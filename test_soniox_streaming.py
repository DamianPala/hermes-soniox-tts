"""Unit tests for the Soniox streaming (WebSocket) TTS provider.

No network: `websockets` is replaced by a scripted fake connection, and the
Hermes streaming contract is stubbed whenever no checkout is reachable. Any
Python >= 3.10 will do::

    python test_soniox_streaming.py

The behaviour suite runs twice: once over the shared connection (the default)
and once over the connection-per-call path the reuse knob falls back to.
"""

import asyncio
import base64
import importlib.util
import json
import os
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

_PLUGIN_DIR = Path(__file__).resolve().parent


def _hermes_paths():
    """Candidate locations of a hermes-agent checkout, most explicit first."""
    from_env = os.environ.get("HERMES_AGENT_PATH")
    if from_env:
        yield Path(from_env)
    # The installed layout: $HERMES_HOME/plugins/<name>/ alongside $HERMES_HOME/hermes-agent/
    yield _PLUGIN_DIR.parents[1] / "hermes-agent"


def _forget(prefix):
    """Drop a half-imported package so the stubs are not shadowed by it."""
    for name in [n for n in sys.modules if n == prefix or n.startswith(f"{prefix}.")]:
        del sys.modules[name]


def _import_hermes():
    """True once a real ``tools.tts_streaming`` is importable."""
    for candidate in (None, *_hermes_paths()):
        if candidate is not None:
            if not (candidate / "tools" / "tts_streaming.py").is_file():
                continue
            sys.path.insert(0, str(candidate))
        try:
            import tools.tts_streaming  # noqa: F401
        except Exception:  # noqa: BLE001 — a checkout missing deps is just "no Hermes"
            _forget("tools")
            if candidate is not None:
                sys.path.pop(0)
            continue
        return True
    return False


def _install_stubs():
    """Stand in for the Hermes modules the streamer imports.

    Lets every test run from a bare clone with no dependencies at all, which
    is what CI has.
    """
    def module(name):
        created = types.ModuleType(name)
        sys.modules[name] = created
        # Bind the submodule onto its parent: mock.patch on Python 3.10
        # resolves dotted targets with getattr() on the parent module, so a
        # bare sys.modules entry is not enough there.
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, created)
        return created

    class StreamingTTSProvider:
        """Shape-compatible stand-in for the real ABC."""

        sample_rate = 24000
        channels = 1
        sample_width = 2

        def __init__(self, tts_config, section):
            self.tts_config = tts_config
            self.section = section

        @staticmethod
        def available():
            raise NotImplementedError

        def stream(self, text):
            raise NotImplementedError

    registry = {}

    def register(name):
        def wrap(cls):
            registry[name] = cls
            return cls

        return wrap

    module("agent")
    module("agent.secret_scope").get_secret = lambda name, default="": default
    module("tools")
    module("tools.tool_backend_helpers").resolve_provider_secret = (
        lambda env_var, provider_id="", config_value="": str(config_value or "")
    )
    module("tools.tts_tool")._load_tts_config = dict
    streaming = module("tools.tts_streaming")
    streaming.StreamingTTSProvider = StreamingTTSProvider
    streaming.register = register
    streaming._REGISTRY = registry


def _load_streamer():
    """Import ``streaming.py`` by path, against whichever Hermes is in play."""
    spec = importlib.util.spec_from_file_location(
        "soniox_streaming_under_test", _PLUGIN_DIR / "streaming.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERMES_AVAILABLE = _import_hermes()
if not HERMES_AVAILABLE:
    _install_stubs()
sx = _load_streamer()

_CONFIG = "tools.tts_tool._load_tts_config"
_RESOLVER = "tools.tool_backend_helpers.resolve_provider_secret"
KEY = "sx-test-key"
TEXT = "Hello there."
WAIT_TIMEOUT = 5.0


def audio_frame(data, *, end=False, stream_id="fake-stream"):
    """A server audio frame carrying *data*, optionally the final one."""
    frame = {"audio": base64.b64encode(data).decode("ascii"), "stream_id": stream_id}
    if end:
        frame["audio_end"] = True
    return json.dumps(frame)


def error_frame(**fields):
    return json.dumps(fields)


class ConnectionClosedOK(Exception):
    """Name-compatible stand-in: the streamer matches on the class name."""


class _FakeSocket:
    """Scripted connection. Script items, consumed in order:

    * ``str`` — returned from ``recv``
    * ``Exception`` — raised from ``recv``
    * ``threading.Event`` — ``recv`` waits for it before moving on

    ``cancelled`` is set the moment a cancel frame goes out, so a script can
    park until the barge-in it is meant to answer.
    """

    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.closed = False
        self.cancelled = threading.Event()
        self.send_error = None  # set to make every further send fail

    async def send(self, message):
        if self.send_error is not None:
            raise self.send_error
        self.sent.append(message)
        try:
            frame = json.loads(message)
        except ValueError:
            return
        if isinstance(frame, dict) and frame.get("cancel"):
            self.cancelled.set()

    async def recv(self):
        while self.script and isinstance(self.script[0], threading.Event):
            while not self.script[0].is_set():
                await asyncio.sleep(0.005)
            self.script.pop(0)
        if not self.script:
            raise ConnectionClosedOK("script exhausted")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    async def close(self):
        self.closed = True


class _FakeConnect:
    """Stands in for ``websockets.connect``: awaitable and a context manager."""

    def __init__(self, socket):
        self._socket = socket

    def __await__(self):
        async def _connected():
            return self._socket

        return _connected().__await__()

    async def __aenter__(self):
        return self._socket

    async def __aexit__(self, *exc_info):
        self._socket.closed = True
        return False


class StreamCase(unittest.TestCase):
    """Base for tests that drive ``SonioxStreamer.stream``.

    ``REUSE`` picks the path under test; the per-call subclasses at the bottom
    of the file flip it.
    """

    REUSE = True

    def setUp(self):
        self.connects = []
        self.sockets = []
        previous = sys.modules.get("websockets")
        self.addCleanup(self._restore, previous)

    @staticmethod
    def _restore(previous):
        if previous is None:
            sys.modules.pop("websockets", None)
        else:
            sys.modules["websockets"] = previous

    def install(self, *scripts):
        """Put a fake `websockets` in place; return the first socket it hands out.

        Each script backs one connection, in order. An ``Exception`` in place
        of a script makes that connection attempt fail. The last entry serves
        every further attempt.
        """
        self.sockets = [
            entry if isinstance(entry, Exception) else _FakeSocket(entry)
            for entry in scripts
        ]
        module = types.ModuleType("websockets")

        def connect(url, **kwargs):
            self.connects.append((url, kwargs))
            entry = self.sockets[min(len(self.connects) - 1, len(self.sockets) - 1)]
            if isinstance(entry, Exception):
                raise entry
            return _FakeConnect(entry)

        module.connect = connect
        sys.modules["websockets"] = module
        return self.sockets[0]

    def streamer(self, **section):
        section.setdefault("api_key", KEY)
        section.setdefault(sx.REUSE_KEY, self.REUSE)
        instance = sx.SonioxStreamer({"soniox": section}, section)
        self.addCleanup(self._retire, instance)
        return instance

    def _retire(self, instance):
        """Stop the shared worker instead of waiting out its idle timer."""
        instance._shutdown(timeout=WAIT_TIMEOUT)
        self.assertIsNone(instance._worker)

    def run_stream(self, script, text=TEXT, **section):
        socket = self.install(script)
        return list(self.streamer(**section).stream(text)), socket

    def wait_until(self, predicate, timeout=WAIT_TIMEOUT):
        """Poll *predicate* — the worker outlives stream() on the shared path."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if predicate():
                return
            time.sleep(0.005)
        self.fail("the worker never reached the expected state")

    @staticmethod
    def frames(socket):
        return [json.loads(frame) for frame in socket.sent]

    @staticmethod
    def cancels(socket):
        return [json.loads(frame) for frame in socket.sent if json.loads(frame).get("cancel")]


class ConfigFrame(StreamCase):
    def config(self, **section):
        _, socket = self.run_stream([audio_frame(b"pcm", end=True)], **section)
        return self.frames(socket)[0]

    def test_defaults(self):
        config = self.config()
        self.assertEqual(config["api_key"], KEY)
        self.assertEqual(config["model"], "tts-rt-v2")
        self.assertEqual(config["voice"], "Bryce")
        self.assertEqual(config["language"], "en")

    def test_audio_format_is_raw_pcm_at_24k(self):
        config = self.config()
        self.assertEqual(config["audio_format"], "pcm_s16le")
        self.assertEqual(config["sample_rate"], 24000)
        self.assertEqual(sx.SonioxStreamer.sample_rate, 24000)

    def test_stream_id_is_present(self):
        self.assertTrue(self.config()["stream_id"])

    def test_section_overrides_the_defaults(self):
        config = self.config(model="tts-rt-v3", voice="Maya", language="pl")
        self.assertEqual(config["model"], "tts-rt-v3")
        self.assertEqual(config["voice"], "Maya")
        self.assertEqual(config["language"], "pl")

    def test_blank_section_values_fall_back(self):
        config = self.config(voice="  ", language="")
        self.assertEqual(config["voice"], "Bryce")
        self.assertEqual(config["language"], "en")

    def test_optional_fields_are_omitted_when_unset(self):
        config = self.config()
        self.assertNotIn("speed", config)
        self.assertNotIn("reduce_silence", config)

    def test_speed_is_passed_through(self):
        self.assertEqual(self.config(speed=1.1)["speed"], 1.1)

    def test_speed_is_clamped_to_the_bounds(self):
        self.assertEqual(self.config(speed=0.1)["speed"], 0.7)
        self.assertEqual(self.config(speed=9)["speed"], 1.3)

    def test_numeric_string_speed_is_accepted(self):
        self.assertEqual(self.config(speed="1.2")["speed"], 1.2)

    def test_junk_speed_is_omitted(self):
        self.assertNotIn("speed", self.config(speed="fast"))

    def test_reduce_silence_only_when_true(self):
        self.assertTrue(self.config(reduce_silence=True)["reduce_silence"])
        self.assertNotIn("reduce_silence", self.config(reduce_silence=False))
        self.assertNotIn("reduce_silence", self.config(reduce_silence="off"))

    def test_every_frame_carries_the_same_stream_id(self):
        _, socket = self.run_stream([audio_frame(b"pcm", end=True)], text="a" * 5000)
        stream_ids = {frame["stream_id"] for frame in self.frames(socket)}
        self.assertEqual(len(stream_ids), 1)
        self.assertTrue(stream_ids.pop())


class LanguageDetection(StreamCase):
    """``tts.soniox.language_detection`` and its per-instance sticky state."""

    ENGLISH = "I will let you know when this is ready, thanks for your patience."
    UNRESOLVED = "OK."
    POLISH = "Dziękuję bardzo za pomoc, wszystko jest już gotowe."

    def frame_language(self, text, **section):
        _, socket = self.run_stream([audio_frame(b"pcm", end=True)], text=text, **section)
        return self.frames(socket)[0]["language"]

    def test_knob_off_uses_the_configured_language(self):
        result = self.frame_language(self.ENGLISH, language="pl", language_detection=False)
        self.assertEqual(result, "pl")

    def test_knob_absent_uses_the_configured_language(self):
        self.assertEqual(self.frame_language(self.ENGLISH, language="pl"), "pl")

    def test_knob_on_detects_english(self):
        result = self.frame_language(self.ENGLISH, language="pl", language_detection=True)
        self.assertEqual(result, "en")

    def test_knob_on_unresolved_text_falls_back_to_the_configured_language(self):
        result = self.frame_language(self.UNRESOLVED, language="pl", language_detection=True)
        self.assertEqual(result, "pl")

    def test_sticky_language_survives_an_unresolved_sentence(self):
        socket = self.install(
            [audio_frame(b"one", end=True), audio_frame(b"two", end=True)]
        )
        streamer = self.streamer(
            language="en", language_detection=True, detect_languages=["pl", "en"]
        )
        list(streamer.stream(self.POLISH))  # detects "pl", becomes sticky
        list(streamer.stream(self.UNRESOLVED))  # unresolved -> sticky "pl", not config "en"
        configs = [frame for frame in self.frames(socket) if "api_key" in frame]
        self.assertEqual([frame["language"] for frame in configs], ["pl", "pl"])

    def test_sticky_seed_falls_back_to_the_configured_language(self):
        # The first sentence is unresolved, so there is no sticky value yet
        # to fall back on: it must use tts.soniox.language, not the second
        # sentence's later result.
        socket = self.install(
            [audio_frame(b"one", end=True), audio_frame(b"two", end=True)]
        )
        streamer = self.streamer(language="pl", language_detection=True)
        list(streamer.stream(self.UNRESOLVED))
        list(streamer.stream(self.ENGLISH))
        configs = [frame for frame in self.frames(socket) if "api_key" in frame]
        self.assertEqual([frame["language"] for frame in configs], ["pl", "en"])

    def test_detect_languages_replaces_the_default_set_and_is_filtered(self):
        section = {
            "language": "en",
            "language_detection": True,
            "detect_languages": ["pl", "xx"],
        }
        self.assertEqual(self.frame_language(self.POLISH, **section), "pl")


class RegionUrl(StreamCase):
    def url_for(self, region=None):
        section = {"region": region} if region is not None else {}
        self.run_stream([audio_frame(b"pcm", end=True)], **section)
        return self.connects[0][0]

    def test_default_region_is_us(self):
        self.assertEqual(self.url_for(), "wss://tts-rt.soniox.com/tts-websocket")

    def test_eu(self):
        self.assertEqual(self.url_for("eu"), "wss://tts-rt.eu.soniox.com/tts-websocket")

    def test_jp(self):
        self.assertEqual(self.url_for("jp"), "wss://tts-rt.jp.soniox.com/tts-websocket")

    def test_case_and_padding_are_ignored(self):
        self.assertEqual(self.url_for("  EU "), "wss://tts-rt.eu.soniox.com/tts-websocket")

    def test_unknown_region_fails_before_connecting(self):
        self.install([audio_frame(b"pcm", end=True)])
        with self.assertRaises(ValueError) as caught:
            list(self.streamer(region="mars").stream(TEXT))
        self.assertIn("mars", str(caught.exception))
        self.assertEqual(self.connects, [])

    def test_missing_key_fails_before_connecting(self):
        self.install([audio_frame(b"pcm", end=True)])
        streamer = sx.SonioxStreamer({}, {})
        with mock.patch(_RESOLVER, return_value=""):
            with self.assertRaises(ValueError) as caught:
                list(streamer.stream(TEXT))
        self.assertIn("SONIOX_API_KEY", str(caught.exception))
        self.assertEqual(self.connects, [])


class TextFrames(StreamCase):
    def texts(self, text):
        _, socket = self.run_stream([audio_frame(b"pcm", end=True)], text=text)
        return self.frames(socket)[1:]

    def test_short_text_is_a_single_closing_frame(self):
        frames = self.texts(TEXT)
        self.assertEqual(len(frames), 1)
        self.assertEqual(frames[0]["text"], TEXT)
        self.assertTrue(frames[0]["text_end"])

    def test_long_text_is_split_under_the_frame_limit(self):
        frames = self.texts("a" * 9001)
        self.assertEqual([len(frame["text"]) for frame in frames], [4000, 4000, 1001])
        self.assertTrue(all(len(frame["text"]) <= 4000 for frame in frames))

    def test_only_the_last_split_frame_ends_the_text(self):
        frames = self.texts("a" * 9001)
        self.assertEqual([frame["text_end"] for frame in frames], [False, False, True])

    def test_split_frames_carry_the_text_verbatim(self):
        text = "".join(str(index % 10) for index in range(8500))
        self.assertEqual("".join(frame["text"] for frame in self.texts(text)), text)

    def test_blank_text_never_connects(self):
        self.install([audio_frame(b"pcm", end=True)])
        self.assertEqual(list(self.streamer().stream("   ")), [])
        self.assertEqual(self.connects, [])


class Audio(StreamCase):
    def test_yields_decoded_chunks_in_order(self):
        chunks, _ = self.run_stream([
            audio_frame(b"one"), audio_frame(b"two"), audio_frame(b"three", end=True),
        ])
        self.assertEqual(chunks, [b"one", b"two", b"three"])

    def test_yields_before_the_stream_ends(self):
        gate = threading.Event()
        socket = self.install([audio_frame(b"first"), gate, audio_frame(b"second", end=True)])
        generator = self.streamer().stream(TEXT)
        try:
            self.assertEqual(next(generator), b"first")  # still mid-connection
            self.assertFalse(gate.is_set())
            gate.set()
            self.assertEqual(list(generator), [b"second"])
        finally:
            generator.close()
        # A per-call connection is torn down with the call; a shared one is
        # kept open for the next sentence, which is the whole point.
        self.assertEqual(socket.closed, not self.REUSE)

    def test_terminated_ends_the_stream(self):
        chunks, _ = self.run_stream([
            audio_frame(b"one"),
            json.dumps({"terminated": True}),
            audio_frame(b"never read", end=True),
        ])
        self.assertEqual(chunks, [b"one"])

    def test_closed_connection_ends_the_stream(self):
        chunks, _ = self.run_stream([audio_frame(b"one")])
        self.assertEqual(chunks, [b"one"])

    def test_unparsable_frames_are_ignored(self):
        chunks, _ = self.run_stream(["not json", "[1, 2]", audio_frame(b"one", end=True)])
        self.assertEqual(chunks, [b"one"])

    def test_bad_base64_costs_only_that_chunk(self):
        chunks, _ = self.run_stream([
            json.dumps({"audio": "a"}), audio_frame(b"one", end=True),
        ])
        self.assertEqual(chunks, [b"one"])

    def test_empty_audio_raises(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_stream([audio_frame(b"", end=True)])
        self.assertIn("no audio", str(caught.exception))

    def test_a_stream_with_no_frames_raises(self):
        with self.assertRaises(RuntimeError):
            self.run_stream([])

    def test_byte_cap_stops_the_stream_cleanly(self):
        with mock.patch.object(sx, "STREAM_BYTE_CAP", 8):
            chunks, socket = self.run_stream([
                audio_frame(b"aaaaaa"), audio_frame(b"bbbbbb"), audio_frame(b"c", end=True),
            ])
        self.assertEqual(chunks, [b"aaaaaa"])
        self.assertTrue(socket.closed)

    def test_a_hung_socket_times_out(self):
        with mock.patch.object(sx, "RECV_TICK", 0.01), \
                mock.patch.object(sx, "MESSAGE_TIMEOUT", 0.03):
            with self.assertRaises(RuntimeError) as caught:
                self.run_stream([threading.Event()])
        self.assertIn("hung", str(caught.exception))


class Errors(StreamCase):
    def test_error_frame_names_the_type_and_the_message(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_stream([error_frame(
                error_code=400, error_type="bad_request", error_message="unknown voice",
            )])
        message = str(caught.exception)
        self.assertIn("bad_request", message)
        self.assertIn("unknown voice", message)
        self.assertIn("400", message)

    def test_unauthenticated_points_at_the_region(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_stream([error_frame(
                error_code=401, error_type="unauthenticated", error_message="bad key",
            )])
        message = str(caught.exception)
        self.assertIn("SONIOX_API_KEY", message)
        self.assertIn("tts.soniox.region", message)

    def test_rate_limit_gets_its_own_hint(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_stream([error_frame(
                error_code=429, error_type="limit_exceeded", error_message="slow down",
            )])
        self.assertIn("Rate limited", str(caught.exception))

    def test_error_after_audio_still_raises(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_stream([
                audio_frame(b"one"),
                error_frame(error_type="internal_error", error_message="boom"),
            ])
        self.assertIn("internal_error", str(caught.exception))

    def test_error_type_alone_is_enough(self):
        with self.assertRaises(RuntimeError) as caught:
            self.run_stream([error_frame(error_type="internal_error")])
        self.assertIn("internal_error", str(caught.exception))


class Cancellation(StreamCase):
    def test_abandoned_generator_cancels_and_stops_the_worker(self):
        socket = self.install([audio_frame(b"one"), threading.Event()])
        with mock.patch.object(sx, "RECV_TICK", 0.05), \
                mock.patch.object(sx, "CANCEL_DRAIN_TIMEOUT", 0.2):
            generator = self.streamer().stream(TEXT)
            self.assertEqual(next(generator), b"one")
            generator.close()
            # The shared worker cancels on its own thread and only hangs up
            # because this script never confirms the cancel.
            self.wait_until(lambda: socket.closed)
        self.assertEqual(len(self.cancels(socket)), 1)
        self.assertEqual(self.cancels(socket)[0]["stream_id"], self.frames(socket)[0]["stream_id"])

    def test_no_worker_thread_survives_the_call(self):
        self.run_stream([audio_frame(b"one", end=True)])
        names = [thread.name for thread in threading.enumerate()]
        self.assertNotIn("soniox-tts-stream", names)


class SharedConnection(StreamCase):
    """The default path: one socket serving every sentence of a reply."""

    def test_two_calls_share_one_connection(self):
        socket = self.install([audio_frame(b"one", end=True), audio_frame(b"two", end=True)])
        streamer = self.streamer()
        self.assertEqual(list(streamer.stream("First.")), [b"one"])
        self.assertEqual(list(streamer.stream("Second.")), [b"two"])
        self.assertEqual(len(self.connects), 1)
        self.assertFalse(socket.closed)
        self.assertEqual(
            [frame.get("text") for frame in self.frames(socket)],
            [None, "First.", None, "Second."],
        )

    def test_every_call_opens_its_own_stream(self):
        socket = self.install([audio_frame(b"one", end=True), audio_frame(b"two", end=True)])
        streamer = self.streamer()
        list(streamer.stream("First."))
        list(streamer.stream("Second."))
        configs = [frame for frame in self.frames(socket) if "api_key" in frame]
        self.assertEqual(len(configs), 2)
        self.assertNotEqual(configs[0]["stream_id"], configs[1]["stream_id"])
        self.assertTrue(all(frame["api_key"] == KEY for frame in configs))

    def test_each_call_gets_only_its_own_audio(self):
        self.install([
            audio_frame(b"one"), audio_frame(b"two", end=True),
            audio_frame(b"three", end=True),
        ])
        streamer = self.streamer()
        self.assertEqual(list(streamer.stream("First.")), [b"one", b"two"])
        self.assertEqual(list(streamer.stream("Second.")), [b"three"])

    def test_late_frames_from_a_finished_stream_are_ignored(self):
        socket = self.install([audio_frame(b"one", end=True)])
        streamer = self.streamer()
        self.assertEqual(list(streamer.stream("First.")), [b"one"])
        stale_id = self.frames(socket)[0]["stream_id"]
        socket.script.extend([
            audio_frame(b"late", stream_id=stale_id),
            audio_frame(b"two", end=True),
        ])
        self.assertEqual(list(streamer.stream("Second.")), [b"two"])
        self.assertEqual(len(self.connects), 1)

    def test_a_late_error_from_a_finished_stream_is_ignored(self):
        socket = self.install([audio_frame(b"one", end=True)])
        streamer = self.streamer()
        list(streamer.stream("First."))
        stale_id = self.frames(socket)[0]["stream_id"]
        socket.script.extend([
            error_frame(error_type="internal_error", stream_id=stale_id),
            audio_frame(b"two", end=True),
        ])
        self.assertEqual(list(streamer.stream("Second.")), [b"two"])

    def test_concurrent_calls_are_served_one_at_a_time(self):
        """Not a supported pattern — but it must queue, not deadlock."""
        self.install([audio_frame(b"one", end=True), audio_frame(b"two", end=True)])
        streamer = self.streamer()
        collected = []
        lock = threading.Lock()

        def speak(text):
            audio = b"".join(streamer.stream(text))
            with lock:
                collected.append(audio)

        threads = [threading.Thread(target=speak, args=(text,))
                   for text in ("First.", "Second.")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=WAIT_TIMEOUT)
            self.assertFalse(thread.is_alive())
        self.assertEqual(sorted(collected), [b"one", b"two"])
        self.assertEqual(len(self.connects), 1)


class Reconnect(StreamCase):
    """An idle-killed socket is the normal case between two sentences."""

    def test_a_dead_socket_is_replaced_transparently(self):
        first = self.install(
            [audio_frame(b"one", end=True)],  # then exhausted: the peer hung up
            [audio_frame(b"two", end=True)],
        )
        streamer = self.streamer()
        self.assertEqual(list(streamer.stream("First.")), [b"one"])
        self.assertEqual(list(streamer.stream("Second.")), [b"two"])
        self.assertEqual(len(self.connects), 2)
        self.assertTrue(first.closed)

    def test_a_socket_that_fails_on_send_is_replaced(self):
        first = self.install(
            [audio_frame(b"one", end=True)], [audio_frame(b"two", end=True)]
        )
        streamer = self.streamer()
        self.assertEqual(list(streamer.stream("First.")), [b"one"])
        # How an idle-killed connection usually announces itself: the next
        # frame out is the one that fails.
        first.send_error = ConnectionClosedOK("idle timeout")
        self.assertEqual(list(streamer.stream("Second.")), [b"two"])
        self.assertEqual(len(self.connects), 2)

    def test_a_failed_reconnect_raises(self):
        self.install([audio_frame(b"one", end=True)], OSError("no route to host"))
        streamer = self.streamer()
        self.assertEqual(list(streamer.stream("First.")), [b"one"])
        with self.assertRaises(OSError):
            list(streamer.stream("Second."))

    def test_only_one_reconnect_is_attempted(self):
        self.install([audio_frame(b"one", end=True)], [], [audio_frame(b"two", end=True)])
        streamer = self.streamer()
        list(streamer.stream("First."))
        with self.assertRaises(RuntimeError):
            list(streamer.stream("Second."))
        self.assertEqual(len(self.connects), 2)

    def test_a_transport_error_after_audio_is_not_retried(self):
        socket = self.install(
            [audio_frame(b"one", end=True), audio_frame(b"two"), OSError("connection reset")],
            [audio_frame(b"three", end=True)],
        )
        streamer = self.streamer()
        self.assertEqual(list(streamer.stream("First.")), [b"one"])
        heard = []
        with self.assertRaises(OSError):
            for chunk in streamer.stream("Second."):
                heard.append(chunk)
        self.assertEqual(heard, [b"two"])  # no silent replay of what was spoken
        self.assertEqual(len(self.connects), 1)
        self.assertTrue(socket.closed)
        self.assertEqual(list(streamer.stream("Third.")), [b"three"])
        self.assertEqual(len(self.connects), 2)

    def test_a_server_error_is_not_retried(self):
        self.install(
            [audio_frame(b"one", end=True), error_frame(error_code=429, error_type="limit_exceeded")],
            [audio_frame(b"two", end=True)],
        )
        streamer = self.streamer()
        list(streamer.stream("First."))
        with self.assertRaises(RuntimeError) as caught:
            list(streamer.stream("Second."))
        self.assertIn("Rate limited", str(caught.exception))
        self.assertEqual(len(self.connects), 1)


class SharedCancellation(StreamCase):
    """Barge-in has to leave the shared socket usable for the next sentence."""

    def test_a_confirmed_cancel_keeps_the_connection(self):
        socket = self.install([audio_frame(b"one")])
        socket.script.append(socket.cancelled)  # parks until the barge-in
        socket.script.append(json.dumps({"terminated": True}))
        socket.script.append(audio_frame(b"two", end=True))
        streamer = self.streamer()
        with mock.patch.object(sx, "RECV_TICK", 0.05):
            generator = streamer.stream("First.")
            self.assertEqual(next(generator), b"one")
            generator.close()
            self.assertEqual(list(streamer.stream("Second.")), [b"two"])
        self.assertEqual(len(self.connects), 1)
        self.assertFalse(socket.closed)

    def test_the_cancel_names_only_the_stream_being_dropped(self):
        socket = self.install([audio_frame(b"one")])
        socket.script.append(socket.cancelled)
        socket.script.append(json.dumps({"terminated": True}))
        socket.script.append(audio_frame(b"two", end=True))
        streamer = self.streamer()
        with mock.patch.object(sx, "RECV_TICK", 0.05):
            generator = streamer.stream("First.")
            next(generator)
            generator.close()
            list(streamer.stream("Second."))
        first_id = self.frames(socket)[0]["stream_id"]
        cancels = self.cancels(socket)
        self.assertEqual([frame["stream_id"] for frame in cancels], [first_id])

    def test_an_unconfirmed_cancel_costs_the_connection(self):
        socket = self.install([audio_frame(b"one"), threading.Event()],
                              [audio_frame(b"two", end=True)])
        streamer = self.streamer()
        with mock.patch.object(sx, "RECV_TICK", 0.05), \
                mock.patch.object(sx, "CANCEL_DRAIN_TIMEOUT", 0.2):
            generator = streamer.stream("First.")
            self.assertEqual(next(generator), b"one")
            generator.close()
            self.wait_until(lambda: socket.closed)
            self.assertEqual(list(streamer.stream("Second.")), [b"two"])
        self.assertEqual(len(self.connects), 2)

    def test_a_generator_dropped_before_its_first_chunk_never_connects(self):
        self.install([audio_frame(b"one", end=True)])
        streamer = self.streamer()
        streamer.stream(TEXT).close()  # nothing was ever pulled
        self.assertEqual(self.connects, [])
        self.assertIsNone(streamer._worker)


class WorkerLifecycle(StreamCase):
    def test_the_worker_is_a_daemon_thread(self):
        self.install([audio_frame(b"one", end=True)])
        streamer = self.streamer()
        list(streamer.stream(TEXT))
        self.assertIsNotNone(streamer._worker)
        self.assertTrue(streamer._worker.daemon)
        self.assertEqual(streamer._worker.name, sx.WORKER_THREAD_NAME)

    def test_the_worker_retires_after_an_idle_stretch(self):
        socket = self.install([audio_frame(b"one", end=True)], [audio_frame(b"two", end=True)])
        streamer = self.streamer()
        with mock.patch.object(sx, "IDLE_SHUTDOWN", 0.05):
            self.assertEqual(list(streamer.stream("First.")), [b"one"])
            self.wait_until(lambda: streamer._worker is None)
            self.assertTrue(socket.closed)
            # The next sentence starts a new worker and a new connection.
            self.assertEqual(list(streamer.stream("Second.")), [b"two"])
        self.assertEqual(len(self.connects), 2)
        self.assertIsNotNone(streamer._worker)

    def test_shutdown_leaves_no_thread_behind(self):
        self.install([audio_frame(b"one", end=True)])
        streamer = self.streamer()
        list(streamer.stream(TEXT))
        streamer._shutdown(timeout=WAIT_TIMEOUT)
        self.assertIsNone(streamer._worker)
        self.assertNotIn(sx.WORKER_THREAD_NAME, [t.name for t in threading.enumerate()])

    def test_shutdown_without_a_worker_is_a_no_op(self):
        self.install([audio_frame(b"one", end=True)])
        self.streamer()._shutdown(timeout=WAIT_TIMEOUT)

    def test_a_crashed_worker_never_leaves_a_caller_waiting(self):
        self.install([audio_frame(b"one", end=True)])
        streamer = self.streamer()

        async def explode(job):
            raise KeyboardInterrupt("worker died")

        with mock.patch.object(streamer, "_run_job", explode):
            with self.assertRaises(RuntimeError) as caught:
                list(streamer.stream("First."))
        self.assertIn("stopped unexpectedly", str(caught.exception))
        self.assertIsNone(streamer._worker)
        self.assertEqual(list(streamer.stream("Second.")), [b"one"])


class ReuseKnob(StreamCase):
    def two_sentences(self):
        """Two sentences down one socket, or one each — whichever the knob picks."""
        self.install(
            [audio_frame(b"one", end=True), audio_frame(b"two", end=True)],
            [audio_frame(b"two", end=True)],
        )

    def calls(self, value):
        """Run two sentences with the knob at *value*; return the connect count."""
        self.two_sentences()
        streamer = self.streamer(**{sx.REUSE_KEY: value})
        self.assertEqual(list(streamer.stream("First.")), [b"one"])
        self.assertEqual(list(streamer.stream("Second.")), [b"two"])
        return len(self.connects)

    def test_default_is_one_shared_connection(self):
        self.two_sentences()
        streamer = sx.SonioxStreamer({}, {"api_key": KEY})
        self.addCleanup(self._retire, streamer)
        list(streamer.stream("First."))
        list(streamer.stream("Second."))
        self.assertEqual(len(self.connects), 1)

    def test_off_values_restore_a_connection_per_call(self):
        for value in (False, "false", "no", "off", "0", "OFF"):
            with self.subTest(value=value):
                self.connects = []
                self.assertEqual(self.calls(value), 2)

    def test_on_values_share_the_connection(self):
        for value in (True, "true", "yes", "on", "1"):
            with self.subTest(value=value):
                self.connects = []
                self.assertEqual(self.calls(value), 1)

    def test_the_off_path_starts_no_shared_worker(self):
        self.install([audio_frame(b"one", end=True)])
        streamer = self.streamer(**{sx.REUSE_KEY: False})
        list(streamer.stream(TEXT))
        self.assertIsNone(streamer._worker)


class Available(unittest.TestCase):
    def check(self, section, *, secret="", installed=True):
        with mock.patch.object(sx, "_websockets_installed", return_value=installed), \
                mock.patch(_CONFIG, return_value={"soniox": section}), \
                mock.patch(_RESOLVER, return_value=secret):
            return sx.SonioxStreamer.available()

    def test_config_key_is_enough(self):
        self.assertTrue(self.check({"api_key": KEY}))

    def test_resolver_key_is_enough(self):
        self.assertTrue(self.check({}, secret=KEY))

    def test_no_key_at_all(self):
        self.assertFalse(self.check({}))

    def test_gate_defaults_to_on(self):
        self.assertTrue(self.check({"api_key": KEY}))

    def test_gate_off_wins_over_a_working_key(self):
        for value in (False, "false", "no", "off", "0"):
            with self.subTest(value=value):
                self.assertFalse(self.check({"api_key": KEY, "streaming": value}))

    def test_gate_on_values(self):
        for value in (True, "true", "yes", "on", "1"):
            with self.subTest(value=value):
                self.assertTrue(self.check({"api_key": KEY, "streaming": value}))

    def test_missing_websockets_package_wins_over_a_working_key(self):
        self.assertFalse(self.check({"api_key": KEY}, installed=False))

    def test_the_package_check_runs_before_the_config_is_read(self):
        with mock.patch.object(sx, "_websockets_installed", return_value=False), \
                mock.patch(_CONFIG, side_effect=AssertionError("must not be read")):
            self.assertFalse(sx.SonioxStreamer.available())

    def test_missing_section_is_not_fatal(self):
        with mock.patch(_CONFIG, return_value={}), mock.patch(_RESOLVER, return_value=""):
            self.assertFalse(sx.SonioxStreamer.available())

    def test_a_broken_config_never_raises(self):
        with mock.patch(_CONFIG, side_effect=RuntimeError("boom")):
            self.assertFalse(sx.SonioxStreamer.available())

    def test_a_broken_resolver_never_raises(self):
        with mock.patch(_CONFIG, return_value={"soniox": {}}), \
                mock.patch(_RESOLVER, side_effect=RuntimeError("boom")):
            self.assertFalse(sx.SonioxStreamer.available())

    def test_a_broken_package_probe_never_raises(self):
        with mock.patch.object(sx, "_websockets_installed", side_effect=RuntimeError("boom")):
            self.assertFalse(sx.SonioxStreamer.available())


class WebsocketsProbe(unittest.TestCase):
    """``available()`` runs every turn, so the probe never imports anything."""

    def forget(self):
        self.enterContext(mock.patch.dict(sys.modules))
        sys.modules.pop("websockets", None)

    def enterContext(self, manager):  # Python 3.10 has no TestCase.enterContext
        value = manager.__enter__()
        self.addCleanup(manager.__exit__, None, None, None)
        return value

    def test_a_spec_means_present(self):
        self.forget()
        with mock.patch.object(sx.importlib.util, "find_spec", return_value=object()):
            self.assertTrue(sx._websockets_installed())

    def test_no_spec_means_missing(self):
        self.forget()
        with mock.patch.object(sx.importlib.util, "find_spec", return_value=None):
            self.assertFalse(sx._websockets_installed())

    def test_an_already_imported_module_counts(self):
        with mock.patch.dict(sys.modules, {"websockets": types.ModuleType("websockets")}):
            self.assertTrue(sx._websockets_installed())

    def test_a_broken_lookup_reads_as_missing(self):
        self.forget()
        with mock.patch.object(sx.importlib.util, "find_spec", side_effect=ValueError("no spec")):
            self.assertFalse(sx._websockets_installed())

    def test_the_probe_does_not_import_the_package(self):
        self.forget()
        sx._websockets_installed()
        self.assertNotIn("websockets", sys.modules)


class Registration(unittest.TestCase):
    def test_registers_the_class_under_soniox(self):
        self.assertTrue(sx.register_streamer())
        registry = sys.modules["tools.tts_streaming"]._REGISTRY
        self.assertIs(registry["soniox"], sx.SonioxStreamer)

    def test_returns_false_without_a_streaming_registry(self):
        with mock.patch.dict(sys.modules, {"tools.tts_streaming": None}):
            self.assertFalse(sx.register_streamer())

    def test_registration_is_idempotent(self):
        self.assertTrue(sx.register_streamer())
        self.assertTrue(sx.register_streamer())
        registry = sys.modules["tools.tts_streaming"]._REGISTRY
        self.assertIs(registry["soniox"], sx.SonioxStreamer)


class Contract(unittest.TestCase):
    def test_subclasses_the_hermes_provider(self):
        from tools.tts_streaming import StreamingTTSProvider

        self.assertTrue(issubclass(sx.SonioxStreamer, StreamingTTSProvider))

    def test_pcm_shape(self):
        self.assertEqual(sx.SonioxStreamer.sample_rate, 24000)
        self.assertEqual(sx.SonioxStreamer.channels, 1)
        self.assertEqual(sx.SonioxStreamer.sample_width, 2)

    def test_instantiates_the_way_the_registry_does(self):
        tts_config = {"soniox": {"voice": "Maya"}}
        streamer = sx.SonioxStreamer(tts_config, tts_config.get("soniox") or {})
        self.assertEqual(streamer.section["voice"], "Maya")
        self.assertEqual(streamer.tts_config, tts_config)

    def test_tolerates_a_missing_section(self):
        streamer = sx.SonioxStreamer(None, None)
        self.assertEqual(streamer.section, {})
        self.assertEqual(streamer.tts_config, {})


# The reuse knob is the regression escape hatch, so the whole behaviour suite
# runs a second time against the connection-per-call path underneath it.
for _case in (ConfigFrame, RegionUrl, TextFrames, Audio, Errors, Cancellation, LanguageDetection):
    _name = f"{_case.__name__}PerCall"
    globals()[_name] = type(_name, (_case,), {"REUSE": False, "__module__": __name__})
del _case, _name


if __name__ == "__main__":
    unittest.main(verbosity=2)
