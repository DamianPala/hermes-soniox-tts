"""Unit tests for the Soniox streaming (WebSocket) TTS provider.

No network: `websockets` is replaced by a scripted fake connection, and the
Hermes streaming contract is stubbed whenever no checkout is reachable. Any
Python >= 3.10 will do::

    python test_soniox_streaming.py
"""

import asyncio
import base64
import importlib.util
import json
import os
import sys
import threading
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
    """

    def __init__(self, script):
        self.script = list(script)
        self.sent = []
        self.closed = False

    async def send(self, message):
        self.sent.append(message)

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


class _FakeConnect:
    def __init__(self, socket):
        self._socket = socket

    async def __aenter__(self):
        return self._socket

    async def __aexit__(self, *exc_info):
        self._socket.closed = True
        return False


class StreamCase(unittest.TestCase):
    """Base for tests that drive ``SonioxStreamer.stream``."""

    def setUp(self):
        self.connects = []
        previous = sys.modules.get("websockets")
        self.addCleanup(self._restore, previous)

    @staticmethod
    def _restore(previous):
        if previous is None:
            sys.modules.pop("websockets", None)
        else:
            sys.modules["websockets"] = previous

    def install(self, script):
        """Put a fake `websockets` in place; return the socket it hands out."""
        socket = _FakeSocket(script)
        module = types.ModuleType("websockets")

        def connect(url, **kwargs):
            self.connects.append((url, kwargs))
            return _FakeConnect(socket)

        module.connect = connect
        sys.modules["websockets"] = module
        return socket

    def streamer(self, **section):
        section.setdefault("api_key", KEY)
        return sx.SonioxStreamer({"soniox": section}, section)

    def run_stream(self, script, text=TEXT, **section):
        socket = self.install(script)
        return list(self.streamer(**section).stream(text)), socket

    @staticmethod
    def frames(socket):
        return [json.loads(frame) for frame in socket.sent]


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
        self.assertTrue(socket.closed)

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
        with mock.patch.object(sx, "RECV_TICK", 0.05):
            generator = self.streamer().stream(TEXT)
            self.assertEqual(next(generator), b"one")
            generator.close()
        cancels = [frame for frame in self.frames(socket) if frame.get("cancel")]
        self.assertEqual(len(cancels), 1)
        self.assertEqual(cancels[0]["stream_id"], self.frames(socket)[0]["stream_id"])
        self.assertTrue(socket.closed)

    def test_no_worker_thread_survives_the_call(self):
        self.run_stream([audio_frame(b"one", end=True)])
        names = [thread.name for thread in threading.enumerate()]
        self.assertNotIn("soniox-tts-stream", names)


class Available(unittest.TestCase):
    def check(self, section, *, secret=""):
        with mock.patch(_CONFIG, return_value={"soniox": section}), \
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


if __name__ == "__main__":
    unittest.main(verbosity=2)
