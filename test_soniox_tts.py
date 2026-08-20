"""Unit tests for the Soniox TTS plugin.

No network: the config helpers run directly, and the HTTP flow runs against a
scripted fake session. Any Python >= 3.10 with `requests` will do; the Hermes
virtualenv additionally runs the Hermes-specific checks::

    python test_soniox_tts.py
"""

import importlib.util
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

_PLUGIN_DIR = Path(__file__).resolve().parent


BUILTIN_TTS_NAMES = frozenset({
    "edge", "elevenlabs", "openai", "minimax", "xai", "mistral", "gemini",
    "neutts", "kittentts", "piper", "deepinfra",
})


def _hermes_paths():
    """Candidate locations of a hermes-agent checkout, most explicit first."""
    from_env = os.environ.get("HERMES_AGENT_PATH")
    if from_env:
        yield Path(from_env)
    # The installed layout: $HERMES_HOME/plugins/<name>/ alongside $HERMES_HOME/hermes-agent/
    yield _PLUGIN_DIR.parents[1] / "hermes-agent"


def _install_stubs():
    """Stand in for the Hermes modules the plugin imports.

    Lets the pure-logic tests run from a bare clone with nothing but
    `requests` installed, which is what CI has. Tests that need the real
    Hermes assert against HERMES_AVAILABLE and skip themselves.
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

    class TTSProvider:
        """Shape-compatible stand-in for the real ABC."""

        @property
        def name(self):
            raise NotImplementedError

        @property
        def display_name(self):
            return self.name.title()

        @property
        def voice_compatible(self):
            return False

        def is_available(self):
            return True

        def list_voices(self):
            return []

        def list_models(self):
            return []

        def default_model(self):
            models = self.list_models()
            return models[0].get("id") if models else None

        def default_voice(self):
            voices = self.list_voices()
            return voices[0].get("id") if voices else None

        def get_setup_schema(self):
            return {"name": self.display_name, "badge": "", "tag": "", "env_vars": []}

        def synthesize(self, text, output_path, *, voice=None, model=None,
                       speed=None, format="mp3", **extra):
            raise NotImplementedError

        def stream(self, text, *, voice=None, model=None, format="opus", **extra):
            raise NotImplementedError(
                f"TTS provider {self.name!r} does not implement streaming synthesis."
            )

    module("agent")
    module("agent.tts_provider").TTSProvider = TTSProvider
    module("agent.secret_scope").get_secret = lambda name, default="": default
    module("agent.tts_registry")._BUILTIN_NAMES = BUILTIN_TTS_NAMES
    module("utils").is_truthy_value = lambda value, default=False: (
        value if isinstance(value, bool)
        else default if value is None
        else str(value).strip().lower() in {"1", "true", "yes", "on"}
    )
    module("tools")
    module("tools.tool_backend_helpers").resolve_provider_secret = (
        lambda env_var, provider_id="", config_value="": str(config_value or "")
    )


def _load_plugin():
    """Import the plugin module against a real Hermes when one is reachable."""
    global HERMES_AVAILABLE
    try:
        import agent.tts_provider  # noqa: F401
        HERMES_AVAILABLE = True
    except ImportError:
        for candidate in _hermes_paths():
            if (candidate / "agent" / "tts_provider.py").is_file():
                sys.path.insert(0, str(candidate))
                HERMES_AVAILABLE = True
                break
        else:
            _install_stubs()
            HERMES_AVAILABLE = False

    spec = importlib.util.spec_from_file_location(
        "soniox_tts_under_test", _PLUGIN_DIR / "__init__.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


HERMES_AVAILABLE = False
sx = _load_plugin()
needs_hermes = unittest.skipUnless(
    HERMES_AVAILABLE, "no hermes-agent checkout (set HERMES_AGENT_PATH to run)"
)

_RESOLVER = "tools.tool_backend_helpers.resolve_provider_secret"

MP3 = b"ID3\x03\x00\x00\x00" + b"\x00" * 32
MP3_SYNC = b"\xff\xfb\x90\x64" + b"\x00" * 32
WAV = b"RIFF\x24\x00\x00\x00WAVEfmt " + b"\x00" * 16
OGG = b"OggS\x00\x02" + b"\x00" * 32
FLAC = b"fLaC\x00\x00\x00\x22" + b"\x00" * 32
JSON_BODY = b'{"error_type": "internal_error"}'


class _FakeResponse:
    def __init__(self, content=b"", *, status_code=200, payload=None, text=""):
        self.content = content
        self.status_code = status_code
        self._payload = payload
        self.text = text

    def json(self):
        if isinstance(self._payload, Exception):
            raise self._payload
        if self._payload is None:
            raise ValueError("no json body")
        return self._payload


class _FakeSession:
    """Scripted stand-in for requests.Session that records every call."""

    def __init__(self, responses, *, repeat_last=False):
        self._responses = list(responses)
        self._repeat_last = repeat_last
        self._last = None
        self.headers = {}
        self.calls = []
        self.closed = False

    def _next(self, method, url, kwargs):
        self.calls.append((method, url, kwargs))
        if not self._responses:
            if self._repeat_last and self._last is not None:
                return self._last
            raise AssertionError(f"unscripted {method} {url}")
        nxt = self._responses.pop(0)
        if isinstance(nxt, Exception):
            raise nxt
        self._last = nxt
        return self._last

    def post(self, url, **kwargs):
        return self._next("POST", url, kwargs)

    def get(self, url, **kwargs):
        return self._next("GET", url, kwargs)

    def close(self):
        self.closed = True


class TextValue(unittest.TestCase):
    def test_returns_first_non_blank(self):
        self.assertEqual(sx._text_value("a", "b"), "a")

    def test_skips_blank_and_none(self):
        self.assertEqual(sx._text_value(None, "   ", "b"), "b")

    def test_strips(self):
        self.assertEqual(sx._text_value("  padded  "), "padded")

    def test_falls_back_to_default(self):
        self.assertEqual(sx._text_value(None, "", default="fallback"), "fallback")

    def test_default_is_empty_string(self):
        self.assertEqual(sx._text_value(None), "")

    def test_coerces_non_strings(self):
        self.assertEqual(sx._text_value(7), "7")


class Clamp(unittest.TestCase):
    def test_uses_default_for_junk(self):
        self.assertEqual(sx._clamp(None, 5.0, (1.0, 10.0)), 5.0)
        self.assertEqual(sx._clamp("abc", 5.0, (1.0, 10.0)), 5.0)
        self.assertEqual(sx._clamp(0, 5.0, (1.0, 10.0)), 5.0)
        self.assertEqual(sx._clamp(-3, 5.0, (1.0, 10.0)), 5.0)

    def test_pins_to_bounds(self):
        self.assertEqual(sx._clamp(0.001, 5.0, (1.0, 10.0)), 1.0)
        self.assertEqual(sx._clamp(86400, 5.0, (1.0, 10.0)), 10.0)

    def test_accepts_in_range_and_strings(self):
        self.assertEqual(sx._clamp(7, 5.0, (1.0, 10.0)), 7.0)
        self.assertEqual(sx._clamp("2.5", 5.0, (1.0, 10.0)), 2.5)


class Speed(unittest.TestCase):
    def test_config_beats_dispatcher(self):
        self.assertEqual(sx._speed(1.2, 0.9), 1.2)

    def test_dispatcher_used_without_config(self):
        self.assertEqual(sx._speed(None, 0.9), 0.9)

    def test_omitted_when_neither_is_set(self):
        self.assertIsNone(sx._speed(None, None))

    def test_clamps_to_the_lower_bound(self):
        self.assertEqual(sx._speed(0.1, None), 0.7)

    def test_clamps_to_the_upper_bound(self):
        self.assertEqual(sx._speed(3.0, None), 1.3)

    def test_clamps_the_dispatcher_value_too(self):
        self.assertEqual(sx._speed(None, 5.0), 1.3)

    def test_junk_config_falls_through_to_dispatcher(self):
        self.assertEqual(sx._speed("fast", 1.1), 1.1)

    def test_numeric_string_is_accepted(self):
        self.assertEqual(sx._speed("1.1", None), 1.1)

    def test_junk_everywhere_is_omitted(self):
        self.assertIsNone(sx._speed("fast", "slow"))


class AudioFormat(unittest.TestCase):
    def test_direct_mappings(self):
        self.assertEqual(sx._audio_format("mp3"), "mp3")
        self.assertEqual(sx._audio_format("wav"), "wav")
        self.assertEqual(sx._audio_format("flac"), "flac")
        self.assertEqual(sx._audio_format("opus"), "opus")

    def test_ogg_maps_to_opus(self):
        self.assertEqual(sx._audio_format("ogg"), "opus")

    def test_unknown_falls_back_to_mp3(self):
        self.assertEqual(sx._audio_format("aiff"), "mp3")

    def test_missing_falls_back_to_mp3(self):
        self.assertEqual(sx._audio_format(None), "mp3")
        self.assertEqual(sx._audio_format(""), "mp3")

    def test_case_and_padding_are_ignored(self):
        self.assertEqual(sx._audio_format("  OGG "), "opus")


class LooksLikeAudio(unittest.TestCase):
    def test_mp3_id3_tag(self):
        self.assertTrue(sx._looks_like_audio(MP3, "mp3"))

    def test_mp3_frame_sync(self):
        self.assertTrue(sx._looks_like_audio(MP3_SYNC, "mp3"))

    def test_mp3_rejects_json(self):
        self.assertFalse(sx._looks_like_audio(JSON_BODY, "mp3"))

    def test_mp3_rejects_a_single_sync_byte(self):
        self.assertFalse(sx._looks_like_audio(b"\xff", "mp3"))

    def test_mp3_rejects_a_broken_sync(self):
        self.assertFalse(sx._looks_like_audio(b"\xff\x0f", "mp3"))

    def test_wav(self):
        self.assertTrue(sx._looks_like_audio(WAV, "wav"))
        self.assertFalse(sx._looks_like_audio(MP3, "wav"))

    def test_opus(self):
        self.assertTrue(sx._looks_like_audio(OGG, "opus"))
        self.assertFalse(sx._looks_like_audio(MP3, "opus"))

    def test_flac(self):
        self.assertTrue(sx._looks_like_audio(FLAC, "flac"))
        self.assertFalse(sx._looks_like_audio(WAV, "flac"))

    def test_every_format_rejects_a_json_body(self):
        for audio_format in ("mp3", "wav", "opus", "flac"):
            with self.subTest(audio_format=audio_format):
                self.assertFalse(sx._looks_like_audio(JSON_BODY, audio_format))

    def test_every_format_rejects_an_empty_body(self):
        for audio_format in ("mp3", "wav", "opus", "flac"):
            with self.subTest(audio_format=audio_format):
                self.assertFalse(sx._looks_like_audio(b"", audio_format))


class Json(unittest.TestCase):
    def test_returns_mapping(self):
        self.assertEqual(sx._json(_FakeResponse(payload={"id": "x"})), {"id": "x"})

    def test_tolerates_non_json_body(self):
        self.assertEqual(sx._json(_FakeResponse()), {})

    def test_tolerates_non_mapping_json(self):
        self.assertEqual(sx._json(_FakeResponse(payload=[1, 2, 3])), {})


class Region(unittest.TestCase):
    def test_defaults_to_us(self):
        self.assertEqual(sx._base_url({}), "https://tts-rt.soniox.com")
        self.assertEqual(sx._metadata_url({}), "https://api.soniox.com")

    def test_eu(self):
        self.assertEqual(sx._base_url({"region": "eu"}), "https://tts-rt.eu.soniox.com")
        self.assertEqual(sx._metadata_url({"region": "eu"}), "https://api.eu.soniox.com")

    def test_jp(self):
        self.assertEqual(sx._base_url({"region": "jp"}), "https://tts-rt.jp.soniox.com")
        self.assertEqual(sx._metadata_url({"region": "jp"}), "https://api.jp.soniox.com")

    def test_case_and_padding_are_ignored(self):
        self.assertEqual(sx._base_url({"region": " EU "}), "https://tts-rt.eu.soniox.com")

    def test_unknown_region_has_no_host(self):
        self.assertIsNone(sx._base_url({"region": "mars"}))
        self.assertIsNone(sx._metadata_url({"region": "mars"}))

    def test_blank_region_is_the_default(self):
        self.assertEqual(sx._base_url({"region": "   "}), sx.BASE_URL)


class Payload(unittest.TestCase):
    def build(self, cfg=None, *, voice=None, model=None, speed=None, format="mp3", text="hi"):
        return sx.SonioxTTSProvider._payload(
            text, cfg or {}, voice=voice, model=model, speed=speed, format=format
        )

    def test_defaults(self):
        payload = self.build()
        self.assertEqual(payload["model"], sx.DEFAULT_MODEL)
        self.assertEqual(payload["voice"], sx.DEFAULT_VOICE)
        self.assertEqual(payload["language"], "en")
        self.assertEqual(payload["audio_format"], "mp3")

    def test_text_is_carried_verbatim(self):
        self.assertEqual(self.build(text="  spaced  ")["text"], "  spaced  ")

    def test_config_model_beats_the_dispatcher(self):
        payload = self.build({"model": "tts-rt-v3"}, model="tts-rt-v1")
        self.assertEqual(payload["model"], "tts-rt-v3")

    def test_dispatcher_model_used_without_config(self):
        self.assertEqual(self.build(model="tts-rt-v1")["model"], "tts-rt-v1")

    def test_config_voice_beats_the_dispatcher(self):
        payload = self.build({"voice": "Maya"}, voice="alloy")
        self.assertEqual(payload["voice"], "Maya")

    def test_dispatcher_voice_used_without_config(self):
        self.assertEqual(self.build(voice="Adrian")["voice"], "Adrian")

    def test_blank_config_voice_is_ignored(self):
        self.assertEqual(self.build({"voice": "  "}, voice="Adrian")["voice"], "Adrian")

    def test_language_from_config(self):
        self.assertEqual(self.build({"language": "pl"})["language"], "pl")

    def test_blank_language_falls_back_to_en(self):
        self.assertEqual(self.build({"language": " "})["language"], "en")

    def test_speed_is_omitted_when_unset(self):
        self.assertNotIn("speed", self.build())

    def test_speed_from_config_is_clamped(self):
        self.assertEqual(self.build({"speed": 9})["speed"], 1.3)

    def test_speed_from_the_dispatcher(self):
        self.assertEqual(self.build(speed=1.1)["speed"], 1.1)

    def test_reduce_silence_only_when_true(self):
        self.assertNotIn("reduce_silence", self.build())
        self.assertNotIn("reduce_silence", self.build({"reduce_silence": False}))
        self.assertTrue(self.build({"reduce_silence": True})["reduce_silence"])
        self.assertTrue(self.build({"reduce_silence": "yes"})["reduce_silence"])

    def test_format_mapping(self):
        self.assertEqual(self.build(format="ogg")["audio_format"], "opus")
        self.assertEqual(self.build(format="wav")["audio_format"], "wav")
        self.assertEqual(self.build(format="aiff")["audio_format"], "mp3")

    def test_carries_no_stray_fields(self):
        cfg = {"api_key": "k", "region": "eu", "timeout": 90, "max_text_length": 2000}
        self.assertEqual(
            set(self.build(cfg)),
            {"text", "model", "voice", "language", "audio_format"},
        )

    def test_full_payload_keys_with_options(self):
        cfg = {"speed": 1.1, "reduce_silence": True}
        self.assertEqual(
            set(self.build(cfg)),
            {"text", "model", "voice", "language", "audio_format", "speed", "reduce_silence"},
        )


class ApiKeyResolution(unittest.TestCase):
    """`tts.soniox.api_key` > env/.env/credential pool, and the import fallback."""

    def test_config_key_wins_without_touching_the_resolver(self):
        with mock.patch(_RESOLVER) as resolver:
            self.assertEqual(
                sx.SonioxTTSProvider._api_key({"api_key": "  from-config  "}),
                "from-config",
            )
        resolver.assert_not_called()

    def test_falls_back_to_shared_resolver(self):
        with mock.patch(_RESOLVER, return_value="from-pool") as resolver:
            self.assertEqual(sx.SonioxTTSProvider._api_key({}), "from-pool")
        resolver.assert_called_once_with("SONIOX_API_KEY", "soniox")

    def test_degrades_to_get_secret_when_helper_is_missing(self):
        import builtins

        real_import = builtins.__import__

        def fake_import(name, *args, **kwargs):
            if name == "tools.tool_backend_helpers":
                raise ImportError("moved in a future Hermes")
            return real_import(name, *args, **kwargs)

        with mock.patch.object(builtins, "__import__", side_effect=fake_import), \
                mock.patch("agent.secret_scope.get_secret", return_value="from-env"):
            self.assertEqual(sx.SonioxTTSProvider._api_key({}), "from-env")

    def test_blank_config_key_is_ignored(self):
        with mock.patch(_RESOLVER, return_value="from-env"):
            self.assertEqual(sx.SonioxTTSProvider._api_key({"api_key": "   "}), "from-env")


class SynthesizeBase(unittest.TestCase):
    def setUp(self):
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, directory, ignore_errors=True)
        self.output = directory / "speech.mp3"
        self.provider = sx.SonioxTTSProvider()

    def synthesize(self, responses, *, cfg=None, key="test-key", session=None, **kwargs):
        session = session or _FakeSession(responses)
        with mock.patch.object(sx.requests, "Session", return_value=session), \
                mock.patch.object(sx, "_tts_section", return_value=cfg or {}), \
                mock.patch.object(sx.time, "sleep") as sleep, \
                mock.patch(_RESOLVER, return_value=key):
            try:
                result = self.provider.synthesize("hello there", str(self.output), **kwargs)
            finally:
                self.sleeps = [call.args[0] for call in sleep.call_args_list]
        return result, session

    def failure(self, responses, **kwargs):
        with self.assertRaises(ValueError) as caught:
            self.synthesize(responses, **kwargs)
        return str(caught.exception)


class Synthesize(SynthesizeBase):
    """The single POST, its payload, and the file it writes."""

    def test_writes_the_audio_and_returns_the_path(self):
        result, _ = self.synthesize([_FakeResponse(MP3)])
        self.assertEqual(result, str(self.output))
        self.assertEqual(self.output.read_bytes(), MP3)

    def test_posts_to_the_synthesis_endpoint(self):
        _, session = self.synthesize([_FakeResponse(MP3)])
        method, url, _ = session.calls[0]
        self.assertEqual((method, url), ("POST", f"{sx.BASE_URL}/tts"))
        self.assertEqual(len(session.calls), 1)

    def test_authorizes_with_bearer_token(self):
        _, session = self.synthesize([_FakeResponse(MP3)], key="secret-key")
        self.assertEqual(session.headers["Authorization"], "Bearer secret-key")

    def test_sends_the_payload_as_json(self):
        _, session = self.synthesize([_FakeResponse(MP3)], cfg={"voice": "Maya"})
        payload = session.calls[0][2]["json"]
        self.assertEqual(payload["text"], "hello there")
        self.assertEqual(payload["voice"], "Maya")

    def test_config_beats_the_dispatcher_kwargs(self):
        _, session = self.synthesize(
            [_FakeResponse(MP3)],
            cfg={"voice": "Maya", "model": "tts-rt-v3", "speed": 0.8},
            voice="alloy", model="gpt-4o-mini-tts", speed=1.25,
        )
        payload = session.calls[0][2]["json"]
        self.assertEqual(
            (payload["voice"], payload["model"], payload["speed"]),
            ("Maya", "tts-rt-v3", 0.8),
        )

    def test_format_kwarg_reaches_the_payload(self):
        _, session = self.synthesize([_FakeResponse(WAV)], format="wav")
        self.assertEqual(session.calls[0][2]["json"]["audio_format"], "wav")

    def test_default_timeout(self):
        _, session = self.synthesize([_FakeResponse(MP3)])
        self.assertEqual(session.calls[0][2]["timeout"], (sx.CONNECT_TIMEOUT, 120.0))

    def test_config_timeout_is_clamped(self):
        _, session = self.synthesize([_FakeResponse(MP3)], cfg={"timeout": 5})
        self.assertEqual(session.calls[0][2]["timeout"], (sx.CONNECT_TIMEOUT, 30.0))

    def test_eu_region_moves_the_call(self):
        _, session = self.synthesize([_FakeResponse(MP3)], cfg={"region": "eu"})
        self.assertEqual(session.calls[0][1], "https://tts-rt.eu.soniox.com/tts")

    def test_extra_kwargs_are_ignored(self):
        result, _ = self.synthesize([_FakeResponse(MP3)], instructions="whisper it")
        self.assertEqual(result, str(self.output))

    def test_session_is_closed_after_success(self):
        _, session = self.synthesize([_FakeResponse(MP3)])
        self.assertTrue(session.closed)

    def test_session_is_closed_after_failure(self):
        session = _FakeSession([_FakeResponse(b"", status_code=400)])
        self.failure([], session=session)
        self.assertTrue(session.closed)

    def test_every_format_round_trips(self):
        for fmt, body in (("mp3", MP3), ("wav", WAV), ("ogg", OGG), ("flac", FLAC)):
            with self.subTest(fmt=fmt):
                result, _ = self.synthesize([_FakeResponse(body)], format=fmt)
                self.assertEqual(self.output.read_bytes(), body)
                self.assertEqual(result, str(self.output))


class SynthesizeGuards(SynthesizeBase):
    """Failures that must happen before any HTTP call."""

    def test_missing_key_names_every_place_it_can_live(self):
        session = _FakeSession([])
        message = self.failure([], key="", session=session)
        self.assertIn("SONIOX_API_KEY", message)
        self.assertIn(".env", message)
        self.assertIn("tts.soniox.api_key", message)
        self.assertEqual(session.calls, [])

    def test_unknown_region_fails_before_any_request(self):
        session = _FakeSession([])
        message = self.failure([], cfg={"region": "mars"}, session=session)
        self.assertIn("unknown tts.soniox.region 'mars'", message)
        self.assertIn("eu, jp, us", message)
        self.assertEqual(session.calls, [])

    def test_nothing_is_written_when_a_guard_trips(self):
        self.failure([], key="", session=_FakeSession([]))
        self.assertFalse(self.output.exists())


class SynthesizeErrors(SynthesizeBase):
    """Non-200 responses, mapped to actionable messages."""

    def error(self, status, payload=None, text=""):
        # repeat_last so a transient status can exhaust its retries here; the
        # retry counts themselves are asserted in SynthesizeRetries.
        response = _FakeResponse(b"", status_code=status, payload=payload, text=text)
        return self.failure([], session=_FakeSession([response], repeat_last=True))

    def test_401_points_at_the_key_and_the_region(self):
        message = self.error(401, {"error_type": "unauthenticated", "error_message": "bad key"})
        self.assertIn("HTTP 401", message)
        self.assertIn("SONIOX_API_KEY", message)
        self.assertIn("tts.soniox.region", message)
        self.assertIn("bad key", message)

    def test_unauthenticated_error_type_under_another_status(self):
        message = self.error(403, {"error_type": "unauthenticated"})
        self.assertIn("tts.soniox.region", message)

    def test_413_explains_the_two_minute_cap(self):
        message = self.error(413, {"error_type": "max_audio_duration_reached"})
        self.assertIn("2 minutes", message)
        self.assertIn("tts.soniox.max_text_length", message)

    def test_duration_error_type_under_another_status(self):
        message = self.error(400, {"error_type": "max_audio_duration_reached"})
        self.assertIn("2 minutes", message)

    def test_429_says_rate_limited(self):
        message = self.error(429, {"error_type": "limit_exceeded"})
        self.assertIn("Rate limited", message)

    def test_500_carries_type_message_and_status(self):
        message = self.error(
            500, {"error_type": "internal_error", "error_message": "upstream exploded"}
        )
        self.assertIn("HTTP 500", message)
        self.assertIn("internal_error", message)
        self.assertIn("upstream exploded", message)

    def test_non_json_error_body_falls_back_to_text(self):
        message = self.error(502, text="<html>bad gateway</html>")
        self.assertIn("HTTP 502", message)
        self.assertIn("bad gateway", message)

    def test_error_body_is_capped(self):
        message = self.error(400, {"error_message": "x" * 5000})
        self.assertLess(len(message), 600)

    def test_nothing_is_written_on_an_error(self):
        self.error(400, {"error_message": "nope"})
        self.assertFalse(self.output.exists())

    def test_connection_error_is_reported(self):
        session = _FakeSession([sx.requests.ConnectionError("connection reset")] * 3)
        message = self.failure([], session=session)
        self.assertIn("Soniox TTS request failed", message)
        self.assertIn("connection reset", message)


class SynthesizeBodyValidation(SynthesizeBase):
    """A 200 whose body is not the audio it claims to be."""

    def test_empty_body(self):
        message = self.failure([_FakeResponse(b"")])
        self.assertIn("empty response body", message)
        self.assertIn("trailers", message)

    def test_json_instead_of_audio(self):
        message = self.failure([_FakeResponse(JSON_BODY)])
        self.assertIn("not mp3 audio", message)
        self.assertIn("trailers", message)

    def test_truncated_body(self):
        message = self.failure([_FakeResponse(b"\xff")])
        self.assertIn("not mp3 audio", message)

    def test_wrong_container_for_the_requested_format(self):
        message = self.failure([_FakeResponse(MP3)], format="wav")
        self.assertIn("not wav audio", message)

    def test_ogg_request_accepts_an_opus_body(self):
        result, _ = self.synthesize([_FakeResponse(OGG)], format="ogg")
        self.assertEqual(result, str(self.output))

    def test_nothing_is_written_when_the_body_is_rejected(self):
        self.failure([_FakeResponse(JSON_BODY)])
        self.assertFalse(self.output.exists())

    def test_a_stale_file_is_left_untouched_on_rejection(self):
        self.output.write_bytes(b"previous take")
        self.failure([_FakeResponse(b"")])
        self.assertEqual(self.output.read_bytes(), b"previous take")


class SynthesizeRetries(SynthesizeBase):
    """Retry the transient, fail fast on everything else."""

    def test_retries_a_500(self):
        responses = [_FakeResponse(b"", status_code=500), _FakeResponse(MP3)]
        result, session = self.synthesize(responses)
        self.assertEqual(result, str(self.output))
        self.assertEqual(len(session.calls), 2)

    def test_retries_a_429(self):
        responses = [_FakeResponse(b"", status_code=429), _FakeResponse(MP3)]
        _, session = self.synthesize(responses)
        self.assertEqual(len(session.calls), 2)

    def test_retries_a_connection_error(self):
        responses = [sx.requests.ConnectionError("reset"), _FakeResponse(MP3)]
        _, session = self.synthesize(responses)
        self.assertEqual(len(session.calls), 2)

    def test_retries_a_read_timeout(self):
        responses = [sx.requests.ReadTimeout("slow"), _FakeResponse(MP3)]
        _, session = self.synthesize(responses)
        self.assertEqual(len(session.calls), 2)

    def test_does_not_retry_a_400(self):
        session = _FakeSession([_FakeResponse(b"", status_code=400)])
        self.failure([], session=session)
        self.assertEqual(len(session.calls), 1)

    def test_does_not_retry_a_401(self):
        session = _FakeSession([_FakeResponse(b"", status_code=401)])
        self.failure([], session=session)
        self.assertEqual(len(session.calls), 1)

    def test_does_not_retry_a_413(self):
        session = _FakeSession([_FakeResponse(b"", status_code=413)])
        self.failure([], session=session)
        self.assertEqual(len(session.calls), 1)

    def test_gives_up_after_three_attempts(self):
        session = _FakeSession([_FakeResponse(b"", status_code=503)], repeat_last=True)
        message = self.failure([], session=session)
        self.assertEqual(len(session.calls), sx.MAX_ATTEMPTS)
        self.assertIn("HTTP 503", message)

    def test_backs_off_between_attempts(self):
        session = _FakeSession([_FakeResponse(b"", status_code=503)], repeat_last=True)
        self.failure([], session=session)
        self.assertEqual(self.sleeps, list(sx.RETRY_BACKOFF))

    def test_does_not_sleep_on_the_happy_path(self):
        self.synthesize([_FakeResponse(MP3)])
        self.assertEqual(self.sleeps, [])

    def test_does_not_sleep_after_a_fatal_status(self):
        session = _FakeSession([_FakeResponse(b"", status_code=400)])
        self.failure([], session=session)
        self.assertEqual(self.sleeps, [])

    def test_a_rejected_body_is_not_retried(self):
        session = _FakeSession([_FakeResponse(JSON_BODY)])
        self.failure([], session=session)
        self.assertEqual(len(session.calls), 1)


CATALOG = {
    "models": [
        {
            "id": "tts-rt-v1",
            "name": "Soniox TTS v1",
            "voices": [{"id": "Ancient", "gender": "male"}],
        },
        {
            "id": "tts-rt-v2",
            "name": "Soniox TTS v2",
            "languages": ["en", "pl"],
            "voices": [
                {"id": "Bryce", "gender": "male", "description": "warm narrator"},
                {"id": "Maya", "gender": "female"},
            ],
        },
    ],
}


class Voices(unittest.TestCase):
    """Live catalog fetch, and the fallback list behind every failure mode."""

    def setUp(self):
        self.provider = sx.SonioxTTSProvider()

    def list_voices(self, responses, *, cfg=None, key="test-key", session=None):
        session = session or _FakeSession(responses)
        with mock.patch.object(sx.requests, "Session", return_value=session), \
                mock.patch.object(sx, "_tts_section", return_value=cfg or {}), \
                mock.patch(_RESOLVER, return_value=key):
            return self.provider.list_voices(), session

    def test_reads_the_configured_model_voices(self):
        voices, _ = self.list_voices([_FakeResponse(payload=CATALOG)])
        self.assertEqual([voice["id"] for voice in voices], ["Bryce", "Maya"])

    def test_hits_the_metadata_host(self):
        _, session = self.list_voices([_FakeResponse(payload=CATALOG)])
        method, url, kwargs = session.calls[0]
        self.assertEqual((method, url), ("GET", f"{sx.METADATA_URL}/v1/tts-models"))
        self.assertEqual(kwargs["timeout"], sx.METADATA_TIMEOUT)

    def test_authorizes_with_bearer_token(self):
        _, session = self.list_voices([_FakeResponse(payload=CATALOG)], key="k")
        self.assertEqual(session.headers["Authorization"], "Bearer k")

    def test_follows_the_configured_region(self):
        _, session = self.list_voices([_FakeResponse(payload=CATALOG)], cfg={"region": "jp"})
        self.assertEqual(session.calls[0][1], "https://api.jp.soniox.com/v1/tts-models")

    def test_selects_the_configured_model(self):
        voices, _ = self.list_voices(
            [_FakeResponse(payload=CATALOG)], cfg={"model": "tts-rt-v1"}
        )
        self.assertEqual([voice["id"] for voice in voices], ["Ancient"])

    def test_falls_back_to_the_first_model_when_the_id_is_absent(self):
        voices, _ = self.list_voices(
            [_FakeResponse(payload=CATALOG)], cfg={"model": "tts-rt-v9"}
        )
        self.assertEqual([voice["id"] for voice in voices], ["Ancient"])

    def test_maps_description_and_gender(self):
        voices, _ = self.list_voices([_FakeResponse(payload=CATALOG)])
        self.assertEqual(voices[0]["display"], "Bryce (warm narrator)")
        self.assertEqual(voices[0]["gender"], "male")
        self.assertNotIn("display", voices[1])

    def test_skips_malformed_entries(self):
        catalog = {"models": [{"id": "tts-rt-v2", "voices": ["junk", {}, {"id": "Maya"}]}]}
        voices, _ = self.list_voices([_FakeResponse(payload=catalog)])
        self.assertEqual([voice["id"] for voice in voices], ["Maya"])

    def test_session_is_closed(self):
        _, session = self.list_voices([_FakeResponse(payload=CATALOG)])
        self.assertTrue(session.closed)

    # -- fallbacks ---------------------------------------------------------

    def assertFallback(self, voices):
        ids = [voice["id"] for voice in voices]
        self.assertEqual(ids[0], sx.DEFAULT_VOICE)
        self.assertEqual(ids, list(sx.FALLBACK_VOICES))
        self.assertIn("Maya", ids)

    def test_without_a_key(self):
        session = _FakeSession([])
        voices, _ = self.list_voices([], key="", session=session)
        self.assertFallback(voices)
        self.assertEqual(session.calls, [])

    def test_with_an_unknown_region(self):
        session = _FakeSession([])
        voices, _ = self.list_voices([], cfg={"region": "mars"}, session=session)
        self.assertFallback(voices)
        self.assertEqual(session.calls, [])

    def test_on_a_non_200(self):
        voices, _ = self.list_voices([_FakeResponse(b"", status_code=500)])
        self.assertFallback(voices)

    def test_on_a_non_json_body(self):
        voices, _ = self.list_voices([_FakeResponse(b"not json")])
        self.assertFallback(voices)

    def test_on_a_catalog_without_models(self):
        voices, _ = self.list_voices([_FakeResponse(payload={"models": "nope"})])
        self.assertFallback(voices)

    def test_on_an_empty_catalog(self):
        voices, _ = self.list_voices([_FakeResponse(payload={"models": []})])
        self.assertFallback(voices)

    def test_on_a_model_without_voices(self):
        voices, _ = self.list_voices([_FakeResponse(payload={"models": [{"id": "x"}]})])
        self.assertFallback(voices)

    def test_on_a_network_error(self):
        voices, _ = self.list_voices([sx.requests.ConnectionError("down")])
        self.assertFallback(voices)

    def test_on_a_broken_config(self):
        with mock.patch.object(sx, "_tts_section", side_effect=RuntimeError("boom")):
            self.assertFallback(self.provider.list_voices())

    def test_fallback_entries_are_unique(self):
        self.assertEqual(len(set(sx.FALLBACK_VOICES)), len(sx.FALLBACK_VOICES))


class Availability(unittest.TestCase):
    def test_unavailable_without_key(self):
        provider = sx.SonioxTTSProvider()
        with mock.patch.object(sx, "_tts_section", return_value={}), \
                mock.patch(_RESOLVER, return_value=""):
            self.assertFalse(provider.is_available())

    def test_available_with_key(self):
        provider = sx.SonioxTTSProvider()
        with mock.patch.object(sx, "_tts_section", return_value={}), \
                mock.patch(_RESOLVER, return_value="k"):
            self.assertTrue(provider.is_available())

    def test_never_raises(self):
        provider = sx.SonioxTTSProvider()
        with mock.patch.object(sx, "_tts_section", side_effect=RuntimeError("boom")):
            self.assertFalse(provider.is_available())

    def test_config_key_is_enough(self):
        provider = sx.SonioxTTSProvider()
        with mock.patch.object(sx, "_tts_section", return_value={"api_key": "k"}), \
                mock.patch(_RESOLVER, return_value=""):
            self.assertTrue(provider.is_available())

    def test_setup_schema_names_the_env_var(self):
        schema = sx.SonioxTTSProvider().get_setup_schema()
        self.assertEqual(schema["env_vars"][0]["key"], "SONIOX_API_KEY")
        self.assertEqual(schema["name"], "Soniox")


class ConfigSection(unittest.TestCase):
    """`tts.soniox` is read straight from the Hermes config, defensively."""

    def _load_config(self, value):
        loader = types.ModuleType("hermes_cli.config")
        loader.load_config = value if callable(value) else (lambda: value)
        package = sys.modules.get("hermes_cli") or types.ModuleType("hermes_cli")
        with mock.patch.dict(
            sys.modules, {"hermes_cli": package, "hermes_cli.config": loader}
        ):
            return sx._tts_section()

    def test_reads_the_section(self):
        self.assertEqual(
            self._load_config({"tts": {"soniox": {"voice": "Maya"}}}), {"voice": "Maya"}
        )

    def test_missing_section_is_empty(self):
        self.assertEqual(self._load_config({"tts": {}}), {})
        self.assertEqual(self._load_config({}), {})
        self.assertEqual(self._load_config(None), {})

    def test_non_mapping_section_is_empty(self):
        self.assertEqual(self._load_config({"tts": {"soniox": "yes"}}), {})

    def test_a_broken_config_reads_as_no_config(self):
        def boom():
            raise RuntimeError("config.yaml is not valid YAML")

        self.assertEqual(self._load_config(boom), {})


class ProviderIdentity(unittest.TestCase):
    def setUp(self):
        self.provider = sx.SonioxTTSProvider()

    def test_registers_under_the_configured_name(self):
        self.assertEqual(self.provider.name, "soniox")

    def test_display_name(self):
        self.assertEqual(self.provider.display_name, "Soniox")

    def test_opts_into_voice_bubbles(self):
        self.assertTrue(self.provider.voice_compatible)

    def test_defaults(self):
        self.assertEqual(self.provider.default_model(), "tts-rt-v2")
        self.assertEqual(self.provider.default_voice(), "Bryce")

    def test_default_voice_does_not_hit_the_network(self):
        with mock.patch.object(sx.requests, "Session", side_effect=AssertionError("no HTTP")):
            self.assertEqual(self.provider.default_voice(), "Bryce")

    def test_list_models(self):
        models = self.provider.list_models()
        self.assertEqual([model["id"] for model in models], ["tts-rt-v2"])

    def test_streaming_is_not_implemented(self):
        with self.assertRaises(NotImplementedError):
            self.provider.stream("hello")

    @needs_hermes
    def test_name_is_not_a_builtin(self):
        from agent.tts_registry import _BUILTIN_NAMES

        self.assertNotIn(sx.PROVIDER_NAME, _BUILTIN_NAMES)
        self.assertEqual(_BUILTIN_NAMES, BUILTIN_TTS_NAMES)

    @needs_hermes
    def test_is_a_real_tts_provider(self):
        from agent.tts_provider import TTSProvider

        self.assertIsInstance(self.provider, TTSProvider)


class Registration(unittest.TestCase):
    class _Context:
        def __init__(self):
            self.registered = []

        def register_tts_provider(self, provider):
            self.registered.append(provider)

    def test_registers_one_provider_instance(self):
        ctx = self._Context()
        sx.register(ctx)
        self.assertEqual(len(ctx.registered), 1)
        self.assertIsInstance(ctx.registered[0], sx.SonioxTTSProvider)

    def test_registers_under_the_configured_name(self):
        ctx = self._Context()
        sx.register(ctx)
        self.assertEqual(ctx.registered[0].name, "soniox")

    def test_register_takes_only_the_context(self):
        ctx = self._Context()
        with self.assertRaises(TypeError):
            sx.register(ctx, "extra")


if __name__ == "__main__":
    unittest.main(verbosity=2)
