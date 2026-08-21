"""Soniox text-to-speech backend.

One request per synthesis::

    POST {tts_host}/tts  ->  raw audio bytes

There is no job to create, poll or delete: the response body *is* the audio.
The endpoint only answers once generation is complete, so long passages spend
tens of seconds on a single response; past ``PARALLEL_THRESHOLD`` characters
the text is split on sentence boundaries, synthesized concurrently as WAV and
joined locally (see ``_synthesize_parallel``).

Per-provider config lives under ``tts.soniox`` in ``config.yaml``; the API key
is ``SONIOX_API_KEY``, shared with the Soniox STT plugin and resolved through
the standard Hermes credential path (see README).
"""

from __future__ import annotations

import io
import logging
import re
import shutil
import subprocess
import tempfile
import time
import wave
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests
from agent.tts_provider import TTSProvider
from utils import is_truthy_value

logger = logging.getLogger(__name__)

PROVIDER_NAME = "soniox"
# Soniox API keys are bound to a console project's region, so both endpoints
# have to follow the key: an EU key against the US host is a plain 401.
REGION_URLS = {
    "us": "https://tts-rt.soniox.com",
    "eu": "https://tts-rt.eu.soniox.com",
    "jp": "https://tts-rt.jp.soniox.com",
}
# Synthesis and metadata live on separate hosts.
METADATA_URLS = {
    "us": "https://api.soniox.com",
    "eu": "https://api.eu.soniox.com",
    "jp": "https://api.jp.soniox.com",
}
DEFAULT_REGION = "us"
BASE_URL = REGION_URLS[DEFAULT_REGION]
METADATA_URL = METADATA_URLS[DEFAULT_REGION]

DEFAULT_MODEL = "tts-rt-v2"
DEFAULT_VOICE = "Bryce"
# The API treats `language` as required; it steers pronunciation, not the
# voice, since every Soniox voice speaks all supported languages.
DEFAULT_LANGUAGE = "en"

# tts.soniox.language_detection (opt-in, see language_id.py): these are added
# to the default candidate set for free, since each is near-certain from its
# script alone and costs nothing to offer.
DETECT_SCRIPT_CERTAIN = frozenset({"ar", "ja", "ko", "zh", "ru", "uk"})

DEFAULT_TIMEOUT = 120.0
TIMEOUT_BOUNDS = (30.0, 600.0)
# Hermes puts no timeout around plugin synthesize(), so an unbounded request
# would hang the caller forever. Connect is separate and stays short.
CONNECT_TIMEOUT = 10
METADATA_TIMEOUT = (10, 10)

SPEED_BOUNDS = (0.7, 1.3)

# A 429 or a 5xx is worth one more try; the whole call is a single request,
# so a retry costs a round trip and not a re-upload.
MAX_ATTEMPTS = 3
RETRY_BACKOFF = (1.0, 2.0)

# Hermes output formats mapped onto Soniox `audio_format` values. Ogg is
# Opus-in-Ogg, which is exactly what Soniox's `opus` produces.
FORMAT_MAP = {
    "mp3": "mp3",
    "wav": "wav",
    "flac": "flac",
    "opus": "opus",
    "ogg": "opus",
}
DEFAULT_FORMAT = "mp3"

# -- parallel synthesis ----------------------------------------------------
# Below this many characters one request is already fast enough that splitting
# only adds joins and per-request latency.
PARALLEL_THRESHOLD = 700
# Target size of a sub-chunk. Small enough to keep every request short, large
# enough that sentences still land together and prosody survives.
PARALLEL_CHUNK_CHARS = 500
# Hermes hands this plugin at most 4000 characters per call; a sub-chunk must
# stay under that even when the text has no sentence boundaries at all.
MAX_CHUNK_CHARS = 4000
# Soniox allows about five concurrent synthesis requests per key; leave room
# for whatever else the same key is doing.
PARALLEL_MAX_WORKERS = 4
# Sub-chunks are fetched as WAV: RIFF carries its own sizes, so a body cut
# short by a trailer-reported failure is detectable, which mp3 does not allow.
PARALLEL_AUDIO_FORMAT = "wav"
PARALLEL_SAMPLE_RATE = 24000
PARALLEL_SAMPLE_WIDTH = 2
PARALLEL_CHANNELS = 1

# Joined WAV -> requested container. Keyed by Soniox `audio_format` values,
# which is what `_audio_format()` returns.
FFMPEG_CODECS = {
    "mp3": ("-c:a", "libmp3lame", "-b:a", "128k"),
    "opus": ("-c:a", "libopus", "-b:a", "64k", "-ac", "1"),
    "flac": ("-c:a", "flac"),
}
TRANSCODE_TIMEOUT = 120

# Used when the live catalog is unreachable, so the picker still shows
# something selectable. The configured default comes first.
FALLBACK_VOICES = (
    "Bryce", "Adrian", "Maya", "Daniel", "Noah", "Nina", "Emma", "Jack",
    "Claire", "Grace", "Owen", "Mina", "Kenji", "Rafael", "Mateo", "Lucia",
    "Sofia", "Oliver", "Arthur", "Isla", "Victoria", "Cooper", "Mason",
    "Ruby", "Elise", "Arjun", "Rohan", "Priya", "Meera",
)


def _tts_section() -> dict[str, Any]:
    """Return the ``tts.soniox`` config section, or an empty mapping."""
    try:
        from hermes_cli.config import load_config
        section = ((load_config() or {}).get("tts") or {}).get(PROVIDER_NAME)
    except Exception:  # noqa: BLE001 — a broken config must read as "no config", not crash TTS
        return {}
    return section if isinstance(section, dict) else {}


def _text_value(*values: Any, default: str = "") -> str:
    """Return the first non-blank value as a stripped string."""
    for value in values:
        cleaned = str(value).strip() if value is not None else ""
        if cleaned:
            return cleaned
    return default


def _base_url(cfg: dict[str, Any]) -> str | None:
    """Map ``tts.soniox.region`` to its synthesis host; None for an unknown one."""
    return REGION_URLS.get(_region(cfg))


def _metadata_url(cfg: dict[str, Any]) -> str | None:
    """Map ``tts.soniox.region`` to its metadata host; None for an unknown one."""
    return METADATA_URLS.get(_region(cfg))


def _region(cfg: dict[str, Any]) -> str:
    return _text_value(cfg.get("region"), default=DEFAULT_REGION).lower()


def _clamp(value: Any, default: float, bounds: tuple) -> float:
    """Coerce a config number and pin it inside *bounds*.

    Unclamped values are a footgun from config: ``timeout: 0.5`` aborts every
    synthesis mid-flight, and an hours-long one pins the thread Hermes calls
    the plugin on, which nothing else is watching.
    """
    try:
        number = float(value)
    except (TypeError, ValueError):
        number = default
    if number <= 0:
        number = default
    return min(max(number, bounds[0]), bounds[1])


def _speed(configured: Any, requested: Any) -> float | None:
    """Resolve the speech rate: config > dispatcher kwarg > omit the field.

    Soniox rejects anything outside 0.7-1.3, and the kwarg carries whatever
    ``tts.speed`` holds, possibly a value meant for another provider, so the
    value is clamped rather than passed through.
    """
    for value in (configured, requested):
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        return min(max(number, SPEED_BOUNDS[0]), SPEED_BOUNDS[1])
    return None


def _audio_format(fmt: Any) -> str:
    """Map a Hermes output format onto a Soniox one, defaulting to mp3."""
    return FORMAT_MAP.get(_text_value(fmt).lower(), DEFAULT_FORMAT)


def _looks_like_audio(audio: bytes, audio_format: str) -> bool:
    """Check the container magic bytes of a 200 response.

    Soniox reports failures that happen after the stream starts in HTTP
    trailers, which requests cannot surface, so a mid-stream error arrives
    as a short or non-audio body under a 200. The magic bytes are the only
    signal this client gets.
    """
    if audio_format == "wav":
        return audio[:4] == b"RIFF"
    if audio_format == "opus":
        return audio[:4] == b"OggS"
    if audio_format == "flac":
        return audio[:4] == b"fLaC"
    # MP3 is either ID3-tagged or starts on a frame sync (11 set bits).
    return audio[:3] == b"ID3" or (
        len(audio) >= 2 and audio[0] == 0xFF and audio[1] & 0xE0 == 0xE0
    )


# A sentence end (.!? plus whitespace) or a blank line. Both are places where
# a speaker would pause anyway, so a cut there is inaudible after joining.
_BOUNDARY = re.compile(r"(?<=[.!?])[\"')\]]*\s+|\n[ \t]*\n\s*")


def _sentence_units(text: str) -> list[str]:
    """Split *text* at sentence ends and blank lines, dropping the separators."""
    units = []
    start = 0
    for match in _BOUNDARY.finditer(text):
        unit = text[start:match.end()].strip()
        if unit:
            units.append(unit)
        start = match.end()
    tail = text[start:].strip()
    if tail:
        units.append(tail)
    return units


def _hard_split(unit: str, limit: int) -> list[str]:
    """Cut a run with no usable boundary into <= *limit* pieces, on whitespace."""
    pieces = []
    while len(unit) > limit:
        window = unit[:limit]
        cut = max(window.rfind(" "), window.rfind("\n"), window.rfind("\t"))
        if cut <= 0:
            cut = limit  # one unbroken token longer than the limit
        pieces.append(unit[:cut].strip())
        unit = unit[cut:].strip()
    if unit:
        pieces.append(unit)
    return [piece for piece in pieces if piece]


def _split_text(
    text: str,
    target: int = PARALLEL_CHUNK_CHARS,
    limit: int = MAX_CHUNK_CHARS,
) -> list[str]:
    """Group *text* into sub-chunks of roughly *target* characters.

    Sentences are kept whole even when one alone overshoots the target: a cut
    inside a sentence is audible after joining, an overshoot is not. Only a
    unit past *limit* (a wall of text with no sentence end in it) is cut by
    force, which is also what keeps every chunk inside the API's per-request
    text budget.
    """
    chunks: list[str] = []
    current = ""
    for unit in _sentence_units(text):
        for piece in (_hard_split(unit, target) if len(unit) > limit else [unit]):
            if current and len(current) + 1 + len(piece) > target:
                chunks.append(current)
                current = ""
            current = f"{current} {piece}" if current else piece
    if current:
        chunks.append(current)
    return chunks


def _parallel_chunks(text: str, cfg: dict[str, Any]) -> list[str]:
    """Return the sub-chunks worth fetching concurrently, or [] for one request."""
    if not is_truthy_value(cfg.get("parallel_synthesis"), True):
        return []
    if len(text) <= PARALLEL_THRESHOLD:
        return []
    chunks = _split_text(text)
    return chunks if len(chunks) >= 2 else []


def _detect_candidates(cfg: dict[str, Any], supported: frozenset[str]) -> frozenset[str]:
    """Languages worth trying, per ``tts.soniox.detect_languages`` or the default.

    An explicit list replaces the default set outright, once filtered down to
    codes ``language_id`` actually knows; a blank or fully-invalid list falls
    back to {configured language, en} plus the script-certain languages,
    which the caller gets for free.
    """
    configured = frozenset(
        str(code).strip().lower() for code in (cfg.get("detect_languages") or [])
    ) & supported
    if configured:
        return configured
    base_language = _text_value(cfg.get("language"), default=DEFAULT_LANGUAGE).lower()
    return frozenset({base_language, "en"}) | DETECT_SCRIPT_CERTAIN


def _detect_language(text: str, cfg: dict[str, Any]) -> str | None:
    """Detect *text*'s language once, or None to keep the configured one.

    Opt-in via ``tts.soniox.language_detection`` (default off). ``language_id``
    is imported lazily and its absence is not fatal: a plugin loaded outside
    a package context (standalone tests, exotic loaders) just skips detection
    rather than failing synthesis over it.
    """
    if not is_truthy_value(cfg.get("language_detection"), False):
        return None
    try:
        from . import language_id
    except ImportError:
        return None
    return language_id.detect(text, _detect_candidates(cfg, language_id.SUPPORTED_LANGUAGES))


def _wav_pcm(audio: bytes) -> bytes:
    """Return the samples of a RIFF/WAVE body, rejecting a truncated one.

    The header is walked rather than assumed to be 44 bytes: an encoder is
    free to put ``LIST``/``fact`` chunks before ``data``. Comparing the
    declared sizes against the body is also the only way to catch a
    generation that failed mid-stream, since Soniox reports that in an HTTP
    trailer this client never sees.
    """
    if len(audio) < 12 or audio[:4] != b"RIFF" or audio[8:12] != b"WAVE":
        raise ValueError(f"{len(audio)} bytes are not a RIFF/WAVE body")
    declared = int.from_bytes(audio[4:8], "little") + 8
    if len(audio) < declared:
        raise ValueError(
            f"wav body is truncated: the RIFF header declares {declared} "
            f"bytes, the response carries {len(audio)}"
        )
    offset = 12
    while offset + 8 <= len(audio):
        chunk_id = audio[offset:offset + 4]
        size = int.from_bytes(audio[offset + 4:offset + 8], "little")
        body = offset + 8
        if chunk_id == b"data":
            if body + size > len(audio):
                raise ValueError(
                    f"wav body is truncated: the data chunk declares {size} "
                    f"bytes, the response carries {len(audio) - body}"
                )
            return audio[body:body + size]
        offset = body + size + (size % 2)  # RIFF chunks are word-aligned
    raise ValueError("wav body has no data chunk")


def _wav_bytes(pcm: bytes) -> bytes:
    """Wrap joined samples in a WAV container with correct RIFF sizes."""
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as out:
        out.setnchannels(PARALLEL_CHANNELS)
        out.setsampwidth(PARALLEL_SAMPLE_WIDTH)
        out.setframerate(PARALLEL_SAMPLE_RATE)
        out.writeframes(pcm)
    return buffer.getvalue()


def _transcode(source: str, output_path: str, audio_format: str) -> bool:
    """Run ffmpeg from the joined WAV into the requested container."""
    codec = FFMPEG_CODECS.get(audio_format)
    if not codec or not shutil.which("ffmpeg"):
        return False
    argv = ["ffmpeg", "-y", "-loglevel", "error", "-i", source, *codec, output_path]
    try:
        completed = subprocess.run(argv, capture_output=True, timeout=TRANSCODE_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        logger.warning("Soniox TTS: ffmpeg transcode failed", exc_info=True)
        return False
    if completed.returncode != 0:
        logger.warning(
            "Soniox TTS: ffmpeg exited %d: %s",
            completed.returncode, (completed.stderr or b"")[:400].decode("utf-8", "replace"),
        )
        return False
    return True


def _deliver(audio: bytes, output_path: str, fmt: Any) -> str:
    """Write the joined WAV out in the requested format, returning the path used.

    Without a working ffmpeg the WAV is kept and the suffix corrected: the
    dispatcher uses the path this returns, and an honest .wav plays, while an
    .mp3 holding RIFF bytes does not.
    """
    audio_format = _audio_format(fmt)
    if audio_format == PARALLEL_AUDIO_FORMAT:
        Path(output_path).write_bytes(audio)
        return output_path

    handle, joined = tempfile.mkstemp(suffix=".wav", dir=str(Path(output_path).parent))
    try:
        with open(handle, "wb") as tmp:
            tmp.write(audio)
        if _transcode(joined, output_path, audio_format):
            return output_path
    finally:
        Path(joined).unlink(missing_ok=True)

    fallback = str(Path(output_path).with_suffix(".wav"))
    logger.warning(
        "Soniox TTS: no usable ffmpeg for %s, writing %s instead", audio_format, fallback
    )
    Path(fallback).write_bytes(audio)
    return fallback


def _json(response: requests.Response) -> dict[str, Any]:
    """Parse a JSON body, tolerating non-JSON from proxies and gateways."""
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


class SonioxTTSProvider(TTSProvider):
    """Text-to-speech over the Soniox synthesis API."""

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    @property
    def display_name(self) -> str:
        return "Soniox"

    @property
    def voice_compatible(self) -> bool:
        # Hermes runs ffmpeg to Ogg/Opus when the platform needs a voice
        # bubble, so this holds for every format the plugin can emit.
        return True

    # -- credentials / availability ----------------------------------------

    @staticmethod
    def _api_key(cfg: dict[str, Any]) -> str:
        """Resolve the key: ``tts.soniox.api_key`` > env/.env > credential pool.

        ``resolve_provider_secret`` is the single owner of STT/TTS key lookup
        and the only path that also sees ``hermes auth add soniox``, so a TTS
        backend should use it — every built-in provider does. It lives in the
        Hermes tools package though, which an out-of-tree plugin should not
        hard-depend on: imported at call time with a fallback to the
        plugin-facing ``get_secret``, so a moved helper degrades to env-only
        resolution instead of failing the whole plugin at import.
        """
        configured = str(cfg.get("api_key") or "").strip()
        if configured:
            return configured
        try:
            from tools.tool_backend_helpers import resolve_provider_secret
        except ImportError:
            from agent.secret_scope import get_secret

            return str(get_secret("SONIOX_API_KEY", "") or "").strip()
        return resolve_provider_secret("SONIOX_API_KEY", PROVIDER_NAME)

    def is_available(self) -> bool:
        # ABC contract: the picker and `hermes setup` call this, so it must
        # answer rather than raise, whatever the config or the resolver do.
        try:
            return bool(self._api_key(_tts_section()))
        except Exception:
            logger.debug("Soniox TTS availability check failed", exc_info=True)
            return False

    # -- metadata ----------------------------------------------------------

    def list_models(self) -> list[dict[str, Any]]:
        return [{"id": DEFAULT_MODEL, "name": "Soniox TTS v2", "display": "Soniox TTS v2"}]

    def default_model(self) -> str | None:
        return DEFAULT_MODEL

    def default_voice(self) -> str | None:
        return DEFAULT_VOICE

    def list_voices(self) -> list[dict[str, Any]]:
        """Return the live voice catalog, or the built-in list on any failure.

        A missing key, a dead network or a reshaped catalog all degrade to the
        static list: a voice picker that raises is worse than a stale one.
        """
        try:
            voices = self._fetch_voices()
        except Exception:
            logger.debug("Soniox voice listing failed", exc_info=True)
            voices = []
        return voices or [{"id": voice} for voice in FALLBACK_VOICES]

    def _fetch_voices(self) -> list[dict[str, Any]]:
        cfg = _tts_section()
        api_key = self._api_key(cfg)
        metadata_url = _metadata_url(cfg)
        if not api_key or not metadata_url:
            return []
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {api_key}"
        try:
            response = session.get(f"{metadata_url}/v1/tts-models", timeout=METADATA_TIMEOUT)
        finally:
            session.close()
        if response.status_code != 200:
            return []
        models = [
            model for model in (_json(response).get("models") or [])
            if isinstance(model, dict)
        ]
        wanted = _text_value(cfg.get("model"), default=DEFAULT_MODEL)
        match = next(
            (model for model in models if _text_value(model.get("id")) == wanted),
            models[0] if models else None,
        )
        return _voice_entries(match) if match else []

    def get_setup_schema(self) -> dict[str, Any]:
        return {
            "name": "Soniox",
            "badge": "paid",
            "tag": "Soniox TTS API",
            "env_vars": [
                {
                    "key": "SONIOX_API_KEY",
                    "prompt": "Soniox API key",
                    "url": "https://console.soniox.com/",
                },
            ],
        }

    # -- synthesis ---------------------------------------------------------

    def synthesize(
        self,
        text: str,
        output_path: str,
        *,
        voice: str | None = None,
        model: str | None = None,
        speed: float | None = None,
        format: str = DEFAULT_FORMAT,
        **extra: Any,
    ) -> str:
        """Synthesize *text* into *output_path* and return the path written.

        Usually that is *output_path*; the parallel path may return a sibling
        ``.wav`` when no ffmpeg is around to convert the joined audio. The
        dispatcher uses the returned path, so a corrected suffix is honored.

        Raises on every failure: the dispatcher turns exceptions into the
        error envelope Hermes shows the user, so an envelope built here
        would be reported as a success carrying a broken file.
        """
        cfg = _tts_section()
        api_key = self._api_key(cfg)
        if not api_key:
            raise ValueError(
                "Soniox TTS: SONIOX_API_KEY is not set. Add "
                "SONIOX_API_KEY=<key> to $HERMES_HOME/.env (get one at "
                "https://console.soniox.com/), or set tts.soniox.api_key "
                "in config.yaml."
            )
        base_url = _base_url(cfg)
        if not base_url:
            # Fail fast rather than let a typo silently synthesize in the
            # default region — the whole point of the setting is residency.
            raise ValueError(
                f"Soniox TTS: unknown tts.soniox.region "
                f"{_text_value(cfg.get('region'))!r} "
                f"(supported: {', '.join(sorted(REGION_URLS))})"
            )

        # Detected once, on the full text, before any splitting: every
        # sub-chunk of a parallel synthesis has to share one language, or the
        # joined audio would switch accent mid-file.
        detected_language = _detect_language(text, cfg)
        payload = self._payload(
            text, cfg, voice=voice, model=model, speed=speed, format=format,
            language=detected_language,
        )
        read_timeout = _clamp(cfg.get("timeout"), DEFAULT_TIMEOUT, TIMEOUT_BOUNDS)
        chunks = _parallel_chunks(text, cfg)
        session = requests.Session()
        session.headers["Authorization"] = f"Bearer {api_key}"
        try:
            if chunks:
                return self._synthesize_parallel(
                    session, f"{base_url}/tts", payload, chunks,
                    output_path, read_timeout, format=format,
                )
            audio = self._request_audio(session, f"{base_url}/tts", payload, read_timeout)
        finally:
            session.close()

        self._verify(audio, payload["audio_format"])
        Path(output_path).write_bytes(audio)
        logger.info(
            "Synthesized %d chars via Soniox (%s, %s, %s, %d bytes)",
            len(text), payload["model"], payload["voice"],
            payload["audio_format"], len(audio),
        )
        return output_path

    def _synthesize_parallel(
        self,
        session: requests.Session,
        url: str,
        payload: dict[str, Any],
        chunks: list[str],
        output_path: str,
        read_timeout: float,
        *,
        format: str,
    ) -> str:
        """Fetch every sub-chunk concurrently, join them, deliver one file.

        Every sub-chunk is requested as 24 kHz mono WAV whatever the caller
        asked for: same-rate mono PCM concatenates gaplessly, so the join is a
        byte splice, and the container is converted once at the end. The
        session is shared on purpose — urllib3's pool is thread-safe and the
        headers are set before any worker starts.
        """
        base = dict(payload, audio_format=PARALLEL_AUDIO_FORMAT, sample_rate=PARALLEL_SAMPLE_RATE)
        payloads = [dict(base, text=chunk) for chunk in chunks]
        parts: list[bytes] = []
        with ThreadPoolExecutor(max_workers=min(PARALLEL_MAX_WORKERS, len(payloads))) as pool:
            futures = [
                pool.submit(self._request_audio, session, url, chunk_payload, read_timeout)
                for chunk_payload in payloads
            ]
            # Consumed in submission order, so a chunk that finishes early
            # still lands in the right place in the joined audio.
            for index, future in enumerate(futures, start=1):
                try:
                    audio = future.result()
                    self._verify(audio, PARALLEL_AUDIO_FORMAT)
                    parts.append(_wav_pcm(audio))
                except Exception as exc:
                    for pending in futures[index:]:
                        pending.cancel()
                    raise ValueError(
                        f"Soniox TTS failed on sub-chunk {index}/{len(payloads)}: {exc}"
                    ) from exc

        joined = _wav_bytes(b"".join(parts))
        result = _deliver(joined, output_path, format)
        logger.info(
            "Synthesized %d chars via Soniox in %d parallel chunks (%s, %s, %d bytes)",
            len(payload["text"]), len(payloads), base["model"], base["voice"], len(joined),
        )
        return result

    @staticmethod
    def _payload(
        text: str,
        cfg: dict[str, Any],
        *,
        voice: str | None,
        model: str | None,
        speed: float | None,
        format: str,
        language: str | None = None,
    ) -> dict[str, Any]:
        """Build the request body.

        ``tts.soniox.*`` wins over the dispatcher kwargs on purpose: those
        carry the flat ``tts.voice`` / ``tts.model`` / ``tts.speed`` values,
        which are often leftovers from whichever provider was configured
        before this one and name voices Soniox has never heard of.

        *language* is the detector's result, if detection ran and resolved
        one; it wins over ``tts.soniox.language`` so a detected reply is not
        spoken with the configured accent.
        """
        payload: dict[str, Any] = {
            "text": text,
            "model": _text_value(cfg.get("model"), model, default=DEFAULT_MODEL),
            "voice": _text_value(cfg.get("voice"), voice, default=DEFAULT_VOICE),
            "language": language or _text_value(cfg.get("language"), default=DEFAULT_LANGUAGE),
            "audio_format": _audio_format(format),
        }
        rate = _speed(cfg.get("speed"), speed)
        if rate is not None:
            payload["speed"] = rate
        if is_truthy_value(cfg.get("reduce_silence")):
            payload["reduce_silence"] = True
        return payload

    def _request_audio(
        self,
        session: requests.Session,
        url: str,
        payload: dict[str, Any],
        read_timeout: float,
    ) -> bytes:
        """POST the payload, retrying only what is worth retrying."""
        failure: Exception = ValueError("Soniox TTS request was not attempted")
        for attempt in range(MAX_ATTEMPTS):
            try:
                response = session.post(
                    url, json=payload, timeout=(CONNECT_TIMEOUT, read_timeout)
                )
            except requests.RequestException as exc:
                logger.debug("Soniox TTS request failed; may retry", exc_info=True)
                failure = ValueError(f"Soniox TTS request failed: {exc}")
            else:
                if response.status_code == 200:
                    return response.content
                failure = self._http_error(response)
                if not _is_transient(response.status_code):
                    raise failure
            if attempt + 1 < MAX_ATTEMPTS:
                time.sleep(RETRY_BACKOFF[attempt])
        raise failure

    @staticmethod
    def _http_error(response: requests.Response) -> ValueError:
        """Turn a non-200 into an actionable error, branching on type not text."""
        body = _json(response)
        status = response.status_code
        error_type = _text_value(body.get("error_type"))
        message = _text_value(
            body.get("error_message"), body.get("message"), response.text
        )[:400]
        if status == 401 or error_type == "unauthenticated":
            hint = (
                "Check SONIOX_API_KEY. Keys are bound to the region of the "
                "console project they come from, so an EU or JP key also "
                "needs tts.soniox.region set to eu or jp."
            )
        elif status == 413 or error_type == "max_audio_duration_reached":
            hint = (
                "Soniox caps generated audio at 2 minutes per request. Lower "
                "tts.soniox.max_text_length so Hermes splits the text into "
                "shorter chunks before calling this plugin."
            )
        elif status == 429 or error_type == "limit_exceeded":
            hint = "Rate limited by Soniox. Retry later or raise your plan's limits."
        else:
            hint = ""
        detail = f"{error_type}: {message}" if error_type else message
        summary = f"Soniox TTS failed (HTTP {status}): {detail}"
        return ValueError(f"{summary} {hint}" if hint else summary)

    @staticmethod
    def _verify(audio: bytes, audio_format: str) -> None:
        """Reject a 200 whose body is not the audio it claims to be."""
        trailers = (
            "Soniox reports errors raised after synthesis starts in HTTP "
            "trailers, which this client cannot read, so a failed generation "
            "arrives as a truncated 200. Retry, and if it persists shorten "
            "the text or lower tts.soniox.max_text_length."
        )
        if not audio:
            raise ValueError(f"Soniox TTS returned an empty response body. {trailers}")
        if not _looks_like_audio(audio, audio_format):
            raise ValueError(
                f"Soniox TTS returned {len(audio)} bytes that are not "
                f"{audio_format} audio. {trailers}"
            )


def _is_transient(status: int) -> bool:
    return status == 429 or status >= 500


def _voice_entries(model: dict[str, Any]) -> list[dict[str, Any]]:
    """Map a catalog model's voices onto the picker's entry shape."""
    entries = []
    for voice in model.get("voices") or []:
        if not isinstance(voice, dict):
            continue
        voice_id = _text_value(voice.get("id"))
        if not voice_id:
            continue
        entry: dict[str, Any] = {"id": voice_id}
        description = _text_value(voice.get("description"))
        if description:
            entry["display"] = f"{voice_id} ({description})"
        gender = _text_value(voice.get("gender"))
        if gender:
            entry["gender"] = gender
        entries.append(entry)
    return entries


def register(ctx) -> None:
    """Register the Soniox TTS provider with the plugin context."""
    ctx.register_tts_provider(SonioxTTSProvider())
    try:
        from . import streaming
    except ImportError:
        # Loaded outside a package context (standalone tests, exotic loaders):
        # the file backend still works, only the low-latency path is skipped.
        return
    streaming.register_streamer()
