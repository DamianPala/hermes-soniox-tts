"""Soniox real-time text-to-speech over WebSocket.

Hermes' conversational path (``tools.tts_streaming``) wants PCM the moment a
sentence is ready, not a finished file, so it talks to a different Soniox
endpoint than the one-shot backend next door::

    wss://tts-rt.soniox.com/tts-websocket

One connection per sentence: a config frame, the text frames, then base64
``pcm_s16le`` chunks coming back until ``audio_end``. That client half is
async while the Hermes contract is a plain sync iterator, so the socket runs
on a daemon worker thread feeding a queue the generator drains.

Nothing here is on the ``synthesize`` path: ``websockets`` and every Hermes
symbol are imported at call time, and ``register_streamer`` degrades to
``False``, so a Hermes without ``tools.tts_streaming`` still gets the file
backend.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import queue
import threading
import uuid
from collections.abc import Iterator
from typing import Any

try:  # Hermes ships the streaming contract; older installs do not.
    from tools.tts_streaming import StreamingTTSProvider as _StreamingBase
except Exception:  # noqa: BLE001 — the module must import standalone (tests, old Hermes)
    _StreamingBase = object  # type: ignore[assignment,misc]

logger = logging.getLogger(__name__)

PROVIDER_NAME = "soniox"

# Mirrors of the file backend's constants (``__init__.py``). Duplicated rather
# than imported so this module stays importable, and testable, on its own.
DEFAULT_MODEL = "tts-rt-v2"
DEFAULT_VOICE = "Bryce"
DEFAULT_LANGUAGE = "en"
DEFAULT_REGION = "us"
SPEED_BOUNDS = (0.7, 1.3)

# Real-time synthesis has its own hosts, one per key region — a key from an EU
# console project against the US host is a plain 401.
REGION_WS_URLS = {
    "us": "wss://tts-rt.soniox.com/tts-websocket",
    "eu": "wss://tts-rt.eu.soniox.com/tts-websocket",
    "jp": "wss://tts-rt.jp.soniox.com/tts-websocket",
}

# The streaming contract is int16 little-endian mono PCM, which Soniox calls
# `pcm_s16le`; the rate has to be spelled out because its default follows the
# model rather than the caller.
AUDIO_FORMAT = "pcm_s16le"
SAMPLE_RATE = 24000

# A text frame over 5000 characters is rejected outright, so long input is cut
# into several frames with a margin under the limit.
MAX_TEXT_CHARS = 4000

CONNECT_TIMEOUT = 10.0
# A sentence streams in seconds; a minute without a frame means the socket is
# hung, not slow.
MESSAGE_TIMEOUT = 60.0
# Receives are woken this often so an abandoned generator stops the worker
# promptly instead of at the message timeout.
RECV_TICK = 1.0
WORKER_JOIN_TIMEOUT = 5.0

# Mirrors ``_STREAM_SENTENCE_BYTE_CAP`` in tools.tts_streaming: one sentence of
# PCM never approaches 16 MiB, so passing it means a runaway upstream.
STREAM_BYTE_CAP = 16 * 1024 * 1024

_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})


def _text_value(*values: Any, default: str = "") -> str:
    """Return the first non-blank value as a stripped string."""
    for value in values:
        cleaned = str(value).strip() if value is not None else ""
        if cleaned:
            return cleaned
    return default


def _is_true(value: Any) -> bool:
    """Config truthiness, standalone twin of ``utils.is_truthy_value``."""
    if isinstance(value, bool):
        return value
    return value is not None and str(value).strip().lower() in _TRUE_VALUES


def _region(cfg: dict[str, Any]) -> str:
    return _text_value(cfg.get("region"), default=DEFAULT_REGION).lower()


def _speed(value: Any) -> float | None:
    """Clamp ``tts.soniox.speed`` into range, or omit the field entirely."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return min(max(number, SPEED_BOUNDS[0]), SPEED_BOUNDS[1])


def _gate_open(cfg: dict[str, Any]) -> bool:
    """False only when ``tts.soniox.streaming`` is explicitly switched off.

    Picking a streamer takes the per-sentence sync path out of play for this
    provider, so the way back has to be reachable from config alone.
    """
    value = cfg.get("streaming")
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in _FALSE_VALUES


def _tts_section() -> dict[str, Any]:
    """Return the ``tts.soniox`` config section, or an empty mapping."""
    try:
        from tools.tts_tool import _load_tts_config

        section = (_load_tts_config() or {}).get(PROVIDER_NAME)
    except Exception:  # noqa: BLE001 — a broken config reads as "no config", never a crash
        return {}
    return section if isinstance(section, dict) else {}


def _api_key(cfg: dict[str, Any]) -> str:
    """Resolve the key: ``tts.soniox.api_key`` > env/.env > credential pool.

    Same order and the same fallbacks as ``SonioxTTSProvider._api_key``: the
    shared resolver when the Hermes tools package is importable, the
    plugin-facing ``get_secret`` when it is not.
    """
    configured = str(cfg.get("api_key") or "").strip()
    if configured:
        return configured
    try:
        from tools.tool_backend_helpers import resolve_provider_secret
    except ImportError:
        from agent.secret_scope import get_secret

        return str(get_secret("SONIOX_API_KEY", "") or "").strip()
    return str(resolve_provider_secret("SONIOX_API_KEY", PROVIDER_NAME) or "").strip()


def _text_messages(text: str, stream_id: str) -> list[dict[str, Any]]:
    """Cut *text* into frames; only the last one closes the stream."""
    pieces = [text[at:at + MAX_TEXT_CHARS] for at in range(0, len(text), MAX_TEXT_CHARS)]
    return [
        {"text": piece, "text_end": at == len(pieces) - 1, "stream_id": stream_id}
        for at, piece in enumerate(pieces)
    ]


def _config_message(cfg: dict[str, Any], api_key: str, stream_id: str) -> dict[str, Any]:
    """Build the opening frame from ``tts.soniox.*``.

    The streaming dispatcher passes no per-call voice or model override, so
    unlike the file backend there is nothing to reconcile here.
    """
    message: dict[str, Any] = {
        "api_key": api_key,
        "model": _text_value(cfg.get("model"), default=DEFAULT_MODEL),
        "voice": _text_value(cfg.get("voice"), default=DEFAULT_VOICE),
        "language": _text_value(cfg.get("language"), default=DEFAULT_LANGUAGE),
        "audio_format": AUDIO_FORMAT,
        "sample_rate": SAMPLE_RATE,
        "stream_id": stream_id,
    }
    speed = _speed(cfg.get("speed"))
    if speed is not None:
        message["speed"] = speed
    if _is_true(cfg.get("reduce_silence")):
        message["reduce_silence"] = True
    return message


def _envelope(message: Any) -> dict[str, Any] | None:
    """Parse one server frame, ignoring anything that is not a JSON object."""
    if isinstance(message, (bytes, bytearray, memoryview)):
        message = bytes(message).decode("utf-8", "replace")
    try:
        body = json.loads(message)
    except (TypeError, ValueError):
        logger.debug("Soniox streaming TTS: unparsable frame")
        return None
    return body if isinstance(body, dict) else None


def _decode_audio(value: Any) -> bytes:
    """Decode a base64 audio field; a broken one costs a chunk, not the call."""
    if not value:
        return b""
    try:
        return base64.b64decode(value)
    except (TypeError, ValueError) as exc:
        logger.warning("Soniox streaming TTS: bad base64 audio: %s", exc)
        return b""


def _server_error(envelope: dict[str, Any]) -> RuntimeError:
    """Turn an error frame into an actionable exception.

    Mirrors ``_http_error`` in ``__init__.py``: branch on the error type
    rather than the message text, and name the setting the user can change.
    """
    code = _text_value(envelope.get("error_code"))
    error_type = _text_value(envelope.get("error_type"))
    message = _text_value(envelope.get("error_message"))[:400]
    if code == "401" or error_type == "unauthenticated":
        hint = (
            "Check SONIOX_API_KEY. Keys are bound to the region of the "
            "console project they come from, so an EU or JP key also needs "
            "tts.soniox.region set to eu or jp."
        )
    elif code == "429" or error_type == "limit_exceeded":
        hint = "Rate limited by Soniox. Retry later or raise your plan's limits."
    else:
        hint = ""
    detail = f"{error_type}: {message}" if error_type else message
    summary = "Soniox streaming TTS failed"
    if code:
        summary = f"{summary} ({code})"
    summary = f"{summary}: {detail}" if detail else summary
    return RuntimeError(f"{summary} {hint}" if hint else summary)


class _End:
    """Queue sentinel: the worker is finished, carrying its failure if any."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error


async def _cancel(socket: Any, stream_id: str) -> None:
    """Best-effort stop signal, so Soniox drops the rest of the synthesis."""
    try:
        await asyncio.wait_for(
            socket.send(json.dumps({"stream_id": stream_id, "cancel": True})),
            timeout=RECV_TICK,
        )
    except Exception:  # the socket is being torn down either way
        logger.debug("Soniox streaming TTS: cancel failed", exc_info=True)


async def _receive(socket: Any, chunks: queue.Queue, stop: threading.Event) -> int:
    """Drain audio frames into *chunks*; return the byte count that went in."""
    total = 0
    idle = 0.0
    while not stop.is_set():
        try:
            message = await asyncio.wait_for(socket.recv(), timeout=RECV_TICK)
        except asyncio.TimeoutError:
            idle += RECV_TICK
            if idle >= MESSAGE_TIMEOUT:
                raise RuntimeError(
                    f"Soniox streaming TTS: no frame for {MESSAGE_TIMEOUT:.0f}s; "
                    "the connection is hung."
                ) from None
            continue
        except Exception as exc:
            # The server hanging up is how a stream can end without a final
            # flag; anything else is a real transport failure.
            if exc.__class__.__name__.startswith("ConnectionClosed"):
                break
            raise
        idle = 0.0
        envelope = _envelope(message)
        if envelope is None:
            continue
        if envelope.get("error_code") is not None or envelope.get("error_type"):
            raise _server_error(envelope)
        audio = _decode_audio(envelope.get("audio"))
        if audio:
            if total + len(audio) > STREAM_BYTE_CAP:
                logger.warning(
                    "Soniox streaming TTS exceeded %d bytes for one sentence; truncating",
                    STREAM_BYTE_CAP,
                )
                return total
            total += len(audio)
            chunks.put(audio)
        if envelope.get("audio_end") or envelope.get("terminated"):
            break
    if total == 0 and not stop.is_set():
        raise RuntimeError(
            "Soniox streaming TTS returned no audio. Retry, and if it persists "
            "check tts.soniox.voice and tts.soniox.model against the catalog "
            "at https://console.soniox.com/."
        )
    return total


async def _pump(
    url: str,
    messages: list[dict[str, Any]],
    stream_id: str,
    chunks: queue.Queue,
    stop: threading.Event,
) -> None:
    """Run one synthesis: connect, send every frame, stream the audio back."""
    import websockets

    # max_size bounds a single frame the way the byte cap bounds the call: a
    # 16 MiB frame is already a runaway.
    async with websockets.connect(
        url, open_timeout=CONNECT_TIMEOUT, max_size=STREAM_BYTE_CAP
    ) as socket:
        for message in messages:
            await socket.send(json.dumps(message))
        try:
            total = await _receive(socket, chunks, stop)
        finally:
            if stop.is_set():
                await _cancel(socket, stream_id)
    logger.debug("Soniox streamed %d bytes of PCM (stream %s)", total, stream_id)


def _pump_thread(
    url: str,
    messages: list[dict[str, Any]],
    stream_id: str,
    chunks: queue.Queue,
    stop: threading.Event,
) -> None:
    """Own the asyncio loop, ending with exactly one sentinel in every path."""
    error: BaseException | None = None
    try:
        asyncio.run(_pump(url, messages, stream_id, chunks, stop))
    except Exception as exc:  # noqa: BLE001 — re-raised on the consumer's thread
        error = exc
    finally:
        chunks.put(_End(error))


class SonioxStreamer(_StreamingBase):
    """Streams int16 mono PCM at 24 kHz from the Soniox real-time endpoint."""

    sample_rate = SAMPLE_RATE
    channels = 1
    sample_width = 2

    def __init__(self, tts_config: dict[str, Any] | None, section: dict[str, Any] | None):
        # Declared rather than inherited so the class also works when the
        # Hermes base class is missing (standalone import, unit tests).
        self.tts_config = tts_config or {}
        self.section = section or {}

    @staticmethod
    def available() -> bool:
        # Called by the resolver on every turn, so it answers rather than
        # raises, whatever the config or the credential resolver do.
        try:
            cfg = _tts_section()
            return bool(_gate_open(cfg) and _api_key(cfg))
        except Exception:
            logger.debug("Soniox streaming availability check failed", exc_info=True)
            return False

    def stream(self, text: str) -> Iterator[bytes]:
        """Yield PCM chunks for *text* as they arrive, one connection per call."""
        cfg = self.section
        if not (text or "").strip():
            return
        url = REGION_WS_URLS.get(_region(cfg))
        if url is None:
            # Fail fast rather than stream from the default region — the whole
            # point of the setting is residency.
            raise ValueError(
                f"Soniox streaming TTS: unknown tts.soniox.region "
                f"{_text_value(cfg.get('region'))!r} "
                f"(supported: {', '.join(sorted(REGION_WS_URLS))})"
            )
        api_key = _api_key(cfg)
        if not api_key:
            raise ValueError(
                "Soniox streaming TTS: SONIOX_API_KEY is not set. Add "
                "SONIOX_API_KEY=<key> to $HERMES_HOME/.env (get one at "
                "https://console.soniox.com/), or set tts.soniox.api_key "
                "in config.yaml."
            )

        stream_id = uuid.uuid4().hex
        messages = [_config_message(cfg, api_key, stream_id)]
        messages.extend(_text_messages(text, stream_id))

        chunks: queue.Queue = queue.Queue()
        stop = threading.Event()
        worker = threading.Thread(
            target=_pump_thread,
            args=(url, messages, stream_id, chunks, stop),
            name="soniox-tts-stream",
            daemon=True,
        )
        worker.start()
        try:
            while True:
                item = chunks.get()
                if isinstance(item, _End):
                    if item.error is not None:
                        raise item.error
                    return
                yield item
        finally:
            # Covers the abandoned generator too: the worker notices the event
            # within a tick, cancels the synthesis and exits on its own.
            stop.set()
            worker.join(timeout=WORKER_JOIN_TIMEOUT)


def register_streamer() -> bool:
    """Add the streamer to Hermes' streaming registry; False when unsupported.

    A Hermes without ``tools.tts_streaming`` still registers the file backend,
    so a missing registry is a downgrade to per-sentence synthesis and never
    an error the plugin should raise.
    """
    try:
        from tools.tts_streaming import register

        register(PROVIDER_NAME)(SonioxStreamer)
    except Exception:
        logger.debug("Hermes streaming TTS registry unavailable", exc_info=True)
        return False
    return True
