"""Soniox real-time text-to-speech over WebSocket.

Hermes' conversational path (``tools.tts_streaming``) wants PCM the moment a
sentence is ready, not a finished file, so it talks to a different Soniox
endpoint than the one-shot backend next door::

    wss://tts-rt.soniox.com/tts-websocket

A config frame, the text frames, then base64 ``pcm_s16le`` chunks coming back
until ``audio_end``. That client half is async while the Hermes contract is a
plain sync iterator, so the socket runs on a daemon worker thread feeding a
queue the generator drains.

One streamer instance serves every sentence of a spoken reply, and opening a
TLS+WebSocket connection per sentence costs ~0.6 s of dead air before the
first chunk. So the default is one *persistent* connection per instance: a
long-lived worker thread takes jobs off a queue and runs them, in submission
order, over the same socket, each job re-sending its own config frame under a
fresh ``stream_id``. ``tts.soniox.streaming_reuse_connection: false`` restores
the connection-per-sentence path below it.

Nothing here is on the ``synthesize`` path: ``websockets`` and every Hermes
symbol are imported at call time, and ``register_streamer`` degrades to
``False``, so a Hermes without ``tools.tts_streaming`` still gets the file
backend.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import json
import logging
import queue
import sys
import threading
import time
import uuid
from collections import deque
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

# tts.soniox.language_detection (opt-in, see language_id.py): free additions
# to the candidate set, since each is near-certain from its script alone.
DETECT_SCRIPT_CERTAIN = frozenset({"ar", "ja", "ko", "zh", "ru", "uk"})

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

# The shared connection has no owner to close it — StreamingTTSProvider has no
# release hook and instances are simply dropped — so the worker retires itself
# after this long without a job rather than leaking a thread for the process
# lifetime. The next stream() starts a new one.
IDLE_SHUTDOWN = 60.0
# After a barge-in the server keeps sending until it sees the cancel; this is
# how long the socket is given to come back clean before it is thrown away.
CANCEL_DRAIN_TIMEOUT = 2.0
# Late frames name a stream that is already finished. Remembering the last few
# ids is enough to tell them from the current job's audio.
STALE_STREAM_MEMORY = 32

WORKER_THREAD_NAME = "soniox-tts-worker"
STREAM_THREAD_NAME = "soniox-tts-stream"

# ``tts.soniox.streaming_reuse_connection`` — the escape hatch for the shared
# connection, one level below ``tts.soniox.streaming``.
REUSE_KEY = "streaming_reuse_connection"

# Mirrors ``_STREAM_SENTENCE_BYTE_CAP`` in tools.tts_streaming: one sentence of
# PCM never approaches 16 MiB, so passing it means a runaway upstream.
STREAM_BYTE_CAP = 16 * 1024 * 1024

_FALSE_VALUES = frozenset({"0", "false", "no", "off"})
_TRUE_VALUES = frozenset({"1", "true", "yes", "on"})

# How a job stopped receiving, and therefore what happens to the socket.
_STATUS_END = "end"  # the stream finished on its own (audio_end/terminated)
_STATUS_CLOSED = "closed"  # the peer hung up
_STATUS_STOPPED = "stopped"  # the consumer asked us to stop (barge-in)
_STATUS_CAPPED = "capped"  # the byte cap tripped — runaway upstream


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


def _enabled(value: Any) -> bool:
    """A default-on switch: False only for an explicit off value."""
    if value is None:
        return True
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() not in _FALSE_VALUES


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
    return _enabled(cfg.get("streaming"))


def _tts_section() -> dict[str, Any]:
    """Return the ``tts.soniox`` config section, or an empty mapping."""
    try:
        from tools.tts_tool import _load_tts_config

        section = (_load_tts_config() or {}).get(PROVIDER_NAME)
    except Exception:  # noqa: BLE001 — a broken config reads as "no config", never a crash
        return {}
    return section if isinstance(section, dict) else {}


def _websockets_installed() -> bool:
    """True when ``websockets`` could be imported, without importing it.

    ``available()`` runs on every turn, so this stays a metadata lookup: the
    real import belongs on the worker thread, off the conversational path.
    """
    if "websockets" in sys.modules:
        return True
    try:
        return importlib.util.find_spec("websockets") is not None
    except (ImportError, ValueError):
        return False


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


def _detect_candidates(cfg: dict[str, Any], supported: frozenset[str]) -> frozenset[str]:
    """Mirrors the file backend's helper of the same name; see there for the rationale."""
    configured = frozenset(
        str(code).strip().lower() for code in (cfg.get("detect_languages") or [])
    ) & supported
    if configured:
        return configured
    base_language = _text_value(cfg.get("language"), default=DEFAULT_LANGUAGE).lower()
    return frozenset({base_language, "en"}) | DETECT_SCRIPT_CERTAIN


def _language_id_module() -> Any:
    """Import ``language_id``, tolerating every way this file gets loaded.

    The relative import is what a real Hermes plugin load resolves, exactly
    like the file backend's. A standalone load (tests, `python streaming.py`
    directly) has no parent package for that to work against, so a plain
    absolute import is tried next -- language_id.py sits next to this file,
    so it resolves whenever this file's own directory is importable. Both
    failing means detection is off, never a broken stream.
    """
    try:
        from . import language_id

        return language_id
    except ImportError:
        pass
    try:
        import language_id

        return language_id
    except ImportError:
        return None


def _detect_language(text: str, cfg: dict[str, Any]) -> str | None:
    """Detect *text*'s language once, or None to keep the sticky/configured one.

    Opt-in via ``tts.soniox.language_detection`` (default off).
    """
    if not _is_true(cfg.get("language_detection")):
        return None
    language_id = _language_id_module()
    if language_id is None:
        return None
    return language_id.detect(text, _detect_candidates(cfg, language_id.SUPPORTED_LANGUAGES))


def _config_message(
    cfg: dict[str, Any], api_key: str, stream_id: str, *, language: str | None = None
) -> dict[str, Any]:
    """Build the opening frame from ``tts.soniox.*``.

    The streaming dispatcher passes no per-call voice or model override, so
    unlike the file backend there is nothing to reconcile here. Every job
    sends one, shared connection or not: the ``stream_id`` it opens is what
    the server's frames are addressed to.

    *language* is this sentence's detected (or sticky) language, if detection
    ran and resolved one; it wins over ``tts.soniox.language``.
    """
    message: dict[str, Any] = {
        "api_key": api_key,
        "model": _text_value(cfg.get("model"), default=DEFAULT_MODEL),
        "voice": _text_value(cfg.get("voice"), default=DEFAULT_VOICE),
        "language": language or _text_value(cfg.get("language"), default=DEFAULT_LANGUAGE),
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


def _is_error(envelope: dict[str, Any]) -> bool:
    return envelope.get("error_code") is not None or bool(envelope.get("error_type"))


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


def _connection_error(exc: BaseException) -> bool:
    """True for failures that mean "this socket is gone", not "this call failed"."""
    if exc.__class__.__name__.startswith("ConnectionClosed"):
        return True
    return isinstance(exc, (OSError, asyncio.TimeoutError))


class _End:
    """Queue sentinel: the worker is finished, carrying its failure if any."""

    def __init__(self, error: BaseException | None = None) -> None:
        self.error = error


class _Job:
    """One ``stream()`` call as the worker sees it."""

    def __init__(self, url: str, messages: list[dict[str, Any]], stream_id: str) -> None:
        self.url = url
        self.messages = messages
        self.stream_id = stream_id
        self.chunks: queue.Queue = queue.Queue()
        self.stop = threading.Event()
        self.received = 0


def _no_audio_error() -> RuntimeError:
    return RuntimeError(
        "Soniox streaming TTS returned no audio. Retry, and if it persists "
        "check tts.soniox.voice and tts.soniox.model against the catalog "
        "at https://console.soniox.com/."
    )


def _require_audio(job: _Job) -> None:
    """A finished stream that produced nothing is a failure, not silence."""
    if job.received == 0 and not job.stop.is_set():
        raise _no_audio_error()


def _retryable(inherited: bool, job: _Job) -> bool:
    """True when this job may be replayed on a fresh connection.

    Only a socket inherited from an earlier job can have been idle-killed
    between calls, and replaying after audio has reached the speaker would
    say the same words twice.
    """
    return inherited and job.received == 0 and not job.stop.is_set()


async def _cancel(socket: Any, stream_id: str) -> None:
    """Best-effort stop signal, so Soniox drops the rest of the synthesis."""
    try:
        await asyncio.wait_for(
            socket.send(json.dumps({"stream_id": stream_id, "cancel": True})),
            timeout=RECV_TICK,
        )
    except Exception:  # the socket is being torn down either way
        logger.debug("Soniox streaming TTS: cancel failed", exc_info=True)


async def _close(socket: Any) -> None:
    """Hang up on a socket we are done with, whatever state it is in."""
    try:
        await asyncio.wait_for(socket.close(), timeout=RECV_TICK)
    except Exception:  # nothing left to salvage
        logger.debug("Soniox streaming TTS: close failed", exc_info=True)


async def _send_frames(socket: Any, job: _Job) -> None:
    """Open the job's stream: its config frame, then its text frames."""
    for message in job.messages:
        await socket.send(json.dumps(message))


async def _drain(socket: Any, job: _Job, stale: Any = ()) -> tuple[int, str]:
    """Feed *job* the audio addressed to it; return its bytes and why we stopped.

    Frames naming a stream in *stale* are late arrivals from a job that is
    already over — they are dropped rather than mixed into this one's audio.
    """
    idle = 0.0
    while not job.stop.is_set():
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
                return job.received, _STATUS_CLOSED
            raise
        idle = 0.0
        envelope = _envelope(message)
        if envelope is None or envelope.get("stream_id") in stale:
            continue
        if _is_error(envelope):
            raise _server_error(envelope)
        audio = _decode_audio(envelope.get("audio"))
        if audio:
            if job.received + len(audio) > STREAM_BYTE_CAP:
                logger.warning(
                    "Soniox streaming TTS exceeded %d bytes for one sentence; truncating",
                    STREAM_BYTE_CAP,
                )
                return job.received, _STATUS_CAPPED
            job.received += len(audio)
            job.chunks.put(audio)
        if envelope.get("audio_end") or envelope.get("terminated"):
            return job.received, _STATUS_END
    return job.received, _STATUS_STOPPED


async def _pump(job: _Job) -> None:
    """Run one synthesis on a connection of its own (reuse switched off)."""
    import websockets

    # max_size bounds a single frame the way the byte cap bounds the call: a
    # 16 MiB frame is already a runaway.
    async with websockets.connect(
        job.url, open_timeout=CONNECT_TIMEOUT, max_size=STREAM_BYTE_CAP
    ) as socket:
        await _send_frames(socket, job)
        try:
            total, status = await _drain(socket, job)
            if status in (_STATUS_END, _STATUS_CLOSED):
                _require_audio(job)
        finally:
            if job.stop.is_set():
                await _cancel(socket, job.stream_id)
    logger.debug("Soniox streamed %d bytes of PCM (stream %s)", total, job.stream_id)


def _pump_thread(job: _Job) -> None:
    """Own the asyncio loop, ending with exactly one sentinel in every path."""
    error: BaseException | None = None
    try:
        asyncio.run(_pump(job))
    except Exception as exc:  # noqa: BLE001 — re-raised on the consumer's thread
        error = exc
    finally:
        job.chunks.put(_End(error))


def _start_pump_thread(job: _Job) -> threading.Thread:
    worker = threading.Thread(
        target=_pump_thread, args=(job,), name=STREAM_THREAD_NAME, daemon=True
    )
    worker.start()
    return worker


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
        # Worker bookkeeping. The lock covers the three fields below plus the
        # in-flight set; the socket and the stale ids belong to the worker
        # thread alone and are never touched from outside it.
        self._lock = threading.Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._jobs: asyncio.Queue | None = None
        self._worker: threading.Thread | None = None
        self._inflight: set[_Job] = set()
        self._socket: Any = None
        self._stale: deque[str] = deque(maxlen=STALE_STREAM_MEMORY)
        # Last successfully detected language, used by an unresolved sentence
        # until a later one resolves. stream() calls are sequential on one
        # instance -- one streamer serves one reply -- so a plain attribute
        # is fine; nothing else touches it concurrently.
        self._sticky_language: str | None = None

    @staticmethod
    def available() -> bool:
        # Called by the resolver on every turn, so it answers rather than
        # raises, whatever the config or the credential resolver do.
        try:
            if not _websockets_installed():
                return False
            cfg = _tts_section()
            return bool(_gate_open(cfg) and _api_key(cfg))
        except Exception:
            logger.debug("Soniox streaming availability check failed", exc_info=True)
            return False

    def stream(self, text: str) -> Iterator[bytes]:
        """Yield PCM chunks for *text* as they arrive."""
        if not (text or "").strip():
            return
        cfg = self.section
        url = _url_for(cfg)
        api_key = _key_for(cfg)
        stream_id = uuid.uuid4().hex

        detected = _detect_language(text, cfg)
        if detected is not None:
            self._sticky_language = detected
        language = detected or self._sticky_language

        messages = [_config_message(cfg, api_key, stream_id, language=language)]
        messages.extend(_text_messages(text, stream_id))
        job = _Job(url, messages, stream_id)

        worker: threading.Thread | None = None
        if _enabled(cfg.get(REUSE_KEY)):
            self._submit(job)
        else:
            worker = _start_pump_thread(job)
        try:
            while True:
                item = job.chunks.get()
                if isinstance(item, _End):
                    if item.error is not None:
                        raise item.error
                    return
                yield item
        finally:
            # Covers the abandoned generator too: the worker notices the event
            # within a tick and cancels the synthesis. The shared worker is
            # left running for the next sentence; a per-call one is joined.
            job.stop.set()
            if worker is not None:
                worker.join(timeout=WORKER_JOIN_TIMEOUT)

    # -- persistent worker ------------------------------------------------

    def _submit(self, job: _Job) -> None:
        """Queue *job* for the persistent worker, starting one when needed."""
        with self._lock:
            for _ in range(2):
                self._start_worker()
                self._inflight.add(job)
                try:
                    self._loop.call_soon_threadsafe(self._jobs.put_nowait, job)
                    return
                except RuntimeError:
                    # The loop shut down between the check and the post; drop
                    # it and try once against a fresh worker.
                    self._inflight.discard(job)
                    self._forget(self._loop)
        raise RuntimeError("Soniox streaming TTS: the connection worker would not start.")

    def _start_worker(self) -> None:
        """Spin up the loop thread. Caller holds the lock."""
        if self._loop is not None:
            return
        loop = asyncio.new_event_loop()
        jobs: asyncio.Queue = asyncio.Queue()
        self._loop, self._jobs = loop, jobs
        self._worker = threading.Thread(
            target=self._work, args=(loop, jobs), name=WORKER_THREAD_NAME, daemon=True
        )
        self._worker.start()

    def _forget(self, loop: asyncio.AbstractEventLoop | None) -> None:
        """Unregister *loop* so the next job starts a worker. Caller holds the lock."""
        if loop is None or self._loop is loop:
            self._loop = self._jobs = self._worker = None

    def _work(self, loop: asyncio.AbstractEventLoop, jobs: asyncio.Queue) -> None:
        """Own the persistent connection for as long as jobs keep coming."""
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(self._serve(jobs))
        except BaseException:  # the sentinels below are the contract
            logger.debug("Soniox streaming TTS: connection worker stopped", exc_info=True)
        finally:
            loop.close()
            with self._lock:
                stranded: set[_Job] = set()
                # Only jobs handed to *this* worker: a submit that raced the
                # crash may already have started its successor.
                if self._loop is loop:
                    self._forget(loop)
                    stranded, self._inflight = self._inflight, set()
            # Whatever the worker did not finish still owes its caller an end.
            for job in stranded:
                job.chunks.put(_End(RuntimeError(
                    "Soniox streaming TTS: the connection worker stopped unexpectedly."
                )))

    async def _serve(self, jobs: asyncio.Queue) -> None:
        """Run queued jobs one at a time; retire after an idle stretch."""
        try:
            while True:
                try:
                    job = await asyncio.wait_for(jobs.get(), timeout=IDLE_SHUTDOWN)
                except asyncio.TimeoutError:
                    if self._retire_if_idle():
                        return
                    continue
                if job is None:  # explicit shutdown
                    return
                await self._run_job(job)
        finally:
            if self._socket is not None:
                await _close(self._socket)
                self._socket = None

    def _retire_if_idle(self) -> bool:
        """Give up the worker slot unless a job raced the idle timer in."""
        with self._lock:
            if self._inflight:
                return False
            self._forget(self._loop)
            return True

    async def _run_job(self, job: _Job) -> None:
        """Serve one job, ending with exactly one sentinel in every path."""
        error: BaseException | None = None
        try:
            await self._synthesize(job)
        except Exception as exc:  # noqa: BLE001 — re-raised on the consumer's thread
            error = exc
        finally:
            # From here on, frames naming this stream are late arrivals.
            self._stale.append(job.stream_id)
            job.chunks.put(_End(error))
            with self._lock:
                self._inflight.discard(job)
        logger.debug(
            "Soniox streamed %d bytes of PCM (stream %s)", job.received, job.stream_id
        )

    async def _synthesize(self, job: _Job) -> None:
        """Run *job* on the shared socket, reconnecting once if it was stale."""
        while True:
            inherited = self._socket is not None
            socket = self._socket if inherited else await self._open(job.url)
            try:
                alive = await self._serve_job(socket, job)
            except Exception as exc:  # retried or re-raised below
                await self._discard(socket)
                if _connection_error(exc) and _retryable(inherited, job):
                    continue
                raise
            if alive:
                _require_audio(job)
                return
            await self._discard(socket)
            if _retryable(inherited, job):
                continue
            _require_audio(job)
            return

    async def _serve_job(self, socket: Any, job: _Job) -> bool:
        """Send the job's frames and stream its audio; True if the socket lives."""
        await _send_frames(socket, job)
        _, status = await _drain(socket, job, self._stale)
        if status == _STATUS_END:
            return True
        if status == _STATUS_STOPPED:
            return await self._settle(socket, job)
        # Closed by the peer, or a runaway upstream: not worth keeping either way.
        return False

    async def _settle(self, socket: Any, job: _Job) -> bool:
        """Cancel the current stream and wait for the server to confirm it.

        The socket is shared, so a barge-in has to leave it clean for the next
        sentence. False means it did not come back in time and has to go.
        """
        await _cancel(socket, job.stream_id)
        deadline = time.monotonic() + CANCEL_DRAIN_TIMEOUT
        while time.monotonic() < deadline:
            try:
                message = await asyncio.wait_for(socket.recv(), timeout=RECV_TICK)
            except asyncio.TimeoutError:
                continue
            except Exception:  # noqa: BLE001 — a dead socket is simply not clean
                return False
            envelope = _envelope(message)
            if envelope is None or envelope.get("stream_id") in self._stale:
                continue
            if _is_error(envelope):
                return False
            if envelope.get("terminated") or envelope.get("audio_end"):
                return True
        logger.debug(
            "Soniox streaming TTS: stream %s not confirmed cancelled in %.0fs",
            job.stream_id,
            CANCEL_DRAIN_TIMEOUT,
        )
        return False

    async def _open(self, url: str) -> Any:
        """Connect, and hold on to the socket for the jobs after this one."""
        import websockets

        # max_size bounds a single frame the way the byte cap bounds the call:
        # a 16 MiB frame is already a runaway.
        self._socket = await websockets.connect(
            url, open_timeout=CONNECT_TIMEOUT, max_size=STREAM_BYTE_CAP
        )
        return self._socket

    async def _discard(self, socket: Any) -> None:
        """Drop *socket* so the next job opens a fresh one."""
        if self._socket is socket:
            self._socket = None
        await _close(socket)

    def _shutdown(self, timeout: float = WORKER_JOIN_TIMEOUT) -> None:
        """Stop the persistent worker now instead of waiting out the idle timer.

        Nothing in Hermes calls this — the contract has no release hook, which
        is why the idle timer exists — but tests should not wait a minute.
        """
        with self._lock:
            worker, loop, jobs = self._worker, self._loop, self._jobs
        if loop is None:
            return
        try:
            loop.call_soon_threadsafe(jobs.put_nowait, None)
        except RuntimeError:
            pass  # already gone
        if worker is not None:
            worker.join(timeout=timeout)


def _url_for(cfg: dict[str, Any]) -> str:
    """The endpoint for the configured region; unknown regions are fatal."""
    url = REGION_WS_URLS.get(_region(cfg))
    if url is None:
        # Fail fast rather than stream from the default region — the whole
        # point of the setting is residency.
        raise ValueError(
            f"Soniox streaming TTS: unknown tts.soniox.region "
            f"{_text_value(cfg.get('region'))!r} "
            f"(supported: {', '.join(sorted(REGION_WS_URLS))})"
        )
    return url


def _key_for(cfg: dict[str, Any]) -> str:
    api_key = _api_key(cfg)
    if not api_key:
        raise ValueError(
            "Soniox streaming TTS: SONIOX_API_KEY is not set. Add "
            "SONIOX_API_KEY=<key> to $HERMES_HOME/.env (get one at "
            "https://console.soniox.com/), or set tts.soniox.api_key "
            "in config.yaml."
        )
    return api_key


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
