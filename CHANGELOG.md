# Changelog

## 1.3.0 (2026-08-21)

- Opt-in automatic language detection: `tts.soniox.language_detection`
  (default `false`) detects the reply's actual language instead of always
  using the static `tts.soniox.language`, so an English answer no longer
  gets spoken with the configured Polish (or any other) delivery. New
  module `language_id.py`, pure standard-library and zero-dependency.
- Detection is a deterministic tiered heuristic: noise stripping (URLs,
  e-mails, code spans, digits never vote) first, then a script tier
  (Japanese kana, Korean Hangul, Han, Arabic decide on sight), a Cyrillic
  tier (Ukrainian vs Russian marker letters, stopword fallback), a Latin
  diacritic-marker tier (decisive only when a character is unique within
  the active candidate set, computed fresh per call), and a stopword vote
  (pairwise-disjoint word lists, requiring at least two hits and a strict
  majority). Ambiguous or too-short text resolves to `None` rather than
  guessing, and falls back to the configured language.
- `tts.soniox.language_detection` (default `false`) gates detection;
  `tts.soniox.detect_languages` (default unset) overrides the candidate
  set detection chooses from. Left unset, the default is `{tts.soniox.language,
  en}` plus the languages that are near-certain from script alone (`ar`,
  `ja`, `ko`, `zh`, `ru`, `uk`).
- 16 supported languages, the Hermes-UX languages Soniox can speak: `af`,
  `ar`, `de`, `en`, `es`, `fr`, `hu`, `it`, `ja`, `ko`, `pl`, `pt`, `ru`,
  `tr`, `uk`, `zh`. Traditional Chinese folds into `zh`; Irish (`ga`) is
  absent because Soniox cannot speak it.
- One-shot synthesis detects once on the full text, before any splitting,
  so every parallel sub-chunk of a long reply shares one language.
  Streaming detects per sentence, with a sticky fallback: an unresolved
  sentence keeps the previous sentence's detected language, and before any
  sentence has resolved, `tts.soniox.language` is used.
- Does not fix a single foreign word embedded in an otherwise
  single-language sentence (e.g. "rabbit" inside a Polish sentence). That
  is the TTS model's own language-mixing behavior on Soniox's side and is
  nondeterministic. Fixes whole replies, and per-sentence switching in
  voice chat, spoken in the wrong language.
- `ruff.toml` gained per-file ignores (`RUF001`-`RUF003`) for
  `language_id.py` and `test_language_id.py`: the ambiguous-unicode checks
  fire on legitimate Cyrillic, Turkish and CJK data.
- Test suite grew from 339 to 403 tests: 230 in `test_soniox_tts.py`, 143
  in `test_soniox_streaming.py`, and a new `test_language_id.py` with 30
  tests, including a 160-sentence corpus across all 16 languages and a
  full cross-language pair matrix. Still stdlib-only, no network.

## 1.2.0 (2026-08-21)

- Persistent WebSocket connection for streamed replies: by default, one
  `SonioxStreamer` instance keeps a single connection open for a whole reply
  instead of opening one per sentence. A long-lived worker thread runs jobs
  sequentially over the same socket, each sentence re-sending its own config
  frame under a fresh `stream_id`. On a real 4-sentence Polish reply, the
  per-sentence connect overhead was pushing generation to ~88% of realtime
  with audible gaps between sentences; removing it (~0.6 s saved per
  sentence) brings generation back inside realtime.
- Robustness: a connection idle-killed by the server between sentences is
  reopened transparently, but only when the sentence that hit it produced no
  audio yet, so nothing is ever spoken twice. A barge-in cancels only the
  stream in flight and leaves the connection clean for the next sentence.
  The worker retires itself after 60 s without a job rather than holding the
  socket open for the process lifetime.
- `tts.soniox.streaming_reuse_connection` (default `true`) gates connection
  reuse; `false` restores the previous connection-per-sentence behavior. It
  is a narrower escape hatch than `tts.soniox.streaming: false`, for when
  streaming itself should stay on.
- `available()` now also checks that the `websockets` package is importable
  (via `find_spec`, without importing it), so a Hermes install missing it
  falls back to per-sentence file synthesis instead of selecting the
  streamer and failing at first synthesis. `websockets` is a standard Hermes
  dependency, so this is defense in depth, not a fix for a known failure.
- Test suite grew from 266 to 339 tests: 210 in `test_soniox_tts.py`
  (unchanged), 129 in `test_soniox_streaming.py`. Still stdlib-only, no
  network.

## 1.1.0 (2026-08-21)

- Real-time streaming for conversational replies: `SonioxStreamer` registers
  into Hermes' streaming-TTS registry (`tools.tts_streaming`) whenever
  `tts.provider: soniox`, so CLI voice chat, the web UI and the desktop
  gateway get chunked PCM over Soniox's real-time WebSocket API
  (`wss://tts-rt.soniox.com/tts-websocket`, `eu`/`jp` variants follow
  `tts.soniox.region`) instead of waiting on a finished file. Reads the same
  `tts.soniox.*` settings and `SONIOX_API_KEY` as the file backend.
- `tts.soniox.streaming` (default `true`) gates the streamer; `false` falls
  back to Hermes' per-sentence synthesis pipeline. On a Hermes version
  without `tools.tts_streaming`, registration silently degrades and the file
  backend is unaffected. Does not touch one-shot surfaces (`text_to_speech`,
  voice bubbles).
- Parallel synthesis for long one-shot texts: past 700 characters in a
  single `synthesize()` call, the text is split on sentence boundaries into
  roughly 500-character sub-chunks, up to 4 fetched concurrently as 24 kHz
  mono WAV, joined gaplessly, and converted once at the end to the requested
  format via `ffmpeg`.
- Sub-chunks are fetched as WAV specifically to add truncation detection:
  RIFF sizes are compared against the response body, catching generation
  failures Soniox otherwise reports only in HTTP trailers that `requests`
  cannot see.
- Without a usable `ffmpeg`, the joined audio is written out as an honest
  `.wav` next to the requested path instead of a mislabeled file.
- `tts.soniox.parallel_synthesis` (default `true`) gates the split; `false`
  reverts to one request per call.
- Test suite grew from 147 to 266 tests: 210 in `test_soniox_tts.py`, 56 new
  in `test_soniox_streaming.py`. Still stdlib-only, no network.

## 1.0.0 (2026-08-20)

First release.

- Soniox text-to-speech backend, registered through
  `ctx.register_tts_provider()` as `tts.provider: soniox`.
- One request per synthesis: the response body is the audio, so there is no
  job to create, poll or delete.
- `tts.soniox` config section: `model`, `voice`, `language`, `region`,
  `speed`, `reduce_silence`, `timeout` and `api_key`. The section wins over
  the flat `tts.voice` / `tts.model` / `tts.speed` values Hermes forwards,
  which are usually leftovers from a previously configured provider.
- `region`: `us` (default), `eu` or `jp`. Soniox API keys are bound to their
  console project's region, so an EU key against the default US endpoint is a
  plain 401. An unknown region fails fast, before any request.
- Output format follows `tts.output_format`, with `ogg` and `opus` mapped to
  Soniox's Opus and anything unsupported falling back to mp3.
  `voice_compatible` is on, so Hermes converts to Ogg/Opus itself for
  platforms that deliver voice bubbles.
- Magic-byte validation of every 200 response: Soniox reports late failures
  in HTTP trailers, which requests cannot see, so a broken generation would
  otherwise be written out as a truncated file and reported as a success.
- Transient tolerance: HTTP 429, 5xx and dropped connections are retried
  twice, 1s then 2s apart. A 4xx fails immediately with an actionable
  message, branching on the API's `error_type` rather than on message text.
- Own request timeout (120s by default, clamped to 30-600), because Hermes
  imposes none around a plugin's `synthesize()`.
- `list_voices()` fetches the live catalog and degrades to a built-in list on
  any failure, so the picker is never empty and never raises.
- Key resolution via the shared Hermes STT/TTS resolver, imported lazily with
  a fallback so a moved helper cannot break plugin import. The key is shared
  with the `soniox-stt` plugin.
- 147 tests, no network required.
