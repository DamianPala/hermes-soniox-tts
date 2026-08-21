# hermes-soniox-tts

[Soniox](https://soniox.com) text-to-speech backend for [Hermes](https://github.com/NousResearch/hermes-agent).

Selected as `tts.provider`, it handles everything Hermes speaks: the `text_to_speech` tool, spoken replies in CLI voice chat, and the voice bubbles delivered on Telegram, WhatsApp, Signal, Matrix and Feishu.

- 60+ languages from every voice, so the voice choice and the language choice are independent
- No job to create, poll or clean up: one-shot synthesis is a request that answers with the audio (or several concurrent ones for long text, see [Low latency](#low-latency))
- Chunked real-time streaming for conversational replies, so speech starts well under a second after a sentence is ready
- No extra dependencies for one-shot synthesis: only `requests`, which Hermes already ships

## Install

```bash
hermes plugins install DamianPala/hermes-soniox-tts
```

The installer prompts for the API key and offers to enable the plugin; the only thing left after a `y` is selecting the provider (Configure, step 2). Or by hand:

```bash
git clone https://github.com/DamianPala/hermes-soniox-tts.git $HERMES_HOME/plugins/soniox-tts
hermes plugins enable soniox-tts
```

The manual route needs the directory named `soniox-tts`, to match `name:` in `plugin.yaml`. `hermes plugins install` handles that itself.

## Configure

`$HERMES_HOME` below is the directory Hermes keeps its state in, the one holding `config.yaml`, `.env` and `plugins/`.

1. Get the API key into `$HERMES_HOME/.env`. `hermes plugins install` already prompted for it and saved it; after a manual clone (or a skipped prompt), add it yourself, from the [Soniox console](https://console.soniox.com/):

   ```
   SONIOX_API_KEY=your_key_here
   ```

   The [soniox-stt](https://github.com/DamianPala/hermes-soniox-stt) plugin reads the same variable, so running both costs one key. `tts.soniox.api_key` in `config.yaml` also works and takes precedence. `hermes auth add soniox` does not: that command only accepts LLM providers.

2. Select the provider. This step is manual, since `hermes tools` cannot list plugin-provided TTS backends:

   ```bash
   hermes config set tts.provider soniox
   ```

No restart needed in most cases: the TTS dispatcher force-refreshes plugin discovery when it meets an unknown provider name, so a running gateway or desktop app picks the plugin up on the next spoken reply. Restart Hermes if the first attempt errors.

## Update

```bash
hermes plugins update soniox-tts
```

Pulls the latest commit into the plugin directory; both install routes leave the `.git` it needs. Here a restart is required: the no-restart refresh above only fires for provider names Hermes does not know yet, and a running session keeps the already-imported module.

## Options

All keys live under `tts.soniox` in `$HERMES_HOME/config.yaml`:

| Key | Default | Notes |
|---|---|---|
| `model` | `tts-rt-v2` | Soniox model id. `tts-rt-v1` is sunset on 2026-08-31 |
| `voice` | `Bryce` | Voice id, see below |
| `language` | `en` | Two-letter code steering pronunciation, e.g. `pl` |
| `region` | `us` | `us`, `eu` or `jp` — must match your Soniox console project's region, keys are region-bound |
| `speed` | | Speech rate, pinned to the 0.7-1.3 Soniox accepts. Unset means the field is not sent |
| `reduce_silence` | `false` | Trim long pauses out of the generated audio |
| `streaming` | `true` | Stream conversational replies over the real-time WebSocket instead of the file pipeline. `false` falls back to per-sentence synthesis |
| `streaming_reuse_connection` | `true` | Keep one WebSocket connection open for a whole reply instead of one per sentence. `false` is the narrower escape hatch, for when `streaming` should stay on but connection reuse should not |
| `parallel_synthesis` | `true` | Split one-shot text over 700 characters into concurrent sub-requests. `false` reverts to one request per call |
| `language_detection` | `false` | Detect the reply's language instead of always using `language`, see [Language detection](#language-detection) |
| `detect_languages` | | Candidate languages for detection. Unset uses the default set, see [Language detection](#language-detection) |
| `timeout` | `120` | Seconds to wait for the audio. Clamped to 30-600; connect timeout is a fixed 10 |
| `max_text_length` | `4000` | Read by Hermes, not by this plugin: characters per request before it splits the text. Lower it if long replies hit the 2-minute output cap |
| `api_key` | | Overrides `SONIOX_API_KEY` |

`voice`, `model` and `speed` also exist as flat `tts.*` keys that Hermes passes to every provider. The `tts.soniox.*` values win, because the flat ones are usually left over from whichever provider was configured before and name voices Soniox has never heard of (`tts.voice: alloy` and friends).

Output format follows `tts.output_format`, mapped onto what Soniox produces: `mp3`, `wav` and `flac` pass through, `ogg` and `opus` both produce Opus in an Ogg container, anything else falls back to mp3. Hermes converts to Ogg/Opus itself when a platform needs a voice bubble, so there is no format to get right by hand.

```yaml
tts:
  provider: soniox
  soniox:
    voice: Bryce
    language: pl
    reduce_silence: true
```

`hermes config set` warns that `tts.soniox.*` keys are "not recognized" — expected, since the key registry only knows core keys. The value is saved anyway and the plugin reads the section directly.

`config.example.yaml` has an annotated block.

## Voices and languages

Every Soniox voice speaks every supported language, so `voice` picks a timbre and `language` picks the pronunciation. A Polish reply through `voice: Bryce` is Bryce speaking Polish, not an English accent reading Polish text.

`hermes tools` lists the live catalog, fetched from the Soniox metadata endpoint. When that call cannot be made (no key yet, no network, a reshaped response), the plugin falls back to a built-in list of the documented voices rather than showing an empty picker. Audition them in the [Soniox console](https://console.soniox.com).

Inline audio tags such as `[excited]` or `[whispering]` are part of the text Soniox reads, so they work through this plugin without anything to configure. There is no SSML support.

## Low latency

Two independent optimizations, each with its own escape hatch.

**Streaming, for conversational replies.** When `tts.provider: soniox`, the plugin also registers `SonioxStreamer` into Hermes' streaming-TTS registry (`tools.tts_streaming`). That covers CLI voice chat, the web UI voice and the desktop gateway: chunked PCM comes back over Soniox's real-time WebSocket API (`wss://tts-rt.soniox.com/tts-websocket`, `eu`/`jp` variants follow `tts.soniox.region`) as each sentence is ready, so speech starts well under a second instead of after a whole file is generated. By default one streamer instance keeps a single connection open for the whole reply instead of reconnecting per sentence, which saves the ~0.6 s of dead air a fresh TLS+WebSocket handshake costs before every sentence's first chunk; a connection the server idle-killed between sentences is reopened transparently, and a barge-in cancels only the sentence in flight and leaves the connection usable for the next one. Set `tts.soniox.streaming_reuse_connection: false` to go back to a connection per sentence. It reads the same `tts.soniox.*` settings and the same `SONIOX_API_KEY` as the file backend, and needs the `websockets` package, which Hermes already ships as a dependency. It does not touch one-shot surfaces: the `text_to_speech` tool and the Telegram/WhatsApp/Signal/Matrix/Feishu voice bubbles need a complete file by design and are unaffected. Set `tts.soniox.streaming: false` to turn the whole streaming path off; Hermes then falls back to its per-sentence synthesis pipeline, still conversational, just with the latency of the file backend per sentence. On a Hermes version without `tools.tts_streaming`, or without `websockets` importable, registration or availability silently degrades and the file backend is unaffected.

**Parallel synthesis, for long one-shot texts.** The Soniox synthesis endpoint only answers once generation is complete, so a long reply used to mean tens of seconds of waiting on one request. Past 700 characters in a single `synthesize()` call, the plugin now splits the text on sentence boundaries into roughly 500-character sub-chunks, fetches up to 4 of them concurrently as 24 kHz mono WAV, joins the PCM gaplessly and converts once at the end to the requested format via `ffmpeg`. This applies to every one-shot surface, the `text_to_speech` tool and the voice bubbles alike, and wall-clock time roughly divides by the number of concurrent chunks. Fetching sub-chunks as WAV also lets the plugin catch truncated generations: RIFF sizes are compared against the response body, which surfaces failures Soniox otherwise reports only in HTTP trailers that `requests` cannot see. Without a usable `ffmpeg` on the machine, the joined audio is written out as an honest `.wav` next to the requested path; Hermes uses the path this plugin returns, and voice-bubble conversion happens downstream anyway. Set `tts.soniox.parallel_synthesis: false` to revert to one request per call.

## Language detection

Soniox requires a `language` per request; it steers delivery and accent for the whole call, and there is no provider-side detection to fall back on. `tts.soniox.language` is otherwise static, so an assistant that answers in English while `language: pl` is configured gets that English reply read with Polish delivery. Set `tts.soniox.language_detection: true` to detect the reply's language instead of always using the configured one.

Detection runs client-side, in `language_id.py`: a pure standard-library, zero-dependency, deterministic tiered heuristic (script tier for Japanese kana, Korean Hangul, Han, Arabic; Cyrillic tier for Ukrainian vs Russian markers; Latin diacritic markers; then a stopword vote requiring at least two hits and a strict majority). Ambiguous or too-short text (a bare "OK.", digits, a URL) resolves to `None` rather than guessing, at which point the configured language is used.

It behaves differently per surface:

- **One-shot** (`text_to_speech`, voice bubbles): detected once on the full text before any splitting, so every parallel sub-chunk of a long reply shares one language and the joined audio never switches accent mid-file.
- **Streaming** (conversational voice chat): detected per sentence. An unresolved sentence keeps the previous sentence's language (sticky fallback); before any sentence has resolved, it falls back to `tts.soniox.language`.

A detected language always wins over `tts.soniox.language`; an unresolved one falls back to it.

The candidate set detection chooses from is `tts.soniox.detect_languages`, a list of two-letter codes. Left unset, the default is `{tts.soniox.language, en}` plus the languages that are near-certain from script alone and cost nothing to add (`ar`, `ja`, `ko`, `zh`, `ru`, `uk`). Restricting the candidate set is what keeps the heuristic sharp: enabling several closely related Latin languages at once (e.g. `es` and `pt` together) weakens it, since Romance stopword and marker sets overlap.

16 languages are supported, the Hermes-UX languages Soniox can speak: `af`, `ar`, `de`, `en`, `es`, `fr`, `hu`, `it`, `ja`, `ko`, `pl`, `pt`, `ru`, `tr`, `uk`, `zh`. Traditional Chinese folds into `zh`; Irish (`ga`, a Hermes UX language) is absent because Soniox cannot speak it.

Detection does not fix a single foreign word embedded in an otherwise single-language sentence (e.g. "rabbit" inside a Polish sentence). That is the TTS model's own language-mixing behavior on Soniox's side, and it is nondeterministic. What it does fix is a whole reply, or a whole sentence in voice chat, coming out in the wrong language.

No new dependencies: `language_id.py` is standard-library only.

## Limits and privacy

- The text leaves your machine, to the Soniox endpoint in your configured region. Nothing is cached locally; every synthesis is a fresh request, or several concurrent ones when parallel synthesis splits a long text.
- Soniox caps each response at 2 minutes of generated audio. Hermes splits long text into chunks of `max_text_length` characters (4000 by default) before calling the plugin, which keeps normal replies well under it; past 700 characters, parallel synthesis further splits each of those chunks client-side into sub-requests short enough to stay well clear of the cap. Lower `tts.soniox.max_text_length` if you still hit it.
- Roughly $0.70 per hour of generated speech, so a typical spoken reply is a fraction of a cent.
- A 429, a 5xx or a dropped connection is retried twice (three attempts total, 1s then 2s apart). A 4xx fails immediately.

## Tests

```bash
python test_soniox_tts.py
python test_soniox_streaming.py
python test_language_id.py
```

403 tests total (230 in `test_soniox_tts.py`, 143 in `test_soniox_streaming.py`, 30 in `test_language_id.py`), no network: the config helpers run directly, and the HTTP and WebSocket flows run against scripted fakes. `test_language_id.py` includes a 160-sentence corpus across all 16 supported languages and a full cross-language pair matrix. Without Hermes on the path, stub modules are installed and the Hermes-specific checks skip, so `pip install requests` is enough for CI.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `tts.provider='soniox'` has no effect, a different voice answers | Plugin not enabled. Run `hermes plugins enable soniox-tts` |
| `Soniox TTS failed (HTTP 401)` | Invalid key — or a key from an EU/JP console project without `tts.soniox.region` set. Keys only work against their own region's endpoint |
| `Soniox TTS: SONIOX_API_KEY is not set` | The key never reached `$HERMES_HOME/.env`, and `tts.soniox.api_key` is unset |
| `Soniox TTS returned N bytes that are not mp3 audio` | The generation failed after the audio stream started. Soniox reports those errors in HTTP trailers, which this client cannot read, so they arrive as a truncated 200. Retry; if it persists, lower `tts.soniox.max_text_length` |
| `Soniox TTS failed (HTTP 413)` | The chunk asked for more than 2 minutes of audio. Lower `tts.soniox.max_text_length` |
| Voice chat replies stutter, drop or error out only in conversation, not through `text_to_speech` | Problem in the real-time streaming path. Try `tts.soniox.streaming_reuse_connection: false` first, to rule out the shared connection; if that doesn't help, set `tts.soniox.streaming: false` to fall back to the per-sentence file pipeline while you investigate |
| Spoken replies come back as `.wav` instead of the configured format | No usable `ffmpeg` on the machine to convert the joined audio from parallel synthesis. Install `ffmpeg`, or set `tts.soniox.parallel_synthesis: false` if you'd rather keep the original format at the cost of latency on long texts |
| A reply comes out with the wrong accent, e.g. an English answer spoken with Polish delivery | `tts.soniox.language` is static and does not follow the reply's actual language. Enable `tts.soniox.language_detection: true` |
| The wrong language gets picked on a short reply, or detection seems to do nothing | By design: text too short or too ambiguous to resolve (e.g. "OK.", digits, a URL) falls back to `tts.soniox.language` rather than guessing. Check that setting matches what you want as the default |

## License

MIT, see [LICENSE](LICENSE).
