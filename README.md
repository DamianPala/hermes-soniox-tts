# hermes-soniox-tts

[Soniox](https://soniox.com) text-to-speech backend for [Hermes](https://github.com/NousResearch/hermes-agent).

Selected as `tts.provider`, it handles everything Hermes speaks: the `text_to_speech` tool, spoken replies in CLI voice chat, and the voice bubbles delivered on Telegram, WhatsApp, Signal, Matrix and Feishu.

- 60+ languages from every voice, so the voice choice and the language choice are independent
- One HTTP request per synthesis: no job to create, poll or clean up
- No extra dependencies: only `requests`, which Hermes already ships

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

## Limits and privacy

- The text leaves your machine, to the Soniox endpoint in your configured region. Nothing is cached locally; every synthesis is a fresh request.
- Soniox caps each response at 2 minutes of generated audio. Hermes splits long text into chunks of `max_text_length` characters (4000 by default) before calling the plugin, which keeps normal replies well under it. Lower `tts.soniox.max_text_length` if you hit it.
- Roughly $0.70 per hour of generated speech, so a typical spoken reply is a fraction of a cent.
- A 429, a 5xx or a dropped connection is retried twice (three attempts total, 1s then 2s apart). A 4xx fails immediately.

## Tests

```bash
python test_soniox_tts.py
```

147 tests, no network: the config helpers run directly, and the HTTP flow runs against a scripted fake session. Without Hermes on the path, stub modules are installed and the Hermes-specific checks skip, so `pip install requests` is enough for CI.

## Troubleshooting

| Symptom | Cause |
|---|---|
| `tts.provider='soniox'` has no effect, a different voice answers | Plugin not enabled. Run `hermes plugins enable soniox-tts` |
| `Soniox TTS failed (HTTP 401)` | Invalid key — or a key from an EU/JP console project without `tts.soniox.region` set. Keys only work against their own region's endpoint |
| `Soniox TTS: SONIOX_API_KEY is not set` | The key never reached `$HERMES_HOME/.env`, and `tts.soniox.api_key` is unset |
| `Soniox TTS returned N bytes that are not mp3 audio` | The generation failed after the audio stream started. Soniox reports those errors in HTTP trailers, which this client cannot read, so they arrive as a truncated 200. Retry; if it persists, lower `tts.soniox.max_text_length` |
| `Soniox TTS failed (HTTP 413)` | The chunk asked for more than 2 minutes of audio. Lower `tts.soniox.max_text_length` |

## License

MIT, see [LICENSE](LICENSE).
