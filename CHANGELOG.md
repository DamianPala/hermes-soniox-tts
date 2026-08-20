# Changelog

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
