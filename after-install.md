# soniox-tts: one step left

The install prompt has already saved `SONIOX_API_KEY` to `$HERMES_HOME/.env`,
and enabling is offered right below this message — answer `y`.

What remains is selecting the backend:

```
hermes config set tts.provider soniox
```

Optional, all under `tts.soniox`:

```
hermes config set tts.soniox.voice Bryce
hermes config set tts.soniox.language pl
```

Key from an EU or Japan console project? Keys are region-bound, so also:

```
hermes config set tts.soniox.region eu
```

Assistant answers in more than one language? `hermes config set tts.soniox.language_detection true` picks the reply's actual language instead of always speaking it as `language`.

If you skipped a prompt:

- key: add `SONIOX_API_KEY=your_key_here` to `$HERMES_HOME/.env`, from
  https://console.soniox.com/. `hermes auth add soniox` does not work; that
  command only accepts LLM providers.
- enable: `hermes plugins enable soniox-tts`

Already running the `soniox-stt` plugin? It reads the same
`SONIOX_API_KEY`, so there is nothing new to add.

From then on every reply Hermes speaks goes through Soniox: the
`text_to_speech` tool, CLI voice chat, and voice bubbles on Telegram,
WhatsApp, Signal and Matrix. Voice chat replies stream in real time out of
the box (`tts.soniox.streaming: false` turns that off).

No restart needed in most cases, since the TTS dispatcher refreshes plugin
discovery when it meets an unknown provider name. Restart Hermes if the first
spoken reply errors.

Full documentation: README.md
