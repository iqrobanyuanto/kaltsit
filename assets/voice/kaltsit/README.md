# Voice assets

`manifest.json` lists the reference clips used for voice cloning. It replaces the
commented-out list that used to live inside `TextToSpeech._synthesize`.

Schema:

```json
{
  "x_vector_only_mode": true,
  "references": [
    { "audio": "relative/or/absolute.wav", "text": "transcript of that clip" }
  ]
}
```

- `audio` — resolved relative to this directory when not absolute.
- `text` — transcript of the clip. Required even in x-vector mode.
- `x_vector_only_mode` — `true` uses the speaker embedding only (cheaper).
- Add as many references as you want; more references generally improve fidelity.

Point `VOICE_MANIFEST` at a different file to switch voices. Missing or
unreadable clips produce a `ConfigError` at startup that names every bad path.

Audio files themselves are not committed (`.gitignore` excludes `*.wav`).
