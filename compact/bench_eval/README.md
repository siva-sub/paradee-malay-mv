# Compact vs parent evaluation (24 held-out texts × 14 voices)

- `manifest.json` — texts (E0–E7 fixed eval, H0–H15 held Tatoeba/Wikipedia),
  per-voice F0/duration/RMS/DTW metrics and the paired WAV paths used on the
  Modal volume (`/malay/compact_eval`).
- `results.json` — Whisper large-v3 CER per clip and UTMOS per clip/voice.
- `summary_stats.json` — robust summary (mean/median/capped CER, splits,
  UTMOS, voice-ID, speed, per-voice table).
- `voice_id.json` — DTW voice-identification matrix over T1/T2/T3
  (14/14 correct, mean margin 0.325).
- `speed.json` — local CPU speed of compact, merged and parent models.
- `compare/` — the 3-text A/B WAVs used by `../compare/index.html`, plus
  `all_voices_T2_{parent,compact}.wav`.

The full 24-text parent/compact WAV pairs are in `parent/` and `compact/`
(336 clips each, as referenced by `manifest.json`); the 3-text A/B subset is in
`compare/`. Regenerate with `scripts/eval_compact.py` (see
`../../train/README.md`). The Hugging Face release keeps the same layout; the
GitHub mirror omits the full `parent/` and `compact/` WAV directories to keep
the repository light.
