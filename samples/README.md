# Audio samples

All audio is 24 kHz mono PCM16 WAV, synthetic speech (please disclose to listeners).
Use the HTML pages in a browser for players; a direct click on the `.wav` files also works.

| set | page | what | WAV count |
| --- | --- | --- | ---: |
| **Merged model** — 14 voices × 3 texts | [`index.html`](index.html) | Elena, Omar, Gary, Eda, Gita, Danial, Arif, Seri, Michael, Yati, Yati v0.5, Nicole, Firdaus, Sean; includes `all_voices_0{1,2,3}.wav` and 6 tone-preset demos (`expression/`) | 48 + 3 + 6 |
| **Merged vs parent A/B** | [`compare/index.html`](compare/index.html) | same 3 texts × 14 voices, parent Suarify model (A) vs merged model (B), Play A → B, plus gembira/sedih expression pairs; 118 paired WAVs and difference charts | 118 |
| **Compact model** — 14 voices × 3 texts | [`compact/index.html`](compact/index.html) | compact-only renders (8.49 MB int8 shared-weight model), same voices/texts, `all_voices_T2.wav` | 42 + 1 |
| **Compact vs parent A/B** | [`../compact/compare/index.html`](../compact/compare/index.html) | parent (A) vs compact (B), Play A → B, per-voice metrics and summary chart; 3 texts × 14 voices + all-voices clips | 84 + 2 |
| **Compact 24-text eval set** | [`../compact/bench_eval/README.md`](../compact/bench_eval/README.md) | metrics/results for 24 held-out texts × 14 voices; 3-text A/B WAVs in `compact/bench_eval/compare/`, full 24-text WAVs on the Modal volume | — |

Parent models are the public Suarify single-voice base models (see `../NOTICE`).
Merged samples pin `RandomNormalLike.seed=1234` so they are reproducible; compact samples pin the same seed and fresh sessions. A/B pairs are seed-pinned too, so the 8 bit-exact merged voices are sample-for-sample identical to their parent while the 5 Kucing + Sean pairs differ only at ≤0.003 (≥59 dB below RMS); compact pairs are a retrained model and differ in timbre/prosody (see metrics).
