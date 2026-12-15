# Benchmarks

- `validation.json` — seed-pinned waveform comparison of each merged voice against
  its source base model (`scripts/validate_malay_mv.py`; 8 sentence pieces,
  `RandomNormalLike.seed=1234`, fresh session per clip). This is the primary
  fidelity check.
- `whisper_results.json` — Whisper large-v3 CER on the seed-pinned 8-sentence
  evaluation set (merged vs source). Because the seed is pinned and sessions are
  new per voice, merged and source get identical (or nearly identical) audio, so
  this checks ASR equivalence without RNG noise. Result: 111/112 transcripts
  identical (99.1%), CER 5.88% merged vs 5.94% source.
- `whisper_results_unseeded.json` — the same 8 sentences with **unseeded** RNG
  (`scripts/make_eval_set.py`). Each model draws its own random noise, so merged
  and source are independent samples of the same distribution; transcript
  agreement is limited by that noise and by Whisper's sensitivity on 8 short
  sentences. Useful as a realism check, not as a fidelity test. Result: 56.2%
  transcript agreement, CER 5.99% merged vs 5.66% source.
- `speed.json` — measured ONNX Runtime CPU speed (merged vs Elena source, 1 and
  4 threads).
- `loudness.json` — mean RMS and max peak over the three sample sentences.
- `f0.json` — `librosa.pyin` median F0 on sample 1, confirming the per-voice F0
  multipliers (Omar/Arif ×0.5, Seri ×1.22).

Whisper settings: `openai/whisper-large-v3`, `language=ms`, `task=transcribe`,
fp16, batch 8. CER is character edit distance over lowercased text after
punctuation removal and normalising `1.8%` / `1.8 peratus`; the 8-sentence set
is a smoke test, not a full benchmark.
