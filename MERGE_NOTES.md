# Merge notes — how 14 single-voice ONNX models became one

These are the engineering notes from building `model/paradee_malay_mv.onnx`.
They are meant to make a similar merge reproducible and to document the
non-obvious failure modes.

## 1. What the sources are

All 14 base models are Paradee-8M-v1.3 int8 ONNX exports (~8.5 MB each,
24 kHz, 178-token Kokoro vocabulary):

- **Kucing TTS v0.2** (8 voices): `kucing-tts-{elena,omar,gary,eda,gita,danial,arif,seri}-0.2`.
- **Kecil TTS** (6 voices): `kecil-tts-michael-v0.3.1`, `-yati-v0.4.1`,
  `-yati-v0.5.0`, `-nicole-v0.2`, `-firdaus-v0.1`, `-sean-v0.1`.

Each is a `StyleTextToSpeech2Model`: text side (`ts`: BERT, predictor,
text encoder, ASR projection) + decoder (`vd`: encode/decode blocks,
`head`/SourceFilterHead2, `out_b` burst head, `asr_res`) + top-level `head.*`
STFT buffers. Checkpoints expose different subsets:

- old-arch (Kucing, Michael, Yati v0.4.1, Sean): no `ts.lf0_*` / `ts.uv_proj`;
  F0 is predicted directly. Kucing uses `Where(F0>50, F0*f0mul, F0)` for
  Omar/Arif/Seri with constants 0.5/0.5/1.22.
- new-arch (Yati v0.5.0, Nicole, Firdaus): adds `ts.lf0_mu`, `ts.lf0_sd`,
  `ts.uv_proj`; F0 = `exp(raw*lf0_sd + lf0_mu) * uv_mask`.
- harmonic count K=64 everywhere except **Michael K=128**.
- head generations: old head wiring (Kucing, Michael, Sean) vs **FIX-H** head
  (Yati v0.4.1+, Nicole, Firdaus). FIX-H moves breath noise into the gaps
  between harmonics and gates the burst-noise path to unvoiced frames.
- output gains: Kucing base 1.0 for Elena/Omar/Gary and 2.0 for
  Eda/Gita/Danial/Arif/Seri; Kecil 1.0 except Nicole 1.25. Kucing expression
  exports used gain 2.0 for every voice and expose `f0_scale`/`energy`.

The Kucing **expression** models are the same trained weights exported with the
old head + `f0_scale`/`energy` + gain 2.0. We used them only to validate that
our `f0_scale`/`energy` controls reproduce the expression exports up to the
documented base-vs-expression gain difference.

## 2. Canonical graph and weight mapping

`scripts/build_malay_mv.py` takes **Yati v0.5.0** as the canonical graph because
it is the newest export with the largest parameter set (519 initializers) and
the FIX-H head. Every voice's initializers are mapped onto canonical slots:

1. Named tensors (`vd.*`, `ts.*`, `head.*`, Kucing F0) match by name + shape.
2. The exporter's unnamed weights (`onnx::MatMul_*`, `onnx::*` LSTM/predictor
   tensors, etc.) are matched by **structural role**: walk forward from the
   initializer through the export's unnamed Cast/Dequantize/MatMul plumbing and
   record the first named consumer (`reach` set), plus the initializer suffix
   (`_q`, `_s16`, `_z`, `_16`) and shape. Skip `Identity` nodes (export
   artefacts) but traverse them.
3. Old voices get zeros/ones for the four new-arch `ts.lf0_*`/`uv_proj` slots,
   which are unused because their F0 path is selected separately.
4. The two K tensors (`head.k_16` and the 2πk table) are rebuilt as K=128 tables:
   the voice's own K row, zero-padded. The K=128 table is what makes Michael and
   all K=64 voices share one graph.

Result: **383 voice-indexed tables**, 136 shared initializers, 4 shared
patterns. The builder asserts that every row is complete: every canonical
initializer is either a shared tensor or has a source value for each of the 14
voices.

Tables are selected with one `Gather(..., voice)` + `Reshape` per table; the
`voice` input is int64 `[1]`. A handful of tensors shared across all voices
(structure constants, STFT bases, etc.) stay plain initializers.

## 3. Graph edits

- **F0 path**: canonical new-arch F0 (`Slice` → `Where(is_new, new_f0, old_f0)`)
  is built with a per-voice `is_new` bool table. The old path is the raw F0; the
  new path is `exp(raw*lf0_sd + lf0_mu) * uv_mask`. Then
  `f0 = Where(raw > 50, f0 * f0mul * f0_scale, raw)`, where `f0mul` is the
  per-voice text-side multiplier. This feeds the head and the uv mask.
- **Output**: `waveform = head_out * gain * energy`, with `gain` and `energy`
  per-voice/input, as float32.
- **Dual head**: the canonical FIX-H head is retained for Yati v0.4.1/v0.5.0,
  Nicole and Firdaus. For the 10 old-head voices, the 580-node old head from
  Elena is copied, its tensor names prefixed `__oh`, external constants folded
  into initializers, and its weights/inputs wired to the same voice-selected
  tensors and the shared trunk output `/decode.3/Mul_output_0`. A
  `Where(is_legacy, old_head_out, new_head_out)` selects the head. Both heads
  share the canonical `/head/RandomNormalLike_output_0` noise draw, so there is
  still exactly one `RandomNormalLike` node.
- **Sean's export quirks**: its old head computes the pitch-phase accumulator
  in **float64** (`/head/Cast` to=DOUBLE) and reverses the noise before the
  burst STFT (`/head/Slice_27` is `Slice(start=-1, step=-1)`; in Elena it is an
  `Identity`). A float64 phase chain selected by `is_sean` and a
  `Where(is_sean, reverse_slice(noise), noise)` reproduce it; with these, Sean
  matches its source to ≤1e-5.
- Nodes are topologically sorted at the end and `onnx.checker.check_model`
  must pass. The output is deterministic: rebuilding from the same sources gives
  the same md5.

## 4. What differs between exports (and why exactness stops at 0.003 for five voices)

The failing-voice investigation is worth recording:

- Tensor **names are not semantically stable across exports**. For example,
  `/Squeeze_output_0` vs `/Squeeze_1_output_0` can swap roles between F0 and N,
  and constant nodes with the same name (`/head/Constant_192`, shape constants,
  `onnx::ReduceSum_*`) can have different values or dtypes. Never compare
  internal tensors across models by name alone; compare by structure or follow
  consumers.
- Old vs FIX-H head: the new head is the old 580 nodes **plus 63 nodes**, and 80
  of the shared nodes are rewired (harmonic/noise masks, burst gating). You
  cannot make one head serve both by a few `Where`s; two head branches are
  simpler.
- Constants: Elena's head clamps with int32 extrema (`±2147483647`); Sean's has
  int64 extrema (`±9223372036854775807`). Most are semantically irrelevant
  (slice/clip bounds beyond tensor sizes) except where the op itself differs
  (Sean's reverse Slice_27).
- Five Kucing voices (Eda, Gita, Danial, Arif, Seri) were exported with a
  different BERT attention implementation/operation order. Their F0 projection
  already differs by ~5e-4 at `F0_proj/Conv_output_0`; final waveform differences
  are ≤3.0e-3 max / ~2–6e-4 mean, with identical durations. Replicating the old
  attention subgraph per voice would add complexity for no audible benefit.
- **RandomNormalLike** is unseeded in all sources. Two runs of the same model
  differ; a comparison must pin `seed` in both models. Also, ONNX Runtime's RNG
  state advances across calls **within a session**: if you compare merged and
  source on several clips, create a fresh session for each (or for each voice,
  in the same call order) or RNG state will diverge and show large (~0.2–0.5)
  wave differences that look like model bugs. This cost us a false alarm during
  the ASR benchmark.
- Validation method used here: pin `RandomNormalLike.seed=1234` in merged and
  source; fresh session per clip; same phoneme inputs; compare waveform.
  Result: 8 voices bit-identical, Sean ≤1e-5, 5 Kucing ≤3.03e-3; all lengths
  match; expression exports match with the documented gain normalization.
  Seed-pinned Whisper large-v3 on the 8-sentence set agrees on 111/112 clips
  (99.1%; overall CER 5.88% vs 5.94%); with unseeded RNG, independent noise
  draws reduce transcript agreement to 56% even though the models are
  equivalent — a useful reminder of what an unpinned A/B actually measures.

## 5. Expression fits

`f0_scale` multiplies voiced F0; `energy` multiplies amplitude; `speed` is the
existing duration/rate input (matching the source models' speed semantics).
With `energy = 2 * exp_energy / base_gain`, `f0_scale = exp_f0_scale`, the
merged model matches `exp_elena`, `exp_omar`, `exp_seri`, `exp_eda` to
0.8e-4–2.7e-4 max abs diff. This confirms both the F0 path and the gain
convention. Kucing expression event tags (`ketawa`, `hela`, `nangis`,
`tercungap`) are separate clips, not graph behavior, so they are not included.

## 6. Train vs merge, and what to do next

Weight-level assembly is exact for these 14 voices: there is no new training
data and no quality loss. Training a single shared-weight model is a different
project: it needs a multi-voice corpus (the source training audio is synthetic
and not released), and would produce a new voice/style table rather than
preserve the exact 14 models. If a compact ~9 MB single-style model is wanted,
the practical route is:

1. Use this merged model (or the 14 sources) as teachers to generate a balanced
   synthetic corpus across all 14 voices and a few thousand Malay sentences.
2. Train one Paradee-8M text side + decoder with a 14-row style/voice table
   (or a learned voice embedding), using the existing Paradee recipe.
3. Distill/quantise to ~8.5 MB; validate with the same seed-pinned checks and
   CER/F0 probes as here.

That is a GPU training run; the merge model is usable immediately and is the
right teacher for it.

## 7. Reproduce

```bash
python scripts/download_sources.py
python scripts/build_malay_mv.py          # md5 fb6f5e2d27f71734c89236a7497f1739
python scripts/validate_malay_mv.py
python scripts/make_samples.py && python scripts/make_samples_html.py
python scripts/make_all_voices.py
python scripts/make_comparison.py        # parent-vs-combined A/B clips + manifest
python scripts/make_compare_charts.py    # diff_summary.png, expr_diff_summary.png
python scripts/make_compare_html.py      # samples/compare/index.html
python scripts/make_eval_set_pinned.py    # seed-pinned; then upload to Modal
modal volume put paradee-tamil-data bench_eval_pinned /malay_mv_eval_pinned -f
modal run scripts/modal_malay_asr_eval.py --data-dir /data/malay_mv_eval_pinned
```
