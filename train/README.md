# Compact 14-voice Malay Paradee — training recipe

This directory contains the code and data used to train `../compact/paradee_int8.onnx`
(8.49 MB int8, 34.81 MB fp32, 7.88M parameters) — a compact 14-voice Paradee-8M-v1.3
model in the same shape as upstream Paradee: one shared text side, one shared
decoder/head and a small learned style table per voice.

## Files

| file | what |
| --- | --- |
| `build_corpus.py` | filters Tatoeba + Malay Wikipedia + templates through the Suarify G2P, writes `corpus_ml.json` |
| `corpus_ml.json` | 3,239 train + 171 held text prompts (IDs, text, source); licence note inside |
| `extract_teacher.py` | runs the merged 14-voice ONNX teacher for one voice and dumps teacher features + audio shards |
| `modal_compact.py` | Modal app: `prepare`, `extract`, `train_text`, `train_vhead`, `train_vhead_gan`, `export`, `status` |
| `scripts/student.py`, `vhead.py`, `student_decoder.py`, `discriminators.py` | upstream Paradee model code (Apache-2.0), multi-voice style tables |
| `scripts/train_text_ml.py` | text-side trainer (no Kokoro dependency; Malay shards) |
| `scripts/train_vhead_ml.py` | decoder + source-filter head trainer (non-GAN and GAN stages) |
| `scripts/export_paradee_v1_2.py` | upstream multi-voice export (fp32 + int8); only the module path was changed |
| `scripts/common_ml.py` | log-mel / DTW metrics without the Kokoro teacher loader |
| `scripts/_orig_train_text.py`, `_orig_train_vhead.py` | upstream trainers for reference |
| `../compact/training_logs/` | training logs, init report and export log from the run |

## 1. Corpus

`build_corpus.py` uses:
- **Tatoeba Malay** (`zsm_sentences.tsv.bz2`, CC BY 2.0 FR): 1,900 train + 100 held.
- **Malay Wikipedia** (`wikimedia/wikipedia` 20231101.ms, CC BY-SA 4.0): 1,250 train + 50 held.
- Project **templates** (numbers, dates, currency, phone numbers, English code-switch): 89 train + 12 held.

Sentences are normalised with the same `ms_norm`, filtered with the same
`G2P(stress=False, r='r', diph='glide', final_a='a')`, limited to 12–120
phoneme tokens, 3–22 words, and deduplicated. Held-out also contains the 9
fixed evaluation sentences. Final: **3,239 train / 171 held** sentences.

Teacher audio for these texts is synthetic: the 14 parent models read them.
Across 14 voices that is ≈49 h of train audio and ≈2.4 h of held audio
(≈3.5 h per voice). No recordings of real people are used.

```bash
# local (needs /tmp/malay_corpus/zsm_sentences.tsv.bz2 and the Wikipedia parquet)
uv run --with pyarrow python build_corpus.py
```

## 2. Teacher extraction

`extract_teacher.py` loads `../model/paradee_malay_mv.onnx` (the exact 14-voice
merge), adds probe outputs and runs one voice at a time:

| shard key | source tensor | meaning |
| --- | --- | --- |
| `ids` | G2P tokens | `[0, tokens..., 0]`, T tokens |
| `dur` | `/Div_output_0` | continuous predicted duration per token |
| `pred_dur` | `/Cast_output_0` | rounded integer durations (sum = F frames) |
| `t_en` | `/Transpose_10_output_0` | text features `[512, T]` |
| `F0` | `__mv_f0` | final F0 curve `[2F]` (includes per-voice F0 multiplier / new-arch F0 mask) |
| `N` | `/Squeeze_2_output_0` | N curve `[2F]` |
| `audio` | `waveform` | int16 waveform, `600·F` samples at 24 kHz |
| `voice`, `text`, `ps`, `utt_id` | — | metadata |

Alignment is verified per clip (`sum(pred_dur) == F == len(F0)/2`, audio length
`600·F`), and the extracted `t_en @ alignment` is bit-identical to the
teacher's own `MatMul_1_output_0` (max diff 0 in the probe). Each voice writes
13 train shards + 1 held shard (`vXX/shard_XXXX.pt`).

On the run: 28 parallel Modal jobs (14 voices × {train, held}, 4 threads each,
CPU) took ~11 min wall; each voice took 515–740 s. Shards + eval WAVs use
≈12 GB on the Modal volume `paradee-malay-mv`.

## 3. Initialisation

The compact model is **initialised from Paradee-8M-v1.3** (Apache-2.0) rather
than from random weights: `pytorch/text_side.pt` (8-voice style table
`(8,32)`) and `pytorch/decoder.pt` (`(8,16)`), expanded to 14 rows by
`load_voices` / `load_ckpt` (new rows start from row 0). `prepare_init()`
downloads the checkpoints and verifies both load into
`TextStudent("s+mlp", n_voices=14)` and `VDecoder(head="v2", dim=160, blocks=4, n_voices=14)`.

## 4. Training

Two halves are trained independently on the same teacher shards, then joined
with no further training (Paradee recipe).

```bash
# one-time (Modal)
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage prepare
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage extract --split both --threads 4

# text side: 8,000 steps, batch 32, AdamW lr 5e-4, cosine after 500-step warmup
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage train_text --steps 8000 --bs 32 --tag _ml

# decoder + v2 head: 30,000 steps, batch 16, lr 2e-4, fine-STFT, harm 2, mod 5
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage train_vhead --steps 30000 --bs 16 --tag 2_ml_full

# GAN stage: 10,000 steps, batch 8, mel-weight 3, from the 30k checkpoint
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage train_vhead_gan --steps 10000 --bs 8 --tag 2_ml_fullgan --init-from checkpoints/vh2_ml_full/last.pt

# export fp32 + int8
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage export --text-tag text_s+mlp_ml --dec-tag vh2_ml_fullgan
```

Each stage ran on one A10G (32 GB) container; text and vhead were started in
parallel. Roughly: text ≈17 min, vhead ≈25 min, GAN ≈40 min including data
loading and evaluation. Checkpoints are resumable: `last.pt` for all three stages is bundled in
`../compact/checkpoints/{text_s+mlp_ml, vh2_ml_full, vh2_ml_fullgan}/` and also
lives on the volume at `/malay/run/checkpoints/`.

Training stats (from the logs):
- Text at 8k: held `l_dur 0.094`, `l_f0 0.228`, `l_n 0.851`, `l_asr 0.0112`,
  duration MAE 0.249 frames, frame F0 RMSE 40 Hz. (Frame-level F0 RMSE is
  dominated by voicing/spikes; the median F0 of every compact voice matches
  its parent within a few Hz — see `compact/README.md`.)
- Vhead DTW at 10k / 20k / 30k: 0.736 / 0.700 / 0.688; GAN 10k: 0.677.

## 5. Export

`export_paradee_v1_2.py` converts the two checkpoints into one ONNX graph with
inputs `input_ids [1,T]`, `speed [1]`, `voice [1]` and output `waveform`, then
writes:
- `paradee.onnx` — 34.81 MB fp32
- `paradee_int8.onnx` — 8.49 MB (105 int8 weight tensors, 164 fp16 vectors,
  4 DFT bases generated at load time)

The export check compares the exported graph with the training code for all 14
voices on the same noise: max abs diff 0.7–3.1e-7. A per-voice gain table is
then inserted into both graphs (`scripts/apply_voice_gain.py`, gains in
`compact/voice_gain.json`) so mean output RMS matches the parent models on the
24-text held-out set.

## 6. Evaluation

```bash
# generate paired parent/compact WAVs + local F0/duration/RMS/DTW metrics
uv run --with onnx --with onnxruntime --with numpy --with soundfile --with librosa \
  python ../scripts/eval_compact.py --compact-dir ../compact --parent-sources /tmp/malay --out ../compact/bench_eval
# Whisper large-v3 CER + UTMOS on the 24 texts × 14 voices (Modal L4)
modal volume put --profile sivasub987 paradee-malay-mv ../compact/bench_eval /malay/compact_eval -f
modal run --profile sivasub987 ../scripts/modal_compact_eval.py
python ../scripts/make_compact_chart.py
python ../scripts/make_compact_compare_html.py
```

Results and listening pages are in `../compact/README.md` and
`../compact/compare/index.html`.
