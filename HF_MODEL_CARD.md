---
license: other
license_name: cc-by-4.0
license_link: https://creativecommons.org/licenses/by/4.0/
language:
  - ms
pipeline_tag: text-to-speech
library_name: onnx
base_model:
  - Suarify/kucing-tts-elena-0.2
  - Suarify/kucing-tts-omar-0.2
  - Suarify/kucing-tts-gary-0.2
  - Suarify/kucing-tts-eda-0.2
  - Suarify/kucing-tts-gita-0.2
  - Suarify/kucing-tts-danial-0.2
  - Suarify/kucing-tts-arif-0.2
  - Suarify/kucing-tts-seri-0.2
  - Suarify/kecil-tts-michael-v0.3.1
  - Suarify/kecil-tts-yati-v0.4.1
  - Suarify/kecil-tts-yati-v0.5.0
  - Suarify/kecil-tts-nicole-v0.2
  - Suarify/kecil-tts-firdaus-v0.1
  - Suarify/kecil-tts-sean-v0.1
  - sahilmahendrakar/Paradee-8M-v1.3
tags:
  - text-to-speech
  - tts
  - malay
  - bahasa-malaysia
  - paradee
  - kokoro
  - distillation
  - multi-voice
  - onnx
  - int8
  - on-device
  - low-resource
---

# Paradee Malay MV — 14 Malay voices (exact merge + 8.5 MB compact model)

**Two 14-voice Malay TTS models in one release**, built from Suarify's Kucing TTS
(8 voices) and Kecil TTS (6 voices: Michael, Yati v0.4.1, Yati v0.5.0, Nicole,
Firdaus, Sean), 24 kHz mono, same 14 voice names/order, same Malay G2P:

| | **Merged (exact)** | **Compact (distilled)** |
| --- | --- | --- |
| file | [`model/paradee_malay_mv.onnx`](model/paradee_malay_mv.onnx) | [`compact/paradee_int8.onnx`](compact/paradee_int8.onnx) (int8) · [`compact/paradee.onnx`](compact/paradee.onnx) (fp32) |
| size | **78.27 MB** | **8.49 MB int8** / 34.81 MB fp32 |
| build | weight-level assembly of the 14 published models | trained by distillation from the merge, init from Paradee-8M-v1.3 |
| params | 14 voice-specific text/decoder heads | **7.88M** shared + 14-row style tables (4.23M text + 3.65M decoder/head) |
| inputs | `input_ids`, `speed`, `voice`, `f0_scale`, `energy` | `input_ids`, `speed`, `voice` |
| voices | 14 | 14 |
| tone presets | yes (`f0_scale`/`energy`; Kucing presets) | no |
| speed (1 / 4 CPU threads, this host) | ≈12–14× / ≈18–23× RT | **≈27× / ≈54× RT** |
| best for | exact published-voice fidelity + tone controls | small size, 14 voices, upstream-Paradee API shape |

Both are **unofficial community work** by Sivasubramanian Ramanathan
([HF](https://huggingface.co/sivasub987) · [GitHub](https://github.com/siva-sub));
not affiliated with, sponsored by, or endorsed by Suarify. Text prompts are
Malay (Bahasa Malaysia), including numbers, dates, currency and common
English code-switching.

> **Live A/B pages** (GitHub Pages, Play A → B buttons):
> [merged vs parent](https://siva-sub.github.io/paradee-malay-mv/samples/compare/) ·
> [compact vs parent](https://siva-sub.github.io/paradee-malay-mv/compact/compare/) ·
> [merged samples](https://siva-sub.github.io/paradee-malay-mv/samples/) ·
> [compact samples](https://siva-sub.github.io/paradee-malay-mv/samples/compact/) ·
> [code & docs](https://github.com/siva-sub/paradee-malay-mv)
> · [audio index](SAMPLES.md)

## 🔊 Listen — audio samples

Synthetic speech — please disclose that to listeners. Samples are seed-pinned
(`RandomNormalLike.seed=1234`, fresh session per clip). The 14 voices, in
order: Elena, Omar, Gary, Eda, Gita, Danial, Arif, Seri, Michael, Yati,
Yati v0.5, Nicole, Firdaus, Sean.

**All 14 voices in one clip** — sentence T2 (“Hari ini cuaca sangat panas, jadi
kita pergi ke pantai.”):

| Merged (78 MB exact) | Compact (8.49 MB) |
|---|---|
| <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/all_voices_02.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/all_voices_T2.wav"></audio> |

**Merged model — sample 1 for each voice** (T1: “Selamat pagi, apa khabar?
Saya mahu makan nasi lemak.”):

| voice | audio | voice | audio |
|---|---|---|---|
| Elena | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/elena_01.wav"></audio> | Omar | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/omar_01.wav"></audio> |
| Gary | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/gary_01.wav"></audio> | Eda | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/eda_01.wav"></audio> |
| Gita | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/gita_01.wav"></audio> | Danial | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/danial_01.wav"></audio> |
| Arif | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/arif_01.wav"></audio> | Seri | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/seri_01.wav"></audio> |
| Michael | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/michael_01.wav"></audio> | Yati | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/yati_01.wav"></audio> |
| Yati v0.5 | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/yati_v05_01.wav"></audio> | Nicole | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/nicole_01.wav"></audio> |
| Firdaus | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/firdaus_01.wav"></audio> | Sean | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/sean_01.wav"></audio> |

**Compact model — sample 1 for each voice** (same T1; rendered by the 8.49 MB
int8 model):

| voice | audio | voice | audio |
|---|---|---|---|
| Elena | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/elena_01.wav"></audio> | Omar | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/omar_01.wav"></audio> |
| Gary | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/gary_01.wav"></audio> | Eda | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/eda_01.wav"></audio> |
| Gita | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/gita_01.wav"></audio> | Danial | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/danial_01.wav"></audio> |
| Arif | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/arif_01.wav"></audio> | Seri | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/seri_01.wav"></audio> |
| Michael | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/michael_01.wav"></audio> | Yati | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/yati_01.wav"></audio> |
| Yati v0.5 | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/yati_v05_01.wav"></audio> | Nicole | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/nicole_01.wav"></audio> |
| Firdaus | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/firdaus_01.wav"></audio> | Sean | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compact/sean_01.wav"></audio> |

**A/B example — same sentence T2, parent (A) → output (B).** Full 14-voice,
3-text A/B pages with Play A → B and metrics are linked above.

| voice | parent (Suarify base) | merged (78 MB) | compact (8.49 MB) |
|---|---|---|---|
| Elena | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compare/base/elena/T2_parent.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compare/base/elena/T2_combined.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/compact/bench_eval/compare/elena_T2_compact.wav"></audio> |
| Danial | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compare/base/danial/T2_parent.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compare/base/danial/T2_combined.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/compact/bench_eval/compare/danial_T2_compact.wav"></audio> |
| Michael | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compare/base/michael/T2_parent.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compare/base/michael/T2_combined.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/compact/bench_eval/compare/michael_T2_compact.wav"></audio> |
| Sean | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compare/base/sean/T2_parent.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/samples/compare/base/sean/T2_combined.wav"></audio> | <audio controls src="https://huggingface.co/sivasub987/paradee-malay-mv/resolve/main/compact/bench_eval/compare/sean_T2_compact.wav"></audio> |

More: [`samples/`](samples/) (merged: 3 texts × 14 voices + 3 all-voices clips +
6 tone-preset demos), [`samples/compact/`](samples/compact/) (compact: 3 texts ×
14 voices + all-voices), [`samples/compare/`](samples/compare/) (merged A/B: 118
paired WAVs, difference charts), [`compact/bench_eval/compare/`](compact/bench_eval/compare/)
(compact A/B: 84 paired WAVs + all-voices), [`SAMPLES.md`](SAMPLES.md) (index).

## Results

### Merged model (exact assembly)

- With `RandomNormalLike.seed` pinned, **8 of 14 voices are bit-identical** to
  their source, Sean is within **1e-5**, and the other 5 Kucing voices are
  within **0.0030** max abs difference (≥59 dB below RMS) with identical
  durations (`bench/validation.json`). The small differences come from
  attention-operation ordering in different exports of the Kucing text side.
- Whisper large-v3 ASR check on 8 sentences (seed-pinned): merged vs source
  transcripts agree on **111/112 clips (99.1%)**, overall CER **5.88% vs 5.94%**
  (`bench/whisper_results.json`). Unseeded (each model draws its own noise):
  56.2% transcript agreement, CER 5.99% vs 5.66% — independent noise draws,
  not a merge effect (`bench/whisper_results_unseeded.json`).
- Tone controls reproduce Suarify's expression exports to 0.8e-4–2.7e-4 max abs
  diff; presets and gain conventions are in [`README.md`](PACKAGE_README.md) and
  [`MERGE_NOTES.md`](MERGE_NOTES.md).

### Compact model (retrained/distilled, 24 held-out texts × 14 voices = 336 pairs)

Evaluation set: 8 fixed eval sentences (incl. code-switch and numbers) + 16
held Tatoeba/Wikipedia sentences, ×14 voices. Parent = Suarify single-voice base
model. Both sides use the same G2P/chunking and pinned seed=1234 with fresh
sessions. Compact output has a per-voice gain table so mean RMS matches parent.

| metric | parent | compact |
| --- | ---: | ---: |
| Whisper CER median | 5.66% | **2.08%** |
| Whisper CER mean | 15.10%* | **4.97%** |
| Whisper CER mean, 8 fixed eval sentences | 6.00% | **3.69%** |
| Whisper CER mean, 16 held Tatoeba/Wikipedia | 19.64%* | **5.61%** |
| UTMOS (1–5) | 2.241 | **2.318** |

\*Parent mean is inflated by one Gary clip where Whisper repeated a phrase (CER
2408%); capped at 100% gives parent 8.23% vs compact 4.97%; excluding Gary,
parent mean 7.53% vs compact 4.77%. Compact CER is lower than its parent for
every voice. UTMOS is higher for 11/14 voices and lower for **Michael** (1.50 vs
1.90), **Nicole** (1.96 vs 1.98) and **Sean** (1.33 vs 1.43) — listen before
using those.

- **Voice identity:** 14/14 compact voices identify their own parent as the
  closest parent by DTW (mean margin 0.325; Yati vs Yati v0.5 closest, as
  expected).
- **F0:** median F0 within ~1–6 Hz of parent for all 14 voices (Omar/Arif ×0.5,
  Seri ×1.22 survive).
- **Duration / loudness:** duration ratio 0.981–0.993; RMS ratio 1.003–1.015.
- **DTW vs parent:** 0.570–0.848 — a retrained model, not the parent waveform.
- Full per-voice table, limitations and comparisons:
  [`compact/README.md`](compact/README.md); chart:
  [`compact/compare/summary.png`](compact/compare/summary.png).

## Quick start

```bash
pip install onnxruntime numpy soundfile
hf download sivasub987/paradee-malay-mv --local-dir paradee-malay-mv
cd paradee-malay-mv

# merged model (default): 78 MB exact, with tone controls
python inference.py --list-voices
python inference.py --text "Selamat pagi, apa khabar? Saya mahu makan nasi lemak." \
    --voice elena --out elena.wav

# compact model: 8.49 MB int8, 14 voices, input_ids/speed/voice only
python inference.py --model-dir compact --text "Selamat pagi, apa khabar?" \
    --voice elena --out elena_compact.wav
```

```python
from inference import MalayMV

merged = MalayMV()                         # model/paradee_malay_mv.onnx
compact = MalayMV(model_dir="compact")     # compact/paradee_int8.onnx
y = compact.speak("Hari ini cuaca sangat panas.", voice="seri")   # 24 kHz float32
```

`inference.py` needs only `onnxruntime`, `numpy`, `soundfile` (and the bundled
`g2p/`). The compact model raises if you pass `--style`, `--f0-scale` or
`--energy` — those exist only on the merged model. Pin `RandomNormalLike.seed`
for exact reproducibility (the graph has one RNG node; inference uses fresh
sessions).

## Model files

| path | what |
| --- | --- |
| `model/paradee_malay_mv.onnx` | merged 14-voice model, 78.27 MB int8, inputs `input_ids`,`speed`,`voice`,`f0_scale`,`energy` → `waveform` |
| `model/voices.json` | voice list, sources, licences, tone presets |
| `model/voices_build.json` | build-time per-voice parameters (gain, F0 multiplier, head generation, harmonic count K) |
| `compact/paradee_int8.onnx` | **compact 8.49 MB int8** 14-voice model, inputs `input_ids`,`speed`,`voice` → `waveform` |
| `compact/paradee.onnx` | compact fp32, 34.81 MB |
| `compact/voices.json`, `compact/voice_gain.json` | voice metadata; per-voice output gain table inserted into both compact graphs |
| `compact/checkpoints/` | PyTorch `last.pt` for text 8k, vhead 30k, GAN 10k (resume/export) |
| `compact/bench_eval/` | compact eval: `results.json` (Whisper/UTMOS per clip), `summary_stats.json`, `voice_id.json`, `speed.json`, manifest, A/B WAVs |
| `compact/compare/index.html`, `summary.png` | compact-vs-parent A/B page and chart |
| `samples/`, `samples/compare/`, `samples/compact/` | all audio samples + listening pages |
| `train/` | compact training: corpus, extractor, trainers, Modal app, recipe |
| `scripts/` | builder, validator, ASR/eval, sample/A-B/chart generators |
| `MERGE_NOTES.md`, `PACKAGE_README.md`, `compact/README.md`, `train/README.md`, `bench/README.md` | engineering notes and recipes |
| `NOTICE`, `LICENSE`, `licenses/` | attribution, licences and upstream notices |

## How the compact model was trained

1. **Corpus** — 3,239 train + 171 held Malay sentences: Tatoeba Malay (CC BY
   2.0 FR), Malay Wikipedia (CC BY-SA 4.0), and number/date/currency/phone/
   code-switch templates (details in `train/corpus_ml.json` and
   [`train/README.md`](train/README.md)).
2. **Teacher shards** — the merged 14-voice model read every sentence in all 14
   voices; we extracted `ids`, durations, text features, F0/N and 24 kHz audio
   (~49 h train + ~2.4 h held synthetic audio). Alignment verified per clip.
3. **Init** — Paradee-8M-v1.3 PyTorch weights (Apache-2.0), style tables expanded
   8 → 14 rows.
4. **Training** — half-wise as upstream Paradee: text side 8,000 steps (bs 32,
   lr 5e-4); decoder + v2 head 30,000 steps (bs 16, lr 2e-4, fine-STFT, harm 2,
   mod 5); GAN 10,000 steps (bs 8, mel weight 3); one A10G GPU. Checkpoint DTW
   vs teacher 0.688 at 30k, 0.677 after GAN.
5. **Export** — fp32 + int8 (`export_paradee_v1_2.py`); export-vs-training max
   diff ≤3.2e-7 over all 14 voices; then a per-voice gain table matches parent
   RMS on the 24-text eval set.

Checkpoints: `compact/checkpoints/{text_s+mlp_ml, vh2_ml_full, vh2_ml_fullgan}/last.pt`
(also on the Modal volume). Logs: `compact/training_logs/`. Reproduce with
[`train/README.md`](train/README.md).

## Limitations and notes

- **Merged model** is not retrained: it inherits every parent's limits,
  including Firdaus being rough/robotic (its own card says so), documented Yati/
  Michael/Nicole/Sean artifacts, Kucing voice-character notes, and the 5 Kucing
  voices' ≤0.0030 export-order difference. It has an unseeded
  `RandomNormalLike` (pin the seed for determinism); loudness varies by voice;
  tone presets are linear f0/energy/rate multipliers, not separately trained
  emotions; Kucing event clips are not included.
- **Compact model** is retrained, not bit-exact; it has no `f0_scale`/`energy`
  or tone presets; 14 voices share 7.88M parameters and small style tables;
  Michael, Nicole and Sean have lower UTMOS than their parents; Yati and Yati
  v0.5 are close; Firdaus/Sean inherit roughness; the evaluation set is 24 texts
  ×14 voices, so per-voice CER/UTMOS is noisy and UTMOS is a predictor, not a
  listening test.
- **Language:** Malay as handled by the Suarify G2P and training data
  (code-switching, numbers, names and rare terms limited). Not Singlish/
  Manglish. Only these 14 voices.
- **Synthetic speech and consent:** all audio is synthetic; please disclose it.
  Sean's voice is an owner-approved own voice (Suarify); do not use any voice
  for impersonation, fraud, harassment, or non-consensual cloning. The compact
  model was trained only on synthetic output of the parent models, plus text
  prompts; no real recordings or voice-owner data are included.

## Licence and attribution

- **Code in this package** (builder, inference, eval, training, docs):
  Apache-2.0 (`LICENSE`).
- **Merged weights** combine Apache-2.0 weights (Kucing, Sean v0.1) and CC BY
  4.0 weights (Michael, Yati v0.4.1, Yati v0.5.0, Nicole, Firdaus). The
  conservative licence for the combined weights is **CC BY 4.0**, with
  Apache-2.0 notices retained and changes stated. Compact weights are a further
  derivative of those parents and of Paradee-8M-v1.3 (Apache-2.0).
- **Please credit:** "Kucing TTS" and "Kecil TTS" by Suarify
  (https://suarify.my; see the individual source model cards and `NOTICE`),
  Paradee-8M-v1.3 by Sahil Mahendrakar (Apache-2.0), and — for compact training
  text — Tatoeba (CC BY 2.0 FR) and Malay Wikipedia (CC BY-SA 4.0).
- **G2P/lexicons** are copied from Suarify's Kucing/Kecil packages (code
  Apache-2.0; embedded `lexicon_e.json` CC BY-SA 4.0). Kucing expression tone
  presets come from Suarify's kucing-tts-web Space (Apache-2.0).
- **Training text** in `train/corpus_ml.json`: Tatoeba rows CC BY 2.0 FR,
  Wikipedia rows CC BY-SA 4.0, templates by this project. If you redistribute
  the corpus, credit Tatoeba and Malay Wikipedia, link both licences, and keep
  Wikipedia-derived sentences under CC BY-SA 4.0. The model does not require
  the corpus to run.
- Full attribution, source URLs and provenance notes: [`NOTICE`](NOTICE) and
  [`licenses/`](licenses/).

## Citation

```bibtex
@misc{ramanathan2026paradeemalaymv,
  author = {Sivasubramanian Ramanathan},
  title  = {Paradee Malay MV: 14-voice Malay TTS (exact merge and 8.5 MB compact Paradee model)},
  year   = {2026},
  howpublished = {\url{https://huggingface.co/sivasub987/paradee-malay-mv}},
  note   = {Unofficial community release; voices by Suarify (Kucing TTS, Kecil TTS); compact model initialised from Paradee-8M-v1.3 by Sahil Mahendrakar}
}
```

*Release: 2026-12-15 · code & listening pages:
https://github.com/siva-sub/paradee-malay-mv · Paradee architecture:
https://github.com/sahilmahendrakar/paradee*
