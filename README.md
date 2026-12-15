# Paradee Malay MV — 14 Malay voices (🔊 audio samples + A/B pages)

Two single-file 14-voice Malay TTS models built from Suarify's **Kucing TTS**
(8 voices) and **Kecil TTS** (6 voices), 24 kHz mono, same voice names/order and
G2P — plus the code, training recipe, checkpoints links and audio samples.

> **🤗 Also on Hugging Face:** **[sivasub987/paradee-malay-mv](https://huggingface.co/sivasub987/paradee-malay-mv)**
> — PyTorch `last.pt` checkpoints (text 8k, vhead 30k, GAN 10k), the full
> 24-text × 14-voice eval WAV set (`compact/bench_eval/parent/` and `compact/`),
> embedded audio players and full docs. This GitHub repo carries both ONNX
> models, the code, training recipe, audio samples, A/B pages and checkpoints
> README; checkpoints themselves are on HF.
>
> **🔊 Listen now (GitHub Pages):**
> [**Merged vs parent A/B**](https://siva-sub.github.io/paradee-malay-mv/samples/compare/) ·
> [**Compact vs parent A/B**](https://siva-sub.github.io/paradee-malay-mv/compact/compare/) ·
> [Merged samples](https://siva-sub.github.io/paradee-malay-mv/samples/) ·
> [Compact samples](https://siva-sub.github.io/paradee-malay-mv/samples/compact/) ·
> [Landing page](https://siva-sub.github.io/paradee-malay-mv/)

## The two models

| | **Merged (exact)** | **Compact (distilled)** |
| --- | --- | --- |
| file | `model/paradee_malay_mv.onnx` | `compact/paradee_int8.onnx` (fp32: `compact/paradee.onnx`) |
| size | **78.27 MB** | **8.49 MB int8** / 34.81 MB fp32 |
| build | weight-level assembly of the 14 published models | trained by distillation from the merge, init Paradee-8M-v1.3 |
| params | 14 voice-specific text/decoder heads | **7.88M** shared + 14-row style tables |
| inputs | `input_ids`, `speed`, `voice`, `f0_scale`, `energy` | `input_ids`, `speed`, `voice` |
| tone presets | yes | no |
| speed (1 / 4 CPU threads, this host) | ≈12–14× / ≈18–23× RT | **≈27× / ≈54× RT** |
| fidelity | 8/14 bit-exact, Sean ≤1e-5, 5 Kucing ≤0.0030 | retrained; 24-text ASR/UTMOS on par with or better than parents |

**Merged** (78.27 MB): exact 14-voice assembly; with the noise seed pinned 8/14
voices are bit-identical to their source, Sean is within 1e-5 and the other 5
Kucing voices are within 0.0030 max abs difference with identical durations.
ASR check: merged vs source transcripts agree on **111/112 clips (99.1%)**,
CER **5.88% vs 5.94%** (seed-pinned, 8 sentences).

**Compact** (8.49 MB int8, 7.88M params, upstream Paradee-8M-v1.3 shape): one
shared text side + decoder/head with 14-row style tables. On 24 held-out texts
×14 voices vs parent Suarify models:

| metric | parent | compact |
| --- | ---: | ---: |
| Whisper large-v3 CER median | 5.66% | **2.08%** |
| Whisper CER mean | 15.10%* | **4.97%** |
| Whisper CER mean, 8 fixed eval sentences | 6.00% | **3.69%** |
| Whisper CER mean, 16 held Tatoeba/Wikipedia | 19.64%* | **5.61%** |
| UTMOS (1–5) | 2.241 | **2.318** |

\*Parent mean inflated by one Gary clip where Whisper repeated a phrase (CER
2408%); capped at 100%: parent 8.23% vs compact 4.97%; excluding Gary: 7.53% vs
4.77%. Compact CER is lower than parent for every voice. UTMOS higher for 11/14
voices; lower for **Michael** (1.50 vs 1.90), **Nicole** (1.96 vs 1.98), **Sean**
(1.33 vs 1.43). Voice ID by DTW **14/14** (mean margin 0.325); F0 medians within
~1–6 Hz; duration ratio 0.981–0.993; RMS ratio 1.003–1.015. Full per-voice
table and limitations: [`compact/README.md`](compact/README.md).

## 🔊 Audio samples

All audio is 24 kHz mono WAV, synthetic speech — **please disclose that to
listeners**. Samples are seed-pinned (`RandomNormalLike.seed=1234`, fresh
session per clip). Full index: [`SAMPLES.md`](SAMPLES.md) · [`samples/README.md`](samples/README.md).

| what | page | WAVs |
| --- | --- | ---: |
| Merged model — 14 voices × 3 texts + tone demos | [`samples/index.html`](https://siva-sub.github.io/paradee-malay-mv/samples/) | 48 + 3 + 6 |
| **Merged vs parent A/B** (Play A → B) | [`samples/compare/index.html`](https://siva-sub.github.io/paradee-malay-mv/samples/compare/) | 118 paired |
| Compact model — 14 voices × 3 texts | [`samples/compact/index.html`](https://siva-sub.github.io/paradee-malay-mv/samples/compact/) | 42 + 1 |
| **Compact vs parent A/B** (Play A → B) | [`compact/compare/index.html`](https://siva-sub.github.io/paradee-malay-mv/compact/compare/) | 84 paired + 2 |
| 24-text compact eval metrics/results | [`compact/bench_eval/README.md`](compact/bench_eval/README.md) | 3-text A/B WAVs in repo; full 24-text set on HF/regenerable |

Direct audio in this repo: [`samples/`](samples/) (merged), [`samples/compact/`](samples/compact/)
(compact), [`samples/compare/`](samples/compare/) (merged A/B), [`compact/bench_eval/compare/`](compact/bench_eval/compare/)
(compact A/B). All-voices clips: [merged](samples/all_voices_02.wav) ·
[compact](samples/compact/all_voices_T2.wav).

A few A/B examples (T2: “Hari ini cuaca sangat panas, jadi kita pergi ke pantai.”):
- Elena: [parent](samples/compare/base/elena/T2_parent.wav) → [merged](samples/compare/base/elena/T2_combined.wav) → [compact](compact/bench_eval/compare/elena_T2_compact.wav)
- Michael: [parent](samples/compare/base/michael/T2_parent.wav) → [merged](samples/compare/base/michael/T2_combined.wav) → [compact](compact/bench_eval/compare/michael_T2_compact.wav)
- Gary: [parent](samples/compare/base/gary/T2_parent.wav) → [merged](samples/compare/base/gary/T2_combined.wav) → [compact](compact/bench_eval/compare/gary_T2_compact.wav)

The **HF model card** ([`HF_MODEL_CARD.md`](HF_MODEL_CARD.md)) embeds players for
all 14 voices of both models plus A/B examples.

## Quick start

```bash
git clone https://github.com/siva-sub/paradee-malay-mv
cd paradee-malay-mv
pip install onnxruntime numpy soundfile

# merged model (default): exact 14 voices + tone controls
python inference.py --list-voices
python inference.py --text "Selamat pagi, apa khabar? Saya mahu makan nasi lemak." --voice elena --out elena.wav

# compact model: 8.49 MB int8, inputs input_ids/speed/voice only
python inference.py --model-dir compact --text "Selamat pagi, apa khabar?" --voice elena --out elena_compact.wav

# checkpoints + full 24-text eval WAVs + embedded-audio model card: from HF
hf download sivasub987/paradee-malay-mv --include "compact/checkpoints/*" "compact/bench_eval/parent/*" "compact/bench_eval/compact/*"
```

```python
from inference import MalayMV
merged  = MalayMV()                     # model/paradee_malay_mv.onnx
compact = MalayMV(model_dir="compact")  # compact/paradee_int8.onnx
y = compact.speak("Hari ini cuaca sangat panas.", voice="seri")   # 24 kHz float32
```

Or clone the HF repo for the full package incl. checkpoints and the complete
24-text eval WAV set: `git clone https://huggingface.co/sivasub987/paradee-malay-mv`.

## What's in this repo

| path | what |
| --- | --- |
| `index.html` | GitHub Pages landing page (samples + A/B links) |
| `model/` | merged 14-voice ONNX (78.27 MB) + voice metadata |
| `compact/paradee_int8.onnx`, `compact/paradee.onnx` | compact 14-voice models (8.49 MB int8 / 34.81 MB fp32) |
| `samples/` | merged samples (14 voices × 3 texts, all-voices, tone demos), `samples/compact/` compact samples, `samples/compare/` merged A/B page + WAVs/charts |
| `compact/compare/` | compact-vs-parent A/B page + chart; `compact/bench_eval/` metrics/results/A/B WAVs |
| `inference.py`, `g2p/` | inference + CLI + Suarify Malay G2P/lexicons |
| `scripts/` | builder, validator, sample/A/B/chart generators, compact eval + ASR/UTMOS + gain scripts |
| `train/` | compact training: corpus (`corpus_ml.json`), teacher extractor, trainers, Modal app, recipe; checkpoints README |
| `compact/checkpoints/README.md` | checkpoints are on HF (`text_s+mlp_ml`, `vh2_ml_full`, `vh2_ml_fullgan`); not committed to GitHub |
| `bench/` | merged validation, seed-pinned/unseeded Whisper results, speed/loudness/F0 |
| `MERGE_NOTES.md`, `PACKAGE_README.md`, `compact/README.md`, `train/README.md`, `bench/README.md` | engineering details, compact model card, recipes |
| `HF_MODEL_CARD.md` | the Hugging Face model card (mirror) |
| `NOTICE`, `LICENSE`, `licenses/` | attribution, Apache-2.0 code licence, upstream notices |

## Licences & attribution

Code here is **Apache-2.0** (`LICENSE`). The merged weights combine Apache-2.0
(Kucing, Sean v0.1) and CC BY 4.0 (Michael, Yati v0.4.1, Yati v0.5.0, Nicole,
Firdaus); compact weights are a further derivative plus Paradee-8M-v1.3
(Apache-2.0) initialisation. Conservative redistribution licence for both weight
sets: **CC BY 4.0** with Apache notices retained and changes stated. Please
credit **Suarify** ("Kucing TTS", "Kecil TTS", https://suarify.my), **Paradee-
8M-v1.3** by Sahil Mahendrakar (Apache-2.0), and for the compact training text
**Tatoeba** (CC BY 2.0 FR) and **Malay Wikipedia** (CC BY-SA 4.0). G2P/lexicons
are from Suarify (Apache-2.0; embedded `lexicon_e.json` CC BY-SA 4.0). Sean's
voice is an owner-approved own voice; do not use any voice for impersonation,
fraud, harassment or non-consensual cloning. Full details: [`NOTICE`](NOTICE).

*Unofficial community release by Sivasubramanian Ramanathan; not affiliated
with or endorsed by Suarify. Synthetic speech — please disclose to listeners.*
