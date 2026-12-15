# Compact 14-voice Malay Paradee — 8.49 MB int8

A **compact, shared-weight 14-voice Malay TTS model** in the same shape as
upstream [Paradee-8M-v1.3](https://huggingface.co/sahilmahendrakar/Paradee-8M-v1.3):
one text side, one decoder and one source-filter head, with a small learned
style table per voice. All 14 voices from the Kucing TTS and Kecil TTS families
are in **one 8.49 MB int8 ONNX file** (34.81 MB fp32); the model has 7.88M
parameters in total.

| | compact | merged (`../model/paradee_malay_mv.onnx`) | parent (single voice) |
| --- | ---: | ---: | ---: |
| voices | **14** | 14 | 1 |
| params | **7.88M** (4.23M text + 3.65M decoder/head) | 14× per-voice tables | 7.88M |
| int8 file | **8.49 MB** | 78.27 MB | 8.49 MB |
| fp32 file | **34.81 MB** | — | 34.8 MB |
| inputs | `input_ids`, `speed`, `voice` | + `f0_scale`, `energy` | `input_ids`, `speed` |
| speed, 1 CPU thread (this host) | **27.1× RT** | 12.4× RT | 25.6× RT |
| speed, 4 CPU threads | **53.6× RT** | 18.4× RT | 46.2× RT |
| speed on Modal A10G host (1 thread) | 30.3× RT | — | — |
| tone presets | no | yes | (Kucing expression exports only) |

The compact model is **retrained/distilled**, not a weight merge. It is meant to
be a directly usable, upstream-Paradee-like replacement: one small file, one
`voice` input, 24 kHz mono, same G2P and same 14 voice names/order as the merged
model. No `f0_scale`/`energy` inputs are present; use the 78 MB merged model if
you need the tone-preset controls.

## Listen

- **[`compare/index.html`](compare/index.html)** — audible A/B: parent Suarify
  model (A) vs compact model (B) on the same 3 texts, per voice, with
  **▶ Play A → B** buttons; includes metrics and the summary chart.
- **[`../train/README.md`](../train/README.md)** — corpus, teacher-shard format,
  training commands, hyperparameters and export.

![Compact vs parent summary](compare/summary.png)

## Results (24 held-out texts × 14 voices)

Evaluation set: 8 fixed eval sentences (including code-switch and numbers) +
16 held-out Tatoeba/Wikipedia sentences, ×14 voices = 336 paired clips per
model. Parent = Suarify single-voice base model. Both sides use the same G2P,
chunking and paused concatenation, with `RandomNormalLike.seed=1234` pinned and
a fresh session per pair. Compact output has a per-voice gain table so mean RMS
matches the parent.

### Speech recognition (Whisper large-v3, `language=ms`)

| split | parent mean CER | parent median | compact mean CER | compact median |
| --- | ---: | ---: | ---: | ---: |
| all 24 texts | 15.10% | 5.66% | **4.97%** | **2.08%** |
| 8 eval sentences | 6.00% | 2.22% | **3.69%** | **2.08%** |
| 16 held Tatoeba/Wikipedia | 19.64% | 6.20% | **5.61%** | **2.59%** |

The parent mean is dominated by **one Gary clip** where Whisper repeated a
phrase ("...sejenis jenis jenis..."): its CER is 2408%, pulling Gary's mean to
113.5% and the parent overall mean to 15.10%. Capping CER at 100% gives parent
**8.23%** vs compact **4.97%**; excluding Gary, parent mean is 7.53% vs compact
4.77%. Median and capped numbers are the fair summary; both show the compact
model is more intelligible to Whisper than the parents on this set. Compact CER
is lower than its parent for every voice; per-voice numbers on 24 texts are
noisy.

### Naturalness (UTMOS, 1–5)

| | parent | compact |
| --- | ---: | ---: |
| UTMOS mean (336 clips each) | 2.241 | **2.318** |

Per voice, compact is higher than parent for 11 of 14 voices; it is lower for
**Michael** (1.50 vs 1.90), **Nicole** (1.96 vs 1.98) and **Sean** (1.33 vs
1.43). These are the weakest compact voices by this predictor; listen to them
in the A/B page before choosing them for production.

### Voice identity, pitch, timing and loudness

- **Voice identification by DTW:** for each compact voice, the closest parent
  voice (mean DTW log-mel over the 3 A/B texts) is its own parent for **14/14
  voices**, mean margin 0.325 (Yati vs Yati v0.5 is the closest pair, margin
  0.038–0.064, as expected).
- **F0:** median F0 matches the parent within a few Hz for all 14 voices
  (table below); the Kucing F0 multipliers (Omar/Arif ×0.5, Seri ×1.22) and
  male/female ranges survive.
- **Duration:** compact/parent duration ratio 0.981–0.993 (compact is ~1–2%
  shorter).
- **Loudness:** per-voice RMS ratio after gain calibration 1.003–1.015.
- **DTW to parent** (lower = closer): 0.570–0.848; this is a retrained model,
  not the parent waveform.

| voice | ASR parent mean/med | ASR compact mean/med | UTMOS parent/compact | F0 parent/compact (Hz) | dur ratio | RMS ratio | DTW |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| elena | 7.6 / 6.2% | 5.1 / 2.3% | 2.60 / 2.63 | 197.7 / 195.9 | 0.991 | 1.005 | 0.570 |
| omar | 11.2 / 11.5% | 5.5 / 2.1% | 2.72 / 2.73 | 96.8 / 100.3 | 0.990 | 1.004 | 0.600 |
| gary | 113.5 / 12.6% | 7.6 / 6.5% | 1.96 / 2.16 | 194.6 / 195.9 | 0.990 | 1.004 | 0.764 |
| eda | 8.9 / 6.3% | 5.0 / 0.0% | 2.53 / 2.67 | 197.4 / 193.9 | 0.990 | 1.005 | 0.719 |
| gita | 10.2 / 10.3% | 5.9 / 3.7% | 2.49 / 2.76 | 197.0 / 195.0 | 0.990 | 1.003 | 0.844 |
| danial | 6.8 / 7.0% | 5.2 / 2.0% | 2.53 / 2.67 | 195.8 / 194.0 | 0.989 | 1.006 | 0.848 |
| arif | 7.4 / 8.3% | 4.8 / 1.8% | 2.59 / 2.74 | 98.2 / 100.3 | 0.989 | 1.006 | 0.586 |
| seri | 8.5 / 6.5% | 5.2 / 4.0% | 2.25 / 2.40 | 238.3 / 235.2 | 0.991 | 1.003 | 0.839 |
| michael | 7.1 / 3.3% | 4.8 / 1.6% | 1.90 / **1.50** | 124.5 / 119.5 | 0.985 | 1.015 | 0.764 |
| yati | 6.3 / 3.9% | 4.6 / 1.0% | 2.24 / 2.32 | 196.3 / 193.5 | 0.981 | 1.013 | 0.704 |
| yati_v05 | 7.9 / 5.5% | 5.2 / 3.8% | 2.29 / 2.43 | 195.9 / 196.7 | 0.988 | 1.010 | 0.695 |
| nicole | 5.3 / 4.3% | 2.9 / 0.8% | 1.98 / 1.96 | 170.5 / 173.1 | 0.981 | 1.003 | 0.602 |
| firdaus | 6.3 / 3.5% | 5.1 / 3.3% | 1.85 / 2.15 | 116.6 / 113.9 | 0.990 | 1.003 | 0.681 |
| sean | 4.2 / 0.6% | 2.9 / 0.0% | 1.43 / 1.33 | 145.7 / 139.4 | 0.993 | 1.012 | 0.697 |

## How it was built

1. **Corpus** — 3,239 train + 171 held Malay sentences from Tatoeba (CC BY 2.0
   FR), Malay Wikipedia (CC BY-SA 4.0) and number/date/currency/code-switch
   templates written for the project. Filtered through the same Suarify G2P as
   inference. Details in [`../train/README.md`](../train/README.md).
2. **Teacher shards** — the 14-voice merged model read every sentence in each
   of the 14 voices; we dumped `ids`, continuous + rounded durations, 512-dim
   text features, final F0/N curves and 24 kHz audio (~49 h train + ~2.4 h held
   synthetic audio). Alignment was verified per clip (`t_en @ alignment` equals
   the teacher's aligned features bit-for-bit).
3. **Initialisation** — from **Paradee-8M-v1.3** PyTorch weights (Apache-2.0),
   style tables expanded from 8 to 14 rows.
4. **Training** — half-wise, as upstream Paradee:
   - text side: 8,000 steps, batch 32, AdamW lr 5e-4;
   - decoder + v2 source-filter head: 30,000 steps, batch 16, lr 2e-4,
     fine-STFT + harmonicity 2 + modulation 5;
   - GAN stage: 10,000 steps, batch 8, mel weight 3.
   One A10G GPU; text and vhead stages run in parallel; checkpoint DTW
   (vs teacher audio) 0.688 at 30k, 0.677 after GAN.
5. **Export and gain** — upstream export script writes fp32 + int8; export-vs-
   training max diff is 0.7–3.1e-7 over all 14 voices. A 14-row gain table
   (`voice_gain.json`) is inserted so mean RMS matches the parents on the
   24-text eval set.

## Use it

```bash
cd malay_mv
# list voices (same 14 names and order as the merged model)
python inference.py --model-dir compact --list-voices
# synthesize (compact: no f0_scale/energy/style inputs)
python inference.py --model-dir compact --text "Selamat pagi, apa khabar?" \
    --voice elena --out elena_compact.wav
```

Python:

```python
from inference import MalayMV
tts = MalayMV(model_dir="compact")        # auto-detects paradee_int8.onnx
audio = tts.speak("Hari ini cuaca sangat panas.", voice="seri")   # 24 kHz float32
```

`inference.py` loads `voices.json`, `paradee_int8.onnx` and the G2P; the compact
model accepts only `input_ids`/`speed`/`voice`. `voices.json` uses the same
indices 0–13 as `../model/voices.json`.

## Limitations and notes

- **Retrained, not bit-exact.** The compact model is a new 7.88M-parameter
  student; it will not match any parent waveform. On the 24-text set its ASR
  and UTMOS are on par with or better than the parents, but timbre/prosody
  differ and some voices are weaker: Michael, Nicole and Sean have lower UTMOS
  than their parents, and Firdaus/Sean inherit the roughness documented for
  those parents.
- **Shared capacity.** 14 voices share one text side and decoder; the style
  tables are only 14×32 (text) and 14×16 (decoder). Look-alike voices (Yati vs
  Yati v0.5) are close; the parent-specific quirks are approximated, not
  reproduced.
- **No tone controls.** Unlike the merged model, there is no `f0_scale` or
  `energy` input and no Kucing event clips. Use the merged model for those.
- **Data/licence provenance.** Training audio is synthetic output of the 14
  parent models (see `../NOTICE`; Sean's voice is an owner-approved own voice,
  not for impersonation). Text prompts: Tatoeba (CC BY 2.0 FR) and Malay
  Wikipedia (CC BY-SA 4.0); the filtered text is in `../train/corpus_ml.json`.
  The compact weights are a derivative of the parents and Paradee-8M-v1.3
  (Apache-2.0); see `../NOTICE` for the recommended CC BY 4.0 attribution and
  the required credits. Output is synthetic speech — please disclose that.
- **Small evaluation set.** 24 held-out texts ×14 voices; per-voice CER/UTMOS
  on this many texts is noisy. UTMOS is a predictor, not a listening test; the
  A/B page is the final judge.
- **Hardware.** Speed figures are this host's CPU (one and four ONNX Runtime
  threads) and a Modal A10G host; upstream Paradee quotes ~62× RT on an M4 Pro.

## Files

| path | what |
| --- | --- |
| `paradee_int8.onnx` | 8.49 MB int8 model (used by default) |
| `paradee.onnx` | 34.81 MB fp32 model |
| `voices.json` | 14 voices, same order/names as the merged model |
| `voice_gain.json` | per-voice output gain table inserted into both graphs |
| `bench_eval/` | paired 24-text eval: `manifest.json`, `results.json` (Whisper/UTMOS per clip), `summary_stats.json`, `voice_id.json`, `speed.json`, full parent/compact WAVs in `parent/` + `compact/`, 3-text A/B WAVs in `compare/` |
| `compare/` | A/B listening page (`index.html`) + `summary.png` |
| `checkpoints/` | resumable PyTorch `last.pt` checkpoints (text 8k, vhead 30k, GAN 10k) + `README.md` |
| `training_logs/` | prepare/extract/text/vhead/GAN/export/eval logs, init report, config (`training_logs/README.md`) |
| `../samples/compact/` | compact-only listening samples: 14 voices × 3 texts + `all_voices_T2.wav` + `index.html` |
| `../train/` | corpus builder, teacher extractor, trainers, recipe |
