# Paradee Malay MV — 14 Malay voices, exact merge + compact 8.5 MB model

This package contains **two single-file 14-voice Malay models** built from
Suarify's Kucing TTS (8 voices) and Kecil TTS (6 voices: Michael, Yati v0.4.1,
Yati v0.5.0, Nicole, Firdaus, Sean), both 24 kHz mono with the same 14 voice
names/order:

1. **`model/paradee_malay_mv.onnx` — 78.27 MB exact merge.** All 14 source
   models' weights in one graph, selected by a `voice` input, plus `f0_scale`,
   `energy` and rate controls for tone. Built by **weight-level assembly, not
   retraining**: with the noise seed pinned, 8 of 14 voices are bit-identical
   to their source, Sean is within 1e-5, and the other 5 Kucing voices are
   within 0.0030 max absolute difference with identical durations.
2. **`compact/paradee_int8.onnx` — 8.49 MB compact model** (34.81 MB fp32,
   7.88M parameters, same shape as upstream Paradee-8M-v1.3): one shared text
   side + decoder + head with 14-row style tables, inputs `input_ids`/`speed`/
   `voice` only. Trained by distillation from the merged teacher on 3,239
   Malay sentences ×14 voices. On 24 held-out texts: **Whisper median CER
   2.08% vs 5.66% parent; UTMOS 2.318 vs 2.241; 14/14 voices identified as
   their parent's closest match**; ~27× real time on one CPU thread. See
   [`compact/README.md`](compact/README.md) and [`compact/compare/index.html`](compact/compare/index.html).

**Release:** [HF `sivasub987/paradee-malay-mv`](https://huggingface.co/sivasub987/paradee-malay-mv) ·
[GitHub `siva-sub/paradee-malay-mv`](https://github.com/siva-sub/paradee-malay-mv) ·
[Audio landing / A/B pages](https://siva-sub.github.io/paradee-malay-mv/)

Both are **unofficial community work** by Sivasubramanian Ramanathan (not
affiliated with or endorsed by Suarify).

> **Listen:** open [`samples/index.html`](samples/index.html) in a browser for
> all 14 merged voices × 3 sentences, quick all-voices-audition clips and
> tone-preset demos (48 WAVs + 3 concatenated clips, 24 kHz mono). For an
> **audible A/B against the parent models** (same texts, parent vs combined,
> Play A → B buttons, difference charts), open
> [`samples/compare/index.html`](samples/compare/index.html).
> For the **compact model vs parent** A/B page (same texts, per-voice metrics),
> open [`compact/compare/index.html`](compact/compare/index.html); compact-only
> samples are in [`samples/compact/index.html`](samples/compact/index.html).
> The quick index of all audio is [`SAMPLES.md`](SAMPLES.md).
> Synthetic speech — please disclose that to listeners.

Whisper large-v3 ASR check on 8 sentences: merged and source transcripts agree
on **111/112 clips (99.1%)** with overall CER 5.88% vs 5.94% (seed-pinned);
details below.

## Files

| path | what |
| --- | --- |
| `model/paradee_malay_mv.onnx` | the merged model: 78.27 MB, inputs `input_ids`, `speed`, `voice`, `f0_scale`, `energy`, output `waveform` |
| `model/voices.json` | voice list, descriptions, sources, licences, tone presets |
| `model/voices_build.json` | build-time per-voice parameters (gain, F0 multiplier, head generation, harmonic count K) |
| `inference.py` | G2P + chunking + ONNX inference + CLI (needs only onnxruntime, numpy, soundfile for WAV) |
| `g2p/` | Suarify Malay G2P/normaliser, vocab and lexicons (copied so phonemisation matches training) |
| `samples/` | listening samples for the merged model + `index.html`; `manifest.json` has duration/RMS/peak; `samples/compact/` holds compact-only samples (14 voices × 3 texts + page) |
| `samples/compare/` | **parent-vs-combined A/B page** (`index.html`), 118 paired WAVs, `manifest.json`, difference charts (`diff_summary.png`, `expr_diff_summary.png`) |
| `SAMPLES.md` | quick audio-samples index (merged, compact, both A/B pages, all-voices clips) |
| `bench/validation.json` | per-voice comparison against the source base models |
| `bench/speed.json`, `bench/loudness.json`, `bench/f0.json` | measured CPU speed, per-voice RMS/peak and median F0 |
| `bench/whisper_results.json`, `bench/whisper_results_unseeded.json` | Whisper large-v3 CER/ASR comparison (seed-pinned / unseeded) |
| `bench/README.md` | benchmark descriptions and caveats |
| `compact/` | **compact 14-voice model**: `paradee_int8.onnx` (8.49 MB), `paradee.onnx`, `voices.json`, `voice_gain.json`, `bench_eval/`, `compare/index.html`, `checkpoints/`, `training_logs/`, `README.md` |
| `train/` | compact-model training code + corpus: `build_corpus.py`, `corpus_ml.json`, `extract_teacher.py`, `modal_compact.py`, adapted Paradee trainers, `README.md` |
| `scripts/` | builder, source downloader, validator, sample and ASR scripts; compact eval/A-B/chart/gain scripts |
| `MERGE_NOTES.md` | engineering notes: weight mapping, export differences, RNG pitfalls, train-vs-merge |
| `NOTICE`, `licenses/` | attribution, upstream notices and licence texts |

## Quick start

```bash
pip install onnxruntime numpy soundfile

# list the voice names
python inference.py --list-voices

# one sentence
python inference.py --text "Selamat pagi, apa khabar? Saya mahu makan nasi lemak." \
    --voice elena --out elena.wav

# other voices, rate and tone controls
python inference.py --text "Kontrak sewa perlu ditandatangani sebelum hari Jumaat." \
    --voice sean --speed 1.0 --out sean.wav
python inference.py --text "Hari ini cuaca sangat panas, jadi kita pergi ke pantai." \
    --voice seri --style gembira --out seri_gembira.wav

# compact 8.49 MB model (input_ids/speed/voice; no f0_scale/energy/style)
python inference.py --model-dir compact --list-voices
python inference.py --model-dir compact --text "Selamat pagi, apa khabar?" \
    --voice elena --out elena_compact.wav
```

Python:

```python
from inference import MalayMV

tts = MalayMV()                       # finds model/ next to inference.py
audio = tts.speak("Selamat pagi, apa khabar?", voice="elena")   # float32, 24 kHz
audio = tts.speak("Hari ini cuaca sangat panas.", voice="omar",
                  f0_scale=1.16, energy=1.18, speed=1.07)       # equivalent to style="gembira"
```

The model takes `input_ids` (int64 `[1, T]`, phoneme ids with a `0` at both
ends, same 178-token Kokoro vocabulary as Kucing/Kecil), `speed` (`[1]`),
`voice` (`[1]`, int64 index or name via `inference.py`), `f0_scale` (`[1]`) and
`energy` (`[1]`), and returns `waveform` (`[1, samples]`, 24 kHz mono).
Text is normalised with `ms_norm.normalize`, split into sentences at
`.!?…`, phonemised with `G2P(stress=False, r='r', diph='glide', final_a='a')`,
and split at ≤400 phonemes per piece; pieces get a 0.12 s pause between them.
`inference.py` matches the Suarify packages' chunking/pause behaviour.

For deterministic audio, pin the `seed` attribute on the graph's single
`RandomNormalLike` node (the source models also draw unseeded noise).

## Voices

| # | name | family | gender | description | source | licence |
| ---: | --- | --- | --- | --- | --- | --- |
| 0 | `elena` (default) | Kucing | female | female voice, calm and clear | Suarify/kucing-tts-elena-0.2 | Apache-2.0 |
| 1 | `omar` | Kucing | male | male voice, natural male pitch (F0 ×0.5) | Suarify/kucing-tts-omar-0.2 | Apache-2.0 |
| 2 | `gary` | Kucing | androgynous | androgynous voice, light, unscaled F0 | Suarify/kucing-tts-gary-0.2 | Apache-2.0 |
| 3 | `eda` | Kucing | female | soft female voice, warm and calm | Suarify/kucing-tts-eda-0.2 | Apache-2.0 |
| 4 | `gita` | Kucing | female | soft female voice, gentle and clear | Suarify/kucing-tts-gita-0.2 | Apache-2.0 |
| 5 | `danial` | Kucing | male | male voice, natural male pitch | Suarify/kucing-tts-danial-0.2 | Apache-2.0 |
| 6 | `arif` | Kucing | male | male voice, natural male pitch (F0 ×0.5) | Suarify/kucing-tts-arif-0.2 | Apache-2.0 |
| 7 | `seri` | Kucing | female | soft female voice, clear and bright (F0 ×1.22) | Suarify/kucing-tts-seri-0.2 | Apache-2.0 |
| 8 | `michael` | Kecil | male | male voice, bright and articulate | Suarify/kecil-tts-michael-v0.3.1 | CC-BY-4.0 |
| 9 | `yati` | Kecil | female | female voice, Yati v0.4.1 export | Suarify/kecil-tts-yati-v0.4.1 | CC-BY-4.0 |
| 10 | `yati_v05` | Kecil | female | female voice, adversarially fine-tuned decoder (v0.5.0) | Suarify/kecil-tts-yati-v0.5.0 | CC-BY-4.0 |
| 11 | `nicole` | Kecil | female | female voice (Kokoro `af_nicole` reference), +25% baked volume | Suarify/kecil-tts-nicole-v0.2 | CC-BY-4.0 |
| 12 | `firdaus` | Kecil | male | male voice (early release; its card calls it robotic) | Suarify/kecil-tts-firdaus-v0.1 | CC-BY-4.0 |
| 13 | `sean` | Kecil | male | male voice (owner-approved own voice) | Suarify/kecil-tts-sean-v0.1 | Apache-2.0 |

The Kucing **expression** models share the same trained weights as the base
models; their tone controls are available here as `f0_scale` / `energy` / rate
(see [Tone presets](#tone-presets)). Their event clips (`ketawa`, `hela`,
`nangis`, `tercungap`) are separate recordings and are not part of this model.
Other Suarify TTS families are not included: **Kapas** is Piper/VITS
(different architecture), and older Kecil/Kucing versions are superseded by the
versions above.

## Fidelity vs the source models

Method: pin `RandomNormalLike.seed = 1234` in the merged model and in each
source ONNX; start a fresh session per clip; feed the same first sentence piece
of 8 texts; compare `f0_scale = energy = 1.0`. Full data in
`bench/validation.json`.

| voices | max abs waveform difference | mean abs diff | durations |
| --- | ---: | ---: | --- |
| elena, omar, gary, michael, yati, yati_v05, nicole, firdaus | **0.000000** (bit-identical) | 0.000000 | match |
| sean | 0.000010 | 0.000005 | match |
| eda, gita, danial, arif, seri | 0.00034–0.00303 | 0.00019–0.00064 | match |

Why the five small differences? Those Kucing exports use a slightly different
BERT attention implementation/operation order from the canonical graph;
mathematically equivalent, with float rounding differences. The other voices
required handling real export differences, which are implemented per voice
inside the graph:

- The **old head wiring** (8 Kucing voices, Michael, Sean) vs the **FIX-H head**
  (Yati v0.4.1/v0.5.0, Nicole, Firdaus). Both are present; a per-voice switch
  selects the head output. Sean additionally uses a **float64 phase
  accumulator** and **reversed burst noise** (its export's Slice_27); those are
  selected for `sean` only.
- Per-voice text-side **F0 multipliers** (`omar`, `arif` ×0.5; `seri` ×1.22)
  and output **gains** (Kucing: 1.0 for elena/omar/gary, 2.0 for
  eda/gita/danial/arif/seri; Nicole 1.25).
- Michael's **K=128** harmonic table vs K=64 for the rest; both are padded into
  a 128-slot table.

**Neutral output = each source base model.** With `f0_scale = energy = 1.0`,
`voice=elena` reproduces `kucing-tts-elena-0.2`, `voice=sean` reproduces
`kecil-tts-sean-v0.1`, etc.

## Parent vs combined — audible A/B

Open **[`samples/compare/index.html`](samples/compare/index.html)**: for every
voice, each of 3 texts, and gembira/sedih tone presets, it puts the **parent**
Suarify model (A) next to the **combined** model (B), with a **▶ Play A → B**
button and the measured differences. 118 WAVs in total
(`samples/compare/base/`, `samples/compare/expression/`,
`all_voices_T2_{parent,combined}.wav`), generated by
`scripts/make_comparison.py`.

Both sides are rendered with `RandomNormalLike.seed=1234` pinned and a fresh
session per pair, so A and B hear the same noise draw; the only difference is
the model/graph. (If you render them unpinned, each draws independent noise and
the waveforms differ randomly by ~0.1–0.4 even for identical weights; the
unseeded ASR run below shows the same effect on transcripts.)

Neutral comparison (3 texts: T1 greeting/2 sentences, T2 weather, T3 rental
contract; values in `samples/compare/manifest.json`):

| voice | parent repo | max abs diff | diff RMS vs parent |
| --- | --- | ---: | ---: |
| elena, omar, gary, michael, yati, yati_v05, nicole, firdaus | respective base repos | **0** (bit-exact) | identical |
| sean | kecil-tts-sean-v0.1 | 0.000005 | −100.3 dB |
| eda | kucing-tts-eda-0.2 | 0.000978 | −63.1 dB |
| gita | kucing-tts-gita-0.2 | 0.000453 | −67.8 dB |
| danial | kucing-tts-danial-0.2 | 0.003030 | −59.0 dB |
| arif | kucing-tts-arif-0.2 | 0.000479 | −69.0 dB |
| seri | kucing-tts-seri-0.2 | 0.000338 | −63.9 dB |

For the 8 bit-exact voices the two WAVs are the same bytes, so the A/B is
literally identical. The other five Kucing voices differ only at the
−59 to −69 dB level (BERT attention export operation order); Sean is −100 dB
(float64 pitch-phase/reverse-noise export handled per voice). The all-voices
clip (`all_voices_T2_parent.wav` vs `all_voices_T2_combined.wav`) lets you
audition the whole 14-voice set in order.

Tone-preset comparison: parent is the Suarify Kucing expression export
(`Suarify/kucing-tts-<voice>-expression-0.2`) with the Space preset; combined
uses the same preset with energy adjusted to match absolute gain
(`2 × preset energy ÷ base gain`). Across the 8 Kucing voices × 2 presets, the
worst-per-voice max absolute difference is 0.00027–0.00173; individual pairs
range from 0.000046 to 0.00173, i.e. −60.6 to −83.5 dB relative RMS (see
`expr_diff_summary.png` and the page). This confirms the tone controls and gain
handling even for `elena`/`omar`/`gary`, whose neutral base gain is 1 versus 2
in the expression exports.

![Base-voice difference chart](samples/compare/diff_summary.png)

![Expression-export difference chart](samples/compare/expr_diff_summary.png)

## ASR check (Whisper large-v3)

Smoke test: 8 sentences × 14 voices = 112 clips per model, scored with
`openai/whisper-large-v3` (`language=ms`, `task=transcribe`, fp16, batch 8).
Full data in `bench/whisper_results.json` (seed-pinned) and
`bench/whisper_results_unseeded.json` (independent noise draws). CER is
character edit distance after lowercasing, removing punctuation and normalising
`1.8%` / `1.8 peratus`; this is a small 8-sentence set, not a full benchmark.

**Seed-pinned run** (same method as the fidelity check, so merged and source get
identical or near-identical audio):

| metric | merged | source |
| --- | ---: | ---: |
| overall CER (8 sentences × 14 voices) | **5.88%** | **5.94%** |
| transcript agreement | **111 / 112 clips (99.1%)** | — |

13 of 14 voices have 100% identical transcripts; the one difference is a
single Danial clip (its audio differs by 0.00069 max abs, and Whisper flipped
one word). Per-voice CER on this small set ranges from 1.0% (Michael) to 16.6%
(Gary); the highest per-sentence error rates (10.1% and 10.9%) are on the rare
words/code-switch and number sentences; these absolute CER values are a Whisper
smoke test, not the
source cards' benchmark numbers (which used different held sets and scorers).

**Unseeded run** (each model draws its own noise, as in normal use): overall CER
5.99% merged vs 5.66% source, transcript agreement 56.2%. Independent random
noise draws make the waveform differ by ~0.1–0.4 max abs even for bit-identical
weights, and Whisper's transcripts of short clips move with that noise; the
per-voice CER deltas (up to a few points) are sampling noise on 8 sentences, not
a merge effect. The pinned run is the fidelity test; the unseeded run is the
realistic-use sanity check.

## Tone presets

`f0_scale` multiplies voiced F0 (`Where(F0 > 50, F0 * f0mul * f0_scale, F0)`),
`energy` multiplies output amplitude, `speed` changes rate. `inference.py
--style` applies the same `[f0_scale, energy, rate]` presets as Suarify's
Kucing Space:

| preset | f0_scale | energy | rate | | preset | f0_scale | energy | rate |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: |
| sedih | 0.80 | 0.72 | 0.90 | | tenang | 0.92 | 0.85 | 0.88 |
| gembira | 1.16 | 1.18 | 1.07 | | keliru / bingung | 1.10 | 0.82 | 0.96 |
| marah | 0.94 | 1.30 | 1.05 | | kecewa | 0.84 | 0.65 | 0.88 |
| takut | 1.22 | 0.82 | 1.04 | | penat | 0.86 | 0.70 | 0.84 |
| terkejut | 1.28 | 1.25 | 1.08 | | | | | |

Validated against Suarify's expression exports: matching the expression
model's `f0_scale` and setting our `energy` to `2 × expression_energy / base_gain`
reproduces `exp_elena`, `exp_omar`, `exp_seri` and `exp_eda` to 0.8e-4–2.7e-4
max abs diff (example: `elena`, f0_scale 1.2, exp energy 0.72 → ours energy 1.44
→ 1.1e-4). Note the gain convention: because neutral matches the **base**
models, `elena`, `omar` and `gary` (base gain 1) are 6 dB quieter under a tone
preset than the Kucing expression exports (which used gain 2). For those three,
pass `--energy 2.0` (or double `energy`) to match expression-export loudness;
the other five Kucing voices already use gain 2. Other voices have no Suarify
expression model; the controls work the same way.

## Size and speed

| | merged | compact | single source (e.g. elena) |
| --- | ---: | ---: | ---: |
| model size | 78.27 MB | **8.49 MB int8** (34.81 MB fp32) | 8.49 MB |
| speed, 1 CPU thread | ≈12–14× real time | **≈27× real time** | ≈26–31× real time |
| speed, 4 CPU threads | ≈18–23× real time | **≈54× real time** | ≈46–57× real time |
| voices | 14 | 14 | 1 |

Measured on the same machine with ONNX Runtime CPU (3 runs after a warm-up;
`compact/bench_eval/speed.json` for the compact run, `bench/speed.json` for the
earlier merge/source run). The merged model is bigger and slower because it
holds per-voice text/decoder tables plus both head generations; the compact
model is about as fast as one parent model while carrying all 14 voices. (For
comparison, the Kucing/Kecil source cards quote ≈25× real time on one thread on
their own hardware; upstream Paradee quotes ≈62× on an M4 Pro.)

## Pitch and loudness checks

The per-voice F0 multipliers survive the merge (`librosa.pyin` medians on
sample 1; `bench/f0.json`): `omar` and `arif` ≈103 Hz (0.5×), `seri` ≈251 Hz
(1.22×), the unscaled voices (elena, gary, eda, gita, danial, yati, yati_v05) ≈195–209 Hz, `michael` ≈122 Hz,
`firdaus` ≈115 Hz, `sean` ≈154 Hz, `nicole` ≈173 Hz.

No loudness normalisation is applied, so neutral output matches each source
model. RMS on the same sentence (samples 1–3) ranges from ≈0.021 (`elena`) to
≈0.069 (`danial`); per-voice values are in `samples/manifest.json`. If you need
consistent levels across voices, normalise downstream or use `energy`; note
that `firdaus` peaks at 0.81 while `elena` peaks at 0.18 in the same material.

## Why the merge and the compact model are different (and both useful)

(Engineering details and failure modes are in [`MERGE_NOTES.md`](MERGE_NOTES.md);
compact training is documented in [`train/README.md`](train/README.md).)

The 14 sources are all Paradee-8M-v1.3 students. Their text sides and decoders
are voice-specific, the original training audio is not published, and the
Kucing expression variants are separate data. **Weight-level assembly** is the
only way to give exactly the 14 published voices in one file with no quality
loss from the merge, which is what the 78 MB model does.

For a **compact** upstream-Paradee-like model, we ran the distillation project:
use the merged model as a teacher, generate a synthetic Malay corpus across
all 14 voices, initialise from Paradee-8M-v1.3, and train one shared text side +
decoder/head with 14-row style tables (corpus, teacher extraction, trainers,
logs and reproduction commands are in [`train/`](train/README.md)). The result
is `compact/paradee_int8.onnx`: 8.49 MB int8, 8M parameters, 14 voices, ~27×
real time on one CPU thread, with 24-text held-out Whisper median CER 2.08% vs
5.66% parent and UTMOS 2.318 vs 2.241. It is retrained, so it is not
bit-identical and some voices (Michael, Nicole, Sean) have lower UTMOS than
their parents; see [`compact/README.md`](compact/README.md). The merged model
remains the exact-fidelity option and the only one with `f0_scale`/`energy`
tone controls.

## Limitations / notes

The limitations below are for the **merged** model; the compact model has its
own list in [`compact/README.md`](compact/README.md) (not bit-exact, no
`f0_scale`/`energy`, weaker Michael/Nicole/Sean UTMOS, shared 14-voice capacity).

- **Not retrained / not a new voice (merged model)**: this is a merge; it
  inherits every source model's limits, including Firdaus being rough/robotic
  (its own card says so), Yati/Michael/Nicole/Sean's documented artifacts, and
  Kucing's voice-character notes.
- **5 Kucing voices are not bit-identical** (≤0.0030 max abs diff) because of
  export-level attention operation ordering; this is far below audibility in
  normalised terms and durations are identical. 8 voices are bit-exact and Sean
  is ≤1e-5 under seed-pinned comparison.
- **Stochastic noise**: like the source models, the graph contains an unseeded
  `RandomNormalLike`; repeated runs differ slightly. Pin its seed for
  deterministic output.
- **Style presets** were tuned for Suarify's expression exports; here they are
  linear f0/energy/rate multipliers, not separately trained emotions. Event
  clips are not included. For `elena`/`omar`/`gary`, expression-preset output
  is 6 dB quieter than the expression exports unless `energy` is doubled (see
  above).
- **Loudness varies by voice**; no normalisation.
- **Language coverage**: Malay as handled by the Suarify G2P and training data;
  code-switching, numbers, names and rare terms are limited (see source
  cards). Not Singlish/Manglish. Only the 14 voices listed; other Suarify
  families (Kapas = Piper/VITS) and older versions are not included.
- **Non-commercial?** Upstream weights are Apache-2.0 / CC BY 4.0 (both permit
  commercial use with attribution). Still check the upstream terms and the
  voice-provenance note for **Sean** (owner-approved own voice; do not use for
  impersonation or non-consensual cloning). See `NOTICE`.
- **Synthetic speech**: always disclose that output is synthetic.

## Build it yourself

```bash
cd malay_mv
pip install onnxruntime onnx numpy huggingface_hub
python scripts/download_sources.py          # 14 source ONNX files -> sources/ (~119 MB)
python scripts/build_malay_mv.py            # -> model/paradee_malay_mv.onnx (78.27 MB, deterministic)
python scripts/validate_malay_mv.py         # -> bench/validation.json
python scripts/make_samples.py              # -> samples/*.wav + manifest.json
python scripts/make_samples_html.py         # -> samples/index.html
python scripts/make_all_voices.py           # -> samples/all_voices_*.wav
python scripts/make_comparison.py           # -> samples/compare/ parent-vs-combined A/B clips
python scripts/make_compare_charts.py       # -> samples/compare/diff_summary.png, expr_diff_summary.png
python scripts/make_compare_html.py         # -> samples/compare/index.html

# compact model training (Modal; full recipe in train/README.md)
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage prepare
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage extract --split both --threads 4
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage train_text --steps 8000 --bs 32 --tag _ml
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage train_vhead --steps 30000 --bs 16 --tag 2_ml_full
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage train_vhead_gan --steps 10000 --bs 8 --tag 2_ml_fullgan --init-from checkpoints/vh2_ml_full/last.pt
modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage export --text-tag text_s+mlp_ml --dec-tag vh2_ml_fullgan
```

The builder uses Yati v0.5.0 as the canonical graph and maps every voice's
weights by name (named tensors) or structural role (the exporter's unnamed
MatMul/LSTM tensors), builds voice-indexed tables, verifies every source
initializer is accounted for, adds the F0/gain/energy controls, installs the
legacy head branch and the Sean-specific phase/noise handling, and topologically
sorts the result. Rebuilding from the same sources gives the same file
(md5 `fb6f5e2d27f71734c89236a7497f1739`).

The Whisper benchmark needs Modal (L4) and the wavs uploaded to its volume:

```bash
python scripts/make_eval_set.py            # -> bench_eval/ (8 sentences × 14 × 2)
modal volume put paradee-tamil-data bench_eval /malay_mv_eval -f
modal run --profile sivasub987 scripts/modal_malay_asr_eval.py
```

## Licence and attribution

This is an unofficial merge; **not affiliated with or endorsed by Suarify**.
See [`NOTICE`](NOTICE) for the full attribution, change statement, provenance
(including Sean's owner-approved own voice), and licence breakdown; upstream
licence texts are in `licenses/`. Summary for a public redistribution:

- Build/inference code and our docs: **Apache-2.0** (`LICENSE`).
- G2P code, `vocab.json`, Kucing/Kecil-derived parts: **Apache-2.0**,
  Copyright 2026 Suarify; `g2p/lexicon_e.json` is **CC BY-SA 4.0**;
  `g2p/lexicon_en.json` is from **misaki (Apache-2.0)**.
- Merged weights: conservative choice **CC BY 4.0** (because they include
  Kecil's CC BY 4.0 weights), with Apache-2.0 notices for Kucing/Sean retained
  and the modifications stated. Please credit "Kucing TTS, Suarify" and
  "Kecil TTS, Suarify (https://suarify.my)" and link to both licences.
- Upstream credits: Paradee-8M v1.3 (Sahil Mahendrakar, Apache-2.0), Kokoro-82M
  (hexgrad, Apache-2.0), Chatterbox Multilingual (Resemble AI, MIT), Kitten TTS
  2 (Apache-2.0, reference audio only for Elena/Omar/Gary), misaki (Apache-2.0),
  WikiPron (CC BY-SA 4.0), g2p-id (MIT), Tatoeba (CC BY 2.0 FR), Malay
  Wikipedia (CC BY-SA 4.0).

Output is synthetic speech; please say so when you use it.
