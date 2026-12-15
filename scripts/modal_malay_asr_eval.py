"""Whisper large-v3 CER check for the Malay multi-voice model vs the single-voice sources.

Seed-pinned (fair equivalence check):
    python scripts/make_eval_set_pinned.py
    modal volume put paradee-tamil-data bench_eval_pinned /malay_mv_eval_pinned -f
    modal run --profile sivasub987 scripts/modal_malay_asr_eval.py \
        --data-dir /data/malay_mv_eval_pinned

Unseeded (independent noise draws):
    python scripts/make_eval_set.py
    modal volume put paradee-tamil-data bench_eval /malay_mv_eval -f
    modal run --profile sivasub987 scripts/modal_malay_asr_eval.py \
        --data-dir /data/malay_mv_eval --out-name whisper_results_unseeded.json
"""
import json
import re
import unicodedata

import modal

app = modal.App("paradee-malay-mv-eval")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1")
    .pip_install("torch==2.8.0", "torchaudio==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=4.48,<5", "soundfile>=0.12", "numpy>=1.26", "librosa", "sentencepiece", "accelerate")
)
data_vol = modal.Volume.from_name("paradee-tamil-data", create_if_missing=True)
ENV = {"HF_HOME": "/data/hf-cache", "PYTHONUNBUFFERED": "1"}
DATA = "/data/malay_mv_eval"



def _norm(s):
    s = unicodedata.normalize("NFKC", str(s)).lower()
    s = re.sub(r"\b1[.,]8\s*(%|peratus)?", " satu perpuluhan lapan peratus ", s)
    s = s.replace("%", " peratus ")
    s = re.sub(r"[^\w\s]", " ", s, flags=re.UNICODE)
    return re.sub(r"\s+", " ", s).strip()


def _cer(ref, hyp):
    a, b = _norm(ref), _norm(hyp)
    if not a:
        return 0.0 if not b else 1.0
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1] / len(a)


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="L4", timeout=3600, memory=32768)
def score(data_dir: str = DATA, out_name: str = "whisper_results.json", batch_size: int = 8):
    import os
    import numpy as np
    from transformers import pipeline

    DATA = data_dir
    items = json.load(open(f"{DATA}/manifest.json", encoding="utf-8"))
    pipe = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3",
                    torch_dtype="float16", device=0, batch_size=batch_size)
    paths, keys = [], []
    for it in items:
        for which in ("merged", "source"):
            paths.append(f"{DATA}/{it[which]}")
            keys.append((it["voice"], it["text_id"], which))
    hyps = pipe(paths, generate_kwargs={"language": "ms", "task": "transcribe"}, return_timestamps=False)
    hyp = {(v, t, w): r["text"].strip() for (v, t, w), r in zip(keys, hyps)}
    per = []
    for it in items:
        v, t = it["voice"], it["text_id"]
        hm, hs = hyp[(v, t, "merged")], hyp[(v, t, "source")]
        per.append({
            "voice": v, "text_id": t, "text": it["text"],
            "hyp_merged": hm, "hyp_source": hs,
            "cer_merged": round(_cer(it["text"], hm), 4), "cer_source": round(_cer(it["text"], hs), 4),
            "same_norm": _norm(hm) == _norm(hs),
            "dur_merged": it["dur_merged"], "dur_source": it["dur_source"], "maxdiff": it["maxdiff"],
        })
        print(f"{v:8s} t{t} CER m={per[-1]['cer_merged']:.3f} s={per[-1]['cer_source']:.3f} same={per[-1]['same_norm']}", flush=True)

    voices = sorted({p["voice"] for p in per})
    agg = {}
    for v in voices:
        rows = [p for p in per if p["voice"] == v]
        agg[v] = {
            "cer_merged": round(float(np.mean([r["cer_merged"] for r in rows])), 4),
            "cer_source": round(float(np.mean([r["cer_source"] for r in rows])), 4),
            "asr_agreement": round(float(np.mean([r["same_norm"] for r in rows])), 3),
            "dur_delta": round(float(np.mean([abs(r["dur_merged"] - r["dur_source"]) for r in rows])), 3),
            "mean_maxdiff": round(float(np.mean([r["maxdiff"] for r in rows])), 6),
        }
    summary = {
        "asr": "openai/whisper-large-v3 (language=ms, task=transcribe, fp16, batch 8)",
        "sentences": len({p["text_id"] for p in per}),
        "clips_per_model": len(per),
        "overall_cer_merged": round(float(np.mean([p["cer_merged"] for p in per])), 4),
        "overall_cer_source": round(float(np.mean([p["cer_source"] for p in per])), 4),
        "asr_agreement": round(float(np.mean([p["same_norm"] for p in per])), 3),
        "per_voice": agg,
        "per_clip": per,
    }
    out = f"{DATA}/{out_name}"
    open(out, "w", encoding="utf-8").write(json.dumps(summary, ensure_ascii=False, indent=1))
    data_vol.commit()
    print(json.dumps({k: summary[k] for k in ("overall_cer_merged", "overall_cer_source", "asr_agreement")}, indent=1))
    print(json.dumps(agg, indent=1))
    return {k: summary[k] for k in ("overall_cer_merged", "overall_cer_source", "asr_agreement", "per_voice")}


@app.local_entrypoint()
def main(data_dir: str = "/data/malay_mv_eval", out_name: str = "whisper_results.json"):
    r = score.remote(data_dir=data_dir, out_name=out_name)
    print(json.dumps(r, indent=1))
