"""Whisper large-v3 CER + UTMOS evaluation for the compact model vs parents.

Upload compact/bench_eval to the Modal volume:
  modal volume put paradee-malay-mv malay_mv/compact/bench_eval /malay/compact_eval -f
Then:
  modal run --profile sivasub987 malay_mv/scripts/modal_compact_eval.py
"""
import json
import re
import unicodedata

import modal

app = modal.App("paradee-malay-compact-eval")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg", "libsndfile1", "git")
    .pip_install("torch==2.8.0", "torchaudio==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers>=4.48,<5", "soundfile>=0.12", "numpy>=1.26", "librosa", "sentencepiece", "accelerate", "tqdm")
)
data_vol = modal.Volume.from_name("paradee-malay-mv", create_if_missing=True)
ENV = {"HF_HOME": "/data/hf-cache", "PYTHONUNBUFFERED": "1"}
DATA = "/data/malay/compact_eval"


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


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu="L4", timeout=7200, memory=32768)
def score(batch_size: int = 8, do_utm: bool = True, data_dir: str = DATA) -> dict:
    import os
    import numpy as np
    import soundfile as sf
    import torch
    from transformers import pipeline

    man = json.load(open(f"{data_dir}/manifest.json", encoding="utf-8"))
    pairs = man["pairs"]
    # ---------- Whisper CER ----------
    pipe = pipeline("automatic-speech-recognition", model="openai/whisper-large-v3", torch_dtype="float16", device=0, batch_size=batch_size)
    paths, keys = [], []
    for p in pairs:
        for side in ("parent", "compact"):
            paths.append(f"{data_dir}/{p[side]}"); keys.append((p["voice"], p["text_id"], side))
    hyps = pipe(paths, generate_kwargs={"language": "ms", "task": "transcribe"}, return_timestamps=False)
    hyp = {(v, t, s): r["text"].strip() for (v, t, s), r in zip(keys, hyps)}
    per = []
    for p in pairs:
        v, t = p["voice"], p["text_id"]
        hp, hc = hyp[(v, t, "parent")], hyp[(v, t, "compact")]
        per.append({"voice": v, "text_id": t, "text": p["text"], "hyp_parent": hp, "hyp_compact": hc,
                    "cer_parent": round(_cer(p["text"], hp), 4), "cer_compact": round(_cer(p["text"], hc), 4),
                    "same_norm": _norm(hp) == _norm(hc),
                    "dur_parent": p["dur_parent"], "dur_compact": p["dur_compact"]})
        print(f"ASR {v:9s} {t:3s} parent={per[-1]['cer_parent']:.3f} compact={per[-1]['cer_compact']:.3f} same={per[-1]['same_norm']}", flush=True)
    voices = sorted({p["voice"] for p in per})
    per_voice = {}
    for v in voices:
        rows = [p for p in per if p["voice"] == v]
        per_voice[v] = {"cer_parent": round(float(np.mean([r["cer_parent"] for r in rows])), 4),
                        "cer_compact": round(float(np.mean([r["cer_compact"] for r in rows])), 4),
                        "asr_agreement": round(float(np.mean([r["same_norm"] for r in rows])), 3)}
    summary = {"asr": "openai/whisper-large-v3 (language=ms, task=transcribe, fp16, batch %d)" % batch_size,
               "texts": len(man["texts"]), "voices": len(voices), "clips_per_model": len(per),
               "overall_cer_parent": round(float(np.mean([p["cer_parent"] for p in per])), 4),
               "overall_cer_compact": round(float(np.mean([p["cer_compact"] for p in per])), 4),
               "asr_agreement": round(float(np.mean([p["same_norm"] for p in per])), 3),
               "per_voice": per_voice, "per_clip": per}
    # ---------- UTMOS ----------
    if do_utm:
        try:
            ut = torch.hub.load("tarepan/SpeechMOS:v1.2.0", "utmos22_strong", trust_repo=True).eval()
            def score_wav(path):
                x, sr = sf.read(path, dtype="float32")
                if x.ndim > 1: x = x.mean(1)
                with torch.no_grad(): return float(ut(torch.tensor(x)[None], sr).item())
            utm = {}
            for side in ("parent", "compact"):
                vals = [score_wav(f"{data_dir}/{p[side]}") for p in pairs]
                utm[side] = vals
                print(f"UTMOS {side}: mean {np.mean(vals):.3f} (n={len(vals)})", flush=True)
            summary["utmos"] = {"parent": round(float(np.mean(utm["parent"])), 3), "compact": round(float(np.mean(utm["compact"])), 3),
                                "per_voice": {v: {"parent": round(float(np.mean([utm["parent"][i] for i, p in enumerate(pairs) if p["voice"] == v])), 3),
                                                   "compact": round(float(np.mean([utm["compact"][i] for i, p in enumerate(pairs) if p["voice"] == v])), 3)} for v in voices},
                                "per_clip": {"parent": [round(x, 3) for x in utm["parent"]], "compact": [round(x, 3) for x in utm["compact"]]}}
        except Exception as e:
            summary["utmos_error"] = repr(e)[:500]
            print("UTMOS failed:", e, flush=True)
    out = f"{data_dir}/results.json"
    open(out, "w", encoding="utf-8").write(json.dumps(summary, ensure_ascii=False, indent=1))
    data_vol.commit()
    return {k: summary[k] for k in ("overall_cer_parent", "overall_cer_compact", "asr_agreement", "utmos") if k in summary}


@app.local_entrypoint()
def main(do_utm: bool = True, batch_size: int = 8):
    print(json.dumps(score.remote(do_utm=do_utm, batch_size=batch_size), indent=1))
