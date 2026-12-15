#!/usr/bin/env python3
"""Modal pipeline for the compact 14-voice Malay Paradee model.

Run from the workspace root:
  modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage prepare
  modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage extract
  modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage train_text
  modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage train_vhead
  modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage train_vhead_gan
  modal run --profile sivasub987 malay_mv/train/modal_compact.py --stage export
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

APP_NAME = "paradee-malay-mv"
VOLUME_NAME = "paradee-malay-mv"
DATA = Path("/data")
RUN = DATA / "malay" / "run"
TEACHER = DATA / "malay" / "teacher"
INIT = DATA / "malay" / "init"
CORPUS = DATA / "malay" / "corpus" / "corpus_ml.json"
VOICES_JSON = DATA / "malay" / "teacher" / "voices.json"
TRAIN_SCRIPTS = Path("/app/train/scripts")
EXTRACTOR = Path("/app/train/extract_teacher.py")

VOICE_ORDER = ["elena", "omar", "gary", "eda", "gita", "danial", "arif", "seri",
               "michael", "yati", "yati_v05", "nicole", "firdaus", "sean"]

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("espeak-ng", "ffmpeg", "git", "libsndfile1")
    .pip_install(
        "torch>=2.4", "torchaudio>=2.4", "kokoro>=0.9.2", "huggingface_hub",
        "soundfile>=0.12", "numpy>=1.26", "pyyaml>=6.0", "datasets>=3.0", "pyarrow", "tqdm",
        "phonemizer-fork>=3.3.2", "espeakng-loader>=0.2.4", "misaki[en]>=0.9.4",
        "onnx>=1.16", "onnxruntime>=1.18", "transformers>=4.40", "torchcodec",
    )
    .add_local_dir("malay_mv/train", remote_path="/app/train")
    .add_local_dir("malay_mv/g2p", remote_path="/app/g2p")
)

app = modal.App(APP_NAME)
data_vol = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True)
ENV = {"HF_HOME": "/data/hf-cache", "PYTHONUNBUFFERED": "1"}
GPU = "A10G"


def _run(cmd, cwd=None, env=None):
    print("+", " ".join(map(str, cmd)), flush=True)
    e = dict(os.environ); e.update(env or {})
    subprocess.run([str(c) for c in cmd], cwd=str(cwd) if cwd else None, check=True, env=e)


def _list(p: Path):
    if not p.exists():
        return {}
    return {f.name: f"{f.stat().st_size/1e6:.2f}MB" for f in sorted(p.rglob("*")) if f.is_file()}


# ------------------------------------------------------------------ prepare
@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=3600, memory=8192)
def prepare_init() -> dict:
    from huggingface_hub import hf_hub_download
    import shutil

    INIT.mkdir(parents=True, exist_ok=True)
    RUN.mkdir(parents=True, exist_ok=True)
    (RUN / "data").mkdir(parents=True, exist_ok=True)
    (RUN / "checkpoints").mkdir(parents=True, exist_ok=True)
    (RUN / "models").mkdir(parents=True, exist_ok=True)
    files = {"config.json": "config.json", "text_side.pt": "pytorch/text_side.pt", "decoder.pt": "pytorch/decoder.pt"}
    for dst, src in files.items():
        p = hf_hub_download("sahilmahendrakar/Paradee-8M-v1.3", src)
        shutil.copy(p, INIT / dst)
    cfg = json.loads((INIT / "config.json").read_text(encoding="utf-8"))
    cfg["voices"] = VOICE_ORDER
    cfg["version"] = "1.3-malay-mv14"
    cfg["languages"] = {v: "ms" for v in VOICE_ORDER}
    (INIT / "config_ml.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")

    # heldout_200.jsonl for export_paradee_v1_2.py
    sys.path.insert(0, "/app/g2p")
    from ms_g2p import G2P
    from ms_norm import normalize
    g = G2P(stress=False, r="r", diph="glide", final_a="a")
    corpus = json.loads(CORPUS.read_text(encoding="utf-8"))
    lines = []
    for r in corpus["held"]:
        ph = g(normalize(r["text"]).strip()).strip()
        lines.append(json.dumps({"phonemes": ph, "text": r["text"], "id": r.get("id", "")}, ensure_ascii=False))
    (RUN / "data" / "heldout_200.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")

    # check the Paradee 1.3 checkpoints load into our modules with n_voices=14
    sys.path.insert(0, str(TRAIN_SCRIPTS))
    import torch
    from student import TextStudent, load_voices
    from vhead import VDecoder
    import torch.nn as nn
    report = {}
    ts = TextStudent("s+mlp", n_voices=len(VOICE_ORDER)).eval()
    ck = torch.load(INIT / "text_side.pt", map_location="cpu")
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    tshapes = {k: tuple(v.shape) for k, v in sd.items() if k.endswith("style")}
    try:
        load_voices(ts, sd); report["text_load"] = "ok"; report["text_style_src"] = tshapes
    except Exception as e:
        report["text_load"] = f"ERROR: {e}"
    vd = VDecoder(head="v2", dim=160, blocks=4, n_voices=len(VOICE_ORDER)).eval()
    try:
        vd.load_ckpt(str(INIT / "decoder.pt"), "cpu"); report["decoder_load"] = "ok"
    except Exception as e:
        report["decoder_load"] = f"ERROR: {e}"
        vck = torch.load(INIT / "decoder.pt", map_location="cpu"); vsd = vck["model"] if isinstance(vck, dict) and "model" in vck else vck
        report["decoder_keys_sample"] = sorted(vsd.keys())[:20]
        report["decoder_style_shapes"] = {k: tuple(v.shape) for k, v in vsd.items() if k.endswith("style")}
    (INIT / "init_report.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    data_vol.commit()
    return {"init": str(INIT), "report": report, "heldout_rows": len(lines), "files": _list(INIT)}


# ------------------------------------------------------------------ teacher extraction
@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=7200, memory=16384)
def extract_voice(job: dict) -> dict:
    vi = int(job["voice_index"]); split = job.get("split", "train"); limit = int(job.get("limit", 0)); threads = int(job.get("threads", 4)); shard_size = int(job.get("shard_size", 250))
    out_root = DATA / "malay" / "teacher" / split
    out_root.mkdir(parents=True, exist_ok=True)
    _run([sys.executable, str(EXTRACTOR), "--voice-index", vi, "--split", split, "--out-dir", str(out_root),
          "--shard-size", str(shard_size), "--threads", str(threads), "--limit", str(limit)])
    data_vol.commit()
    return {"voice_index": vi, "split": split, "limit": limit, "info": json.loads((out_root / f"v{vi:02d}" / "info.json").read_text())}


# ------------------------------------------------------------------ training
@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu=GPU, timeout=43200, memory=32768)
def train_text(steps: int = 8000, bs: int = 32, lr: float = 5e-4, tag: str = "_ml",
               init_from: str = "/data/malay/init/text_side.pt", eval_every: int = 2000) -> dict:
    RUN.mkdir(parents=True, exist_ok=True)
    _run([sys.executable, str(TRAIN_SCRIPTS / "train_text_ml.py"), "s+mlp",
          "--steps", str(steps), "--bs", str(bs), "--lr", str(lr), "--tag", tag,
          "--n-voices", str(len(VOICE_ORDER)), "--init-from", init_from,
          "--data-dir", str(TEACHER / "train"), "--held-dir", str(TEACHER / "held"),
          "--eval-every", str(eval_every), "--device", "cuda"], cwd=RUN)
    data_vol.commit()
    return {"stage": "train_text", "checkpoints": _list(RUN / "checkpoints")}


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, gpu=GPU, timeout=43200, memory=32768)
def train_vhead(steps: int = 30000, bs: int = 16, lr: float = 2e-4, tag: str = "2_ml_full",
                init_from: str = "/data/malay/init/decoder.pt", eval_every: int = 10000,
                gan: bool = False, mel_weight: float = 3.0, harm_weight: float = 2.0,
                mod_weight: float = 5.0, eval_n: int = 14) -> dict:
    RUN.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(TRAIN_SCRIPTS / "train_vhead_ml.py"),
           "--head", "v2", "--fine-stft", "--harm-weight", str(harm_weight), "--mod-weight", str(mod_weight),
           "--n-voices", str(len(VOICE_ORDER)), "--steps", str(steps), "--bs", str(bs), "--lr", str(lr),
           "--eval-every", str(eval_every), "--eval-n", str(eval_n),
           "--tag", tag, "--init-from", init_from, "--device", "cuda",
           "--data-dir", str(TEACHER / "train"), "--held-dir", str(TEACHER / "held")]
    if gan:
        cmd += ["--gan", "--mel-weight", str(mel_weight)]
    _run(cmd, cwd=RUN)
    data_vol.commit()
    return {"stage": "train_vhead", "tag": tag, "gan": gan, "checkpoints": _list(RUN / "checkpoints")}


# ------------------------------------------------------------------ export
@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=3600, memory=16384)
def export_compact(text_tag: str = "text_s+mlp_ml", dec_tag: str = "vh2_ml_fullgan") -> dict:
    import shutil
    held_path = RUN / "data" / "heldout_200.jsonl"
    if not held_path.exists():
        raise RuntimeError("heldout_200.jsonl missing; run --stage prepare first")
    dec = RUN / "checkpoints" / dec_tag / "last.pt"
    txt = RUN / "checkpoints" / text_tag / "last.pt"
    for q in (dec, txt):
        if not q.exists():
            raise RuntimeError(f"missing checkpoint {q}")
    out = RUN / "models" / "compact"
    _run([sys.executable, str(TRAIN_SCRIPTS / "export_paradee_v1_2.py"), str(dec), "--text", str(txt),
          "--config", str(INIT / "config_ml.json"), "--voices", ",".join(VOICE_ORDER), "--out", str(out)], cwd=RUN)
    dst = DATA / "malay" / "outputs" / "compact"
    if dst.exists():
        shutil.rmtree(dst)
    dst.mkdir(parents=True, exist_ok=True)
    for f in out.glob("*"):
        if f.is_file():
            shutil.copy2(f, dst / f.name)
    shutil.copy2(VOICES_JSON, dst / "voices.json")
    data_vol.commit()
    return {"stage": "export", "outputs": _list(dst)}


@app.function(image=image, volumes={"/data": data_vol}, env=ENV, timeout=600, memory=8192)
def status() -> dict:
    out = {}
    for name, p in (("init", INIT), ("teacher_train", TEACHER / "train"), ("teacher_held", TEACHER / "held"),
                    ("checkpoints", RUN / "checkpoints"), ("outputs", DATA / "malay" / "outputs")):
        out[name] = _list(p)
        if p.exists():
            out[name + "_dirs"] = sorted([d.name for d in p.iterdir() if d.is_dir()])[:30]
    for logp in sorted((RUN / "checkpoints").glob("*/log.jsonl")) if (RUN / "checkpoints").exists() else []:
        out[f"log:{logp.parent.name}"] = logp.read_text(encoding="utf-8").splitlines()[-6:]
    return out


# ------------------------------------------------------------------ local entrypoint
@app.local_entrypoint()
def main(stage: str = "status", steps: int = 0, bs: int = 0, lr: float = 0.0, limit: int = 0,
         voices: str = "", split: str = "train", threads: int = 4, tag: str = "",
         init_from: str = "", eval_every: int = 0, gan: bool = False, mel_weight: float = 3.0,
         eval_n: int = 14, text_tag: str = "", dec_tag: str = ""):
    if stage == "prepare":
        print(json.dumps(prepare_init.remote(), indent=1)); return
    if stage == "extract":
        ids = [int(x) for x in voices.split(",")] if voices else list(range(len(VOICE_ORDER)))
        splits = ["train", "held"] if split == "both" else [split]
        jobs = [{"voice_index": vi, "split": sp, "limit": limit, "threads": threads} for sp in splits for vi in ids]
        print(f"extracting {len(jobs)} jobs: {[(j['split'], j['voice_index']) for j in jobs]}", flush=True)
        for r in extract_voice.map(jobs):
            print(json.dumps(r), flush=True)
        return
    if stage == "train_text":
        r = train_text.remote(steps=steps or 8000, bs=bs or 32, lr=lr or 5e-4, tag=tag or "_ml",
                              init_from=init_from or "/data/malay/init/text_side.pt", eval_every=eval_every or 2000)
        print(json.dumps(r, indent=1)); return
    if stage == "train_vhead":
        r = train_vhead.remote(steps=steps or 30000, bs=bs or 16, lr=lr or 2e-4, tag=tag or "2_ml_full",
                               init_from=init_from or "/data/malay/init/decoder.pt", eval_every=eval_every or 10000,
                               gan=False, eval_n=eval_n)
        print(json.dumps(r, indent=1)); return
    if stage == "train_vhead_gan":
        r = train_vhead.remote(steps=steps or 10000, bs=bs or 8, lr=lr or 2e-4, tag=tag or "2_ml_fullgan",
                               init_from=init_from or "checkpoints/vh2_ml_full/last.pt", eval_every=eval_every or 10000,
                               gan=True, mel_weight=mel_weight, eval_n=eval_n)
        print(json.dumps(r, indent=1)); return
    if stage == "export":
        print(json.dumps(export_compact.remote(text_tag=text_tag or "text_s+mlp_ml", dec_tag=dec_tag or "vh2_ml_fullgan"), indent=1)); return
    print(json.dumps(status.remote(), indent=1))
