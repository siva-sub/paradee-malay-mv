#!/usr/bin/env python3
"""Generate parent-vs-combined A/B comparison clips for every voice.

Parent = the original Suarify single-voice model (base repo for neutral; the
Kucing expression repo for tone presets). Combined = this package's merged
model. Both sides get RandomNormalLike.seed=1234 pinned and a fresh session per
pair, so the only difference is the model itself (not independent noise draws).

Outputs:
    samples/compare/base/<voice>/<Text>_{parent,combined}.wav
    samples/compare/expression/<voice>/<style>_{parent,combined}.wav
    samples/compare/all_voices_T2_{parent,combined}.wav
    samples/compare/manifest.json
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
from onnx import helper

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE
sys.path.insert(0, str(HERE))
from inference import MalayMV, SAMPLE_RATE, G2P_OPTIONS  # noqa: E402

SOURCES = Path(os.environ.get("MALAY_SOURCES", ROOT / "sources"))
EXPR_SOURCES = Path(os.environ.get("MALAY_EXPR_SOURCES", ROOT / "sources_expression"))
OUT = ROOT / "samples" / "compare"

FOLDER = {
    "elena": "kucing_elena", "omar": "kucing_omar", "gary": "kucing_gary", "eda": "kucing_eda",
    "gita": "kucing_gita", "danial": "kucing_danial", "arif": "kucing_arif", "seri": "kucing_seri",
    "michael": "kecil_m", "yati": "kecil_y", "yati_v05": "kecil_y5", "nicole": "kecil_n",
    "firdaus": "kecil_f", "sean": "kecil_s",
}
VOICE_ORDER = ["elena", "omar", "gary", "eda", "gita", "danial", "arif", "seri",
               "michael", "yati", "yati_v05", "nicole", "firdaus", "sean"]
KUCING = VOICE_ORDER[:8]
REPOS = {
    "elena": "Suarify/kucing-tts-elena-0.2", "omar": "Suarify/kucing-tts-omar-0.2",
    "gary": "Suarify/kucing-tts-gary-0.2", "eda": "Suarify/kucing-tts-eda-0.2",
    "gita": "Suarify/kucing-tts-gita-0.2", "danial": "Suarify/kucing-tts-danial-0.2",
    "arif": "Suarify/kucing-tts-arif-0.2", "seri": "Suarify/kucing-tts-seri-0.2",
    "michael": "Suarify/kecil-tts-michael-v0.3.1", "yati": "Suarify/kecil-tts-yati-v0.4.1",
    "yati_v05": "Suarify/kecil-tts-yati-v0.5.0", "nicole": "Suarify/kecil-tts-nicole-v0.2",
    "firdaus": "Suarify/kecil-tts-firdaus-v0.1", "sean": "Suarify/kecil-tts-sean-v0.1",
}
TEXTS = [
    ("T1", "Selamat pagi, apa khabar? Saya mahu makan nasi lemak."),
    ("T2", "Hari ini cuaca sangat panas, jadi kita pergi ke pantai."),
    ("T3", "Kontrak sewa perlu ditandatangani sebelum hari Jumaat."),
]
EXPR_STYLES = ["gembira", "sedih"]
EXPR_TEXT_ID = "T2"
SEED = 1234.0
PAUSE = 0.12


def resolve(paths, repo):
    for p in paths:
        if Path(p).exists():
            return str(p)
    from huggingface_hub import hf_hub_download
    print("downloading", repo, "->", paths[0])
    return hf_hub_download(repo, "onnx/model_quantized.onnx")


def pin(src, dst, seed=SEED):
    m = onnx.load(str(src))
    for n in m.graph.node:
        if n.op_type in ("RandomNormalLike", "RandomNormal"):
            for a in list(n.attribute):
                if a.name == "seed":
                    n.attribute.remove(a)
            n.attribute.append(helper.make_attribute("seed", float(seed)))
    onnx.save(m, str(dst))
    return str(dst)


def metrics(a, b):
    n = min(len(a), len(b))
    d = a[:n].astype(np.float64) - b[:n].astype(np.float64)
    rms_d = float(np.sqrt(np.mean(d * d))) if n else 0.0
    rms_p = float(np.sqrt(np.mean(b[:n].astype(np.float64) ** 2))) if n else 0.0
    md = float(np.abs(d).max()) if n else 0.0
    rel = float(20 * np.log10(rms_d / rms_p)) if (rms_d > 0 and rms_p > 0) else None
    return {
        "max_abs_diff": round(md, 7),
        "rms_diff": round(rms_d, 7),
        "rel_rms_db": round(rel, 1) if rel is not None else None,
        "dur_parent": round(len(a) / SAMPLE_RATE, 3),
        "dur_combined": round(len(b) / SAMPLE_RATE, 3),
    }


def verdict(md):
    if md == 0:
        return "bit-exact"
    if md <= 0.0031:
        return "near-identical"
    return "differs"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for sub in ("base", "expression"):
        (OUT / sub).mkdir(exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="malay_mv_compare_"))
    tts = MalayMV(model_dir=ROOT / "model", threads=1)  # G2P + voice metadata
    build = json.loads((ROOT / "model" / "voices_build.json").read_text(encoding="utf-8"))
    gains = {v["name"]: float(v["gain"]) for v in build["voices"]}
    presets = json.loads((ROOT / "model" / "voices.json").read_text(encoding="utf-8"))["tone_presets"]

    pinned_merged = pin(ROOT / "model" / "paradee_malay_mv.onnx", tmp / "merged.onnx")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.log_severity_level = 3

    def pieces(text):
        return tts.phonemize(text)

    def synth(sess, text, extra, speed=1.0):
        """Same G2P/chunk/pause as inference.py; extra = additional input feeds."""
        ps = pieces(text)
        gap = np.zeros(int(round(PAUSE * SAMPLE_RATE)), dtype=np.float32)
        out = []
        for i, ph in enumerate(ps):
            ids = np.array([tts.g2p.tokens(ph)], dtype=np.int64)
            feed = {"input_ids": ids, "speed": np.array([speed], dtype=np.float32)}
            feed.update(extra)
            y = sess.run(None, feed)[0]
            if i:
                out.append(gap)
            out.append(np.asarray(y).reshape(-1).astype(np.float32))
        return np.concatenate(out) if out else np.zeros(0, dtype=np.float32)

    manifest = {"seed": SEED, "method": "RandomNormalLike.seed pinned; fresh session per pair; same G2P/pieces/pause",
                "texts": [{"id": i, "text": t} for i, t in TEXTS], "base": {}, "expression": {}, "all_voices": {}}

    # ---------------- neutral: parent base model vs combined -----------------
    for name in VOICE_ORDER:
        base_path = resolve([SOURCES / FOLDER[name] / "model_quantized.onnx"], REPOS[name])
        pinned_parent = pin(base_path, tmp / f"base_{name}.onnx")
        vdir = OUT / "base" / name
        vdir.mkdir(parents=True, exist_ok=True)
        row = {"parent_repo": REPOS[name], "texts": {}}
        diffs = []
        for tid, text in TEXTS:
            sess_p = ort.InferenceSession(pinned_parent, so, providers=["CPUExecutionProvider"])
            sess_c = ort.InferenceSession(pinned_merged, so, providers=["CPUExecutionProvider"])
            a = synth(sess_p, text, {}, speed=1.0)
            b = synth(sess_c, text, {"voice": np.array([tts.voice_index(name)], dtype=np.int64),
                                     "f0_scale": np.array([1.0], dtype=np.float32),
                                     "energy": np.array([1.0], dtype=np.float32)}, speed=1.0)
            fp = vdir / f"{tid}_parent.wav"
            fc = vdir / f"{tid}_combined.wav"
            sf.write(str(fp), a, SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(fc), b, SAMPLE_RATE, subtype="PCM_16")
            m = metrics(a, b)
            m.update({"parent": str(fp.relative_to(OUT)), "combined": str(fc.relative_to(OUT)),
                      "verdict": verdict(m["max_abs_diff"])})
            row["texts"][tid] = m
            diffs.append(m["max_abs_diff"])
        row["max_abs_diff"] = round(max(diffs), 7)
        row["mean_abs_diff"] = round(float(np.mean(diffs)), 7)
        rel = [m["rel_rms_db"] for m in row["texts"].values() if m["rel_rms_db"] is not None]
        row["worst_rel_rms_db"] = max(rel) if rel else None
        row["verdict"] = verdict(row["max_abs_diff"])
        manifest["base"][name] = row
        print(f"base  {name:9s} max={row['max_abs_diff']:.6f}  {row['verdict']}", flush=True)

    # ---------------- tone presets: parent expression export vs combined ------
    expr_text = dict(TEXTS)[EXPR_TEXT_ID]
    for name in KUCING:
        repo = f"Suarify/kucing-tts-{name}-expression-0.2"
        epath = resolve([EXPR_SOURCES / f"exp_{name}" / "model_quantized.onnx",
                         SOURCES / f"exp_{name}" / "model_quantized.onnx"], repo)
        pinned_parent = pin(epath, tmp / f"expr_{name}.onnx")
        vdir = OUT / "expression" / name
        vdir.mkdir(parents=True, exist_ok=True)
        row = {"parent_repo": repo, "styles": {}}
        diffs = []
        for style in EXPR_STYLES:
            f0s, e_exp, rate = presets[style]
            # parent: expression export takes f0_scale / energy / speed directly
            sess_p = ort.InferenceSession(pinned_parent, so, providers=["CPUExecutionProvider"])
            a = synth(sess_p, expr_text, {"f0_scale": np.array([f0s], dtype=np.float32),
                                          "energy": np.array([e_exp], dtype=np.float32)}, speed=rate)
            # combined: base gain * energy = 2.0 * exp energy (expression exports baked gain 2)
            e_comb = 2.0 * e_exp / gains[name]
            sess_c = ort.InferenceSession(pinned_merged, so, providers=["CPUExecutionProvider"])
            b = synth(sess_c, expr_text, {"voice": np.array([tts.voice_index(name)], dtype=np.int64),
                                          "f0_scale": np.array([f0s], dtype=np.float32),
                                          "energy": np.array([e_comb], dtype=np.float32)}, speed=rate)
            fp = vdir / f"{style}_parent.wav"
            fc = vdir / f"{style}_combined.wav"
            sf.write(str(fp), a, SAMPLE_RATE, subtype="PCM_16")
            sf.write(str(fc), b, SAMPLE_RATE, subtype="PCM_16")
            m = metrics(a, b)
            m.update({"parent": str(fp.relative_to(OUT)), "combined": str(fc.relative_to(OUT)),
                      "preset": {"f0_scale": f0s, "exp_energy": e_exp, "combined_energy": round(e_comb, 4), "rate": rate},
                      "verdict": verdict(m["max_abs_diff"])})
            row["styles"][style] = m
            diffs.append(m["max_abs_diff"])
        row["max_abs_diff"] = round(max(diffs), 7)
        row["mean_abs_diff"] = round(float(np.mean(diffs)), 7)
        rel = [m["rel_rms_db"] for m in row["styles"].values() if m["rel_rms_db"] is not None]
        row["worst_rel_rms_db"] = max(rel) if rel else None
        row["verdict"] = verdict(row["max_abs_diff"])
        manifest["expression"][name] = row
        print(f"expr  {name:9s} max={row['max_abs_diff']:.6f}  {row['verdict']}", flush=True)

    # ---------------- all-voices concatenations (T2) -------------------------
    gap = np.zeros(int(0.35 * SAMPLE_RATE), dtype=np.float32)
    for which in ("parent", "combined"):
        parts = []
        for j, name in enumerate(VOICE_ORDER):
            y, _ = sf.read(str(OUT / "base" / name / f"{EXPR_TEXT_ID}_{which}.wav"))
            if j:
                parts.append(gap)
            parts.append(y.astype(np.float32))
        fn = f"all_voices_{EXPR_TEXT_ID}_{which}.wav"
        sf.write(str(OUT / fn), np.concatenate(parts), SAMPLE_RATE, subtype="PCM_16")
        manifest["all_voices"][EXPR_TEXT_ID] = manifest["all_voices"].get(EXPR_TEXT_ID, {}) | {which: fn}

    (OUT / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    exact = [v for v, r in manifest["base"].items() if r["verdict"] == "bit-exact"]
    near = [v for v, r in manifest["base"].items() if r["verdict"] == "near-identical"]
    print(f"wrote {OUT}; base bit-exact={len(exact)}, near-identical={len(near)}")
    print("expression max diff:", max(r["max_abs_diff"] for r in manifest["expression"].values()))


if __name__ == "__main__":
    main()
