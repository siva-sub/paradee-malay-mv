#!/usr/bin/env python3
"""Verify each voice in the merged model against its source base model.

The source models draw random noise with RandomNormalLike (no seed). For a
meaningful comparison we pin that node's seed to 1234 in both the merged model
and each source, start a fresh session per clip, and compare the first piece of
each sentence. Run from ../sources (see download_sources.py).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inference import MalayMV, SAMPLE_RATE  # noqa: E402

SOURCES = Path(__import__("os").environ.get("MALAY_SOURCES", ROOT / "sources"))
FOLDER = {
    "elena": "kucing_elena", "omar": "kucing_omar", "gary": "kucing_gary", "eda": "kucing_eda",
    "gita": "kucing_gita", "danial": "kucing_danial", "arif": "kucing_arif", "seri": "kucing_seri",
    "michael": "kecil_m", "yati": "kecil_y", "yati_v05": "kecil_y5", "nicole": "kecil_n",
    "firdaus": "kecil_f", "sean": "kecil_s",
}
TEXTS = [
    "Selamat pagi, apa khabar? Saya mahu makan nasi lemak.",
    "Hari ini cuaca sangat panas, jadi kita pergi ke pantai.",
    "Boleh saya dapatkan tiket bas ke Kuala Lumpur?",
    "Dia bekerja di bank dan tinggal di Petaling Jaya.",
    "Terima kasih kerana membantu saya menyiapkan kerja rumah ini.",
    "Kanak-kanak itu bermain bola di padang.",
    "Kontrak sewa perlu ditandatangani sebelum hari Jumaat.",
    "Tolong save nombor ni dalam phone Dato. Kadar faedah tahunan ialah 1.8%.",
]


def pin(src, dst, seed=1234.0):
    m = onnx.load(str(src))
    for n in m.graph.node:
        if n.op_type in ("RandomNormalLike", "RandomNormal"):
            for a in list(n.attribute):
                if a.name == "seed":
                    n.attribute.remove(a)
            n.attribute.append(helper.make_attribute("seed", float(seed)))
    onnx.save(m, str(dst))
    return str(dst)


def main():
    tts = MalayMV(threads=1)
    tmp = ROOT / "bench" / "_pin"
    tmp.mkdir(parents=True, exist_ok=True)
    merged = pin(ROOT / "model" / "paradee_malay_mv.onnx", tmp / "merged.onnx")
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.log_severity_level = 3
    per_voice = {}
    for v in tts.voices:
        name = v["name"]
        src = pin(SOURCES / FOLDER[name] / "model_quantized.onnx", tmp / f"src_{name}.onnx")
        diffs = []
        lens = []
        for text in TEXTS:
            # first sentence piece of each text (same phonemes are fed to both models)
            ph = tts.phonemize(text)[0]
            ids = np.array([tts.g2p.tokens(ph)], dtype=np.int64)
            sm = ort.InferenceSession(merged, so, providers=["CPUExecutionProvider"])
            ss = ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
            a = sm.run(None, {"input_ids": ids, "speed": np.array([1.0], dtype=np.float32),
                              "voice": np.array([v["index"]], dtype=np.int64),
                              "f0_scale": np.array([1.0], dtype=np.float32),
                              "energy": np.array([1.0], dtype=np.float32)})[0]
            b = ss.run(None, {"input_ids": ids, "speed": np.array([1.0], dtype=np.float32)})[0]
            n = min(a.shape[1], b.shape[1])
            diffs.append(float(np.abs(a[:, :n] - b[:, :n]).max()))
            lens.append((int(a.shape[1]), int(b.shape[1])))
        per_voice[name] = {
            "max_abs_diff": round(max(diffs), 6),
            "mean_abs_diff": round(float(np.mean(diffs)), 6),
            "lengths_match": all(x == y for x, y in lens),
            "pieces": len(TEXTS),
        }
        print(f"{name:9s} max={per_voice[name]['max_abs_diff']:.6f} mean={per_voice[name]['mean_abs_diff']:.6f} lengths_match={per_voice[name]['lengths_match']}", flush=True)
    out = {
        "method": "RandomNormalLike.seed=1234 pinned in merged and source; fresh session per piece; single sentence piece per text; f0_scale=energy=1.0; 8 texts",
        "voices": per_voice,
        "bit_exact_voices": [k for k, v in per_voice.items() if v["max_abs_diff"] == 0.0],
        "within_1e-5_voices": [k for k, v in per_voice.items() if v["max_abs_diff"] <= 1e-5],
        "within_5e-3_voices": [k for k, v in per_voice.items() if v["max_abs_diff"] <= 5e-3],
    }
    (ROOT / "bench" / "validation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    print("wrote bench/validation.json")


if __name__ == "__main__":
    main()
