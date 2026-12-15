#!/usr/bin/env python3
"""Evaluate the compact 14-voice model against the parent Suarify models.

Renders the same texts with A) the parent single-voice base models and
B) the compact 14-voice ONNX (seed pinned, fresh session per pair), writes
paired WAVs, and computes duration/RMS/F0/DTW metrics locally. ASR and UTMOS are
run on the resulting manifest by scripts/modal_compact_eval.py.

Usage:
  python scripts/eval_compact.py --compact-dir compact --parent-sources /tmp/malay --out compact/bench_eval
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import soundfile as sf
from onnx import helper

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from inference import SAMPLE_RATE, MAX_PHONEMES, G2P_OPTIONS, SENT_END  # noqa: E402
sys.path.insert(0, str(HERE / "g2p"))
from ms_g2p import G2P, VOCAB, chunk  # noqa: E402
from ms_norm import normalize  # noqa: E402

FOLDER = {
    "elena": "kucing_elena", "omar": "kucing_omar", "gary": "kucing_gary", "eda": "kucing_eda",
    "gita": "kucing_gita", "danial": "kucing_danial", "arif": "kucing_arif", "seri": "kucing_seri",
    "michael": "kecil_m", "yati": "kecil_y", "yati_v05": "kecil_y5", "nicole": "kecil_n",
    "firdaus": "kecil_f", "sean": "kecil_s",
}
E_TEXTS = [
    "Selamat pagi, apa khabar? Saya mahu makan nasi lemak.",
    "Hari ini cuaca sangat panas, jadi kita pergi ke pantai.",
    "Boleh saya dapatkan tiket bas ke Kuala Lumpur?",
    "Dia bekerja di bank dan tinggal di Petaling Jaya.",
    "Terima kasih kerana membantu saya menyiapkan kerja rumah ini.",
    "Kanak-kanak itu bermain bola di padang.",
    "Kontrak sewa perlu ditandatangani sebelum hari Jumaat.",
    "Tolong save nombor ni dalam phone Dato. Kadar faedah tahunan ialah 1.8%.",
]
H_IDS = ["tat_10682870", "tat_10680350", "tat_12966256", "tat_8968065", "tat_10326420",
         "tat_8672382", "tat_6446498", "tat_8941380", "tat_10161863", "tat_2391773",
         "wiki_371", "wiki_356", "wiki_87", "wiki_37", "wiki_293", "wiki_323"]
PAUSE = 0.12
SEED = 1234.0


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


def piece_list(text, g2p):
    out = []
    for s in SENT_END.split(normalize(text).strip()):
        s = s.strip()
        if not s:
            continue
        ph = g2p(s).strip()
        if not any(c.isalpha() and c in VOCAB for c in ph):
            continue
        out.extend(chunk(ph, MAX_PHONEMES) if len(ph) > MAX_PHONEMES else [ph])
    return out


def synth(sess, ps, g2p, extra=None, pause=PAUSE):
    gap = np.zeros(int(round(pause * SAMPLE_RATE)), dtype=np.float32)
    chunks = []
    for i, ph in enumerate(ps):
        ids = np.array([g2p.tokens(ph)], dtype=np.int64)
        feed = {"input_ids": ids, "speed": np.array([1.0], dtype=np.float32)}
        feed.update(extra or {})
        y = sess.run(None, feed)[0]
        if i:
            chunks.append(gap)
        chunks.append(np.asarray(y).reshape(-1).astype(np.float32))
    return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)


def logmel(y, sr=24000, n_mels=80):
    import librosa
    S = librosa.feature.melspectrogram(y=y.astype(np.float32), sr=sr, n_fft=1024, hop_length=256, n_mels=n_mels)
    return np.log(np.maximum(S, 1e-5))


def dtw_l1(a, b):
    # a, b: [n_mels, frames] -> compare frames as feature vectors
    C = np.abs(a.T[:, None, :] - b.T[None, :, :]).mean(-1)
    n, m = C.shape; D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, path = n, m, 0
    while i > 0 and j > 0:
        path += 1; k = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return float(D[n, m] / path)


def f0_median(y):
    import librosa
    f0, voiced, _ = librosa.pyin(y.astype(np.float32), fmin=60, fmax=500, sr=SAMPLE_RATE, frame_length=2048)
    v = f0[voiced & np.isfinite(f0)]
    return float(np.median(v)) if len(v) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--compact-dir", default=str(HERE / "compact"))
    ap.add_argument("--compact-model", default="")
    ap.add_argument("--parent-sources", default="/tmp/malay")
    ap.add_argument("--out", default=str(HERE / "compact" / "bench_eval"))
    ap.add_argument("--corpus", default=str(HERE / "train" / "corpus_ml.json"))
    ap.add_argument("--voices-json", default=str(HERE / "compact" / "voices.json"))
    ap.add_argument("--threads", type=int, default=4)
    A = ap.parse_args()
    OUT = Path(A.out); (OUT / "parent").mkdir(parents=True, exist_ok=True); (OUT / "compact").mkdir(parents=True, exist_ok=True)
    (OUT / "compare").mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="compact_eval_"))
    voices = json.loads(Path(A.voices_json).read_text(encoding="utf-8"))["voices"]
    names = [v["name"] for v in voices]
    g2p = G2P(**G2P_OPTIONS)
    corpus = json.loads(Path(A.corpus).read_text(encoding="utf-8"))
    by_id = {r["id"]: r for r in corpus["held"]}
    texts = [(f"E{i}", t) for i, t in enumerate(E_TEXTS)] + [(f"H{j}", by_id[i]["text"]) for j, i in enumerate(H_IDS)]
    # dedupe while keeping ids
    compact_model = Path(A.compact_model) if A.compact_model else (Path(A.compact_dir) / "paradee_int8.onnx")
    pinned_compact = pin(compact_model, tmp / "compact.onnx")
    so = ort.SessionOptions(); so.intra_op_num_threads = A.threads; so.inter_op_num_threads = 1; so.log_severity_level = 3
    pinned_parents = {}
    for n in names:
        src = Path(A.parent_sources) / FOLDER[n] / "model_quantized.onnx"
        pinned_parents[n] = pin(src, tmp / f"parent_{n}.onnx")
    print(f"generating {len(texts)} texts x {len(names)} voices x 2 models ...", flush=True)
    pairs = []
    for n, v in zip(names, voices):
        vi = v["index"]
        for tid, text in texts:
            ps = piece_list(text, g2p)
            sp = ort.InferenceSession(pinned_parents[n], so, providers=["CPUExecutionProvider"])
            sc = ort.InferenceSession(pinned_compact, so, providers=["CPUExecutionProvider"])
            a = synth(sp, ps, g2p, {})
            b = synth(sc, ps, g2p, {"voice": np.array([vi], dtype=np.int64)})
            fpa = OUT / "parent" / f"{n}_{tid}.wav"; fpb = OUT / "compact" / f"{n}_{tid}.wav"
            sf.write(str(fpa), a, SAMPLE_RATE, subtype="PCM_16"); sf.write(str(fpb), b, SAMPLE_RATE, subtype="PCM_16")
            pairs.append({"voice": n, "voice_index": vi, "text_id": tid, "text": text,
                          "parent": str(fpa.relative_to(OUT)), "compact": str(fpb.relative_to(OUT)),
                          "dur_parent": round(len(a) / SAMPLE_RATE, 3), "dur_compact": round(len(b) / SAMPLE_RATE, 3)})
        print("rendered", n, flush=True)
    # local metrics
    per_voice = {}
    for n in names:
        rows = [p for p in pairs if p["voice"] == n]
        dtw, ratios, rms_r, f0p, f0c = [], [], [], [], []
        for p in rows:
            a, _ = sf.read(str(OUT / p["parent"])); b, _ = sf.read(str(OUT / p["compact"]))
            la, lb = logmel(a), logmel(b)
            dtw.append(dtw_l1(la, lb))
            ratios.append(len(b) / max(len(a), 1))
            rms_r.append(float(np.sqrt(np.mean(b ** 2)) / max(np.sqrt(np.mean(a ** 2)), 1e-9)))
            if p["text_id"].startswith("E"):
                fa, fb = f0_median(a), f0_median(b)
                if fa: f0p.append(fa)
                if fb: f0c.append(fb)
        per_voice[n] = {"dtw_l1": round(float(np.mean(dtw)), 4), "dur_ratio": round(float(np.mean(ratios)), 3),
                        "rms_ratio": round(float(np.mean(rms_r)), 3),
                        "f0_parent_hz": round(float(np.mean(f0p)), 1) if f0p else None,
                        "f0_compact_hz": round(float(np.mean(f0c)), 1) if f0c else None}
        print(n, per_voice[n], flush=True)
    (OUT / "manifest.json").write_text(json.dumps({"texts": [{"id": i, "text": t} for i, t in texts], "pairs": pairs,
                                                   "per_voice": per_voice, "seed": SEED}, ensure_ascii=False, indent=1), encoding="utf-8")
    # A/B listening subset: 3 texts (E0, E1, E6) -> T1/T2/T3
    ab = [("T1", 0), ("T2", 1), ("T3", 6)]
    for label, ei in ab:
        tid = f"E{ei}"
        for n in names:
            for side in ("parent", "compact"):
                srcf = OUT / side / f"{n}_{tid}.wav"
                dstf = OUT / "compare" / f"{n}_{label}_{side}.wav"
                dstf.write_bytes(srcf.read_bytes())
    (OUT / "ab.json").write_text(json.dumps({"texts": [{"id": lab, "text": E_TEXTS[ei]} for lab, ei in ab]}, ensure_ascii=False, indent=1), encoding="utf-8")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
