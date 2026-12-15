#!/usr/bin/env python3
"""Dump teacher intermediates from the merged 14-voice ONNX for one voice.

For every sentence: ids, dur (pre-round), pred_dur, t_en [512,T], F0 [2F],
N [2F], audio (int16, 600 samples/frame), voice. Saves shards of rows:
    <out-dir>/v{voice:02d}/shard_{i:04d}.pt
The same keys are consumed by train_text_ml.py and train_vhead_ml.py.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import helper

G2P_DIR = Path("/app/g2p") if Path("/app/g2p").exists() else Path(__file__).resolve().parent.parent / "g2p"
import sys
sys.path.insert(0, str(G2P_DIR))
from ms_g2p import G2P, VOCAB  # noqa: E402
from ms_norm import normalize  # noqa: E402

G2P_OPTIONS = dict(stress=False, r="r", diph="glide", final_a="a")
PROBES = ["/Div_output_0", "/Cast_output_0", "/Transpose_10_output_0", "__mv_f0", "/Squeeze_2_output_0", "waveform"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="/data/malay/teacher/paradee_malay_mv.onnx")
    ap.add_argument("--voices-json", default="/data/malay/teacher/voices.json")
    ap.add_argument("--corpus", default="/data/malay/corpus/corpus_ml.json")
    ap.add_argument("--split", default="train", choices=["train", "held"])
    ap.add_argument("--voice-index", type=int, required=True)
    ap.add_argument("--out-dir", default="/data/malay/teacher/train")
    ap.add_argument("--shard-size", type=int, default=250)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    A = ap.parse_args()

    voices = json.loads(Path(A.voices_json).read_text(encoding="utf-8"))["voices"]
    vi = A.voice_index
    vname = voices[vi]["name"]
    corpus = json.loads(Path(A.corpus).read_text(encoding="utf-8"))
    rows_in = corpus[A.split]
    if A.limit:
        rows_in = rows_in[:A.limit]
    out_dir = Path(A.out_dir) / f"v{vi:02d}"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Add probe outputs to the merged graph.
    m = onnx.load(A.model); g = m.graph
    out_names = {o.name for o in g.output}
    nout = {o for n in g.node for o in n.output}
    for p in PROBES:
        if p in nout and p not in out_names:
            g.output.append(helper.make_empty_tensor_value_info(p))
    probe_path = Path("/tmp") / f"_teacher_probe_v{vi:02d}.onnx"
    onnx.save(m, str(probe_path))
    so = ort.SessionOptions(); so.intra_op_num_threads = A.threads; so.inter_op_num_threads = 1; so.log_severity_level = 3
    sess = ort.InferenceSession(str(probe_path), so, providers=["CPUExecutionProvider"])
    outn = [o.name for o in sess.get_outputs()]
    g2p = G2P(**G2P_OPTIONS)

    rows = []; shard_i = 0; total_audio = 0.0; skipped = 0; t0 = time.time()
    def flush():
        nonlocal rows, shard_i
        if rows:
            torch.save(rows, out_dir / f"shard_{shard_i:04d}.pt"); shard_i += 1; rows = []
    for k, r in enumerate(rows_in):
        text = normalize(r["text"]).strip()
        ph = g2p(text).strip()
        ids = g2p.tokens(ph)
        if len(ids) > 402:
            skipped += 1; continue
        feed = {"input_ids": np.array([ids], dtype=np.int64), "speed": np.array([1.0], dtype=np.float32),
                "voice": np.array([vi], dtype=np.int64), "f0_scale": np.array([1.0], dtype=np.float32),
                "energy": np.array([1.0], dtype=np.float32)}
        out = dict(zip(outn, sess.run(None, feed)))
        dur = out["/Div_output_0"].astype(np.float32)             # [T]
        pred = out["/Cast_output_0"].astype(np.int64)             # [T]
        ten = out["/Transpose_10_output_0"][0].astype(np.float16) # [512,T]
        f0 = out["__mv_f0"][0].astype(np.float32)                 # [2F]
        N = out["/Squeeze_2_output_0"][0].astype(np.float32)      # [2F]
        wave = out["waveform"][0].astype(np.float32)              # [600F]
        F = wave.shape[0] // 600
        if not (int(pred.sum()) == F and f0.shape[0] == 2 * F and N.shape[0] == 2 * F and ten.shape[1] == len(ids) and wave.shape[0] == 600 * F):
            skipped += 1
            if skipped <= 5:
                print(f"SKIP {r['id']} T={len(ids)} sum_pred={int(pred.sum())} F={F} f0={f0.shape} N={N.shape} wave={wave.shape}", flush=True)
            continue
        audio = (np.clip(wave, -1.0, 1.0) * 32767.0).astype(np.int16)
        rows.append({
            "ids": torch.from_numpy(np.asarray(ids, dtype=np.int64)),
            "dur": torch.from_numpy(dur),
            "pred_dur": torch.from_numpy(pred),
            "t_en": torch.from_numpy(ten),
            "F0": torch.from_numpy(f0),
            "N": torch.from_numpy(N),
            "audio": torch.from_numpy(audio),
            "voice": vi,
            "utt_id": r.get("id", str(k)),
            "text": text,
            "ps": ph,
        })
        total_audio += wave.shape[0] / 24000.0
        if len(rows) >= A.shard_size:
            flush()
        if (k + 1) % 200 == 0:
            print(f"v{vi:02d} {vname}: {k+1}/{len(rows_in)} rows, {total_audio/3600:.2f}h, {time.time()-t0:.0f}s", flush=True)
    flush()
    info = {"voice": vname, "voice_index": vi, "split": A.split, "rows": len(rows_in) - skipped, "skipped": skipped,
            "shards": shard_i, "hours": round(total_audio / 3600, 3), "seconds": round(time.time() - t0, 1)}
    (out_dir / "info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("DONE", json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
