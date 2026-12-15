#!/usr/bin/env python3
"""Insert a per-voice output gain table into the compact ONNX graph.

waveform = waveform * gain[voice]. Gains are chosen so the compact model's mean
RMS matches the parent models on the evaluation set (voice_gain.json).
"""
from __future__ import annotations

import argparse
import json

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def apply(src: str, dst: str, gains: np.ndarray):
    m = onnx.load(src); g = m.graph
    out_name = [o.name for o in g.output][0]
    prod = next(n for n in g.node if out_name in n.output)
    idx = list(prod.output).index(out_name)
    pre = "__pre_gain_waveform"
    prod.output[idx] = pre
    gain_name = "__voice_gain_tab"
    g.initializer.append(numpy_helper.from_arr if False else numpy_helper.from_array(gains.astype(np.float32), name=gain_name))
    # Gather axis=0: table [n_voices] with voice [1] -> [1]
    g.node.extend([
        helper.make_node("Gather", [gain_name, "voice"], ["__voice_gain"], axis=0),
        helper.make_node("Mul", [pre, "__voice_gain"], [out_name]),
    ])
    onnx.checker.check_model(m)
    onnx.save(m, dst)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True); ap.add_argument("--dst", required=True)
    ap.add_argument("--gain-json", required=True)
    ap.add_argument("--voices-json", default="model/voices.json")
    A = ap.parse_args()
    voices = json.loads(open(A.voices_json, encoding="utf-8").read())["voices"]
    gj = json.loads(open(A.gain_json, encoding="utf-8").read())
    gains = np.array([gj[v["name"]] for v in voices], dtype=np.float32)
    apply(A.src, A.dst, gains)
    print("wrote", A.dst, "gains:", dict(zip([v["name"] for v in voices], [round(float(x), 3) for x in gains])))
    # sanity check: ORT output = old * gain
    so = ort.SessionOptions(); so.log_severity_level = 3
    a = ort.InferenceSession(A.src, so, providers=["CPUExecutionProvider"])
    b = ort.InferenceSession(A.dst, so, providers=["CPUExecutionProvider"])
    ids = np.array([[0, 43, 44, 45, 46, 47, 48, 0]], dtype=np.int64)
    for vi in (0, 5, 13):
        feed = {"input_ids": ids, "speed": np.array([1.0], dtype=np.float32), "voice": np.array([vi], dtype=np.int64)}
        ya = a.run(None, feed)[0]; yb = b.run(None, feed)[0]
        exp = ya * gains[vi]
        print(f"  voice {vi}: maxdiff vs old*gain = {float(np.abs(yb - exp).max()):.2e}, len {yb.shape[1]}")


if __name__ == "__main__":
    main()
