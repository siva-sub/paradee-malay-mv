#!/usr/bin/env python3
"""Summarise compact-vs-parent evaluation: robust CER, UTMOS, F0, duration, RMS, DTW."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=str(ROOT / "compact" / "bench_eval"))
    ap.add_argument("--voices-json", default=str(ROOT / "model" / "voices.json"))
    ap.add_argument("--out", default="")
    A = ap.parse_args()
    BE = Path(A.bench)
    meta = {v["name"]: v for v in json.loads(Path(A.voices_json).read_text(encoding="utf-8"))["voices"]}
    man = json.loads((BE / "manifest.json").read_text(encoding="utf-8"))
    res = json.loads((BE / "results.json").read_text(encoding="utf-8"))
    names = list(man["per_voice"])
    per = {}
    for n in names:
        rows = [c for c in res["per_clip"] if c["voice"] == n]
        cp = np.array([c["cer_parent"] for c in rows]); cc = np.array([c["cer_compact"] for c in rows])
        ut = res.get("utmos", {}).get("per_voice", {}).get(n, {})
        per[n] = {"cer_parent_mean": float(cp.mean()), "cer_parent_median": float(np.median(cp)),
                  "cer_compact_mean": float(cc.mean()), "cer_compact_median": float(np.median(cc)),
                  "utmos_parent": ut.get("parent"), "utmos_compact": ut.get("compact"), **man["per_voice"][n]}
    allp = np.array([c["cer_parent"] for c in res["per_clip"]]); allc = np.array([c["cer_compact"] for c in res["per_clip"]])
    def stats(rows):
        p = np.array([c["cer_parent"] for c in rows]); c = np.array([c["cer_compact"] for c in rows])
        return {"n": len(rows), "parent_mean": float(p.mean()), "parent_median": float(np.median(p)), "parent_capped": float(np.minimum(p, 1).mean()),
                "compact_mean": float(c.mean()), "compact_median": float(np.median(c)), "compact_capped": float(np.minimum(c, 1).mean())}
    out = {"overall": stats(res["per_clip"]),
           "E": stats([c for c in res["per_clip"] if c["text_id"].startswith("E")]),
           "H": stats([c for c in res["per_clip"] if c["text_id"].startswith("H")]),
           "utmos": {"parent": res.get("utmos", {}).get("parent"), "compact": res.get("utmos", {}).get("compact")},
           "per_voice": per}
    if (BE / "voice_id.json").exists():
        v = json.loads((BE / "voice_id.json").read_text(encoding="utf-8"))
        out["voice_id"] = {"correct": v["correct"], "total": v["total"], "mean_margin": v["mean_margin"]}
    if (BE / "speed.json").exists():
        out["speed"] = json.loads((BE / "speed.json").read_text(encoding="utf-8"))["results"]
    if A.out:
        Path(A.out).write_text(json.dumps(out, indent=1), encoding="utf-8")
    o = out["overall"]
    print(f"ASR overall (n={o['n']}): parent mean {o['parent_mean']*100:.2f}% / median {o['parent_median']*100:.2f}% / capped {o['parent_capped']*100:.2f}% | "
          f"compact mean {o['compact_mean']*100:.2f}% / median {o['compact_median']*100:.2f}% / capped {o['compact_capped']*100:.2f}%")
    for k in ("E", "H"):
        s = out[k]; print(f"  {k} (n={s['n']}): parent mean {s['parent_mean']*100:.2f}% med {s['parent_median']*100:.2f}% | compact mean {s['compact_mean']*100:.2f}% med {s['compact_median']*100:.2f}%")
    if out["utmos"]["parent"] is not None:
        print(f"UTMOS: parent {out['utmos']['parent']:.3f} compact {out['utmos']['compact']:.3f}")
    if "voice_id" in out:
        print("voice ID:", out["voice_id"])
    print(f"\n{'voice':9s} {'ASR p mean/med':>15s} {'ASR c mean/med':>15s} {'UTMOS p/c':>11s} {'F0 p/c':>11s} {'dur':>6s} {'RMS':>6s} {'DTW':>6s}")
    for n in names:
        p = per[n]
        print(f"{n:9s} {p['cer_parent_mean']*100:6.1f}/{p['cer_parent_median']*100:5.1f}% {p['cer_compact_mean']*100:6.1f}/{p['cer_compact_median']*100:5.1f}% "
              f"{p['utmos_parent']:5.2f}/{p['utmos_compact']:5.2f} {p['f0_parent_hz']:5.1f}/{p['f0_compact_hz']:5.1f} {p['dur_ratio']:.3f} {p['rms_ratio']:.3f} {p['dtw_l1']:.3f}")
    if A.out: print("\nwrote", A.out)


if __name__ == "__main__":
    main()
