#!/usr/bin/env python3
"""Summary chart for compact vs parent: F0, DTW, median ASR CER, UTMOS."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
BE = ROOT / "compact" / "bench_eval"
OUT = ROOT / "compact" / "compare"
voices = json.loads((ROOT / "model" / "voices.json").read_text(encoding="utf-8"))["voices"]
meta = {v["name"]: v for v in voices}
man = json.loads((BE / "manifest.json").read_text(encoding="utf-8"))
res = json.loads((BE / "results.json").read_text(encoding="utf-8"))
names = list(man["per_voice"])
labels = [meta[n]["display"] for n in names]
x = np.arange(len(names))
P = "#4b78b8"; C = "#2e8b57"


def style(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dfe5ee", lw=0.8); ax.set_axisbelow(True)


def medians(key):
    out = []
    for n in names:
        rows = [c[key] for c in res["per_clip"] if c["voice"] == n]
        out.append(float(np.median(rows)))
    return np.array(out)


fig, axes = plt.subplots(2, 2, figsize=(13.5, 8.2), dpi=160)
# A F0
ax = axes[0, 0]; w = 0.38
f0p = np.array([man["per_voice"][n]["f0_parent_hz"] or np.nan for n in names])
f0c = np.array([man["per_voice"][n]["f0_compact_hz"] or np.nan for n in names])
ax.bar(x - w / 2, f0p, w, color=P, label="parent"); ax.bar(x + w / 2, f0c, w, color=C, label="compact")
ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8); ax.set_ylabel("median F0 (Hz)")
ax.set_title("A. Median F0 — parent vs compact", loc="left", fontsize=10.5); ax.legend(fontsize=8, frameon=False); style(ax)
# B DTW
ax = axes[0, 1]
d = np.array([man["per_voice"][n]["dtw_l1"] for n in names])
ax.bar(x, d, 0.72, color=C)
ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8); ax.set_ylabel("DTW log-mel L1")
ax.set_title("B. Distance to parent (lower = closer); parent voice ID 14/14", loc="left", fontsize=10.5); style(ax)
for xi, v in zip(x, d): ax.text(xi, v + 0.015, f"{v:.2f}", ha="center", va="bottom", fontsize=6.5, color="#1d4d33", rotation=90)
ax.set_ylim(0, 1.05)
# C median CER
ax = axes[1, 0]; w = 0.38
cp = medians("cer_parent"); cc = medians("cer_compact")
ax.bar(x - w / 2, cp * 100, w, color=P, label="parent"); ax.bar(x + w / 2, cc * 100, w, color=C, label="compact")
ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8); ax.set_ylabel("median CER (%)")
ax.set_title("C. Whisper large-v3 CER (median per voice; 24 held texts)", loc="left", fontsize=10.5); ax.legend(fontsize=8, frameon=False); style(ax)
# D UTMOS
ax = axes[1, 1]; w = 0.38
up = np.array([res["utmos"]["per_voice"][n]["parent"] for n in names]); uc = np.array([res["utmos"]["per_voice"][n]["compact"] for n in names])
ax.bar(x - w / 2, up, w, color=P, label="parent"); ax.bar(x + w / 2, uc, w, color=C, label="compact")
ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8); ax.set_ylabel("UTMOS (1–5)")
ax.set_title("D. UTMOS — parent vs compact", loc="left", fontsize=10.5); ax.legend(fontsize=8, frameon=False); style(ax)
ax.set_ylim(0, max(up.max(), uc.max()) * 1.15)
fig.suptitle("Compact 14-voice Paradee (8.49 MB int8) vs parent Suarify models — 24 held-out texts", fontsize=12, x=0.01, ha="left")
fig.tight_layout(rect=[0, 0, 1, 0.96])
OUT.mkdir(parents=True, exist_ok=True)
fig.savefig(OUT / "summary.png", bbox_inches="tight")
print("wrote", OUT / "summary.png")
