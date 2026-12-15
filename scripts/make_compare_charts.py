#!/usr/bin/env python3
"""Charts for the parent-vs-combined A/B comparison."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "samples" / "compare"
voices = {v["name"]: v for v in json.loads((ROOT / "model" / "voices.json").read_text(encoding="utf-8"))["voices"]}


def style_ax(ax):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#dfe5ee", lw=0.8, zorder=0)
    ax.set_axisbelow(True)


def base_chart(m):
    names = list(m["base"])
    labels = [voices[n]["display"] for n in names]
    md = np.array([m["base"][n]["max_abs_diff"] for n in names])
    exact = md == 0
    rel = np.array([m["base"][n]["worst_rel_rms_db"] if m["base"][n]["worst_rel_rms_db"] is not None else -120.0 for n in names])
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), dpi=160)
    x = np.arange(len(names))

    ax = axes[0]
    heights = np.where(exact, 1e-7, md)
    colors = ["#2e8b57" if e else "#e08a00" for e in exact]
    ax.bar(x, heights, color=colors, width=0.72, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 5e-2)
    ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("max |parent − combined| (waveform, log)")
    ax.set_title("A. Max absolute waveform difference — base voices\n(seed-pinned; green = bit-exact 0, orange = near-identical)",
                 fontsize=10, loc="left")
    style_ax(ax)
    for xi, e, v in zip(x, exact, md):
        if e:
            ax.text(xi, 1.35e-7, "0", ha="center", va="bottom", fontsize=7.5, color="#1d6b42", rotation=90)
        else:
            ax.text(xi, v * 1.35, f"{v:.6f}" if v < 0.0005 else f"{v:.4f}", ha="center", va="bottom", fontsize=7, color="#7a4800", rotation=90)
    ax.axhline(0.003, color="#b33", lw=0.8, ls="--", zorder=2)
    ax.text(len(names) - 0.45, 0.0035, "0.003", ha="right", va="bottom", fontsize=7, color="#b33")

    ax = axes[1]
    ax.bar(x, rel, color=["#2e8b57" if e else "#e08a00" for e in exact], width=0.72, zorder=3)
    ax.set_ylim(-132, 0)
    ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("difference RMS relative to parent (dB)")
    ax.set_title("B. Relative RMS difference — base voices\n(over the 3 comparison texts; bit-exact = 0)", fontsize=10, loc="left")
    style_ax(ax)
    for xi, e, r in zip(x, exact, rel):
        txt = "bit-exact" if e else f"{r:.1f} dB"
        ax.text(xi, r - 3 if not e else -126, txt, ha="center", va="top" if not e else "bottom",
                fontsize=7, color="#1d6b42" if e else "#7a4800", rotation=90)
    fig.suptitle("Combined 14-voice model vs parent Suarify models — neutral (f0_scale = energy = 1.0)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT / "diff_summary.png", bbox_inches="tight")
    plt.close(fig)


def expr_chart(m):
    names = [n for n in m["expression"]]
    labels = [voices[n]["display"] for n in names]
    styles = ["gembira", "sedih"]
    md = {s: np.array([m["expression"][n]["styles"][s]["max_abs_diff"] for n in names]) for s in styles}
    rel = {s: np.array([m["expression"][n]["styles"][s]["rel_rms_db"] if m["expression"][n]["styles"][s]["rel_rms_db"] is not None else -120.0 for n in names]) for s in styles}
    x = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4), dpi=160)
    w = 0.38
    colors = {"gembira": "#d9822b", "sedih": "#4b78b8"}
    ax = axes[0]
    for j, s in enumerate(styles):
        ax.bar(x + (j - 0.5) * w, np.maximum(md[s], 1e-7), width=w, color=colors[s], label=s, zorder=3)
    ax.set_yscale("log")
    ax.set_ylim(1e-7, 1e-2)
    ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("max |parent − combined| (log)")
    ax.set_title("A. Expression exports: max absolute difference", fontsize=10.5, loc="left")
    ax.legend(fontsize=8, frameon=False)
    style_ax(ax)
    for j, s in enumerate(styles):
        for xi, v in zip(x, md[s]):
            ax.text(xi + (j - 0.5) * w, max(v, 1e-7) * 1.35, f"{v*1e4:.1f}", ha="center", va="bottom",
                    fontsize=6.5, color=colors[s], rotation=90)
    ax.text(0.01, 0.97, "labels ×10⁻⁴", transform=ax.transAxes, fontsize=7, color="#555", va="top")
    ax = axes[1]
    for j, s in enumerate(styles):
        ax.bar(x + (j - 0.5) * w, rel[s], width=w, color=colors[s], label=s, zorder=3)
    ax.set_ylim(-90, 0)
    ax.set_xticks(x, labels, rotation=45, ha="right", fontsize=8.5)
    ax.set_ylabel("difference RMS relative to parent (dB)")
    ax.set_title("B. Expression exports: relative RMS difference", fontsize=10.5, loc="left")
    style_ax(ax)
    for j, s in enumerate(styles):
        for xi, v in zip(x, rel[s]):
            ax.text(xi + (j - 0.5) * w, v - 2.5, f"{v:.0f}", ha="center", va="top", fontsize=6.5, color=colors[s], rotation=90)
    fig.suptitle("Kucing expression exports vs combined model with the same tone preset (gain-matched)",
                 fontsize=12, x=0.01, ha="left")
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT / "expr_diff_summary.png", bbox_inches="tight")
    plt.close(fig)


def main():
    m = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    base_chart(m)
    expr_chart(m)
    print("wrote", OUT / "diff_summary.png", OUT / "expr_diff_summary.png")


if __name__ == "__main__":
    main()
