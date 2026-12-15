#!/usr/bin/env python3
"""Bundle compact-model listening samples (from the A/B eval) under samples/compact/."""
from __future__ import annotations

import html
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "compact" / "bench_eval" / "compare"
OUT = ROOT / "samples" / "compact"
VOICES = json.loads((ROOT / "model" / "voices.json").read_text(encoding="utf-8"))["voices"]
TEXTS = {
    "T1": "Selamat pagi, apa khabar? Saya mahu makan nasi lemak.",
    "T2": "Hari ini cuaca sangat panas, jadi kita pergi ke pantai.",
    "T3": "Kontrak sewa perlu ditandatangani sebelum hari Jumaat.",
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    files = []
    for v in VOICES:
        n = v["name"]
        for i, tid in enumerate(("T1", "T2", "T3"), 1):
            src = SRC / f"{n}_{tid}_compact.wav"
            dst = OUT / f"{n}_{i:02d}.wav"
            shutil.copy2(src, dst)
            y, sr = sf.read(str(dst))
            files.append({"voice": n, "text_id": tid, "file": dst.name, "seconds": round(len(y) / sr, 3),
                          "rms": round(float(np.sqrt(np.mean(y ** 2))), 4), "peak": round(float(np.max(np.abs(y))), 3)})
        print("sample", n, flush=True)
    shutil.copy2(SRC / "all_voices_T2_compact.wav", OUT / "all_voices_T2.wav")
    (OUT / "manifest.json").write_text(json.dumps({"model": "compact/paradee_int8.onnx", "texts": TEXTS,
                                                   "note": "seed-pinned compact renders; parent audio + A/B pairs are in compact/bench_eval/compare/",
                                                   "files": files}, ensure_ascii=False, indent=1), encoding="utf-8")
    # HTML page
    css = """
body{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;max-width:1050px;margin:2rem auto;padding:0 1rem;color:#1d2430;background:#f6f8fb;line-height:1.45}
a{color:#1b4f9c} h1{font-size:1.55rem;margin-bottom:.2rem} .sub{color:#5b6675;margin-top:0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:1rem}
.card{background:#fff;border:1px solid #dce3ec;border-radius:10px;padding:1rem 1.1rem;box-shadow:0 1px 3px rgba(20,30,50,.05)}
.card h2{font-size:1.05rem;margin:0 0 .15rem} .meta{font-size:.8rem;color:#5b6675;margin:0 0 .5rem}
.row{display:flex;align-items:center;gap:.5rem;margin:.35rem 0} .row label{font-size:.78rem;color:#5b6675;width:4.6rem;flex:none}
audio{width:100%;height:34px} .small{font-size:.75rem;color:#5b6675}
.note{background:#eef6ff;border:1px solid #b9d7f5;border-radius:8px;padding:.7rem .9rem;font-size:.85rem;margin:1rem 0}
"""
    h = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Compact 14-voice model — listening samples</title>",
         f"<style>{css}</style></head><body>",
         "<h1>Compact 14-voice model — listening samples</h1>",
         "<p class='sub'>8.49 MB int8 shared-weight Paradee-8M model covering all 14 Malay voices (same voice names/order as the merged 78 MB model). "
         "Each card has 3 samples; the same sentence spoken by the parent Suarify model is on the <a href='../../compact/compare/index.html'>parent-vs-compact A/B page</a>.</p>",
         "<div class='note'>Samples were rendered by the compact ONNX model with <code>RandomNormalLike.seed=1234</code> pinned and a fresh session per clip; "
         "they are the compact side of the A/B pairs. No <code>f0_scale</code>/<code>energy</code>/tone presets in this model — use the merged model for those. "
         "See <a href='https://github.com/siva-sub/paradee-malay-mv/blob/main/compact/README.md'>compact/README.md</a> for metrics and limitations.</div>",
         "<div class='row'><label>All 14</label><audio controls preload='none' src='all_voices_T2.wav'></audio></div>",
         "<p class='small'>All 14 compact voices in order (Elena → Sean), sentence T2.</p>",
         "<div class='grid'>"]
    for v in VOICES:
        n = v["name"]; rows = [f for f in files if f["voice"] == n]
        h.append("<div class='card'>")
        h.append(f"<h2>{html.escape(v['display'])}</h2><p class='meta'>{html.escape(v['gender'])} · {html.escape(v['description'])}</p>")
        for i, (tid, r) in enumerate(zip(("T1", "T2", "T3"), rows), 1):
            h.append(f"<div class='row'><label>Sample {i}</label><audio controls preload='none' src='{r['file']}'></audio></div>")
        h.append(f"<p class='small'>{min(r['seconds'] for r in rows):.1f}–{max(r['seconds'] for r in rows):.1f} s · RMS {min(r['rms'] for r in rows):.3f}–{max(r['rms'] for r in rows):.3f}</p>")
        h.append("</div>")
    h.append("</div>")
    h.append("<p class='small'>Synthetic speech — please disclose to listeners. Text prompts: T1 “Selamat pagi, apa khabar? Saya mahu makan nasi lemak.”; T2 “Hari ini cuaca sangat panas, jadi kita pergi ke pantai.”; T3 “Kontrak sewa perlu ditandatangani sebelum hari Jumaat.” · "
             "<a href='https://github.com/siva-sub/paradee-malay-mv/blob/main/compact/README.md'>compact model card</a> · <a href='../index.html'>merged-model samples</a> · <a href='https://github.com/siva-sub/paradee-malay-mv/blob/main/NOTICE'>NOTICE</a></p>")
    h.append("</body></html>")
    (OUT / "index.html").write_text("\n".join(h), encoding="utf-8")
    print("wrote", OUT, "manifest + index.html")


if __name__ == "__main__":
    main()
