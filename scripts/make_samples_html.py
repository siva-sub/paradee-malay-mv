#!/usr/bin/env python3
"""Build samples/index.html — a local listening page for every voice."""
from __future__ import annotations

import html
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"


def main():
    manifest = json.loads((SAMPLES / "manifest.json").read_text(encoding="utf-8"))
    voices = json.loads((ROOT / "model" / "voices.json").read_text(encoding="utf-8"))["voices"]
    val = json.loads((ROOT / "bench" / "validation.json").read_text(encoding="utf-8"))["voices"] if (ROOT / "bench" / "validation.json").exists() else {}
    by_voice = {}
    for row in manifest:
        by_voice.setdefault(row["voice"], []).append(row)
    css = """
body{font-family:system-ui,-apple-system,Segoe UI,Roboto,sans-serif;max-width:1050px;margin:2rem auto;padding:0 1rem;color:#1d2430;background:#f6f8fb;line-height:1.45}
h1{font-size:1.6rem;margin-bottom:.2rem} .sub{color:#5b6675;margin-top:0}
.grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(310px,1fr));gap:1rem}
.card{background:#fff;border:1px solid #dce3ec;border-radius:10px;padding:1rem 1.1rem;box-shadow:0 1px 3px rgba(20,30,50,.05)}
.card h2{font-size:1.05rem;margin:0 0 .15rem} .meta{font-size:.8rem;color:#5b6675;margin:0 0 .5rem}
.badge{display:inline-block;font-size:.68rem;font-weight:600;padding:.12rem .45rem;border-radius:99px;background:#e8f0fe;color:#1b4f9c;margin-left:.35rem;vertical-align:middle}
.badge.kecil{background:#fdf0e3;color:#8a4a00}
.row{display:flex;align-items:center;gap:.5rem;margin:.35rem 0} .row label{font-size:.78rem;color:#5b6675;width:4.6rem;flex:none}
audio{width:100%;height:34px}
.small{font-size:.75rem;color:#5b6675} code{background:#eef2f7;padding:.05rem .3rem;border-radius:4px}
table{border-collapse:collapse;font-size:.82rem;width:100%;background:#fff} th,td{border:1px solid #dce3ec;padding:.35rem .5rem;text-align:left} th{background:#eef2f7}
.note{background:#fff7e6;border:1px solid #f0d48a;border-radius:8px;padding:.7rem .9rem;font-size:.85rem}
section{margin-top:2rem}
"""
    out = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Malay multi-voice TTS — listening samples</title>",
           f"<style>{css}</style></head><body>"]
    out.append("<h1>Malay multi-voice TTS — listening samples</h1>")
    out.append("<p class='sub'>14 voices in one 78 MB ONNX model (unofficial merge of Suarify Kucing TTS + Kecil TTS). "
               "Samples were synthesised by <code>inference.py</code> with default settings (speed 1.0, f0_scale 1.0, energy 1.0), 24 kHz mono.</p>")
    out.append("<div class='note'>These are 14 different source models, so their loudness and timbre vary by design. "
               "No loudness normalisation is applied. The neutral output matches each source base model. "
               "Click any clip to play; all files are also in this folder as WAV.<br><br>"
               "<b>Parent vs combined A/B:</b> <a href='compare/index.html'>open the side-by-side listening page</a> "
               "(same texts, parent Suarify model vs combined model, seed-pinned, with Play A → B buttons and difference charts).<br>"
               "<b>Compact 8.49 MB model vs parent:</b> <a href='../compact/compare/index.html'>open the compact A/B page</a> "
               "(one shared-weight 14-voice Paradee model; same texts, Play A → B, ASR/UTMOS metrics), or listen to "
               "<a href='compact/index.html'>compact-only samples</a>.</div>")
    out.append("<section><h2>All 14 voices in a row</h2><p class='sub'>The same sentence rendered by each voice in order: Elena, Omar, Gary, Eda, Gita, Danial, Arif, Seri, Michael, Yati, Yati v0.5, Nicole, Firdaus, Sean.</p>")
    for i, label in ((1, "Sentence 1"), (2, "Sentence 2"), (3, "Sentence 3")):
        f = f"all_voices_{i:02d}.wav"
        if (SAMPLES / f).exists():
            out.append(f"<div class='row'><label>{label}</label><audio controls preload='none' src='{f}'></audio></div>")
    out.append("</section>")
    out.append("<section><h2>Voice samples</h2><div class='grid'>")
    for v in voices:
        name = v["name"]
        rows = [r for r in by_voice.get(name, []) if r["style"] is None]
        fam = "Kucing TTS" if v["family"] == "Kucing TTS" else "Kecil TTS"
        cls = "" if v["family"] == "Kucing TTS" else " kecil"
        out.append("<div class='card'>")
        out.append(f"<h2>{html.escape(v['display'])} <span class='badge{cls}'>{fam}</span></h2>")
        out.append(f"<p class='meta'>{html.escape(v['gender'])} · {html.escape(v['description'])}<br>source: <code>{html.escape(v['source'])}</code> ({html.escape(v['license'])})</p>")
        for i, r in enumerate(rows, 1):
            out.append(f"<div class='row'><label>Sample {i}</label><audio controls preload='none' src='{html.escape(r['file'])}'></audio></div>")
        if rows:
            out.append(f"<p class='small'>{rows[0]['seconds']:.1f}–{max(x['seconds'] for x in rows):.1f} s · RMS {min(x['rms'] for x in rows):.3f}–{max(x['rms'] for x in rows):.3f}</p>")
        if name in val:
            out.append(f"<p class='small'>vs source base model (seed-pinned): max abs diff {val[name]['max_abs_diff']:.6f} · lengths {'match' if val[name]['lengths_match'] else 'differ'}</p>")
        out.append("</div>")
    out.append("</div></section>")
    expr = [r for r in manifest if r["style"]]
    if expr:
        out.append("<section><h2>Tone presets (f0_scale / energy / rate)</h2><p class='sub'>Suarify Kucing Space tone presets applied to this model. "
                   "They are simple multipliers; for Elena/Omar/Gary the source base has gain 1 while the Kucing expression exports used gain 2, so these clips are 6 dB quieter than the expression exports (double energy to match).</p><div class='grid'>")
        for r in expr:
            out.append("<div class='card'>")
            out.append(f"<h2>{html.escape(r['voice'])} · {html.escape(r['style'])}</h2>")
            out.append(f"<p class='meta'>{html.escape(r['text'])}</p>")
            out.append(f"<audio controls preload='none' src='{html.escape(r['file'])}'></audio>")
            out.append("</div>")
        out.append("</div></section>")
    out.append("<section><h2>Texts</h2><ol>")
    for t in sorted({r["text"] for r in manifest if r["style"] is None}):
        out.append(f"<li>{html.escape(t)}</li>")
    out.append("</ol></section>")
    out.append("<p class='small'>Synthetic speech — please disclose to listeners. Attribution and licences: see <code>NOTICE</code> and <code>licenses/</code>.</p>")
    out.append("</body></html>")
    (SAMPLES / "index.html").write_text("\n".join(out), encoding="utf-8")
    print("wrote", SAMPLES / "index.html")


if __name__ == "__main__":
    main()
