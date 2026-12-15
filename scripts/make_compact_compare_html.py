#!/usr/bin/env python3
"""Build compact/compare/index.html — parent-vs-compact audible A/B page."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
BE = ROOT / "compact" / "bench_eval"
OUT = ROOT / "compact" / "compare"
CMP = BE / "compare"
VOICES = json.loads((ROOT / "model" / "voices.json").read_text(encoding="utf-8"))["voices"]
META = {v["name"]: v for v in VOICES}
ORDER = [v["name"] for v in VOICES]

CSS = """
:root{--ink:#1d2430;--mut:#5b6675;--line:#dce3ec;--bg:#f6f8fb;--card:#fff;--blue:#1b4f9c;--green:#1d6b42;--orange:#8a4a00}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;color:var(--ink);background:var(--bg);line-height:1.45}
a{color:var(--blue)}
h1{font-size:1.55rem;margin:0 0 .25rem} h2{font-size:1.15rem;margin:2rem 0 .4rem}
.sub{color:var(--mut);margin:.1rem 0 .8rem}
.note{background:#eef6ff;border:1px solid #b9d7f5;border-radius:9px;padding:.8rem 1rem;font-size:.88rem;margin:1rem 0}
.note.warn{background:#fff7e6;border-color:#f0d48a}
.chips{display:flex;flex-wrap:wrap;gap:.45rem;margin:.8rem 0}
.chip{font-size:.78rem;background:#e8f0fe;color:#173f80;border-radius:99px;padding:.22rem .65rem}
.chip.g{background:#e6f4ec;color:var(--green)} .chip.o{background:#fff1dc;color:var(--orange)}
nav.toc{display:flex;flex-wrap:wrap;gap:.35rem;margin:.8rem 0 1.2rem}
nav.toc a{font-size:.78rem;text-decoration:none;background:#fff;border:1px solid var(--line);border-radius:99px;padding:.2rem .6rem}
details.voice{background:var(--card);border:1px solid var(--line);border-radius:10px;margin:.7rem 0;box-shadow:0 1px 3px rgba(20,30,50,.04);overflow:hidden}
details.voice>summary{cursor:pointer;padding:.75rem 1rem;display:flex;align-items:center;gap:.55rem;flex-wrap:wrap;font-weight:600;list-style:none}
details.voice>summary::-webkit-details-marker{display:none}
details.voice>summary:before{content:"▸";color:var(--mut);font-size:.85rem;transition:transform .15s}
details.voice[open]>summary:before{transform:rotate(90deg)}
details.voice .body{padding:.1rem 1rem 1rem}
.meta{font-size:.8rem;color:var(--mut);font-weight:400;margin-left:.2rem}
.pair{border-top:1px solid #eef2f7;padding:.6rem 0 .35rem}
.ptext{font-size:.86rem;margin-bottom:.35rem} .ptext .tid{font-weight:700;color:var(--blue);margin-right:.35rem}
.abgrid{display:grid;grid-template-columns:1fr 1fr;gap:.6rem;align-items:end}
.side{min-width:0} .lab{font-size:.74rem;color:var(--mut);margin-bottom:.15rem}
audio{width:100%;height:36px}
.abbtn{grid-column:1 / -1;justify-self:start;background:#173f80;color:#fff;border:0;border-radius:7px;padding:.35rem .7rem;font-size:.8rem;cursor:pointer}
.abbtn:hover{background:#0f2f61}
.metrics{font-size:.75rem;color:var(--mut);margin-top:.35rem}
.metrics b{font-weight:600;color:#3c4858}
table{border-collapse:collapse;font-size:.8rem;width:100%;background:#fff} th,td{border:1px solid #dce3ec;padding:.3rem .45rem;text-align:right} th:first-child,td:first-child{text-align:left} th{background:#eef2f7}
section.overview img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:10px;background:#fff;padding:.3rem}
footer{font-size:.78rem;color:var(--mut);margin:2rem 0 1rem;border-top:1px solid var(--line);padding-top:.8rem}
@media(max-width:700px){.abgrid{grid-template-columns:1fr}}
"""

JS = """
function playAB(aId,bId){
  const a=document.getElementById(aId), b=document.getElementById(bId);
  document.querySelectorAll('audio').forEach(x=>{ if(x!==a && x!==b) x.pause(); });
  a.pause(); b.pause(); a.currentTime=0; b.currentTime=0;
  a.onended=()=>{ b.currentTime=0; b.play(); };
  a.play();
}
document.addEventListener('play', e=>{ document.querySelectorAll('audio').forEach(a=>{ if(a!==e.target) a.pause(); }); }, true);
"""


def fmt(v, n=3):
    return "—" if v is None else f"{v:.{n}f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    man = json.loads((BE / "manifest.json").read_text(encoding="utf-8"))
    ab = json.loads((BE / "ab.json").read_text(encoding="utf-8"))
    res = json.loads((BE / "results.json").read_text(encoding="utf-8")) if (BE / "results.json").exists() else {}
    pv = man["per_voice"]
    rv = res.get("per_voice", {})
    cer_stats = {}
    if res:
        for n in ORDER:
            rows = [c for c in res["per_clip"] if c["voice"] == n]
            cp = np.array([c["cer_parent"] for c in rows]); cc = np.array([c["cer_compact"] for c in rows])
            cer_stats[n] = {"mean_p": float(cp.mean()), "med_p": float(np.median(cp)), "mean_c": float(cc.mean()), "med_c": float(np.median(cc))}
        allp = np.array([c["cer_parent"] for c in res["per_clip"]]); allc = np.array([c["cer_compact"] for c in res["per_clip"]])
        overall = {"mean_p": float(allp.mean()), "med_p": float(np.median(allp)), "cap_p": float(np.minimum(allp, 1).mean()),
                   "mean_c": float(allc.mean()), "med_c": float(np.median(allc)), "cap_c": float(np.minimum(allc, 1).mean())}
    else:
        overall = {}
    # all-voices T2 clips
    for side in ("parent", "compact"):
        parts = []
        for j, n in enumerate(ORDER):
            y, _ = sf.read(str(CMP / f"{n}_T2_{side}.wav"))
            if j:
                parts.append(np.zeros(int(0.35 * 24000), dtype=np.float32))
            parts.append(y.astype(np.float32))
        sf.write(str(CMP / f"all_voices_T2_{side}.wav"), np.concatenate(parts), 24000, subtype="PCM_16")
    out = ["<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
           "<title>Compact 14-voice model vs parent — audible A/B</title>", f"<style>{CSS}</style></head><body>"]
    out.append("<h1>Compact 14-voice model vs parent — audible A/B</h1>")
    out.append("<p class='sub'><b>A = parent</b> (Suarify single-voice base model) · <b>B = compact</b> (this package's 8.49 MB int8 14-voice model). "
               "Same texts, same G2P/chunking, <code>RandomNormalLike.seed=1234</code> pinned in both so the comparison is reproducible. "
               "The compact model is <b>retrained/distilled</b>, not a weight merge, so A and B are not expected to be bit-identical: listen for intelligibility, voice identity, timing and timbre.</p>")
    chips = ["<span class='chip g'>8.49 MB int8 · 14 voices · 8M params</span>",
             "<span class='chip'>same 14 voice names/order as the merged model</span>",
             "<span class='chip'>F0 medians within a few Hz of parent</span>",
             "<span class='chip'>duration ratio 0.98–0.99</span>",
             "<span class='chip g'>voice ID by DTW: 14 / 14 correct (mean margin 0.32)</span>"]
    if res:
        chips.append(f"<span class='chip'>Whisper median CER {overall['med_c']*100:.1f}% vs parent {overall['med_p']*100:.1f}%</span>")
        chips.append(f"<span class='chip'>Whisper mean CER {overall['mean_c']*100:.1f}% vs parent {overall['mean_p']*100:.1f}% (one parent outlier)</span>")
        if "utmos" in res:
            chips.append(f"<span class='chip'>UTMOS {res['utmos']['compact']:.2f} vs parent {res['utmos']['parent']:.2f}</span>")
    out.append("<div class='chips'>" + "".join(chips) + "</div>")
    out.append("<div class='note'><b>How to listen:</b> press <b>▶ Play A → B</b> in any row to hear the parent clip immediately followed by the compact clip. "
               "The compact model has no <code>f0_scale</code>/<code>energy</code> inputs (unlike the merged model), so there is no tone-preset section here. "
               "A doesn't have to match sample-for-sample; the compact model should sound like the same voice reading the same sentence. "
               "Metrics below are from <code>bench_eval</code> (24 texts × 14 voices: 8 eval sentences + 16 held-out corpus sentences); per-voice DTW/F0/RMS/duration use all 24, ASR/UTMOS use the same 24 when present.</div>")
    out.append("<nav class='toc'><b style='font-size:.78rem;margin-right:.2rem'>Jump:</b>" +
               "".join(f"<a href='#v-{n}'>{html.escape(META[n]['display'])}</a>" for n in ORDER) +
               "<a href='#table'>Metrics table</a></nav>")
    if (OUT / "summary.png").exists():
        out.append("<section class='overview'><h2>Overview</h2>"
                   "<p class='sub'>Per-voice comparison over 24 held-out texts. F0: median over voiced frames. DTW: log-mel distance between compact and parent (lower = closer; the same matrix identifies each compact voice as its own parent 14/14). "
                   "ASR: Whisper large-v3 CER (lower better). UTMOS: naturalness predictor, 1–5 (higher better).</p>"
                   "<img src='summary.png' alt='Compact vs parent summary'></section>")
    out.append("<section><h2>All 14 compact voices in a row</h2><p class='sub'>Sentence T2 (“Hari ini cuaca sangat panas, jadi kita pergi ke pantai.”), voices in order Elena → Sean.</p>")
    for side, lab in (("parent", "A · Parent models (14)"), ("compact", "B · Compact model (14)")):
        out.append(f"<div class='row'><div class='lab'>{lab}</div><audio controls preload='none' src='../bench_eval/compare/all_voices_T2_{side}.wav'></audio></div>")
    out.append("<div class='row'><button class='abbtn' onclick=\"playAB('allp','allc')\">▶ Play A → B</button></div>")
    out.append("<audio id='allp' preload='none' src='../bench_eval/compare/all_voices_T2_parent.wav' style='display:none'></audio>"
               "<audio id='allc' preload='none' src='../bench_eval/compare/all_voices_T2_compact.wav' style='display:none'></audio></section>")
    out.append("<section><h2>Voice-by-voice A/B</h2>")
    for i, n in enumerate(ORDER):
        v = META[n]; m = pv[n]; r = rv.get(n, {})
        f0p = m.get("f0_parent_hz"); f0c = m.get("f0_compact_hz")
        extra = ""
        cs = cer_stats.get(n)
        if cs:
            extra += f" · ASR parent mean/med {cs['mean_p']*100:.1f}/{cs['med_p']*100:.1f}% · compact {cs['mean_c']*100:.1f}/{cs['med_c']*100:.1f}%"
        ut = res.get("utmos", {}).get("per_voice", {}).get(n) if "utmos" in res else None
        if ut:
            extra += f" · UTMOS parent {ut['parent']:.2f} / compact {ut['compact']:.2f}"
        out.append(f"<details class='voice' id='v-{n}' open><summary>{html.escape(v['display'])}"
                   f"<span class='meta'>{html.escape(v['gender'])} · {html.escape(v['description'])}</span></summary><div class='body'>")
        out.append(f"<p class='meta' style='margin:.2rem 0 .5rem'>parent <code>{html.escape(v['source'])}</code> · DTW {fmt(m.get('dtw_l1'))} · "
                   f"F0 parent {fmt(f0p,1)} Hz / compact {fmt(f0c,1)} Hz · duration ratio {fmt(m.get('dur_ratio'))} · RMS ratio {fmt(m.get('rms_ratio'))}{extra}</p>")
        for t in ab["texts"]:
            lab = t["id"]
            a_id = f"{n}_{lab}_a"; b_id = f"{n}_{lab}_b"
            out.append("<div class='pair'>")
            out.append(f"<div class='ptext'><span class='tid'>{lab}</span>{html.escape(t['text'])}</div>")
            out.append("<div class='abgrid'>"
                       f"<div class='side'><div class='lab'>A · Parent (Suarify base)</div><audio id='{a_id}' controls preload='none' src='../bench_eval/compare/{n}_{lab}_parent.wav'></audio></div>"
                       f"<div class='side'><div class='lab'>B · Compact (8.49 MB, 14 voices)</div><audio id='{b_id}' controls preload='none' src='../bench_eval/compare/{n}_{lab}_compact.wav'></audio></div>"
                       f"<button class='abbtn' onclick=\"playAB('{a_id}','{b_id}')\">▶ Play A → B</button></div>")
            out.append("</div>")
        out.append("</div></details>")
    out.append("</section>")
    # metrics table
    out.append("<section id='table'><h2>Metrics table (24 texts × 14 voices)</h2>")
    out.append("<table><tr><th>voice</th><th>DTW vs parent</th><th>F0 parent Hz</th><th>F0 compact Hz</th><th>dur ratio</th><th>RMS ratio</th>"
               + ("<th>CER parent mean / med.</th><th>CER compact mean / med.</th>" if res else "") + ("<th>UTMOS parent</th><th>UTMOS compact</th>" if "utmos" in res else "") + "</tr>")
    for n in ORDER:
        m = pv[n]; r = rv.get(n, {}); ut = res.get("utmos", {}).get("per_voice", {}).get(n) if "utmos" in res else None
        row = [f"<td>{html.escape(META[n]['display'])}</td>", f"<td>{fmt(m.get('dtw_l1'))}</td>", f"<td>{fmt(m.get('f0_parent_hz'),1)}</td>", f"<td>{fmt(m.get('f0_compact_hz'),1)}</td>",
               f"<td>{fmt(m.get('dur_ratio'))}</td>", f"<td>{fmt(m.get('rms_ratio'))}</td>"]
        if res:
            cs = cer_stats[n]
            row += [f"<td>{cs['mean_p']*100:.1f}% / {cs['med_p']*100:.1f}%</td>", f"<td>{cs['mean_c']*100:.1f}% / {cs['med_c']*100:.1f}%</td>"]
        if "utmos" in res:
            row += [f"<td>{ut['parent']:.2f}</td>", f"<td>{ut['compact']:.2f}</td>"]
        out.append("<tr>" + "".join(row) + "</tr>")
    out.append("</table>")
    if res:
        out.append(f"<p class='sub'>Overall Whisper CER (24 held texts): <b>median {overall['med_c']*100:.1f}% compact vs {overall['med_p']*100:.1f}% parent</b>; "
                   f"mean {overall['mean_c']*100:.1f}% vs {overall['mean_p']*100:.1f}% (parent mean is inflated by one Gary clip where Whisper repeated a phrase; capped at 100%: "
                   f"{overall['cap_c']*100:.1f}% vs {overall['cap_p']*100:.1f}%). "
                   + (f"UTMOS: compact {res['utmos']['compact']:.2f} vs parent {res['utmos']['parent']:.2f}. " if "utmos" in res else "") +
                   "Per-voice numbers on 24 texts are noisy; listen to the A/B clips for the final judgement.</p>")
    out.append("</section>")
    out.append("<footer>Synthetic speech — please disclose to listeners. Parent models: Suarify Kucing TTS / Kecil TTS; compact model trained by this project (Paradee-1.3 init + Tatoeba/Wikipedia/template text + teacher shards). "
               "Compact-only samples: <a href='../../samples/compact/index.html'>samples/compact</a>. See <a href='https://github.com/siva-sub/paradee-malay-mv/blob/main/compact/README.md'>compact/README.md</a>, <a href='https://github.com/siva-sub/paradee-malay-mv/blob/main/PACKAGE_README.md'>main README</a>, <a href='https://github.com/siva-sub/paradee-malay-mv/blob/main/NOTICE'>NOTICE</a> and <a href='https://github.com/siva-sub/paradee-malay-mv/tree/main/licenses'>licenses/</a>.</footer>")
    out.append(f"<script>{JS}</script></body></html>")
    (OUT / "index.html").write_text("\n".join(out), encoding="utf-8")
    print("wrote", OUT / "index.html")


if __name__ == "__main__":
    main()
