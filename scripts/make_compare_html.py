#!/usr/bin/env python3
"""Build samples/compare/index.html — audible parent-vs-combined A/B page."""
from __future__ import annotations

import html
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "samples" / "compare"


def fmt_md(v):
    if v == 0:
        return "0 (bit-exact)"
    if v < 0.0005:
        return f"{v:.6f}"
    return f"{v:.5f}"


def fmt_db(v):
    return "−∞ dB (identical)" if v is None else f"{v:.1f} dB"


def badge(verdict):
    cls = "exact" if verdict == "bit-exact" else ("near" if verdict == "near-identical" else "diff")
    label = {"bit-exact": "bit-exact", "near-identical": "near-identical", "differs": "differs"}[verdict]
    return f"<span class='badge {cls}'>{label}</span>"


def pair_block(a_src, b_src, label_a, label_b, m, extra_note=""):
    uid = re.sub(r"[^A-Za-z0-9]", "", a_src + b_src)
    aid, bid = f"a_{uid}", f"b_{uid}"
    md = fmt_md(m["max_abs_diff"])
    db = fmt_db(m.get("rel_rms_db"))
    verdict = m.get("verdict", "near-identical")
    dur = f"{m['dur_parent']:.2f} s" if abs(m["dur_parent"] - m.get("dur_combined", m["dur_parent"])) < 0.005 else f"{m['dur_parent']:.2f} / {m['dur_combined']:.2f} s"
    return f"""
<div class="pair">
  <div class="abgrid">
    <div class="side"><div class="lab">{html.escape(label_a)}</div>
      <audio id="{aid}" controls preload="none" src="{html.escape(a_src)}"></audio></div>
    <div class="side"><div class="lab">{html.escape(label_b)}</div>
      <audio id="{bid}" controls preload="none" src="{html.escape(b_src)}"></audio></div>
    <button class="abbtn" onclick="playAB('{aid}','{bid}')">▶ Play A → B</button>
  </div>
  <div class="metrics">{badge(verdict)} <b>max |A−B|</b> {md} &nbsp;·&nbsp; <b>RMS diff</b> {db} &nbsp;·&nbsp; <b>duration</b> {dur} {extra_note}</div>
</div>"""


CSS = """
:root{--ink:#1d2430;--mut:#5b6675;--line:#dce3ec;--bg:#f6f8fb;--card:#fff;--blue:#1b4f9c;--green:#1d6b42;--orange:#8a4a00}
*{box-sizing:border-box}
body{font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;max-width:1120px;margin:2rem auto;padding:0 1rem;color:var(--ink);background:var(--bg);line-height:1.45}
a{color:var(--blue)}
h1{font-size:1.55rem;margin:0 0 .25rem} h2{font-size:1.15rem;margin:2rem 0 .4rem} h3{font-size:1rem;margin:1rem 0 .3rem}
.sub{color:var(--mut);margin:.1rem 0 .8rem}
.note{background:#fff7e6;border:1px solid #f0d48a;border-radius:9px;padding:.8rem 1rem;font-size:.88rem;margin:1rem 0}
.note b{color:#6d4a00}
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
.badge{display:inline-block;font-size:.68rem;font-weight:600;padding:.1rem .45rem;border-radius:99px;margin-left:.25rem;vertical-align:middle}
.badge.exact{background:#e6f4ec;color:var(--green)} .badge.near{background:#fff1dc;color:var(--orange)} .badge.diff{background:#fde8e8;color:#9b1c1c}
.badge.kucing{background:#e8f0fe;color:var(--blue)} .badge.kecil{background:#fdf0e3;color:#7a4800}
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
section.overview img{max-width:100%;height:auto;border:1px solid var(--line);border-radius:10px;background:#fff;padding:.3rem}
.twoimg{display:grid;grid-template-columns:1fr;gap:.8rem}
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
document.addEventListener('play', e=>{
  document.querySelectorAll('audio').forEach(a=>{ if(a!==e.target) a.pause(); });
}, true);
"""


def main():
    man = json.loads((OUT / "manifest.json").read_text(encoding="utf-8"))
    meta = {v["name"]: v for v in json.loads((ROOT / "model" / "voices.json").read_text(encoding="utf-8"))["voices"]}
    texts = {t["id"]: t["text"] for t in man["texts"]}
    order = list(man["base"].keys())

    out = [f"<!doctype html><html lang='en'><head><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>",
           "<title>Parent vs combined — audible A/B (14 Malay voices)</title>",
           f"<style>{CSS}</style></head><body>"]
    out.append("<h1>Parent vs combined — audible A/B</h1>")
    out.append("<p class='sub'>Every voice on the same texts: <b>A = parent</b> (Suarify single-voice model) vs <b>B = combined</b> (this package's 14-voice ONNX). "
               "Both sides were rendered with <code>RandomNormalLike.seed=1234</code> pinned and a fresh session per pair, so the only difference is the model, not the random noise draw. "
               "The 8 bit-exact pairs are the same audio; the other 6 differ by ≤0.003 max absolute (≥59 dB below the signal RMS).</p>")
    out.append("<div class='chips'>"
               "<span class='chip g'>8 / 14 voices bit-exact (0)</span>"
               "<span class='chip o'>5 Kucing: max diff 0.0003–0.0030 (≥59 dB below RMS)</span>"
               "<span class='chip o'>Sean: max diff 0.000005 (−100 dB)</span>"
               "<span class='chip'>ASR: 111 / 112 transcripts identical</span>"
               "<span class='chip'>3 texts × 14 voices + 2 tone styles × 8 Kucing voices</span>"
               "</div>")
    out.append("<div class='note'><b>How to listen:</b> use the <b>▶ Play A → B</b> button in any row to hear the parent clip immediately followed by the combined clip; the two players also allow manual scrubbing and re-playing. "
               "All audio is 24 kHz mono, default settings (<code>speed=1.0</code>, <code>f0_scale=1.0</code>, <code>energy=1.0</code>) except the tone-preset section. "
               "If you render the models without pinning the seed, both draw independent noise and the waveforms differ randomly by ~0.1–0.4; that is stochasticity, not a merge difference — the ASR smoke test showed 56% transcript agreement unpinned vs 99.1% pinned. "
               "Bit-exact means sample-for-sample identical under the pinned seed.</div>")
    out.append("<nav class='toc'><b style='font-size:.78rem;margin-right:.2rem'>Jump:</b>" +
               "".join(f"<a href='#v-{n}'>{html.escape(meta[n]['display'])}</a>" for n in order) +
               "<a href='#expression'>Tone presets</a><a href='#allvoices'>All voices</a></nav>")

    # overview charts
    out.append("<section class='overview'><h2>Overview</h2>")
    out.append("<p class='sub'>Difference magnitudes across all 14 base voices (left: max absolute waveform difference; right: difference RMS relative to the parent signal). "
               "The 8 green voices are bit-identical; the orange voices are Eda, Gita, Danial, Arif, Seri (float-ordering in their BERT attention export) and Sean (float64 phase/reverse-noise export).</p>")
    out.append("<div class='twoimg'><img src='diff_summary.png' alt='Base-voice difference charts'>"
               "<img src='expr_diff_summary.png' alt='Expression-export difference charts'></div></section>")

    # all voices
    av = man["all_voices"].get("T2", {})
    if av:
        out.append("<section id='allvoices'><h2>All 14 voices in one clip (sentence T2)</h2>")
        out.append("<p class='sub'>Voices in order: Elena, Omar, Gary, Eda, Gita, Danial, Arif, Seri, Michael, Yati, Yati v0.5, Nicole, Firdaus, Sean. Each voice is a fresh pinned session; the 14 clips are concatenated with 0.35 s gaps.</p>")
        a_id, b_id = "allp", "allc"
        out.append("<div class='pair'><div class='abgrid'>"
                   f"<div class='side'><div class='lab'>A · Parent models (14 concatenated)</div><audio id='{a_id}' controls preload='none' src='{av['parent']}'></audio></div>"
                   f"<div class='side'><div class='lab'>B · Combined model (14 concatenated)</div><audio id='{b_id}' controls preload='none' src='{av['combined']}'></audio></div>"
                   f"<button class='abbtn' onclick=\"playAB('{a_id}','{b_id}')\">▶ Play A → B</button></div>"
                   "<div class='metrics'>The two clips contain the same 14 voices; 8 voices' segments are bit-identical, the other 6 differ at the ≤0.003 level described below.</div></div></section>")

    # base voices
    out.append("<section><h2>Neutral voices — A/B by voice and text</h2>")
    for name in order:
        v = meta[name]; b = man["base"][name]
        fam = "Kucing TTS" if v["family"] == "Kucing TTS" else "Kecil TTS"
        famcls = "" if v["family"] == "Kucing TTS" else " kecil"
        out.append(f"<details class='voice' id='v-{name}' open><summary>{html.escape(v['display'])}"
                   f"<span class='badge{famcls}'>{fam}</span>{badge(b['verdict'])}"
                   f"<span class='meta'>{html.escape(v['gender'])} · {html.escape(v['description'])}</span></summary><div class='body'>")
        worst = fmt_md(b["max_abs_diff"]) + ("" if b["worst_rel_rms_db"] is None else f" ({fmt_db(b['worst_rel_rms_db'])})")
        out.append(f"<p class='meta' style='margin:.2rem 0 .5rem'>A = parent <code>{html.escape(b['parent_repo'])}</code> · B = combined 14-voice model · "
                   f"worst across the 3 texts: max |A−B| {worst}</p>")
        for tid in ("T1", "T2", "T3"):
            m = b["texts"][tid]
            out.append("<div class='pair'>")
            out.append(f"<div class='ptext'><span class='tid'>{tid}</span>{html.escape(texts[tid])}</div>")
            out.append(pair_block(m["parent"], m["combined"], "A · Parent (Suarify base)", "B · Combined (14-voice model)", m))
            out.append("</div>")
        out.append("</div></details>")
    out.append("</section>")

    # expression styles
    out.append("<section id='expression'><h2>Tone presets — parent expression export vs combined + preset</h2>")
    out.append("<p class='sub'>Kucing expression exports were released as separate ONNX files (same trained weights + <code>f0_scale</code>/<code>energy</code> inputs + output gain 2.0). "
               "Here A is <code>Suarify/kucing-tts-&lt;voice&gt;-expression-0.2</code> with the Space preset, and B is the combined model with the same preset and its energy adjusted so the absolute gain matches (2 × preset energy ÷ base gain). "
               "Text: T2 (“Hari ini cuaca sangat panas, jadi kita pergi ke pantai.”). Differences are 0.5–17 × 10⁻⁴ max abs (0.00005–0.0017; worst-per-voice 0.00027–0.00173), i.e. ≥60.6 dB below the parent RMS.</p>")
    for name in man["expression"]:
        v = meta[name]; e = man["expression"][name]
        out.append(f"<details class='voice' id='e-{name}' open><summary>{html.escape(v['display'])} tone presets"
                   f"<span class='badge kucing'>Kucing TTS</span>{badge(e['verdict'])}<span class='meta'>A = expression export · B = combined + preset</span></summary><div class='body'>")
        worst = fmt_md(e["max_abs_diff"]) + ("" if e["worst_rel_rms_db"] is None else f" ({fmt_db(e['worst_rel_rms_db'])})")
        out.append(f"<p class='meta' style='margin:.2rem 0 .5rem'>parent <code>{html.escape(e['parent_repo'])}</code> · worst max |A−B| {worst}</p>")
        for style in ("gembira", "sedih"):
            m = e["styles"][style]
            p = m["preset"]
            note = f" &nbsp;·&nbsp; preset f0 ×{p['f0_scale']}, energy {p['exp_energy']} (B uses {p['combined_energy']}), rate ×{p['rate']}"
            out.append("<div class='pair'>")
            out.append(f"<div class='ptext'><span class='tid'>{html.escape(style)}</span>{html.escape(texts['T2'])}</div>")
            out.append(pair_block(m["parent"], m["combined"], f"A · Parent expression ({style})", f"B · Combined + {style}", m, note))
            out.append("</div>")
        out.append("</div></details>")
    out.append("</section>")

    out.append("<footer>Synthetic speech — please disclose to listeners. Parent models: Suarify Kucing TTS / Kecil TTS; see <a href='https://github.com/siva-sub/paradee-malay-mv/blob/main/NOTICE'>NOTICE</a> and <a href='https://github.com/siva-sub/paradee-malay-mv/tree/main/licenses'>licenses/</a>. "
               "Full model documentation: <a href='https://github.com/siva-sub/paradee-malay-mv/blob/main/PACKAGE_README.md'>README.md</a> · fidelity data: <a href='../../bench/validation.json'>bench/validation.json</a> · ASR: <a href='../../bench/whisper_results.json'>bench/whisper_results.json</a> · listening page: <a href='../index.html'>samples/index.html</a>.</footer>")
    out.append(f"<script>{JS}</script></body></html>")
    (OUT / "index.html").write_text("\n".join(out), encoding="utf-8")
    print("wrote", OUT / "index.html")


if __name__ == "__main__":
    main()
