#!/usr/bin/env python3
"""Build the seed-pinned merged-vs-source evaluation set (8 sentences x 14 voices x 2).

Both the merged model and every source model get RandomNormalLike.seed=1234, and
fresh sessions are used per voice, so merged and source receive identical noise.
The 8 bit-exact voices then produce identical WAVs (max diff 0); the other 6 are
within 0.0031. Usage: python scripts/make_eval_set_pinned.py [output_dir]
"""
import json, os, sys, tempfile
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, soundfile as sf
from onnx import helper
HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from inference import MalayMV, SAMPLE_RATE, MAX_PHONEMES, G2P_OPTIONS, SENT_END
from ms_g2p import G2P, VOCAB, chunk
from ms_norm import normalize
ROOT=HERE
SOURCES=Path(os.environ.get("MALAY_SOURCES", ROOT/"sources"))
TEXTS=[
 "Selamat pagi, apa khabar? Saya mahu makan nasi lemak.",
 "Hari ini cuaca sangat panas, jadi kita pergi ke pantai.",
 "Boleh saya dapatkan tiket bas ke Kuala Lumpur?",
 "Dia bekerja di bank dan tinggal di Petaling Jaya.",
 "Terima kasih kerana membantu saya menyiapkan kerja rumah ini.",
 "Kanak-kanak itu bermain bola di padang.",
 "Kontrak sewa perlu ditandatangani sebelum hari Jumaat.",
 "Tolong save nombor ni dalam phone Dato. Kadar faedah tahunan ialah 1.8%.",
]
FOLDER={"elena":"kucing_elena","omar":"kucing_omar","gary":"kucing_gary","eda":"kucing_eda","gita":"kucing_gita","danial":"kucing_danial","arif":"kucing_arif","seri":"kucing_seri","michael":"kecil_m","yati":"kecil_y","yati_v05":"kecil_y5","nicole":"kecil_n","firdaus":"kecil_f","sean":"kecil_s"}
OUT=Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"bench_eval_pinned"
(OUT/"merged").mkdir(parents=True, exist_ok=True); (OUT/"source").mkdir(parents=True, exist_ok=True)
PIN=Path(tempfile.mkdtemp(prefix="malay_mv_pinned_"))
def pin(src,dst,seed=1234.0):
    m=onnx.load(str(src))
    for n in m.graph.node:
        if n.op_type in ("RandomNormalLike","RandomNormal"):
            for a in list(n.attribute):
                if a.name=="seed": n.attribute.remove(a)
            n.attribute.append(helper.make_attribute("seed", float(seed)))
    onnx.save(m,str(dst)); return str(dst)
pinned_merged=pin(ROOT/"model"/"paradee_malay_mv.onnx", PIN/"merged.onnx")
tts=MalayMV(model_dir=ROOT/"model", model_path=pinned_merged, threads=1)  # for voice list only
g2p=G2P(**G2P_OPTIONS)
def pieces(text):
    text=normalize(str(text)).strip(); out=[]
    for s in SENT_END.split(text):
        s=s.strip()
        if not s: continue
        ph=g2p(s).strip()
        if not any(c.isalpha() and c in VOCAB for c in ph): continue
        out.extend(chunk(ph, MAX_PHONEMES) if len(ph)>MAX_PHONEMES else [ph])
    return out
def synth_source(sess, text, pause=0.12):
    gap=np.zeros(int(round(pause*SAMPLE_RATE)), dtype=np.float32); chunks=[]
    for i,ph in enumerate(pieces(text)):
        ids=np.array([g2p.tokens(ph)], dtype=np.int64)
        y=sess.run(None, {"input_ids":ids,"speed":np.array([1.0],dtype=np.float32)})[0]
        if i: chunks.append(gap)
        chunks.append(np.asarray(y).reshape(-1).astype(np.float32))
    return np.concatenate(chunks) if chunks else np.zeros(0,dtype=np.float32)
so=ort.SessionOptions(); so.intra_op_num_threads=1; so.log_severity_level=3
manifest=[]
for v in tts.voices:
    name=v["name"]
    src=pin(SOURCES/FOLDER[name]/"model_quantized.onnx", PIN/f"src_{name}.onnx")
    # fresh sessions for both models per voice so the RNG starts from the same state
    tts_v=MalayMV(model_dir=ROOT/"model", model_path=pinned_merged, threads=1)
    sess=ort.InferenceSession(src, so, providers=["CPUExecutionProvider"])
    for ti,text in enumerate(TEXTS):
        a=tts_v.speak(text, voice=name); b=synth_source(sess, text)
        fa=OUT/"merged"/f"{name}_{ti:02d}.wav"; fb=OUT/"source"/f"{name}_{ti:02d}.wav"
        sf.write(str(fa), a, SAMPLE_RATE, subtype="PCM_16"); sf.write(str(fb), b, SAMPLE_RATE, subtype="PCM_16")
        manifest.append({"voice":name,"text_id":ti,"text":text,"merged":str(fa.relative_to(OUT)),"source":str(fb.relative_to(OUT)),
                         "dur_merged":round(len(a)/SAMPLE_RATE,3),"dur_source":round(len(b)/SAMPLE_RATE,3),
                         "maxdiff":round(float(np.abs(a[:min(len(a),len(b))]-b[:min(len(a),len(b))]).max()) if min(len(a),len(b)) else 0,6)})
    print("done", name, flush=True)
(OUT/"manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
print("wrote", len(manifest), "pairs; max maxdiff", max(m["maxdiff"] for m in manifest))
