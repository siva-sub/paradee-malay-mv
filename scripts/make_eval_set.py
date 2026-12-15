#!/usr/bin/env python3
"""Build the merged-vs-source evaluation set (8 sentences x 14 voices x 2).

Usage: python scripts/make_eval_set.py [output_dir]
Writes wavs and manifest.json; upload output_dir to the Modal volume for the
Whisper benchmark (scripts/modal_malay_asr_eval.py).
"""
import json, sys, re
from pathlib import Path
import numpy as np, onnxruntime as ort, soundfile as sf

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE))
from inference import MalayMV, SAMPLE_RATE, MAX_PHONEMES, G2P_OPTIONS, SENT_END
from ms_g2p import G2P, VOCAB, chunk
from ms_norm import normalize

ROOT = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "bench_eval"
(ROOT / "merged").mkdir(parents=True, exist_ok=True); (ROOT / "source").mkdir(parents=True, exist_ok=True)
SOURCES = Path(__import__("os").environ.get("MALAY_SOURCES", HERE / "sources"))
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
tts=MalayMV(threads=1)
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
def synth_source(sess, text, speed=1.0, pause=0.12):
    gap=np.zeros(int(round(pause*SAMPLE_RATE)), dtype=np.float32); chunks=[]
    for i,ph in enumerate(pieces(text)):
        ids=np.array([g2p.tokens(ph)], dtype=np.int64)
        y=sess.run(None, {"input_ids":ids,"speed":np.array([speed],dtype=np.float32)})[0]
        if i: chunks.append(gap)
        chunks.append(np.asarray(y).reshape(-1).astype(np.float32))
    return np.concatenate(chunks) if chunks else np.zeros(0,dtype=np.float32)
so=ort.SessionOptions(); so.intra_op_num_threads=1; so.log_severity_level=3
manifest=[]
for v in tts.voices:
    name=v["name"]
    sess=ort.InferenceSession(str(SOURCES / FOLDER[name] / "model_quantized.onnx"), so, providers=["CPUExecutionProvider"])
    for ti,text in enumerate(TEXTS):
        a=tts.speak(text, voice=name)
        b=synth_source(sess, text)
        fa=ROOT/"merged"/f"{name}_{ti:02d}.wav"; fb=ROOT/"source"/f"{name}_{ti:02d}.wav"
        sf.write(str(fa), a, SAMPLE_RATE, subtype="PCM_16"); sf.write(str(fb), b, SAMPLE_RATE, subtype="PCM_16")
        manifest.append({"voice":name,"text_id":ti,"text":text,
                         "merged":str(fa.relative_to(ROOT)),"source":str(fb.relative_to(ROOT)),
                         "dur_merged":round(len(a)/SAMPLE_RATE,3),"dur_source":round(len(b)/SAMPLE_RATE,3),
                         "maxdiff":round(float(np.abs(a[:min(len(a),len(b))]-b[:min(len(a),len(b))]).max()) if min(len(a),len(b)) else 0,6)})
    print("done", name, flush=True)
(ROOT/"manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
print("wrote", len(manifest), "pairs")
