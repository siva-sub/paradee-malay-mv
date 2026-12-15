#!/usr/bin/env python3
"""Generate listening samples for every voice (and a few tone presets)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from inference import MalayMV, SAMPLE_RATE  # noqa: E402

TEXTS = [
    "Selamat pagi, apa khabar? Saya mahu makan nasi lemak.",
    "Kontrak sewa perlu ditandatangani sebelum hari Jumaat. Sila pastikan kenderaan tuan dikunci dengan selamat.",
    "Tolong save nombor ni dalam phone Dato. Kadar faedah tahunan ialah 1.8%.",
]
EXPR = [
    ("elena", "gembira"), ("elena", "sedih"),
    ("seri", "gembira"), ("seri", "sedih"),
    ("omar", "marah"), ("arif", "tenang"),
]


def main():
    tts = MalayMV(threads=1)
    out = ROOT / "samples"
    out.mkdir(exist_ok=True)
    manifest = []
    for v in tts.voices:
        name = v["name"]
        for i, text in enumerate(TEXTS, 1):
            audio = tts.speak(text, voice=name)
            path = out / f"{name}_{i:02d}.wav"
            sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_16")
            manifest.append({
                "file": path.name, "voice": name, "text": text,
                "seconds": round(len(audio) / SAMPLE_RATE, 3),
                "rms": round(float(np.sqrt(np.mean(audio ** 2))), 4),
                "peak": round(float(np.max(np.abs(audio))), 3),
                "style": None,
            })
        print("samples", name)
    exdir = out / "expression"
    exdir.mkdir(exist_ok=True)
    expr_text = "Hari ini cuaca sangat panas, jadi kita pergi ke pantai."
    for voice, style in EXPR:
        audio = tts.speak(expr_text, voice=voice, style=style)
        path = exdir / f"{voice}_{style}.wav"
        sf.write(str(path), audio, SAMPLE_RATE, subtype="PCM_16")
        manifest.append({
            "file": f"expression/{path.name}", "voice": voice, "text": expr_text,
            "seconds": round(len(audio) / SAMPLE_RATE, 3),
            "rms": round(float(np.sqrt(np.mean(audio ** 2))), 4),
            "peak": round(float(np.max(np.abs(audio))), 3),
            "style": style,
        })
        print("expression", voice, style)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print("wrote", len(manifest), "samples")


if __name__ == "__main__":
    main()
