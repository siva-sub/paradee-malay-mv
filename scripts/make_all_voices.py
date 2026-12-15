#!/usr/bin/env python3
"""Concatenate the same sentence across all 14 voices (0.35 s gaps) for quick audition."""
import json
from pathlib import Path
import numpy as np
import soundfile as sf

ROOT = Path(__file__).resolve().parent.parent
SAMPLES = ROOT / "samples"
voices = json.loads((ROOT / "model" / "voices.json").read_text(encoding="utf-8"))["voices"]
gap = np.zeros(int(0.35 * 24000), dtype=np.float32)
for i in (1, 2, 3):
    parts = []
    for j, v in enumerate(voices):
        y, sr = sf.read(str(SAMPLES / f"{v['name']}_{i:02d}.wav"))
        if j:
            parts.append(gap)
        parts.append(y.astype(np.float32))
    sf.write(str(SAMPLES / f"all_voices_{i:02d}.wav"), np.concatenate(parts), 24000, subtype="PCM_16")
    print("wrote", f"all_voices_{i:02d}.wav")
