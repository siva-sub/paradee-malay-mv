#!/usr/bin/env python3
"""Download the 14 source ONNX files needed by build_malay_mv.py into ../sources/.

The mapping (folder name -> HF repo file) matches the `VOICES` table in
build_malay_mv.py and the canonical graph (Yati v0.5.0). All files are int8
`onnx/model_quantized.onnx` from the Suarify base repos listed below.
"""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCES = ROOT / "sources"

KUCING_VOICES = ["elena", "omar", "gary", "eda", "gita", "danial", "arif", "seri"]
EXPR_REPOS = {f"exp_{v}": f"Suarify/kucing-tts-{v}-expression-0.2" for v in KUCING_VOICES}

REPOS = {
    "kucing_elena": "Suarify/kucing-tts-elena-0.2",
    "kucing_omar": "Suarify/kucing-tts-omar-0.2",
    "kucing_gary": "Suarify/kucing-tts-gary-0.2",
    "kucing_eda": "Suarify/kucing-tts-eda-0.2",
    "kucing_gita": "Suarify/kucing-tts-gita-0.2",
    "kucing_danial": "Suarify/kucing-tts-danial-0.2",
    "kucing_arif": "Suarify/kucing-tts-arif-0.2",
    "kucing_seri": "Suarify/kucing-tts-seri-0.2",
    "kecil_m": "Suarify/kecil-tts-michael-v0.3.1",
    "kecil_y": "Suarify/kecil-tts-yati-v0.4.1",
    "kecil_y5": "Suarify/kecil-tts-yati-v0.5.0",
    "kecil_n": "Suarify/kecil-tts-nicole-v0.2",
    "kecil_f": "Suarify/kecil-tts-firdaus-v0.1",
    "kecil_s": "Suarify/kecil-tts-sean-v0.1",
}


def main():
    from huggingface_hub import hf_hub_download

    jobs = list(REPOS.items())
    if "--expression" in sys.argv:
        jobs += [(folder, repo) for folder, repo in EXPR_REPOS.items()]
        out_root = ROOT / "sources_expression"
    else:
        out_root = SOURCES
    for folder, repo in jobs:
        dst_dir = out_root / folder
        dst_dir.mkdir(parents=True, exist_ok=True)
        dst = dst_dir / "model_quantized.onnx"
        if dst.exists() and dst.stat().st_size > 1_000_000:
            print("ok", folder)
            continue
        src = hf_hub_download(repo, "onnx/model_quantized.onnx")
        dst.write_bytes(Path(src).read_bytes())
        print("downloaded", folder, "<-", repo, f"{dst.stat().st_size/1e6:.2f} MB", flush=True)
    print("sources ready in", out_root)


if __name__ == "__main__":
    sys.exit(main())
