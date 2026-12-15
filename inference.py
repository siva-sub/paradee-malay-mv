#!/usr/bin/env python3
"""Malay multi-voice TTS — 14 voices in one Paradee-8M ONNX model.

Models, code and data credits: see NOTICE. Output is synthetic speech; please
disclose that to listeners.

Quick use:
    from inference import MalayMV
    tts = MalayMV()                       # finds model/ next to this file
    audio = tts.speak("Selamat pagi, apa khabar?", voice="elena")
    # audio: float32 numpy array, 24 kHz mono

    tts.speak(text, voice="omar", speed=1.0, f0_scale=1.0, energy=1.0)
    tts.speak(text, voice="seri", style="gembira")   # optional tone presets

CLI:
    python inference.py --list-voices
    python inference.py --text "Selamat pagi." --voice elena --out elena.wav
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
G2P_DIR = HERE / "g2p"
if str(G2P_DIR) not in sys.path:
    sys.path.insert(0, str(G2P_DIR))

from ms_g2p import G2P, VOCAB, chunk  # noqa: E402
from ms_norm import normalize  # noqa: E402

SAMPLE_RATE = 24000
MAX_PHONEMES = 400        # trained on single sentences of at most 400 phonemes
PAUSE_SECONDS = 0.12      # silence inserted between sentence pieces
G2P_OPTIONS = dict(stress=False, r="r", diph="glide", final_a="a")
SENT_END = re.compile(r"(?<=[.!?…])\s+|\n+")

# Tone presets from Suarify's Kucing Space (f0_scale, energy, speed/rate).
# They were tuned on the Kucing expression exports; on this model they are
# simply multipliers on F0, output amplitude and rate.
TONE_PRESETS = {
    "sedih": (0.80, 0.72, 0.90),
    "gembira": (1.16, 1.18, 1.07),
    "marah": (0.94, 1.30, 1.05),
    "takut": (1.22, 0.82, 1.04),
    "terkejut": (1.28, 1.25, 1.08),
    "tenang": (0.92, 0.85, 0.88),
    "keliru": (1.10, 0.82, 0.96),
    "bingung": (1.10, 0.82, 0.96),
    "kecewa": (0.84, 0.65, 0.88),
    "penat": (0.86, 0.70, 0.84),
}


def _find_model_dir(model_dir: str | Path | None) -> Path:
    if model_dir is not None:
        return Path(model_dir)
    env = os.environ.get("MALAY_MV_MODEL_DIR")
    if env:
        return Path(env)
    local = HERE / "model"
    if (local / "paradee_malay_mv.onnx").exists():
        return local
    return local


class MalayMV:
    """One ONNX session, 14 voices. Works for both the merged model and the compact model.

    voices.json lists the voice names, sources and licenses. Voice names:
    elena, omar, gary, eda, gita, danial, arif, seri (Kucing TTS);
    michael, yati, yati_v05, nicole, firdaus, sean (Kecil TTS).

    The merged model accepts f0_scale/energy (and tone presets); the compact
    model exposes only input_ids/speed/voice, so the tone arguments are rejected
    there. Merged model file: paradee_malay_mv.onnx; compact: paradee_int8.onnx.
    """

    def __init__(self, model_dir: str | Path | None = None, model_path: str | Path | None = None,
                 threads: int = 1):
        import onnxruntime as ort

        mdir = _find_model_dir(model_dir)
        self.model_dir = mdir
        if model_path:
            self.model_path = Path(model_path)
        else:
            cand = mdir / "paradee_malay_mv.onnx"
            if not cand.exists():
                for nm in ("paradee_int8.onnx", "paradee.onnx"):
                    if (mdir / nm).exists():
                        cand = mdir / nm; break
            self.model_path = cand
        meta_path = mdir / "voices.json"
        if meta_path.exists():
            self.meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.voices = self.meta["voices"]
        else:
            self.meta = {}
            self.voices = []
        self._index = {v["name"]: v["index"] for v in self.voices}
        so = ort.SessionOptions()
        so.intra_op_num_threads = int(threads)
        so.inter_op_num_threads = 1
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(self.model_path), so, providers=["CPUExecutionProvider"])
        self.g2p = G2P(**G2P_OPTIONS)
        self._input_names = {i.name for i in self.session.get_inputs()}
        self.has_controls = {"f0_scale", "energy"}.issubset(self._input_names)

    # ------------------------------------------------------------------ voices
    def voice_index(self, voice: str | int) -> int:
        if isinstance(voice, (int, np.integer)):
            idx = int(voice)
        else:
            key = str(voice).strip().lower()
            if key not in self._index:
                raise ValueError(f"unknown voice {voice!r}; choose from {list(self._index)}")
            idx = self._index[key]
        if not 0 <= idx < max(1, len(self.voices)):
            raise ValueError(f"voice index {idx} out of range 0..{len(self.voices) - 1}")
        return idx

    def list_voices(self):
        return [dict(v) for v in self.voices]

    # ------------------------------------------------------------------ text
    def phonemize(self, text: str) -> list[str]:
        """Normalise, split into sentences and return phoneme pieces (<=400 symbols)."""
        text = normalize(str(text)).strip()
        if not text:
            return []
        out = []
        for sentence in SENT_END.split(text):
            sentence = sentence.strip()
            if not sentence:
                continue
            ph = self.g2p(sentence).strip()
            if not any(c.isalpha() and c in VOCAB for c in ph):
                continue
            if len(ph) > MAX_PHONEMES:
                out.extend(chunk(ph, MAX_PHONEMES))
            else:
                out.append(ph)
        return out

    # ------------------------------------------------------------------ synth
    def speak(self, text: str, voice: str | int = "elena", speed: float = 1.0,
              f0_scale: float = 1.0, energy: float = 1.0, style: str | None = None,
              pause: float = PAUSE_SECONDS) -> np.ndarray:
        """Synthesise text; returns float32 mono audio at 24 kHz.

        f0_scale multiplies voiced F0 (pitch); energy multiplies output amplitude;
        speed controls rate (as in Suarify's models). style applies a tone preset
        from TONE_PRESETS on top of the given values.
        """
        speed = float(speed)
        f0_scale = float(f0_scale)
        energy = float(energy)
        if style and not self.has_controls:
            raise ValueError("tone presets need f0_scale/energy inputs, which this compact model does not have")
        if (f0_scale != 1.0 or energy != 1.0) and not self.has_controls:
            raise ValueError("f0_scale/energy controls are available in the merged model, not in the compact model")
        if style:
            key = style.strip().lower()
            if key not in TONE_PRESETS:
                raise ValueError(f"unknown style {style!r}; choose from {sorted(TONE_PRESETS)}")
            f, e, rate = TONE_PRESETS[key]
            f0_scale *= f
            energy *= e
            speed *= rate
        vi = self.voice_index(voice)
        pieces = self.phonemize(text)
        if not pieces:
            return np.zeros(0, dtype=np.float32)
        gap = np.zeros(int(round(pause * SAMPLE_RATE)), dtype=np.float32)
        chunks = []
        for i, ph in enumerate(pieces):
            ids = np.array([self.g2p.tokens(ph)], dtype=np.int64)
            feed = {
                "input_ids": ids,
                "speed": np.array([speed], dtype=np.float32),
                "voice": np.array([vi], dtype=np.int64),
            }
            if self.has_controls:
                feed["f0_scale"] = np.array([f0_scale], dtype=np.float32)
                feed["energy"] = np.array([energy], dtype=np.float32)
            y = self.session.run(None, feed)[0]
            y = np.asarray(y).reshape(-1).astype(np.float32)
            if i:
                chunks.append(gap)
            chunks.append(y)
        return np.concatenate(chunks) if chunks else np.zeros(0, dtype=np.float32)

    __call__ = speak


def _cli(argv=None):
    ap = argparse.ArgumentParser(description="Malay multi-voice TTS (14 voices, one ONNX)")
    ap.add_argument("--text", help="text to speak; '-' reads stdin")
    ap.add_argument("--voice", default="elena", help="voice name or index (default: elena)")
    ap.add_argument("--out", default="out.wav", help="output WAV path")
    ap.add_argument("--model-dir", default=None, help="directory with paradee_malay_mv.onnx + voices.json")
    ap.add_argument("--model", default=None, help="explicit ONNX path")
    ap.add_argument("--speed", type=float, default=1.0)
    ap.add_argument("--f0-scale", type=float, default=1.0, help="pitch multiplier for voiced frames")
    ap.add_argument("--energy", type=float, default=1.0, help="output amplitude multiplier")
    ap.add_argument("--style", default=None, help="tone preset: " + ", ".join(TONE_PRESETS))
    ap.add_argument("--pause", type=float, default=PAUSE_SECONDS, help="pause between sentence pieces (s)")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--list-voices", action="store_true")
    args = ap.parse_args(argv)

    tts = MalayMV(model_dir=args.model_dir, model_path=args.model, threads=args.threads)
    if args.list_voices:
        print(f"{'idx':>3}  {'name':<10} {'family':<11} {'gender':<12} description")
        for v in tts.voices:
            print(f"{v['index']:>3}  {v['name']:<10} {v.get('family', ''):<11} {v.get('gender', ''):<12} {v.get('description', '')}")
        return 0
    if not args.text:
        ap.error("--text is required unless --list-voices is used")
    text = sys.stdin.read() if args.text == "-" else args.text
    audio = tts.speak(text, voice=args.voice, speed=args.speed, f0_scale=args.f0_scale,
                      energy=args.energy, style=args.style, pause=args.pause)
    import soundfile as sf

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(out), audio, SAMPLE_RATE, subtype="PCM_16")
    dur = len(audio) / SAMPLE_RATE
    rms = float(np.sqrt(np.mean(audio ** 2))) if len(audio) else 0.0
    peak = float(np.max(np.abs(audio))) if len(audio) else 0.0
    print(f"wrote {out}  voice={args.voice}  {dur:.2f}s  rms={rms:.4f}  peak={peak:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_cli())
