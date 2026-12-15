"""Train the compact multi-voice text side on Malay teacher shards.

usage: train_text_ml.py s+mlp --steps 8000 --bs 32 --n-voices 14 \
          --data-dir /data/malay/teacher/train --held-dir /data/malay/teacher/held \
          --init-from /data/malay/init/text_side.pt --tag _ml
Resumable from checkpoints/text_<preset><tag>/last.pt.
"""
import sys, os, glob, math, time, json, argparse, warnings, random
warnings.filterwarnings("ignore")
import torch, torch.nn.functional as F, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from student import TextStudent, alignment, load_voices

ap = argparse.ArgumentParser(); ap.add_argument("preset", nargs="?", default="s+mlp")
ap.add_argument("--steps", type=int, default=8000); ap.add_argument("--bs", type=int, default=32)
ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--device", default="cuda")
ap.add_argument("--data-dir", default="/data/malay/teacher/train")
ap.add_argument("--held-dir", default="/data/malay/teacher/held")
ap.add_argument("--n-voices", type=int, default=14); ap.add_argument("--tag", default="_ml")
ap.add_argument("--init-from", default=""); ap.add_argument("--eval-every", type=int, default=2000)
ap.add_argument("--asr-weight", type=float, default=1.0); ap.add_argument("--seed", type=int, default=1234)
A = ap.parse_args(); DEV = A.device
RUN = f"checkpoints/text_{A.preset}{A.tag}"; os.makedirs(RUN, exist_ok=True)
random.seed(A.seed); torch.manual_seed(A.seed)

def lean(r):
    r.pop("audio_mps", None); r.pop("audio_cpu", None); r.pop("d", None); r.pop("audio", None)
    r.pop("ps", None); r.pop("text", None); r.setdefault("voice", 0)
    return r

def load_rows():
    train = [lean(r) for p in sorted(glob.glob(os.path.join(A.data_dir, "**", "*.pt"), recursive=True)) for r in torch.load(p, map_location="cpu")]
    held = [lean(r) for p in sorted(glob.glob(os.path.join(A.held_dir, "**", "*.pt"), recursive=True)) for r in torch.load(p, map_location="cpu")]
    return held, train

held, train = load_rows()
print(f"{len(train)} train / {len(held)} held rows from {A.data_dir}", flush=True)

def collate(batch):
    B = len(batch); T = max(len(r["ids"]) for r in batch); Fm = max(len(r["F0"]) for r in batch) // 2
    ids = torch.zeros(B, T, dtype=torch.long); L = torch.tensor([len(r["ids"]) for r in batch])
    dur = torch.zeros(B, T); ten = torch.zeros(B, 512, T); aln = torch.zeros(B, T, Fm)
    F0 = torch.zeros(B, 2 * Fm); N = torch.zeros(B, 2 * Fm); fm = torch.zeros(B, 2 * Fm, dtype=torch.bool)
    for i, r in enumerate(batch):
        t = len(r["ids"]); f = len(r["F0"]) // 2
        ids[i, :t] = r["ids"]; dur[i, :t] = r["dur"]; ten[i, :, :t] = r["t_en"].float()
        aln[i, :t, :f] = alignment(r["pred_dur"], f); F0[i, :2 * f] = r["F0"]; N[i, :2 * f] = r["N"]; fm[i, :2 * f] = True
    tm = torch.arange(T)[None] < L[:, None]
    return ids, L, dur, ten, aln, F0, N, tm, fm, torch.tensor([int(r.get("voice", 0)) for r in batch], dtype=torch.long)

def losses(model, batch):
    ids, L, dur, ten, aln, F0, N, tm, fm, voi = [x.to(DEV) for x in batch]
    pd, pF0, pN, pasr = model(ids, L, aln, voice=voi)
    l_dur = (F.l1_loss(torch.log(pd.clamp_min(1e-3)), torch.log(dur.clamp_min(1e-3)), reduction="none") * tm).sum() / tm.sum()
    l_f0 = (F.l1_loss(pF0, F0, reduction="none") * fm).sum() / fm.sum() / 100
    l_n = (F.l1_loss(pN, N, reduction="none") * fm).sum() / fm.sum()
    l_asr = (F.l1_loss(pasr, ten, reduction="none") * tm[:, None]).sum() / tm.sum() / 512 * A.asr_weight
    return l_dur, l_f0, l_n, l_asr

model = TextStudent(A.preset, n_voices=A.n_voices).to(DEV)
nparam = sum(p.numel() for p in model.parameters())
opt = torch.optim.AdamW(model.parameters(), lr=A.lr, weight_decay=0.01)
sched = lambda s: min(1, s / 500) * 0.5 * (1 + math.cos(math.pi * min(s, A.steps) / A.steps))
step = 0; last = f"{RUN}/last.pt"
if A.init_from and not os.path.exists(last):
    ck = torch.load(A.init_from, map_location=DEV)
    sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
    load_voices(model, sd)
    print(f"initialised from {A.init_from} (style table expanded to {A.n_voices} voices)", flush=True)
if os.path.exists(last):
    ck = torch.load(last, map_location=DEV); model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); step = ck["step"]
    print(f"resumed at step {step}", flush=True)

@torch.no_grad()
def evaluate():
    model.eval(); acc = None; nb = 0; dmae = []; f0r = []
    for i in range(0, len(held), 32):
        batch = collate(held[i:i + 32])
        ls = np.array([l.item() for l in losses(model, batch)]); acc = ls if acc is None else acc + ls; nb += 1
        ids, L, dur, ten, aln, F0, N, tm, fm, voi = [x.to(DEV) for x in batch]
        pd, pF0, pN, _ = model(ids, L, aln, voice=voi)
        for bi in range(len(ids)):
            r = held[i + bi]; pt = torch.round(pd[bi, :len(r["ids"])]).clamp(min=1)
            dmae.append((pt.cpu() - r["pred_dur"]).abs().float().mean().item())
            f = min(len(pF0[bi]), len(r["F0"])); v = r["F0"][:f] > 30
            if v.any(): f0r.append((pF0[bi, :f].cpu() - r["F0"][:f])[v].pow(2).mean().sqrt().item())
    acc /= max(nb, 1); model.train()
    return {"step": step, "l_dur": round(float(acc[0]), 5), "l_f0": round(float(acc[1]), 5), "l_n": round(float(acc[2]), 5),
            "l_asr": round(float(acc[3]), 5), "dur_mae_frames": round(float(np.mean(dmae)), 4), "f0_rmse_hz": round(float(np.mean(f0r)), 2),
            "held_rows": len(held), "params_m": round(nparam / 1e6, 2)}

if A.eval_only:
    print(json.dumps(evaluate(), indent=1)); sys.exit()
print(f"text student {A.preset}: {nparam/1e6:.2f}M params, {len(train)} rows, device {DEV}", flush=True)
model.train(); t0 = time.time(); s0 = step; log = open(f"{RUN}/log.jsonl", "a")
while step < A.steps:
    batch = collate(random.sample(train, A.bs))
    for g in opt.param_groups: g["lr"] = A.lr * sched(step)
    ls = losses(model, batch); loss = sum(ls)
    opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step(); step += 1
    if step % 50 == 0:
        print(f"step {step} loss {loss.item():.4f} dur {ls[0].item():.4f} f0 {ls[1].item():.4f} n {ls[2].item():.4f} asr {ls[3].item():.4f} {(time.time()-t0)/max(step-s0,1):.2f}s/step", flush=True)
    if step % 500 == 0 or step == A.steps:
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step}, last)
    if step % A.eval_every == 0 or step == A.steps:
        ev = evaluate(); print("EVAL", json.dumps(ev), flush=True); log.write(json.dumps(ev) + "\n"); log.flush()
print("done")
