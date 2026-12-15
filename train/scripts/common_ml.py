"""Minimal metrics for Malay compact-model training (no Kokoro teacher dependency)."""
import warnings
import numpy as np, torch, torchaudio
warnings.filterwarnings("ignore")

_mel = torchaudio.transforms.MelSpectrogram(24000, n_fft=1024, hop_length=256, n_mels=80)
def logmel(x): return torch.log(_mel(x).clamp_min(1e-5))

def dtw_l1(a, b):
    """Mean L1 between log-mel frames [n_mels, T] along a DTW path (timing-insensitive)."""
    a, b = a.T.numpy(), b.T.numpy()
    C = np.abs(a[:, None, :] - b[None, :, :]).mean(-1)
    n, m = C.shape; D = np.full((n + 1, m + 1), np.inf); D[0, 0] = 0
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            D[i, j] = C[i - 1, j - 1] + min(D[i - 1, j], D[i, j - 1], D[i - 1, j - 1])
    i, j, path = n, m, 0
    while i > 0 and j > 0:
        path += 1; k = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
        i, j = (i - 1, j - 1) if k == 0 else (i - 1, j) if k == 1 else (i, j - 1)
    return D[n, m] / path

def rmsnorm(x): return x / x.pow(2).mean().sqrt().clamp_min(1e-8)

def compare(refs, outs):
    """Returns (raw log-mel L1, DTW log-mel L1, mean |duration delta| ms). Gain-invariant."""
    raw, dtw, ld = [], [], []
    for r, o in zip(refs, outs):
        if torch.isnan(o).any(): return float("nan"), float("nan"), float("nan")
        r, o = rmsnorm(torch.as_tensor(r).float()), rmsnorm(torch.as_tensor(o).float())
        k = min(len(r), len(o)); lr, lo = logmel(r), logmel(o)
        raw.append((lr[:, :k // 256 + 1] - lo[:, :k // 256 + 1]).abs().mean().item())
        dtw.append(dtw_l1(lr, lo)); ld.append(abs(len(o) - len(r)) / 24)
    return float(np.mean(raw)), float(np.mean(dtw)), float(np.mean(ld))
