#!/usr/bin/env python3
"""How much of the pairing advantage depends on the decoder?

Sixteen binary features, exactly four active, every feature active with probability 1/4:
  structured   four of eight exclusive pairs, one member each   (1,120 supports)
  unstructured any four of the sixteen features                 (1,820 supports)
Each distribution and width N gets its own trained encoders. Channel: h = W x + noise,
unit-norm columns of W, Gaussian noise sigma = 0.18 in training and evaluation.

Readouts, exact-set recovery on 20,000 fresh test samples:
  tied      tied-weight decoder: logits = exp(g) (h W) + b, trained jointly with W
  mlp       separate encoder with an MLP decoder (N -> 128 -> 128 -> 16, GELU), trained jointly
  lmmse     linear MMSE estimate of x from h (mlp encoder), then the four largest entries
  map_tied  Bayes-optimal support decoder (MAP over the distribution's supports), tied encoder
  map_mlp   the same for the mlp encoder
  map_rand  the same for a random Gaussian encoder (no learning)
MAP is the most any decoder can recover from that encoder; the trained decoders show what a
given decoder class recovers.

Nominal loading = H(S) / (N b), b = 0.5 log2(1 + K / (N sigma^2)): the distribution's entropy over the
capacity of N Gaussian channels with total transmit power K. It is a reference scale only: unit-norm
columns fix each feature's own contribution, but co-active columns can reinforce or cancel, so a learned
code's actual signal power differs from K.
Synthetic data, not a trained language model.

Run: python decoder_width.py --workers 2      (writes decoder_results.csv)
"""
import argparse
import csv
import itertools
import math
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
L, K, SIGMA = 16, 4, 0.18
PAIRS = np.arange(L).reshape(L // 2, 2)
WIDTHS = (3, 4, 5, 6, 8, 10, 12, 16)
STEPS, BATCH, LR = 6000, 512, 0.003
N_TEST = 20000
READOUTS = ("tied", "mlp", "lmmse", "map_tied", "map_mlp", "map_rand")


def pair_mixture(seed, n):
    """Structured samples: K of the L/2 pairs uniformly, then one member of each uniformly."""
    rng = np.random.default_rng(seed)
    slots = np.argpartition(rng.random((n, len(PAIRS))), K - 1, axis=1)[:, :K]
    sides = rng.integers(0, 2, size=(n, K))
    x = np.zeros((n, L), dtype=np.float32)
    x[np.arange(n)[:, None], PAIRS[slots, sides]] = 1.0
    return x


def uniform_k(seed, n):
    """Unstructured samples: any K of the L features uniformly."""
    rng = np.random.default_rng(seed)
    idx = np.argpartition(rng.random((n, L)), K - 1, axis=1)[:, :K]
    x = np.zeros((n, L), dtype=np.float32)
    x[np.arange(n)[:, None], idx] = 1.0
    return x


def sample(dist, seed, n):
    return pair_mixture(seed, n) if dist == "structured" else uniform_k(seed, n)


def supports(dist):
    """All allowed supports of a distribution as 0/1 rows."""
    if dist == "unstructured":
        sets = list(itertools.combinations(range(L), K))
    else:
        sets = [tuple(sorted(PAIRS[g, side] for g, side in zip(gs, sides)))
                for gs in itertools.combinations(range(L // 2), K)
                for sides in itertools.product((0, 1), repeat=K)]
    X = np.zeros((len(sets), L), dtype=np.float64)
    for i, st in enumerate(sets):
        X[i, list(st)] = 1.0
    return X


class Tied(nn.Module):
    def __init__(self, N):
        super().__init__()
        self.W = nn.Parameter(0.3 * torch.randn(N, L))
        self.bias = nn.Parameter(torch.full((L,), -2.0))
        self.loggain = nn.Parameter(torch.tensor(1.0))

    def enc(self):
        return F.normalize(self.W, dim=0)

    def decode(self, h):
        return torch.exp(self.loggain) * (h @ self.enc()) + self.bias

    def forward(self, x, gen):
        w = self.enc()
        h = x @ w.T + SIGMA * torch.randn((len(x), w.shape[0]), generator=gen)
        return torch.exp(self.loggain) * (h @ w) + self.bias


class MLP(nn.Module):
    def __init__(self, N):
        super().__init__()
        self.W = nn.Parameter(0.3 * torch.randn(N, L))
        self.dec = nn.Sequential(nn.Linear(N, 128), nn.GELU(), nn.Linear(128, 128), nn.GELU(), nn.Linear(128, L))

    def enc(self):
        return F.normalize(self.W, dim=0)

    def decode(self, h):
        return self.dec(h)

    def forward(self, x, gen):
        w = self.enc()
        return self.decode(x @ w.T + SIGMA * torch.randn((len(x), w.shape[0]), generator=gen))


def train(model, pool, seed, steps):
    gen = torch.Generator().manual_seed(7000 + seed)
    rng = np.random.default_rng(7100 + seed)
    opt = torch.optim.Adam(model.parameters(), lr=LR)
    for _ in range(steps):
        x = pool[torch.from_numpy(rng.integers(0, len(pool), size=BATCH))]
        loss = F.binary_cross_entropy_with_logits(model(x, gen), x)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


def trained_exact(model, h, x):
    with torch.no_grad():
        logits = model.decode(torch.from_numpy(h).float()).numpy()
    return float(np.mean(np.all((logits > 0) == (x > 0), axis=1)))


def map_scores(W, X_sup, h):
    """Gaussian log-likelihood of each support, up to a constant, times 2 sigma^2."""
    M = W @ X_sup.T                                   # N x S
    return 2 * h @ M - (M ** 2).sum(axis=0)


def map_exact(W, X_sup, x_test, h_test):
    pred = X_sup[np.argmax(map_scores(W, X_sup, h_test), axis=1)]
    return float(np.mean(np.all(pred == x_test, axis=1)))


def lmmse_topk_exact(W, x_pool, x_test, h_test, rng):
    h_pool = x_pool @ W.T + SIGMA * rng.standard_normal((len(x_pool), W.shape[0]))
    mx, mh = x_pool.mean(0), h_pool.mean(0)
    C_hh = np.cov(h_pool, rowvar=False).reshape(W.shape[0], W.shape[0])
    C_xh = (x_pool - mx).T @ (h_pool - mh) / (len(x_pool) - 1)
    xhat = mx + (h_test - mh) @ np.linalg.solve(C_hh, C_xh.T)
    top = np.argpartition(-xhat, K - 1, axis=1)[:, :K]
    pred = np.zeros_like(x_test)
    pred[np.arange(len(x_test))[:, None], top] = 1.0
    return float(np.mean(np.all(pred == x_test, axis=1)))


def job(args):
    N, dist, seed, steps = args
    torch.set_num_threads(1)
    torch.manual_seed(100 * N + seed + (0 if dist == "structured" else 50))
    pool = torch.from_numpy(sample(dist, 1000 + seed, 200000))
    x_test = sample(dist, 2000 + seed, N_TEST).astype(np.float64)
    rng = np.random.default_rng(3000 + seed)
    noise = SIGMA * rng.standard_normal((N_TEST, N))
    X_sup = supports(dist)
    out = dict(N=N, dist=dist, seed=seed, steps=steps)
    for name, cls in (("tied", Tied), ("mlp", MLP)):
        m = train(cls(N), pool, seed, steps)
        W = m.enc().detach().double().numpy()
        h = x_test @ W.T + noise
        out[name] = trained_exact(m, h, x_test)
        out[f"map_{name}"] = map_exact(W, X_sup, x_test, h)
        if name == "mlp":
            out["lmmse"] = lmmse_topk_exact(W, pool.numpy()[:50000].astype(np.float64), x_test, h, rng)
    Wr = np.random.default_rng(4000 + seed).standard_normal((N, L))
    Wr /= np.linalg.norm(Wr, axis=0, keepdims=True)
    out["map_rand"] = map_exact(Wr, X_sup, x_test, x_test @ Wr.T + noise)
    return out


def loading(N, dist="structured"):
    H = math.log2(len(supports(dist)))
    return H / (N * 0.5 * math.log2(1 + K / (N * SIGMA ** 2)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--output", default=str(ROOT / "decoder_results.csv"))
    args = ap.parse_args()
    widths = [int(v) for v in args.widths.split(",")]
    jobs = [(N, dist, sd, args.steps) for N in widths for dist in ("structured", "unstructured") for sd in range(args.seeds)]
    t0 = time.time()
    with Pool(args.workers) as p:
        rows = p.map(job, jobs, chunksize=1)
    for r in rows:
        r["loading"] = loading(r["N"], r["dist"])
    print(f"{len(rows)} runs in {time.time() - t0:.0f} s")
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nmean exact-set recovery, structured / unstructured (nominal loading for the structured distribution)")
    print("   N  load  " + "  ".join(f"{r:>15s}" for r in READOUTS))
    for N in widths:
        cell = {d: [r for r in rows if r["N"] == N and r["dist"] == d] for d in ("structured", "unstructured")}
        vals = "  ".join(f"{np.mean([r[k] for r in cell['structured']]):6.3f} / {np.mean([r[k] for r in cell['unstructured']]):6.3f}"
                         for k in READOUTS)
        print(f"  {N:2d}  {loading(N):4.2f}  {vals}")
    print("saved", args.output)


if __name__ == "__main__":
    main()
