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
  tied_top4, mlp_top4            the four highest scores of that decoder (it knows K)
  tied_top4_pairs, mlp_top4_pairs   the best member of each pair, then the four best pairs (it knows K and,
                                 for structured data, the pairs; for unstructured data the same as top four)
  mf_rand_top4, mf_rand_top4_pairs  the same two rules on the matched filter W^T h of the random encoder
For a fixed encoder and the true support prior, MAP maximizes the probability of exact recovery.

Nominal loading = H(S) / (N b), b = 0.5 log2(1 + K / (N sigma^2)): the distribution's entropy over the
capacity of N Gaussian channels with total transmit power K. It is a reference scale only: unit-norm
columns fix each feature's own contribution, but co-active columns can reinforce or cancel, so a learned
code's actual signal power differs from K.
Synthetic data, not a trained language model.

Run: python decoder_width.py --workers 2      (writes decoder_results.csv)
Pass --probability-output decoder_probability_metrics.csv to also save test log losses.
"""
import argparse
import csv
import itertools
import math
import time
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent
L, K, SIGMA = 16, 4, 0.18
PAIRS = np.arange(L).reshape(L // 2, 2)
WIDTHS = (3, 4, 5, 6, 7, 8, 9, 10, 12, 16)
STEPS, BATCH, LR = 6000, 512, 0.003
N_TEST = 20000
READOUTS = ("tied", "tied_top4", "tied_top4_pairs", "mlp", "mlp_top4", "mlp_top4_pairs", "lmmse",
            "map_tied", "map_mlp", "mf_rand_top4", "mf_rand_top4_pairs", "map_rand")
RUN_FIELDS = ("N", "dist", "seed", "steps", "loading")
PROBABILITY_FIELDS = (*RUN_FIELDS,
                      "tied", "bce_tied", "map_tied", "bce_posterior_tied", "joint_posterior_tied_bits",
                      "mlp", "bce_mlp", "map_mlp", "bce_posterior_mlp", "joint_posterior_mlp_bits",
                      "map_rand", "bce_posterior_rand", "joint_posterior_rand_bits")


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


def decoder_scores(model, h):
    with torch.no_grad():
        return model.decode(torch.from_numpy(h).float()).double().numpy()


def top_k(scores):
    """The K highest scores in each row."""
    pred = np.zeros_like(scores)
    pred[np.arange(len(scores))[:, None], np.argpartition(-scores, K - 1, axis=1)[:, :K]] = 1.0
    return pred


def top_k_pairs(scores):
    """The best member of each exclusive pair, then the K pairs whose best member scores highest."""
    member = np.argmax(scores[:, PAIRS], axis=2)
    best = np.take_along_axis(scores[:, PAIRS], member[..., None], axis=2)[..., 0]
    groups = np.argpartition(-best, K - 1, axis=1)[:, :K]
    rows = np.arange(len(scores))[:, None]
    pred = np.zeros_like(scores)
    pred[rows, PAIRS[groups, member[rows, groups]]] = 1.0
    return pred


def set_exact(pred, x):
    return float(np.mean(np.all(pred == x, axis=1)))


def map_scores(W, X_sup, h):
    """Gaussian log-likelihood of each support, up to a constant, times 2 sigma^2."""
    M = W @ X_sup.T                                   # N x S
    return 2 * h @ M - (M ** 2).sum(axis=0)


def map_exact(W, X_sup, x_test, h_test):
    pred = X_sup[np.argmax(map_scores(W, X_sup, h_test), axis=1)]
    return float(np.mean(np.all(pred == x_test, axis=1)))


def posterior_metrics(W, X_sup, x_test, h_test):
    """Return MAP accuracy, marginal BCE in nats per feature and support log loss in bits."""
    scale = 2 * SIGMA**2
    clean = x_test @ W.T
    complements = 1.0 - X_sup
    correct_supports, bit_nll, support_nll = 0, 0.0, 0.0
    for start in range(0, len(x_test), 1024):
        section = slice(start, start + 1024)
        received, active, signal = h_test[section], x_test[section], clean[section]
        scores = map_scores(W, X_sup, received) / scale
        maxima = scores.max(axis=1)
        selected = X_sup[np.argmax(scores, axis=1)]
        correct_supports += int(np.all(selected == active, axis=1).sum())
        scores -= maxima[:, None]
        weights = np.exp(scores, out=scores)
        log_normalizer = np.log(weights.sum(axis=1))
        correct_bit_mass = np.where(active == 1, weights @ X_sup, weights @ complements)
        bit_nll += float((log_normalizer[:, None] - np.log(correct_bit_mass)).sum())
        true_score = (2 * np.sum(received * signal, axis=1) - np.sum(signal**2, axis=1)) / scale
        support_nll += float((maxima + log_normalizer - true_score).sum())
    return (correct_supports / len(x_test), bit_nll / x_test.size,
            support_nll / (len(x_test) * np.log(2)))


def evaluate_map(W, X_sup, x_test, h_test, probability, code):
    if probability is None:
        return map_exact(W, X_sup, x_test, h_test)
    exact, bce, joint = posterior_metrics(W, X_sup, x_test, h_test)
    probability[f"bce_posterior_{code}"] = bce
    probability[f"joint_posterior_{code}_bits"] = joint
    return exact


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


def job(args, collect_probabilities=False):
    N, dist, seed, steps = args
    torch.set_num_threads(1)
    torch.manual_seed(100 * N + seed + (0 if dist == "structured" else 50))
    pool = torch.from_numpy(sample(dist, 1000 + seed, 200000))
    x_test = sample(dist, 2000 + seed, N_TEST).astype(np.float64)
    rng = np.random.default_rng(3000 + seed)
    noise = SIGMA * rng.standard_normal((N_TEST, N))
    X_sup = supports(dist)
    out = dict(N=N, dist=dist, seed=seed, steps=steps)
    known = {}                        # readouts that know K, or K and the pairs; appended after the others
    probability = {} if collect_probabilities else None
    constrained = top_k_pairs if dist == "structured" else top_k
    for name, cls in (("tied", Tied), ("mlp", MLP)):
        m = train(cls(N), pool, seed, steps)
        W = m.enc().detach().double().numpy()
        h = x_test @ W.T + noise
        scores = decoder_scores(m, h)
        out[name] = set_exact(scores > 0, x_test)
        known[f"{name}_top4"] = set_exact(top_k(scores), x_test)
        known[f"{name}_top4_pairs"] = set_exact(constrained(scores), x_test)
        if probability is not None:
            probability[f"bce_{name}"] = float(np.logaddexp(0.0, (1.0 - 2.0 * x_test) * scores).mean())
        out[f"map_{name}"] = evaluate_map(W, X_sup, x_test, h, probability, name)
        if name == "mlp":
            out["lmmse"] = lmmse_topk_exact(W, pool.numpy()[:50000].astype(np.float64), x_test, h, rng)
    Wr = np.random.default_rng(4000 + seed).standard_normal((N, L))
    Wr /= np.linalg.norm(Wr, axis=0, keepdims=True)
    hr = x_test @ Wr.T + noise
    out["map_rand"] = evaluate_map(Wr, X_sup, x_test, hr, probability, "rand")
    known["mf_rand_top4"] = set_exact(top_k(hr @ Wr), x_test)
    known["mf_rand_top4_pairs"] = set_exact(constrained(hr @ Wr), x_test)
    out.update(known)
    if probability is not None:
        out.update(probability)
    return out


def loading(N, dist="structured"):
    H = math.log2(len(supports(dist)))
    return H / (N * 0.5 * math.log2(1 + K / (N * SIGMA ** 2)))


def write_csv(path, rows, fields):
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--output", default=str(ROOT / "decoder_results.csv"))
    ap.add_argument("--probability-output", type=Path, help="also write noisy test log losses by seed")
    args = ap.parse_args()
    if args.probability_output and args.probability_output.resolve() == Path(args.output).resolve():
        ap.error("the recovery and probability outputs must be different files")
    widths = [int(v) for v in args.widths.split(",")]
    jobs = [(N, dist, sd, args.steps) for N in widths for dist in ("structured", "unstructured") for sd in range(args.seeds)]
    t0 = time.time()
    evaluate = partial(job, collect_probabilities=args.probability_output is not None)
    with Pool(args.workers) as p:
        rows = p.map(evaluate, jobs, chunksize=1)
    for r in rows:
        r["loading"] = loading(r["N"], r["dist"])
    print(f"{len(rows)} runs in {time.time() - t0:.0f} s")
    fields = [key for key in rows[0] if key in (*RUN_FIELDS, *READOUTS)]
    write_csv(args.output, rows, fields)
    if args.probability_output is not None:
        write_csv(args.probability_output, rows, PROBABILITY_FIELDS)
        print("saved", args.probability_output)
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
