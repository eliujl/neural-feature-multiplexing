#!/usr/bin/env python3
"""What does a code that exploits exclusive pairs lose when the statistics shift?

Setting of decoder_width.py: sixteen binary features, exactly four active, h = W x + noise
(sigma = 0.18 in training and evaluation), unit-norm encoder columns.

Training data: with probability 1 - eps_train a sample respects the eight exclusive pairs
(structured); with probability eps_train it is any four of the sixteen features.
eps_train in {0, 0.01, 0.05, 0.2, 1}; eps_train = 1 is the fully unstructured code.

Test sets (20,000 samples each, fresh noise):
  struct     structured samples
  violating  one exclusive pair fully active plus one member of each of two other pairs,
             a co-occurrence that structured training data never contains (672 supports)

Readouts for each trained encoder (tied model and MLP-decoder model):
  trained    the decoder trained with it
  map_train  Bayes-optimal support decoder with the training prior over supports
  map_unif   MAP with a uniform prior over all 1,820 supports
  map_test   MAP with a uniform prior over the test set's own supports; for the violating set
             this is the Bayes-optimal decoder, the most any decoder could recover
partner_cos is the mean cosine between exclusive partners' encoder columns (-1 = antipodal).
Synthetic data, not a trained language model.

Run: python cooccurrence_shift.py --workers 2      (writes cooccurrence_results.csv)
"""
import argparse
import csv
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

import decoder_width as dw

ROOT = Path(__file__).resolve().parent
L, K, SIGMA, PAIRS = dw.L, dw.K, dw.SIGMA, dw.PAIRS
EPS_TRAIN = (0.0, 0.01, 0.05, 0.2, 1.0)
WIDTHS = (6, 8, 10, 12, 16)
STEPS = 6000
N_TEST = 20000

ALL = dw.supports("unstructured")                                   # 1,820 supports
PAIR_SUM = ALL[:, PAIRS[:, 0]] + ALL[:, PAIRS[:, 1]]
IS_STRUCT = PAIR_SUM.max(axis=1) <= 1                                # 1,120
IS_VIOL = (PAIR_SUM == 2).sum(axis=1) == 1                           # 672


def mixture(seed, n, eps):
    rng = np.random.default_rng(seed)
    x = dw.pair_mixture(seed + 1, n)
    if eps > 0:
        swap = rng.random(n) < eps
        x[swap] = dw.uniform_k(seed + 2, int(swap.sum()))
    return x


def violating(seed, n):
    rng = np.random.default_rng(seed)
    x = np.zeros((n, L), dtype=np.float32)
    for r in range(n):
        groups = rng.permutation(L // 2)[:3]
        x[r, PAIRS[groups[0]]] = 1.0
        x[r, PAIRS[groups[1], rng.integers(2)]] = 1.0
        x[r, PAIRS[groups[2], rng.integers(2)]] = 1.0
    return x


def log_prior(eps):
    p = eps / len(ALL) + (1 - eps) * IS_STRUCT / IS_STRUCT.sum()
    with np.errstate(divide="ignore"):
        return np.log(p)


def map_exact(W, x, h, logp):
    M = W @ ALL.T
    scores = (2 * h @ M - (M ** 2).sum(axis=0)) / (2 * SIGMA ** 2) + logp
    return float(np.mean(np.all(ALL[np.argmax(scores, axis=1)] == x, axis=1)))


def job(args):
    N, eps, seed = args
    torch.set_num_threads(1)
    torch.manual_seed(10_000 + 100 * N + seed + int(eps * 1000))
    pool = torch.from_numpy(mixture(5000 + seed, 200_000, eps))
    tests = {"struct": dw.pair_mixture(6000 + seed, N_TEST).astype(np.float64),
             "violating": violating(7000 + seed, N_TEST).astype(np.float64)}
    test_prior = {"struct": np.where(IS_STRUCT, 0.0, -np.inf), "violating": np.where(IS_VIOL, 0.0, -np.inf)}
    noise = np.random.default_rng(8000 + seed).standard_normal((N_TEST, N)) * SIGMA
    rows = []
    for name, cls in (("tied", dw.Tied), ("mlp", dw.MLP)):
        m = dw.train(cls(N), pool, seed, STEPS)
        W = m.enc().detach().double().numpy()
        row = dict(N=N, eps_train=eps, seed=seed, model=name,
                   partner_cos=float(np.mean((W.T @ W)[PAIRS[:, 0], PAIRS[:, 1]])))
        for tname, x in tests.items():
            h = x @ W.T + noise
            row[f"{tname}_trained"] = dw.trained_exact(m, h, x)
            row[f"{tname}_map_train"] = map_exact(W, x, h, log_prior(eps))
            row[f"{tname}_map_unif"] = map_exact(W, x, h, log_prior(1.0))
            row[f"{tname}_map_test"] = map_exact(W, x, h, test_prior[tname])
        rows.append(row)
    return rows


def breakeven(a_struct, a_viol, b_struct, b_viol):
    """Fraction of violating inputs at which code b (robust) matches code a (exploiting)."""
    gain, loss = a_struct - b_struct, b_viol - a_viol
    if gain <= 0:
        return 0.0
    if loss <= 0:
        return float("nan")
    return gain / (gain + loss)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--widths", default=",".join(map(str, WIDTHS)))
    ap.add_argument("--output", default=str(ROOT / "cooccurrence_results.csv"))
    args = ap.parse_args()
    widths = [int(v) for v in args.widths.split(",")]
    jobs = [(N, e, sd) for N in widths for e in EPS_TRAIN for sd in range(args.seeds)]
    t0 = time.time()
    with Pool(args.workers) as p:
        rows = [r for block in p.map(job, jobs, chunksize=1) for r in block]
    print(f"{len(jobs)} jobs in {time.time() - t0:.0f} s")
    with open(args.output, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    def mean(model, N, eps, key):
        return float(np.mean([r[key] for r in rows if r["model"] == model and r["N"] == N and r["eps_train"] == eps]))

    for model in ("tied", "mlp"):
        print(f"\n[{model}] exact recovery: struct test / violating test, by training violation rate")
        print("   N  readout     " + "  ".join(f"eps={e:<5}" + " " * 9 for e in EPS_TRAIN) + "  partner cos (eps=0 / 1)")
        for N in widths:
            for ro in ("trained", "map_train", "map_unif", "map_test"):
                cells = "  ".join(f"{mean(model, N, e, 'struct_' + ro):.3f} / {mean(model, N, e, 'violating_' + ro):.3f}" for e in EPS_TRAIN)
                tail = f"  {mean(model, N, 0.0, 'partner_cos'):+.2f} / {mean(model, N, 1.0, 'partner_cos'):+.2f}" if ro == "trained" else ""
                print(f"  {N:2d}  {ro:10s}  {cells}{tail}")
        print("  break-even violating fraction (eps=0 code vs eps=1 code), trained decoder / map_train:")
        for N in widths:
            be = [breakeven(mean(model, N, 0.0, f"struct_{ro}"), mean(model, N, 0.0, f"violating_{ro}"),
                            mean(model, N, 1.0, f"struct_{ro}"), mean(model, N, 1.0, f"violating_{ro}"))
                  for ro in ("trained", "map_train")]
            print(f"    N={N:2d}: {be[0]:.3f} / {be[1]:.3f}")
    print("saved", args.output)


if __name__ == "__main__":
    main()
