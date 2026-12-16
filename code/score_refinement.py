"""Rescore the Powell and BP comparisons from stored matrices.

Run from the assembled root after building the integrator (see FIGURE_NOTES.md).
Use --validate to check the entire validation pool, or --train 5 expanded 1
to replay one run. By default, check the test scores without writing files.
"""
import argparse
import csv
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import score_maps as sm
from score_maps import DATA, P, SD, Sample, rows, solve

FOLDER = DATA / "refinement"


def matrix(row):
    L = int(row["L"])
    return np.array([[float(row[f"w{i}_{j}"]) for j in range(1, L+1)] for i in (1, 2)])


def unit(w):
    a, b = P/3 - P**2/4, P**2/4
    return w / np.sqrt((a*(w*w).sum() + b*(w.sum(1)**2).sum()) / 2)


def geometry(w):
    norms = np.linalg.norm(w, axis=0)
    whitened = np.linalg.norm(np.linalg.qr(w.T)[0], axis=1)
    return norms.max()/norms.min(), whitened.max()/whitened.min()


def full_bp_matrix():
    """Load the adjusted five-feature design and check its post-training rescaling."""
    saved = {r["stage"]: r for r in rows("refinement/full_posterior_bp.csv")}
    before, adjusted = matrix(saved["archived"]), matrix(saved["adjusted"])
    exponent = float(saved["adjusted"]["length_exponent"])
    expected = unit(before * np.linalg.norm(before, axis=0)**(exponent - 1))
    np.testing.assert_allclose(adjusted, expected, atol=1e-12, rtol=0)
    if geometry(adjusted)[1] > 16:
        raise ValueError("Full-posterior BP exceeds the leverage limit after adjustment")
    return adjusted


def sample(L, validation=False):
    counts = [8192, 65536, 196608, 32768] + [8192]*(L-3)
    if validation:
        return Sample(L, counts, 32719500)
    return Sample(L, [2*n for n in counts], 35861500)


def errors(s, w, threads, posterior=solve, order=24):
    def part(i):
        x = s.x[i]
        y = posterior(w, x @ w.T + SD*s.z[i], SD, order=order)
        return ((x-y)**2).sum(1)
    with ThreadPoolExecutor(threads) as pool:
        return np.concatenate(list(pool.map(part, np.array_split(np.arange(len(s.x)), 8*threads))))


def select(L, validate=False, threads=4):
    candidates = [r for r in rows("refinement/candidates.csv") if int(r["L"]) == L]
    if validate:
        s = sample(L, True)
        def evaluate(r):
            w = matrix(r)
            e = s.loss(solve(w, s.obs(w, SD), SD, order=20))
            np.testing.assert_allclose(s.score(e), float(r["validation_D"]), atol=2e-9, rtol=0)
        with ThreadPoolExecutor(threads) as pool:
            list(pool.map(evaluate, candidates))
    start = {}
    best = {}
    for tag in (["tms", "original", "expanded"] if L == 5 else ["tms", "original"]):
        runs = [r for r in candidates if r["start"] == tag]
        assert len(runs) == 13
        assert {(int(r["seed"]), int(r["step"])) for r in runs} == (
            {(0, 0)} | {(seed, n) for seed in range(3) for n in [128, 512, 1024, 2048]})
        for r in runs:
            w = matrix(r)
            np.testing.assert_allclose(unit(w), w, atol=2e-12, rtol=0)
            np.testing.assert_allclose(geometry(w), [float(r["ratio"]), float(r["kappa"])])
            assert float(r["kappa"]) <= float(r["max_kappa"])+1e-9 <= 16+1e-8
        start[tag], = [r for r in runs if int(r["step"]) == 0]
        best[tag] = min(runs, key=lambda r: float(r["validation_D"]))
    return start, best


def test_tables(L, validate, threads):
    start, best = select(L, validate, threads)
    s = sample(L)
    losses, totals, differences, counts = {}, [], [], []
    for key in start:
        for name, r in [(key, start[key]), ("bp_"+key, best[key])]:
            e = errors(s, matrix(r), threads)
            losses[name] = e
            totals.append(dict(L=L, model=name, seed=r["seed"], step=r["step"],
                               n=len(s.x), **s.stats(e), ratio=r["ratio"], kappa=r["kappa"]))
            for k, value in enumerate(np.bincount(s.k, s.coef*e)):
                counts.append(dict(L=L, model=name, K=k, n=s.n[k],
                                   probability=s.weight[k]*L*P/3, contribution=value))
    pairs = [(tag, "bp_"+tag) for tag in start]
    pairs.extend([("tms", "original"), ("bp_tms", "bp_original")])
    if L == 5:
        pairs.extend([("tms", "bp_expanded"), ("original", "expanded"),
                      ("original", "bp_expanded"), ("bp_tms", "bp_expanded")])
    for a, b in pairs:
        gain = losses[a] - losses[b]
        values = s.stats(gain)
        fractions = np.bincount(s.k, s.coef*gain)/values["D"]
        differences.append(dict(L=L, before=a, after=b, gain=values["D"], se=values["se"],
                                lo=values["lo"], hi=values["hi"],
                                reduction=values["D"]/s.score(losses[a]), pair_share=fractions[2]))
    return totals, differences, counts


def check_or_export(name, records, export):
    if export:
        export.mkdir(exist_ok=True, parents=True)
        if export.resolve() == FOLDER.resolve():
            raise ValueError("Choose a scratch directory to preserve the reference measurements.")
        with (export/name).open("w", newline="", encoding="utf-8") as f:
            out = csv.DictWriter(f, list(records[0]), lineterminator="\n")
            out.writeheader()
            out.writerows(records)
    else:
        expected = rows("refinement/"+name)
        assert len(records) == len(expected)
        for r, ref in zip(records, expected):
            assert set(r) == set(ref)
            for k, v in r.items():
                if k in ("model", "before", "after"):
                    assert v == ref[k]
                else:
                    np.testing.assert_allclose(float(v), float(ref[k]), rtol=2e-6, atol=2e-9)
    print("Exported" if export else "Verified", name, len(records), "rows")


def decode(v):
    radius = np.exp(v[1])
    return unit(np.array([radius*np.cos(v[0]), radius*np.sin(v[0])]))


def derivative(v, x, z, coefficients, order=12):
    w = decode(v)
    h = x @ w.T + SD*z
    error = solve(w, h, SD, order=order) - x
    _, dh, dw = solve(w, h, SD, up=2*error*coefficients[:, None], order=order)
    g = dw + dh.T @ x  # both the posterior and the observation depend on W
    a, b = P/3-P**2/4, P**2/4
    g -= (g*w).sum()*.5*(a*w + b*w.sum(1)[:, None])
    return np.stack([g[1]*w[0]-g[0]*w[1], (g*w).sum(0)])


def leverage(w):
    a, b = w
    aa, bb, ab = a@a, b@b, a@b
    lev = bb*a*a + aa*b*b - 2*ab*a*b
    if aa*bb - ab**2 < 1e-11 or min(lev) <= 1e-15:
        return np.inf
    return np.sqrt(lev.max()/lev.min())


def replay(L, tag, seed):
    """Train one candidate path. Floating-point differences can change optimizer trajectories."""
    starts, _ = select(L)
    if tag not in starts or seed not in range(3):
        raise ValueError(f"Use one of {list(starts)} and seed 0, 1 or 2")
    ref = {int(r["step"]): r for r in rows("refinement/candidates.csv")
           if int(r["L"]) == L and r["start"] == tag and int(r["seed"]) == seed}
    w = matrix(starts[tag])
    v = np.array([np.arctan2(w[1], w[0]), np.log(np.linalg.norm(w, axis=0))])
    m, vv = np.zeros_like(v), np.zeros_like(v)
    steps = 2048
    n = [8, 32, 72, 16] + [4]*(L-3)
    data = Sample(L, [k*steps for k in n], 20950000 + seed*50000)
    parts = np.split(np.arange(len(data.x)), np.cumsum(n)[:-1]*steps)
    order = np.concatenate([i.reshape(steps, k) for i, k in zip(parts, n)], axis=1)
    coef = data.coef[order[0]]*steps
    validation = sample(L, True)
    for t, ids in enumerate(order, 1):
        g = derivative(v, data.x[ids], data.z[ids], coef)
        m = .9*m + .1*g
        vv = .999*vv + .001*g*g
        lr = .003*(.02 + .98*.5*(1 + math.cos(math.pi*(t-1)/steps)))
        change = -lr*(m/(1-.9**t))/(np.sqrt(vv/(1-.999**t)) + 1e-8)
        for _ in range(28):
            candidate = v + change
            if leverage(decode(candidate)) <= 16:
                v = candidate
                break
            change *= .5
        if t in ref:
            w = decode(v)
            score = validation.score(errors(validation, w, 4, order=20))
            print("Step", t, "validation D", score, "recorded", ref[t]["validation_D"],
                  "max matrix difference", np.max(abs(w - matrix(ref[t]))))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, help="Compiled pair or full integrator")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--validate", action="store_true", help="Also rescore the 91 validation candidates")
    parser.add_argument("--train", nargs=3, metavar=("L", "START", "SEED"))
    parser.add_argument("--export", type=Path, help="Write recomputed tables to a separate directory")
    args = parser.parse_args()
    sm.LIB = args.library.resolve() if args.library else None
    if args.train:
        replay(int(args.train[0]), args.train[1], int(args.train[2]))
        return
    results = [test_tables(L, args.validate, args.threads) for L in (4, 5, 6)]
    for i, name in enumerate(("scores.csv", "gains.csv", "by_count.csv")):
        check_or_export(name, [r for cell in results for r in cell[i]], args.export)


if __name__ == "__main__":
    main()
