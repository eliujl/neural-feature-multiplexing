"""Score the frozen designs used for the geometry, count, error and noise figures.

--bayes needs a library with the pair_layer solve entry point. --neural
uses the same CPU PyTorch recipe as verify_crossover.py. Use --check-noise for
the independent noise check. The encoder matrices stay fixed.
"""
import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import score_maps as sm
from score_maps import DATA, P, SD, rows, solve
from score_refinement import full_bp_matrix, geometry, matrix, sample, select

LEVELS = (SD, .001, .003, .03, .05, .1, .2, .3)


def designs(L):
    original, best = select(L)
    frozen = {r["start"]: r for r in rows("frozen_22ed2c2.csv")
              if int(r["L"]) == L and float(r["sd"]) == SD}
    tag = "expanded" if L == 5 else "original"
    result = {key: matrix(frozen[key]) for key in ("tms", "equal", "ratio2", "main")}
    for key, start in [("tms", "tms"), ("main", "original")]:
        np.testing.assert_allclose(result[key], matrix(original[start]), atol=1e-12, rtol=0)
    result["refined"] = matrix(best[tag])
    return result


def noise_designs(L):
    # Only the noise sweep adds column 4 of the new opening figure.
    encoders = designs(L)
    if L == 5:
        encoders["full_bp"] = full_bp_matrix()
    return encoders


def save(folder, name, records):
    with (folder/name).open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=records[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def bins(s, h, e, name, decoder):
    # 0.25 by 0.25 bins, identical axes and normalization for every panel.
    assert np.max(np.abs(h)) < 11
    def hist(weights):
        return np.histogram2d(*h.T, bins=88, range=[(-11, 11)]*2, weights=weights)[0]
    n = hist(None)
    mass = hist(s.coef*5*P/3)
    d = hist(s.coef*e)
    np.testing.assert_allclose([n.sum(), mass.sum(), d.sum()], [len(e), 1, s.score(e)])
    return [dict(design=name, decoder=decoder, x=i, y=j, draws=int(n[i, j]),
                 mass=f"{mass[i, j]:.12g}", contribution=f"{d[i, j]:.12g}")
            for i, j in zip(*np.nonzero(n))]


def bayes(out, threads):
    scores, counts, maps = [], [], []
    for L in (5, 4, 6):
        s = sample(L)
        encoders = noise_designs(L)
        expected = {r["model"]: float(r["D"]) for r in rows("refinement/scores.csv")
                    if int(r["L"]) == L}
        check = {"tms": "tms", "main": "original",
                 "refined": "bp_expanded" if L == 5 else "bp_original"}
        parts = np.array_split(np.arange(len(s.x)), threads*8)
        with ThreadPoolExecutor(threads) as pool:
            for sd in LEVELS:
                for name, w in encoders.items():
                    h = s.obs(w, sd)
                    def loss(i, order=24):
                        return ((s.x[i]-solve(w, h[i], sd, order=order))**2).sum(1)
                    e = np.concatenate(list(pool.map(loss, parts)))
                    if name == "tms":
                        base = e
                    delta = s.stats(base-e)
                    ratio, kappa = geometry(w)
                    idx = slice(None, None, 101)
                    gap = np.max(np.abs(loss(idx, 40)-e[idx]))
                    scores.append(dict(L=L, sd=sd, design=name, n=len(e), **s.stats(e),
                                       gain=delta["D"], gain_lo=delta["lo"], gain_hi=delta["hi"],
                                       ratio=ratio, kappa=kappa, max_order_gap=gap))
                    if sd == SD and name != "full_bp":
                        if name in check:
                            np.testing.assert_allclose(s.score(e), expected[check[name]],
                                                       atol=2e-10, rtol=0)
                        for k, d in enumerate(np.bincount(s.k, s.coef*e)):
                            counts.append(dict(L=L, design=name, K=k, n=s.n[k],
                                               probability=s.weight[k]*L*P/3, contribution=d))
                        if L == 5 and name in check:
                            maps.extend(bins(s, h, e, name, "pairs"))
                print(L, sd, [round(r["D"], 6) for r in scores[-len(encoders):]], flush=True)
    # Finish every size before replacing the reference files. Keep the original
    # rows together, followed by the eight later Full-posterior BP measurements.
    scores.sort(key=lambda r: r["design"] == "full_bp")
    save(out, "noise.csv", scores)
    save(out, "by_count.csv", counts)
    save(out, "map_pairs.csv", maps)


def check_noise(out, threads):
    """Fresh five-feature draw to check the observed reversals at higher noise."""
    s = sm.Sample(5, sample(5).n.tolist(), 62810000)
    scores = []
    encoders = noise_designs(5)
    with ThreadPoolExecutor(threads) as pool:
        for sd in (.03, .05, .10):
            for key in ("tms", "main", "refined", "full_bp"):
                w = encoders[key]
                h = s.obs(w, sd)
                estimates = pool.map(lambda x: solve(w, x, sd, order=32),
                                     np.array_split(h, threads*8))
                e = s.loss(np.concatenate(list(estimates)))
                if key == "tms":
                    base = e
                gain = s.stats(base-e)
                scores.append(dict(sd=sd, design=key, n=len(e), **s.stats(e),
                                   gain=gain["D"], gain_lo=gain["lo"], gain_hi=gain["hi"]))
                print("fresh", sd, key, s.score(e), gain["lo"], gain["hi"], flush=True)
    scores.sort(key=lambda r: r["design"] == "full_bp")
    save(out, "noise_check.csv", scores)


def neural(out):
    from verify_crossover import fit, neural_error
    s = sample(5)
    encoders = designs(5)
    W = np.stack(list(encoders.values())*5)
    results = []
    for kind in ("tied", "untied", "mlp"):
        head = fit(kind, W)
        for i, (name, w) in enumerate(encoders.items()):
            es = [neural_error(s, w, [a[j] for a in head], kind)
                  for j in range(i, len(W), len(encoders))]
            mean = np.mean(es, axis=0)
            results.append(dict(design=name, decoder=kind, n=len(mean), D=s.score(mean),
                                **{f"run{j+1}": s.score(e) for j, e in enumerate(es)}))
            if kind == "tied" and name == "tms":
                save(out, "map_tied.csv", bins(s, s.obs(w, SD), mean, name, kind))
            print(kind, name, s.score(mean), flush=True)
        save(out, "fixed.csv", results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bayes", action="store_true")
    p.add_argument("--neural", action="store_true")
    p.add_argument("--check-noise", action="store_true")
    p.add_argument("--library", type=Path)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path, default=DATA/"diagnostics")
    args = p.parse_args()
    if not (args.bayes or args.neural or args.check_noise):
        p.error("choose --bayes, --check-noise or --neural")
    args.out.mkdir(exist_ok=True, parents=True)
    sm.LIB = args.library.resolve() if args.library else None
    if args.bayes:
        bayes(args.out, args.threads)
    if args.check_noise:
        check_noise(args.out, args.threads)
    if args.neural:
        neural(args.out)


if __name__ == "__main__":
    main()
