"""Check the opening figure and the earlier Expanded Powell control on common draws.

Use --neural to train the frozen-encoder readouts with CPU PyTorch.
Use --bayes with the compiled full_posterior library to score both posterior means.
"""
import argparse
import ctypes as ct
import math
from pathlib import Path

import numpy as np

import score_maps as sm
from score_maps import SD, P, rows, quad
from score_refinement import matrix, errors, full_bp_matrix, sample, select


def models():
    """Keep the original five-model order for saved controls and continuations."""
    initial, winners = select(5)
    first = [matrix(initial[key]) for key in ("tms", "original", "expanded")]
    first.append(matrix(winners["expanded"]))
    long = sorted(rows("untied_120k.csv"), key=lambda r: int(r["rep"]))
    return np.stack([w for r in long for w in first + [matrix(r)]])


def all_sets(lib):
    f = ct.CDLL(str(lib)).allsets
    f.argtypes = ([ct.c_int]*2 + [ct.c_void_p]*2 + [ct.c_double]*2 + [ct.c_void_p]*2
                  + [ct.c_int] + [ct.c_void_p]*8)
    f.restype = ct.c_int

    def posterior(w, h, sd, order=20):
        w, h = [np.ascontiguousarray(a, dtype="d") for a in (w, h)]
        y = np.empty((len(h), w.shape[1]))
        x, a = quad(order)
        drop = np.zeros(1)
        status = f(w.shape[1], len(h), w.ctypes.data, h.ctypes.data, sd, P,
                   x.ctypes.data, a.ctypes.data, order, y.ctypes.data, None,
                   None, None, None, None, None, drop.ctypes.data)
        if status or not np.isfinite(y).all():
            raise ArithmeticError(f"Integration failed {status}")
        return y
    return posterior


def fit(kind, W, initial_bias=0.):
    import torch as t
    t.set_num_threads(1)
    g0=0.05176115997247969  # fitted TMS scale squared, common initialization
    L, M, SEEDS, sd = 5, 128, 5, SD
    k=len(W)//SEEDS
    w=t.tensor(W,dtype=t.float32)
    rng=t.Generator().manual_seed(1160000+L)
    init=t.Generator().manual_seed(1150000+L)
    def repeat(y):
        return t.nn.Parameter(y.repeat_interleave(k,dim=0))
    if kind=='mlp':
        a=t.rand(SEEDS,1,M,generator=init)*2*math.pi
        u=repeat(t.cat([a.cos(),a.sin()],1))
        v=repeat(t.zeros(SEEDS,M,L))
        cut=t.rand(SEEDS,1,M,generator=init)*2-1
        cut[:,:,::2]*=.05
        c=repeat(cut)
        A=repeat(t.zeros(SEEDS,2,L))
        b=repeat(t.zeros(SEEDS,1,L))
        head=[u,v,c,A,b]
        def predict(h):return t.bmm(h,A)+b+t.bmm(t.relu(t.bmm(h,u)+c),v)
    else:
        b=repeat(t.full((SEEDS,1,L),float(initial_bias)))
        if kind=='tied':
            gain=repeat(t.full((SEEDS,1,1),math.log(g0)))
            head=[gain,b]
            def predict(h):return t.relu(t.bmm(h,w)*gain.exp()+b)
        else:
            A=t.nn.Parameter(w.clone()*g0)
            head=[A,b]
            def predict(h):return t.relu(t.bmm(h,A)+b)
    opt=t.optim.Adam(head,lr=.002)
    for j in range(6000):
        opt.param_groups[0]['lr']=.002*(.02+.98*(1+math.cos(math.pi*j/6000))/2)
        x=t.rand(SEEDS,128,L,generator=rng)*(t.rand(SEEDS,128,L,generator=rng)<P)
        z=t.randn(SEEDS,128,2,generator=rng)
        x=x.repeat_interleave(k,0)
        h=t.bmm(x,w.transpose(1,2))+sd*z.repeat_interleave(k,0)
        loss=(predict(h)-x).square().mean((1,2)).sum()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return [x.detach().double().numpy() for x in head]


def neural_error(s, w, head, kind):
    h = s.obs(w, SD)
    if kind == "tied":
        logg, b = head
        return s.loss(np.maximum((h@w)*np.exp(logg)+b, 0))
    if kind == "untied":
        a, b = head
        return s.loss(np.maximum(h@a+b, 0))
    u, v, c, a, b = head
    chunks = np.array_split(h, math.ceil(len(h)/1024))
    y = np.concatenate([x@a+b+np.maximum(x@u+c, 0)@v for x in chunks])
    return s.loss(y.clip(0, 1))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--bayes", type=Path, help="Compiled full_posterior library")
    ap.add_argument("--fresh-bayes", type=Path, help="Recheck column 5 on independent draws with the same library")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--neural", action="store_true", help="Repeat 6,000-step decoder training on each frozen encoder")
    ap.add_argument("--old-bias", action="store_true", help="Also replay both ReLU rows with initial biases of -0.05")
    args = ap.parse_args()
    if args.old_bias and not args.neural:
        ap.error("--old-bias requires --neural")
    if not (args.neural or args.bayes or args.fresh_bayes):
        ap.error("Choose --neural, --bayes LIBRARY or --fresh-bayes LIBRARY")
    s = sample(5)
    W = models()
    names = ["tms", "original", "expanded", "refined", "untied_120k"]
    ref = {(r["model"], r["decoder"]): r for r in rows("refinement/cross_models.csv")}

    def check(name, kind, losses, tolerance=2e-8):
        target = ref[name, kind]
        assert int(target["n"]) == len(s.x) and int(target["fits"]) == len(losses)
        stats = s.stats(np.mean(losses, axis=0))
        print(name, kind, stats["D"], "recorded", target["D"], flush=True)
        for key, value in stats.items():
            np.testing.assert_allclose(value, float(target[key]), atol=tolerance, rtol=0)

    if args.bayes:
        sm.LIB = args.bayes.resolve()
        full = all_sets(sm.LIB)
        for i in range(5):
            ids = [i] if i < 4 else range(4, 25, 5)
            check(names[i], "pairs", [errors(s, W[j], args.threads) for j in ids])
            check(names[i], "full", [errors(s, W[j], args.threads, full, 20) for j in ids])
        # Column 4 was added later. Its scores use order 24 for both rules.
        w = full_bp_matrix()
        h = s.obs(w, SD)[::53]
        for kind, posterior in (("pairs", sm.solve), ("full", full)):
            gap = np.max(np.abs(posterior(w, h, SD, order=24) - posterior(w, h, SD, order=40)))
            if gap >= 1e-8:
                raise ArithmeticError(f"Full-posterior BP quadrature check failed for {kind}: {gap}")
            check("full_bp", kind, [errors(s, w, args.threads, posterior, 24)])
    if args.fresh_bayes:
        sm.LIB = args.fresh_bayes.resolve()
        full = all_sets(sm.LIB)
        test = sm.Sample(5, [12288, 131072, 393216, 65536, 8192, 4096], 63847000)
        targets = {r["model"]: r for r in rows("decoder_check/continuation.csv") if r["sample"] == "fresh"}
        for name, posterior, order, higher in (("pairs", sm.solve, 24, 40), ("full", full, 20, 32)):
            losses = []
            for rep, w in enumerate(W[4::5]):
                h = test.obs(w, SD)[::101]
                gap = np.max(np.abs(posterior(w, h, SD, order=order) - posterior(w, h, SD, order=higher)))
                print("higher order", name, rep, len(h), gap, flush=True)
                assert gap < 1e-10
                losses.append(errors(test, w, args.threads, posterior, order))
            stats = test.stats(np.mean(losses, axis=0))
            print("fresh", name, stats["D"], "recorded", targets[name]["D"], flush=True)
            for key, value in stats.items():
                np.testing.assert_allclose(value, float(targets[name][key]), atol=2e-8, rtol=0)
    if args.neural:
        tms_relu = {}
        # Use the same five seed streams without changing the original batches.
        adjusted = np.repeat(full_bp_matrix()[None], 5, axis=0)
        recorded = {(r["decoder"], int(r["rep"])): float(r["D"])
                    for r in rows("refinement/cross_by_run.csv") if r["model"] == "full_bp"}
        for kind in ["tied", "untied", "mlp"]:
            h = fit(kind, W)
            for i in range(5):
                losses = [neural_error(s, W[j], [a[j] for a in h], kind) for j in range(i, 25, 5)]
                check(names[i], kind, losses, 1e-4)
                if i == 0 and kind in ("tied", "untied"):
                    tms_relu[kind] = np.mean(losses, axis=0)
            head = fit(kind, adjusted)
            losses = [neural_error(s, w, [a[j] for a in head], kind)
                      for j, w in enumerate(adjusted)]
            check("full_bp", kind, losses, 1e-4)
            np.testing.assert_allclose([s.score(e) for e in losses],
                                       [recorded[kind, j] for j in range(5)], atol=1e-4, rtol=0)
        # The runs share test draws. Average losses across runs before taking
        # the paired difference so the interval reflects only test sampling.
        gap = s.stats(tms_relu["tied"] - tms_relu["untied"])
        print("Pentagon, tied minus untied, paired test", gap, flush=True)
        if args.old_bias:
            old = {(r["model"], r["decoder"]): r for r in rows("decoder_check/bias_comparison.csv")
                   if r["sample"] == "figure"}
            for kind in ("tied", "untied"):
                h = fit(kind, W, initial_bias=-.05)
                for i, name in enumerate(names):
                    target = old[name, kind]
                    scores = [s.score(neural_error(s, W[j], [a[j] for a in h], kind)) for j in range(i, 25, 5)]
                    print(name, kind, "bias -0.05", np.mean(scores), flush=True)
                    np.testing.assert_allclose(scores, [float(target[f"negative_run_{j}"]) for j in range(5)],
                                               atol=1e-4, rtol=0)
        long = rows("refinement/long_heads.csv")
        losses = []
        for rep in range(5):
            group = sorted([r for r in long if int(r["rep"]) == rep], key=lambda r: int(r["feature"]))
            a, b, bias = np.array([[float(r[k]) for r in group] for k in ("v1", "v2", "bias")])
            losses.append(neural_error(s, W[5*rep+4], [np.stack([a, b]), bias], "untied"))
        check(names[4], "untied_as_trained", losses)


if __name__ == "__main__":
    main()
