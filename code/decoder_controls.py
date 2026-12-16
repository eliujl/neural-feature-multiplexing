"""Reproduce decoder training diagnostics with CPU PyTorch on the archived matrices.

Run --relu for the last-column intervention. Use --mlp-run 0 through 4 for the
five longer MLP repeats. Neither mode adjusts encoder weights or reads external
checkpoints. Small numeric differences across PyTorch versions can accumulate.
"""
import argparse
import math

import numpy as np
import torch as t

from score_maps import P, SD, Sample, rows
from score_refinement import sample
from verify_crossover import fit, models, neural_error

NAMES = ["tms", "original", "expanded", "refined", "untied_120k"]
G0 = 0.05176115997247969


def tests():
    return {"figure": sample(5), "fresh": Sample(5, [12288, 131072, 393216, 65536, 8192, 4096], 63847000)}


def rate(step, start, end, peak, floor=.01):
    factor = .5 * (1 + math.cos(math.pi * (step - start) / (end - start)))
    return peak * (floor + (1 - floor) * factor)


def draw(rng, shape):
    return t.rand(*shape, generator=rng) * (t.rand(*shape, generator=rng) < P)


def parameters(*arrays):
    return [t.nn.Parameter(t.as_tensor(x, dtype=t.float32).clone()) for x in arrays]


def relu_check():
    matrices = models()[4::5]
    w = t.tensor(matrices, dtype=t.float32)
    s = tests()
    long = rows("refinement/long_heads.csv")
    heads = np.array([[list(map(float, [r["v1"], r["v2"], r["bias"]]))
                       for r in sorted(long, key=lambda r: int(r["feature"])) if int(r["rep"]) == rep]
                      for rep in range(5)]).transpose(0, 2, 1)
    reference = {(r["sample"], r["model"]): float(r["D"]) for r in rows("decoder_check/continuation.csv")}
    curve = {(int(r["step"]), r["method"]): float(r["D"]) for r in rows("decoder_check/figure_learning.csv")}

    def measure(A, b, labels, step, intervention=False):
        aa, bb = [z.detach().double().numpy() for z in (A, b)]
        for i, name in enumerate(labels):
            key = name + "_" + (str(step) if intervention else f"{step//1000}k")
            for label, data in s.items():
                target = reference.get((label, key))
                if target is None and label == "figure":
                    target = curve.get((step, name))
                if target is None:
                    continue
                loss = [neural_error(data, m, [aa[j], bb[j]], "untied")
                        for j, m in zip(range(i, len(aa), len(labels)), matrices)]
                d = data.score(np.mean(loss, axis=0))
                print(label, key, d, "recorded", target, flush=True)
                np.testing.assert_allclose(d, target, atol=1e-4, rtol=0)

    # Only the decoder changes. A fresh Adam state starts at step 0 and again at 6k.
    init = w * G0
    neg = t.full((5, 1, 5), -.05)
    A, b = parameters(t.stack([t.Tensor(heads[:, :2]), init, init], 1).reshape(-1, 2, 5),
                      t.stack([t.Tensor(heads[:, 2:]), neg, t.zeros_like(neg)], 1).reshape(-1, 1, 5))
    for left, right, peak, seed in [(0, 6000, .002, 1160005), (6000, 60000, .001, 61174000),
                                    (60000, 120000, .00025, 61273000)]:
        if left != 60000:
            opt = t.optim.Adam([A, b], lr=peak)
        rng = t.Generator().manual_seed(seed)
        for j in range(left, right):
            opt.param_groups[0]["lr"] = rate(j, left, right, peak, .02 if left == 0 else .01)
            x = draw(rng, (5, 128, 5))
            h = t.bmm(x, w.transpose(1, 2)) + SD * t.randn(5, 128, 2, generator=rng)
            y = t.relu(t.bmm(h.repeat_interleave(3, 0), A) + b)
            loss = (y - x.repeat_interleave(3, 0)).square().mean((1, 2)).sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            if j + 1 == 6000:
                stalled = [q[1::3].detach().clone() for q in (A, b)]
            if j + 1 in (1000, 3000, 6000, 12000, 24000, 60000, 120000):
                measure(A, b, ["retained", "restart", "bias0"], j + 1)

    # Give copies of the stalled fits the same further batches. In one copy
    # change just the two intercepts associated with the smallest column norms.
    A, b = parameters(*(q.repeat_interleave(2, 0) for q in stalled))
    weak = np.argsort(np.linalg.norm(matrices, axis=1), axis=1)[:, :2]
    with t.no_grad():
        for j, ids in enumerate(weak):
            b[2*j+1, 0, ids] = 0.
    rng = t.Generator().manual_seed(64174000)
    opt = t.optim.Adam([A, b], lr=.002)
    counts = t.zeros(3, 10, 5, dtype=t.long)
    for j in range(6000):
        opt.param_groups[0]["lr"] = rate(j, 0, 6000, .002, .02)
        x = draw(rng, (5, 128, 5))
        h = t.bmm(x, w.transpose(1, 2)) + SD * t.randn(5, 128, 2, generator=rng)
        z = x.repeat_interleave(2, 0)
        y = t.relu(t.bmm(h.repeat_interleave(2, 0), A) + b)
        counts += t.stack([(z > 0).sum(1), (y > 0).sum(1), ((y > 0) & (z > 0)).sum(1)])
        opt.zero_grad(set_to_none=True)
        (y - z).square().mean((1, 2)).sum().backward()
        opt.step()
    measure(A, b, ["unchanged", "revived"], 6000, intervention=True)
    for r in rows("decoder_check/rescue_train.csv"):
        rep, arm, u = int(r["rep"]), int(r["intervention"]), int(r["feature"]) - 1
        assert u == weak[rep, int(r["rank"]) - 1]
        print(rep, arm, u + 1, counts[:, 2*rep+arm, u].tolist(),
              "recorded", [int(r[k]) for k in ("active", "fired", "fired_on_active")])


def mlp_check(rep, stop):
    matrices = models()
    start = fit("mlp", matrices)
    s = tests()
    reference = {(r["sample"], int(r["step"]), r["model"]): float(r[f"run_{rep}"])
                 for r in rows("decoder_check/mlp_training.csv") if int(r["step"]) <= stop}
    # The last column was run separately. Repeat its batch stream for the other
    # four, retaining the original order and batching for numerical replay.
    for single in (False, True):
        idx = 5*rep + 4 if single else slice(5*rep, 5*rep + 4)
        w = t.tensor(matrices[idx], dtype=t.float32)
        u, v, c, A, b = params = parameters(*(a[idx] for a in start))
        rng = t.Generator().manual_seed(61123500 + rep*1200)
        for left, right, peak in [(6000, 60000, .001), (60000, 120000, .0005),
                                  (120000, 180000, .0004), (180000, 240000, .00018)]:
            if left >= stop:
                break
            if left != 180000:
                opt = t.optim.Adam(params, lr=peak)
            for j in range(left, right):
                opt.param_groups[0]["lr"] = rate(j, left, right, peak)
                x = draw(rng, (128, 5))
                h = x @ w.transpose(-1, -2) + SD * t.randn(128, 2, generator=rng)
                if single:
                    y = h @ A + b + t.relu(h @ u + c) @ v
                else:
                    y = t.bmm(h, A) + b + t.bmm(t.relu(t.bmm(h, u) + c), v)
                opt.zero_grad(set_to_none=True)
                (y - x).square().mean((-2, -1)).sum().backward()
                opt.step()
            for i in ([4] if single else range(4)):
                head = [(q if single else q[i]).detach().double().numpy() for q in params]
                for label, data in s.items():
                    d = data.score(neural_error(data, matrices[5*rep+i], head, "mlp"))
                    print(label, right, NAMES[i], rep, d, "recorded", reference[label, right, NAMES[i]], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--relu", action="store_true")
    parser.add_argument("--mlp-run", type=int, choices=range(5))
    parser.add_argument("--stop", type=int, default=240000, choices=[60000, 120000, 180000, 240000])
    args = parser.parse_args()
    if not args.relu and args.mlp_run is None:
        parser.error("Choose --relu or --mlp-run REPEAT")
    t.set_num_threads(1)
    if args.relu:
        relu_check()
    if args.mlp_run is not None:
        mlp_check(args.mlp_run, args.stop)
