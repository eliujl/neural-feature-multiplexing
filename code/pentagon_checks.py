"""Replay the pentagon population Hessians and, with --train, both figure panels.

The encoder and readout store the five directions as rows. The integrated
objective is local to the regular pentagon. Its endpoint formula divides by
dot products, so it is unsuitable near an orthogonal pair of directions.
"""
import argparse
import math
from itertools import product

import numpy as np
import torch as t

from score_maps import P, SD, Sample, rows
from verify_crossover import models


N = 5
GAIN = .05162758529321997
BIAS = -.2463288624809233
COUNTS = [8192, 131072, 262144, 65536, 16384, 8192]


def regular():
    angles = np.arange(5) * 2 * np.pi / 5
    scale = np.sqrt(2 * GAIN / (5 * (P / 3 - P**2 / 4)))
    return np.stack([np.cos(angles), np.sin(angles)], 1) * scale


def power(w):
    """Expected signal power per coordinate, before normalization."""
    return ((P / 3 - P**2 / 4) * w.square().sum((-2, -1))
            + (P**2 / 4) * w.sum(-2).square().sum(-1)) / 2


def population(untied):
    # An inactive feature contributes no integral. Each active uniform
    # amplitude gives the difference between the upper and lower endpoints.
    state = t.tensor(list(product((0, 1, 2), repeat=5)))
    active = state != 0
    upper = (state == 2).double()
    count = active.sum(1)
    prob = P**count.double() * (1-P)**(5-count.double())
    sign = (-1.)**(state == 1).sum(1)

    def risk(params):
        w = params[:10].reshape(5, 2)
        v = params[10:20].reshape(5, 2) if untied else w
        b = params[-5:]
        a = v @ w.T
        if a.abs().min() < .05:
            raise ValueError("Near-zero projection in the local integration formula")
        noise = SD * power(w).sqrt() * v.norm(dim=1)
        q = upper @ a.T + b
        # Gaussian positive-part moments M_k(q) at every vertex.
        z = q / noise
        cdf = .5 * t.erfc(-z / math.sqrt(2))
        moments = [cdf, q * cdf + noise * t.exp(-.5 * z.square()) / math.sqrt(2 * math.pi)]
        for k in range(2, 8):
            moments.append(q * moments[-1] + (k-1) * noise.square() * moments[-2])
        denom = t.where(active[:, :, None], a.T[None, :, :], 1.).prod(1)
        terms = t.zeros_like(q)
        for k in range(6):
            # Integrating the squared ReLU repeatedly yields 2 M_(k+2)/(k+2)!.
            # Its derivative in a_ii at fixed noise is 2 E[x_i ReLU_i].
            square = moments[k+2]
            cross = (k+2) * upper * moments[k+1] - square * active / a.diagonal()
            terms = terms + (count == k)[:, None].double() * 2 / math.factorial(k+2) * (square - cross)
        return 1 + ((prob * sign)[:, None] * terms / denom).sum() / (5 * P / 3)

    return risk


def curvature():
    archive = rows("pentagon/spectrum.csv")
    w = t.tensor(regular(), dtype=t.float64).flatten()
    b = t.full((5,), BIAS, dtype=t.float64)
    for name, untied in (("tied", False), ("untied", True)):
        risk = population(untied)
        params = t.cat([w, w, b] if untied else [w, b])
        d = risk(params)
        gradient = t.autograd.functional.jacobian(risk, params)
        hessian = t.autograd.functional.hessian(risk, params)
        eigen, vectors = t.linalg.eigh(hessian)
        expected = sorted((r for r in archive if r["architecture"] == name), key=lambda r: int(r["index"]))
        np.testing.assert_allclose(float(d), float(expected[0]["D"]), atol=1e-11, rtol=0)
        np.testing.assert_allclose(eigen.numpy(), [float(r["eigenvalue"]) for r in expected], atol=1e-8, rtol=0)
        assert gradient.abs().max() < 1e-9
        assert int((eigen < -1e-8).sum()) == (2 if untied else 0)
        assert int((eigen.abs() < 1e-8).sum()) == (2 if untied else 1)
        print(name, "D", float(d), "gradient max", float(gradient.abs().max()), "eigenvalues", eigen.tolist())
        if untied:
            for block in (hessian[:10, :10], hessian[10:, 10:]):
                smallest = float(t.linalg.eigvalsh(block)[0])
                print("Single block minimum", smallest)
                assert smallest > 0
        # Direct differences on both sides along each negative mode, or
        # the lowest positive mode after removing common rotation for tied.
        for i in ([0, 1] if untied else [1]):
            step = 1.e-4
            delta = step * vectors[:, i]
            left, right = risk(params-delta) - d, risk(params+delta) - d
            assert (max(left, right) < 0 if untied else min(left, right) > 0)
            np.testing.assert_allclose(float((left+right)/step**2), float(eigen[i]), atol=2e-6)


def batch(generator, size):
    x = t.rand(N, size, 5, generator=generator)
    return x * (t.rand(N, size, 5, generator=generator) < P)


def update(opt, loss, j, steps):
    opt.param_groups[0]["lr"] = .002 * (.02 + .98 * .5 * (1 + math.cos(math.pi*j/steps)))
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()


def frozen(test):
    # Same fitted TMS encoder as in column 1. Refit the gain in every arm.
    matrix = models()[0]
    w = t.tensor(matrix.T, dtype=t.float32)[None].repeat(3*N, 1, 1)
    gain = t.nn.Parameter(t.full((3*N, 1, 1), math.log(.05176115997247969)))
    shared = t.nn.Parameter(t.zeros(N, 1, 1))
    separate = t.nn.Parameter(t.zeros(N, 1, 5))

    def offsets():
        return t.cat([t.zeros_like(separate), shared.expand(-1, -1, 5), separate])

    opt = t.optim.Adam([gain, shared, separate], lr=.002)
    xgen = t.Generator().manual_seed(24151226)
    zgen = t.Generator().manual_seed(24151227)
    for j in range(6000):
        x = batch(xgen, 1024).repeat(3, 1, 1)
        noise = t.randn(N, 1024, 2, generator=zgen).repeat(3, 1, 1)
        h = t.bmm(x, w) + SD * noise
        y = t.relu(t.bmm(h, w.transpose(1, 2)) * gain.exp() + offsets())
        update(opt, (y-x).square().mean((1, 2)).sum(), j, 6000)
    projection = test.obs(matrix, SD) @ matrix
    ref = {(r["condition"], int(r["run"])): r for r in rows("pentagon/fixed_bias.csv")}
    for arm, key in enumerate(("zero", "shared", "separate")):
        values = []
        for rep in range(N):
            i = arm*N + rep
            b = offsets()[i].detach().double().numpy()[0]
            g = gain[i].exp().item()
            score = test.score(test.loss(np.maximum(projection*g+b, 0)))
            expected = ref[key, rep]
            np.testing.assert_allclose(score, float(expected["D"]), atol=1e-5, rtol=0)
            np.testing.assert_allclose(b, [float(expected[f"b{k}"]) for k in range(1, 6)], atol=5e-4, rtol=0)
            values.append(score)
        print(key, "D", np.mean(values), flush=True)


def joint(test):
    # Raw scaling absorbs the positive gain. The same Gaussian noise after
    # normalizing w is obtained by multiplying it by sqrt(power(w)) here.
    w = t.nn.Parameter(t.tensor(regular(), dtype=t.float32)[None].repeat(2*N, 1, 1))
    v = t.nn.Parameter(w[:N].detach().clone())
    b = t.nn.Parameter(t.full((2*N, 1, 5), BIAS))
    rng = t.Generator().manual_seed(177051215)
    opt = t.optim.Adam([w, v, b], lr=.002)
    ref = {(r["arm"], int(r["step"])): r for r in rows("pentagon/joint_training.csv")}

    @t.no_grad()
    def check(step):
        raw = w.double().numpy()
        scale = np.sqrt(((P/3-P**2/4)*(raw**2).sum((1, 2)) + (P**2/4)*(raw.sum(1)**2).sum(1))/2)
        encoder = raw / scale[:, None, None]
        decoder = np.concatenate([raw[:N], v.double().numpy()]) * scale[:, None, None]
        for arm, name in enumerate(("Tied", "Untied")):
            expected = ref[name, step]
            scores = []
            for rep in range(N):
                i = N*arm + rep
                h = test.obs(encoder[i].T, SD)
                y = np.maximum(h @ decoder[i].T + b[i].double().numpy(), 0)
                scores.append(test.score(test.loss(y)))
            print(name, step, np.mean(scores), "recorded", expected["D"], flush=True)
            if step == 0:
                np.testing.assert_allclose(scores, float(expected["D"]), atol=1e-7, rtol=0)
            if step == 16000:
                lengths = np.linalg.norm(encoder[arm*N:(arm+1)*N], axis=2)
                ratios = lengths.max(1) / lengths.min(1)
                print("Final norm ratios", ratios, flush=True)
                assert (np.all(ratios < 1.1) if arm == 0 else np.all(ratios > 2))
                np.testing.assert_allclose(np.mean(scores), float(expected["D"]), atol=.002, rtol=0)

    check(0)
    for j in range(16000):
        x = batch(rng, 128).repeat(2, 1, 1)
        z = t.randn(N, 128, 2, generator=rng).repeat(2, 1, 1)
        h = t.bmm(x, w) + SD * power(w).sqrt()[:, None, None] * z
        y = t.relu(t.bmm(h, t.cat([w[:N], v]).transpose(1, 2)) + b)
        update(opt, (y-x).square().mean((1, 2)).sum(), j, 16000)
        if ("Tied", j+1) in ref:
            check(j+1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", action="store_true", help="Also retrain both panels on CPU")
    args = parser.parse_args()
    t.set_num_threads(1)
    curvature()
    if args.train:
        test = Sample(5, COUNTS, 38151226)
        frozen(test)
        joint(test)
