"""Claude's independent checks of the decoder and pentagon results (numpy only).

1. ReLU decoders on frozen five-feature encoders, starting biases at zero. A numpy port of the
   6,000-step training in verify_crossover.fit (Adam, cosine learning rate 0.002 -> 0.00004,
   128 draws per step, five runs, V = g0 W or gain g0), with its own random streams. Scored on the
   opening figure's 638,976 draws (score_refinement.sample(5)). Encoders: the TMS fit and the three
   original Powell designs of section 3, plus the expanded and refined encoders and Full-posterior BP.
2. Untied ReLU error split by feature on the Powell encoders and Full-posterior BP: which output stays almost constant.
3. Training from the exact regular pentagon at the tied optimum (W = V = sqrt(c) W_reg,
   b = -0.2463288625): tied and untied, 16,000 Adam steps of 128 draws, five runs.
4. Hessian of the sample loss at that point, by central differences of the exact sample gradient.

Writes ../data/claude_check/*.csv. Run from this folder: python claude_checks.py
"""
import csv
import math
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_maps import P, SD
from score_refinement import sample, select, matrix, full_bp_matrix as full_bp

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "claude_check"
L, S = 5, 5
G0 = 0.05176115997247969
M = (P/3 - P*P/4) * np.eye(L) + (P*P/4) * np.ones((L, L))


def write(name, rows):
    OUT.mkdir(exist_ok=True)
    with open(OUT / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def frozen(design):
    r, = [r for r in csv.DictReader(open(HERE.parent / "data" / "frozen_22ed2c2.csv"))
          if r["L"] == "5" and float(r["sd"]) == 0.01 and r["start"] == design]
    return np.array([[float(r[f"w{i}_{j}"]) for j in range(1, 6)] for i in (1, 2)])


def train_relu(W, kind, seed, steps=6000, batch=128, bias0=0.0):
    """Five independent runs at once; returns per-run parameters."""
    rng = np.random.default_rng(seed)
    b = np.full((S, L), bias0)
    if kind == "tied":
        theta = [np.full(S, math.log(G0)), b]
    else:
        theta = [np.repeat((G0 * W)[None], S, 0), b]
    m = [np.zeros_like(p) for p in theta]
    v = [np.zeros_like(p) for p in theta]
    for j in range(steps):
        lr = .002 * (.02 + .98 * (1 + math.cos(math.pi * j / steps)) / 2)
        x = rng.random((S, batch, L)) * (rng.random((S, batch, L)) < P)
        h = x @ W.T + SD * rng.standard_normal((S, batch, 2))
        if kind == "tied":
            u = h @ W
            g = np.exp(theta[0])[:, None, None]
            pre = u * g + theta[1][:, None, :]
        else:
            pre = np.einsum("sbi,sij->sbj", h, theta[0]) + theta[1][:, None, :]
        r = np.maximum(pre, 0) - x
        d = (2 / (batch * L)) * r * (pre > 0)
        if kind == "tied":
            grads = [np.sum(d * u * g, axis=(1, 2)), d.sum(1)]
        else:
            grads = [np.einsum("sbi,sbj->sij", h, d), d.sum(1)]
        for k, gr in enumerate(grads):
            m[k] = .9 * m[k] + .1 * gr
            v[k] = .999 * v[k] + .001 * gr * gr
            theta[k] -= lr * (m[k] / (1 - .9 ** (j + 1))) / (np.sqrt(v[k] / (1 - .999 ** (j + 1))) + 1e-8)
    return theta


def predict(theta, kind, W, h, s):
    if kind == "tied":
        return np.maximum((h @ W) * math.exp(theta[0][s]) + theta[1][s], 0)
    return np.maximum(h @ theta[0][s] + theta[1][s], 0)


def check_frozen():
    test = sample(5)
    start, best = select(5)
    enc = {"tms": frozen("tms"), "equal": frozen("equal"), "ratio2": frozen("ratio2"),
           "original": frozen("main"), "expanded": matrix(start["expanded"]), "refined": matrix(best["expanded"]),
           "full_bp": full_bp()}
    gap = np.abs(enc["original"] - matrix(start["original"])).max()
    print(f"frozen 'main' vs figure column 2: max |difference| {gap:.1e}")
    scores, features = [], []
    prob = test.coef / test.coef.sum()
    for name, W in enc.items():
        h = test.obs(W, SD)
        norms = np.linalg.norm(W, axis=0)
        for kind in ("tied", "untied"):
            theta = train_relu(W, kind, seed=8100 + 10 * list(enc).index(name) + (kind == "untied"))
            Ds = []
            for s in range(S):
                y = predict(theta, kind, W, h, s)
                e = test.loss(y)
                Ds.append(test.score(e))
                scores.append(dict(encoder=name, decoder=kind, run=s, D=test.score(e)))
                if kind == "untied" and name in ("original", "expanded", "refined", "full_bp"):
                    pre = h @ theta[0][s] + theta[1][s]
                    for i in range(L):
                        features.append(dict(encoder=name, run=s, feature=i + 1, column_norm=norms[i],
                                             D_part=float(test.coef @ (test.x[:, i] - y[:, i]) ** 2),
                                             positive_share=float(prob @ (pre[:, i] > 0))))
            print(f"{name:9s} {kind:6s} D mean {np.mean(Ds):.5f} (runs {min(Ds):.5f}-{max(Ds):.5f})", flush=True)
    write("frozen_relu_zero_bias.csv", scores)
    write("untied_by_feature.csv", features)


def q_of(W):
    return 0.5 * np.einsum("ij,jk,ik->", W, M, W)


def loss_grad(W, V, b, x, z, tied, need_grad=True):
    s = math.sqrt(q_of(W))
    h = x @ W.T + SD * s * z
    pre = h @ V + b
    r = np.maximum(pre, 0) - x
    n = len(x); norm = n * L * P / 3
    loss = float(np.sum(r * r)) / norm
    if not need_grad:
        return loss
    d = (2 / norm) * r * (pre > 0)
    dV = h.T @ d
    dh = d @ V.T
    dW = dh.T @ x + (np.sum(dh * (SD * z)) / (2 * s)) * (W @ M)
    if tied:
        dW, dV = dW + dV, np.zeros_like(dV)
    return loss, dW, dV, d.sum(0)


def check_pentagon():
    ang = 2 * np.pi * np.arange(L) / L
    Wreg = math.sqrt(2 / (L * (P/3 - P*P/4))) * np.vstack([np.cos(ang), np.sin(ang)])
    W0 = math.sqrt(0.0516275853) * Wreg
    b0 = np.full(L, -0.2463288625)
    rng = np.random.default_rng(20261215)
    xt = (rng.random((1 << 22, L)) < P) * rng.random((1 << 22, L)); zt = rng.standard_normal((1 << 22, 2))
    rows = [dict(arm="start", run=-1, D=loss_grad(W0, W0, b0, xt, zt, True, False), norm_ratio=1.0)]
    for run in range(5):
        for tied in (True, False):
            W, V, b = W0.copy(), W0.copy(), b0.copy()
            par = [W, V, b]; m = [np.zeros_like(p) for p in par]; v = [np.zeros_like(p) for p in par]
            r2 = np.random.default_rng(1000 + run)
            for j in range(16000):
                lr = .002 * (.02 + .98 * .5 * (1 + math.cos(math.pi * j / 16000)))
                x = (r2.random((128, L)) < P) * r2.random((128, L)); z = r2.standard_normal((128, 2))
                _, *gr = loss_grad(W, V, b, x, z, tied)
                for k in range(3):
                    if tied and k == 1:
                        continue
                    m[k] = .9 * m[k] + .1 * gr[k]; v[k] = .999 * v[k] + .001 * gr[k] ** 2
                    par[k] -= lr * (m[k] / (1 - .9 ** (j + 1))) / (np.sqrt(v[k] / (1 - .999 ** (j + 1))) + 1e-8)
                if tied:
                    V[...] = W
            n = np.linalg.norm(W, axis=0)
            rows.append(dict(arm="tied" if tied else "untied", run=run,
                             D=loss_grad(W, V, b, xt, zt, tied, False), norm_ratio=n.max() / n.min()))
            print(rows[-1], flush=True)
    write("pentagon_training.csv", rows)
    hx = (np.random.default_rng(777).random((1 << 22, L)) < P) * np.random.default_rng(778).random((1 << 22, L))
    hz = np.random.default_rng(779).standard_normal((1 << 22, 2))
    spec = []
    for tied in (True, False):
        def grad(t):
            W = t[:10].reshape(2, L)
            V, b = (W, t[10:]) if tied else (t[10:20].reshape(2, L), t[20:])
            _, dW, dV, db = loss_grad(W, V, b, hx, hz, tied)
            return np.concatenate([dW.ravel(), db] if tied else [dW.ravel(), dV.ravel(), db])
        t0 = np.concatenate([W0.ravel(), b0] if tied else [W0.ravel(), W0.ravel(), b0])
        for eps in (2e-3, 5e-3):
            H = np.column_stack([(grad(t0 + eps * e) - grad(t0 - eps * e)) / (2 * eps) for e in np.eye(len(t0))])
            for i, ev in enumerate(np.sort(np.linalg.eigvalsh((H + H.T) / 2))):
                spec.append(dict(architecture="tied" if tied else "untied", step=eps, index=i, eigenvalue=ev))
    write("pentagon_hessian.csv", spec)
    for arch in ("tied", "untied"):
        for eps in (2e-3, 5e-3):
            ev = np.array([r["eigenvalue"] for r in spec if r["architecture"] == arch and r["step"] == eps])
            print(arch, eps, "negative", int((ev < -5e-3).sum()), "near zero", int((abs(ev) <= 5e-3).sum()),
                  "positive", int((ev > 5e-3).sum()), "lowest", np.round(ev[:3], 4))


if __name__ == "__main__":
    check_frozen()
    check_pentagon()
