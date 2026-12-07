#!/usr/bin/env python3
"""Gradient-trained feature re-packing stress test.

Tied-weight sparse binary autoencoder; two incompatible planted matchings.
Synthetic data, NOT a trained language model.
"""
import csv
import argparse
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(1)
N, L, K = 8, 16, 4
SIGMA = 0.18
PA = np.arange(L).reshape(N, 2)
PB = np.array([[(2*i+1) % L, (2*i+2) % L] for i in range(N)], dtype=int)
TIMES = (0, 10, 25, 50, 100, 200, 250, 300, 400, 500)
PROTOCOLS = ("B1000", "B500", "A_B_continue", "A_B_decay")

def make_data(seed, matching, m):
    rng = np.random.default_rng(seed)
    order = np.argpartition(rng.random((m, N)), K-1, axis=1)[:, :K]
    side = rng.integers(0, 2, size=(m, K))
    indices = matching[order, side]
    out = np.zeros((m, L), dtype=np.float32)
    out[np.arange(m)[:, None], indices] = 1
    return torch.from_numpy(out)

class TiedSparseAE(nn.Module):
    def __init__(self):
        super().__init__()
        self.W = nn.Parameter(torch.randn(N, L)*0.25)
        self.bias = nn.Parameter(torch.full((L,), -3.0))
        self.loggain = nn.Parameter(torch.tensor(2.0))

    def forward(self, x, noise=0.0, generator=None):
        w = F.normalize(self.W, dim=0)
        h = x @ w.T
        if noise:
            h = h + noise * torch.randn(h.shape, generator=generator)
        return torch.exp(self.loggain) * (h @ w) + self.bias

@torch.no_grad()
def evaluate(net, x, matching, q):
    logits = net(x)
    pred = logits > 0
    loss = F.binary_cross_entropy_with_logits(logits, x).item()
    exact = (pred == (x > 0)).all(dim=1).float().mean().item()
    recall = ((pred & (x > 0)).float().sum() / x.sum()).item()
    w = F.normalize(net.W, dim=0)
    gram = (w.T @ w).numpy()
    cp = float(gram[matching[:, 0], matching[:, 1]].mean())
    chi = float(N * (q * gram**2).sum() / q.sum())
    return dict(loss=loss, exact=exact, recall=recall, cos_pair=cp, chi=chi)

def run_seed(seed, which, trA, trB, va, vb, qA, qB):
    torch.manual_seed(1000 + seed)
    model = TiedSparseAE()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.005)
    rngA = np.random.default_rng(2000 + seed)
    rngB = np.random.default_rng(3000 + seed)
    generator = torch.Generator().manual_seed(4000 + seed)
    traj = []

    def steps(x, n, rng):
        for _ in range(n):
            ids = torch.from_numpy(rng.integers(0, len(x), size=256))
            batch = x[ids]
            loss = F.binary_cross_entropy_with_logits(
                model(batch, noise=SIGMA, generator=generator), batch
            )
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

    # Phase 1 (500 steps) determines the history before training on B.
    if which == "B1000":
        steps(trB, 500, rngB)
    elif which in ("A_B_continue", "A_B_decay"):
        steps(trA, 500, rngA)
    # B500: no phase 1.

    if which == "A_B_decay":
        for pg in optimizer.param_groups:
            pg["lr"] = 0.0005

    for t in TIMES:
        if t > 0:
            steps(trB, t - traj[-1]["b_step"] if traj else t, rngB)
        r = evaluate(model, vb, PB, qB)
        ar = evaluate(model, va, PA, qA)
        traj.append(dict(
            seed=seed, protocol=which, b_step=t, bce_B=r["loss"],
            exact_B=r["exact"], recall_B=r["recall"], chi_B=r["chi"],
            cos_B=r["cos_pair"], bce_A=ar["loss"], cos_A=ar["cos_pair"]
        ))
    return traj

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--protocols", type=str, default=",".join(PROTOCOLS),
                        help="comma-separated subset of " + ",".join(PROTOCOLS))
    parser.add_argument("--output", type=str, default="gradient_results.csv")
    args = parser.parse_args()
    if args.seeds < 1:
        parser.error("--seeds must be positive")
    trA = make_data(101, PA, 30000)
    trB = make_data(202, PB, 30000)
    va = make_data(303, PA, 4000)
    vb = make_data(404, PB, 4000)
    protocols = args.protocols.split(",")
    unknown = sorted(set(protocols) - set(PROTOCOLS))
    if unknown:
        parser.error("unknown protocol(s): " + ",".join(unknown))
    aa = va.numpy().astype(np.float64)
    bb = vb.numpy().astype(np.float64)
    qA = aa.T @ aa / len(va)
    qB = bb.T @ bb / len(vb)
    np.fill_diagonal(qA, 0)
    np.fill_diagonal(qB, 0)
    rows = []
    for i in range(args.seeds):
        for protocol in protocols:
            rows.extend(run_seed(i, protocol, trA, trB, va, vb, qA, qB))
        print("seed", i+1, "of", args.seeds, flush=True)
    output = Path(args.output)
    if output.name == args.output:            # a bare file name goes beside this script
        output = Path(__file__).with_name(args.output)
    with output.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("\nSUMMARY: MEAN +/- SD OVER SEEDS")
    for p in protocols:
        data = [r for r in rows if r["protocol"] == p and r["b_step"] == 500]
        metrics = ["bce_B", "exact_B", "chi_B", "cos_B", "bce_A"]
        txt = " ".join(
            f"{key}={np.mean([r[key] for r in data]):.5f}"
            f"+/-{np.std([r[key] for r in data], ddof=1) if len(data) > 1 else float('nan'):.5f}"
            for key in metrics
        )
        print(p, txt)
    print("saved", output)

if __name__ == "__main__":
    main()
