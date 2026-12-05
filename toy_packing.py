#!/usr/bin/env python3
"""Reproducible antipodal-pair test of statistical feature multiplexing.

All settings and results concern a constrained synthetic encoder/decoder,
NOT a gradient-trained neural network or language model.
Requires numpy only.
"""
import csv
from pathlib import Path
import numpy as np

SEED = 20261120
N, L, K = 8, 16, 4
SIGMA, THRESH = 0.18, 0.50
N_TRAIN, N_TEST = 10_000, 100_000
rng = np.random.default_rng(SEED)


def structured_activations(n_rows, pairing):
    """Exactly K occupied pairs, one randomly chosen member per occupied pair."""
    u = rng.random((n_rows, N))
    chosen_pairs = np.argpartition(u, K-1, axis=1)[:, :K]
    side = rng.integers(0, 2, size=(n_rows, K))
    selected = pairing[chosen_pairs, side]
    a = np.zeros((n_rows, L), dtype=np.int8)
    a[np.arange(n_rows)[:, None], selected] = 1
    return a


def uniform_activations(n_rows):
    """Exactly K active features, selected uniformly among all L features."""
    scores = rng.random((n_rows, L))
    chosen = np.argpartition(scores, K-1, axis=1)[:, :K]
    a = np.zeros((n_rows, L), dtype=np.int8)
    a[np.arange(n_rows)[:, None], chosen] = 1
    return a


def discover_exclusive_pairs(activations):
    """Specialized greedy matcher, valid in this planted-pair experiment only."""
    co = activations.astype(np.int64).T @ activations.astype(np.int64)
    available = set(range(L))
    pairs = []
    while available:
        i = min(available)
        available.remove(i)
        j = min(available, key=lambda x: (co[i, x], x))
        available.remove(j)
        pairs.append((i, j))
    return np.asarray(pairs, dtype=int)


def recover(activations, pairing):
    # Each pair shares one coordinate with opposite signs (+1, -1).
    # Dims of activations: examples x L.
    z = activations[:, pairing[:, 0]] - activations[:, pairing[:, 1]]
    h = z + rng.normal(0.0, SIGMA, size=z.shape)
    decoded = np.zeros_like(activations)
    decoded[:, pairing[:, 0]] = (h > THRESH)
    decoded[:, pairing[:, 1]] = (h < -THRESH)
    exact = np.mean(np.all(decoded == activations, axis=1))
    true_positive = np.sum((decoded == 1) & (activations == 1))
    recall = true_positive / np.sum(activations)
    return float(exact), float(recall)


def main():
    natural_pairs = np.arange(L).reshape(N, 2)
    train = structured_activations(N_TRAIN, natural_pairs)
    recovered_pairs = discover_exclusive_pairs(train)
    assert set(map(frozenset, recovered_pairs)) == set(map(frozenset, natural_pairs)), recovered_pairs
    rand_pairs = rng.permutation(L).reshape(N, 2)

    datasets = {
        'structured_learned': (structured_activations(N_TEST, natural_pairs), recovered_pairs),
        'structured_random': (structured_activations(N_TEST, natural_pairs), rand_pairs),
        'unstructured_fixed': (uniform_activations(N_TEST), recovered_pairs),
    }
    rows = []
    for name, (a, pairing) in datasets.items():
        exact, recall = recover(a, pairing)
        rows.append({'configuration': name, 'N': N, 'L': L, 'K': K,
                     'sigma': SIGMA, 'threshold': THRESH, 'n_test': N_TEST,
                     'exact_recovery': round(exact, 6), 'recall': round(recall, 6)})
    outpath = Path(__file__).with_name('results.csv')
    with outpath.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print('seed:', SEED, 'discovered true pairs:', True)
    for r in rows:
        print(r['configuration'], 'exact=', f"{100*r['exact_recovery']:.2f}%",
              'recall=', f"{100*r['recall']:.2f}%")
    print('saved:', outpath)

if __name__ == '__main__':
    main()
