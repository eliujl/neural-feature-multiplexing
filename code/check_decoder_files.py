"""Fail fast if the width sweep and posterior export describe different runs."""
import csv
from pathlib import Path
import sys
from itertools import product

ROOT = Path(__file__).resolve().parents[1]
KEY = ('N', 'dist', 'seed')
SHARED = ('steps', 'loading', 'tied', 'map_tied', 'mlp', 'map_mlp', 'map_rand')


def records(path):
    out = {}
    with path.open(encoding='utf-8-sig', newline='') as file:
        for row in csv.DictReader(file):
            key = tuple(row[k] for k in KEY)
            if key in out:
                raise ValueError(f'{path.name} duplicates {key}')
            if row['steps'] != '6000':
                raise ValueError(f'Unexpected training budget at {key}')
            out[key] = {k: float(row[k]) for k in SHARED}
    expected = set(product(map(str, [3,4,5,6,7,8,9,10,12,16]),
                           ['structured', 'unstructured'], ['0','1','2']))
    if out.keys() != expected:
        raise ValueError(f'Unexpected or missing runs in {path.name} {expected ^ out.keys()}')
    return out


def check(folder):
    a = records(folder / 'decoder_results.csv')
    b = records(folder / 'decoder_probability_metrics.csv')
    errors = [(key, k, a[key][k], b[key][k]) for key in a for k in SHARED if a[key][k] != b[key][k]]
    if errors:
        for key, field, x, y in errors:
            print(key, field, x, y)
        raise SystemExit(f'{len(errors)} discrepancies in {len(set(r[0] for r in errors))} rows')
    print(f'{len(a)} runs match across all {len(SHARED)} shared fields after key alignment.')


if __name__ == '__main__':
    check(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT)
