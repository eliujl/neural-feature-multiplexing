import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import toy_packing as t


class Tests(unittest.TestCase):
    def setUp(self):
        t.rng = np.random.default_rng(t.SEED)
        self.pairs = np.arange(t.L).reshape(t.N, 2)

    def test_exclusive_support_and_pair_discovery(self):
        a = t.structured_activations(10000, self.pairs)
        self.assertTrue(np.all(a.sum(1) == t.K))
        self.assertTrue(np.all(a[:, self.pairs].sum(2) <= 1))
        self.assertEqual(set(map(frozenset, t.discover_exclusive_pairs(a))),
                         set(map(frozenset, self.pairs)))

    def test_noiseless_recovery(self):
        a = t.structured_activations(10000, self.pairs)
        old = t.SIGMA
        try:
            t.SIGMA = 0.0
            self.assertEqual(t.recover(a, self.pairs), (1.0, 1.0))
        finally:
            t.SIGMA = old

    def test_gaussian_probability(self):
        # Exact recovery needs K active coordinates past the threshold (q each)
        # and N-K inactive coordinates inside it (r each).
        a = t.structured_activations(100000, self.pairs)
        observed, _ = t.recover(a, self.pairs)
        q = 0.5 * (1 + math.erf((1 - t.THRESH) / t.SIGMA / math.sqrt(2)))
        r = math.erf(t.THRESH / t.SIGMA / math.sqrt(2))
        self.assertLess(abs(observed - q**t.K * r**(t.N - t.K)), 0.003)


if __name__ == "__main__":
    unittest.main()
