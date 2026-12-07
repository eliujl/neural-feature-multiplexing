import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import cooccurrence_shift as cs
import decoder_width as dw


class DecoderTests(unittest.TestCase):
    def test_structured_samples_respect_the_pairs(self):
        x = dw.pair_mixture(0, 20000)
        self.assertTrue(np.all(x.sum(1) == dw.K))
        self.assertTrue(np.all(x[:, dw.PAIRS].sum(2) <= 1))
        # every feature is active with probability K / L = 1/4
        self.assertLess(np.abs(x.mean(0) - dw.K / dw.L).max(), 0.02)

    def test_unstructured_samples(self):
        x = dw.uniform_k(0, 20000)
        self.assertTrue(np.all(x.sum(1) == dw.K))
        self.assertGreater(np.mean(x[:, dw.PAIRS].sum(2).max(1) == 2), 0.3)

    def test_support_counts(self):
        self.assertEqual(len(dw.supports("structured")), 1120)
        self.assertEqual(len(dw.supports("unstructured")), 1820)
        self.assertEqual(int(cs.IS_STRUCT.sum()), 1120)
        self.assertEqual(int(cs.IS_VIOL.sum()), 672)

    def test_violating_samples(self):
        x = cs.violating(0, 2000)
        pair_sum = x[:, dw.PAIRS].sum(2)
        self.assertTrue(np.all(x.sum(1) == dw.K))
        self.assertTrue(np.all((pair_sum == 2).sum(1) == 1))
        self.assertTrue(np.all((pair_sum == 1).sum(1) == 2))

    def test_map_recovers_noiseless_supports(self):
        # A generic encoder maps every support to a distinct point, so noiseless MAP is exact.
        W = np.random.default_rng(1).standard_normal((dw.L, dw.L))
        W /= np.linalg.norm(W, axis=0, keepdims=True)
        x = dw.uniform_k(2, 5000).astype(np.float64)
        self.assertEqual(dw.map_exact(W, dw.supports("unstructured"), x, x @ W.T), 1.0)
        self.assertEqual(cs.map_exact(W, x, x @ W.T, cs.log_prior(1.0)), 1.0)

    def test_antipodal_partners_are_indistinguishable(self):
        # With exactly antipodal partners, "both active" reads the same as "neither active".
        W = np.zeros((8, dw.L))
        for g, (u, v) in enumerate(dw.PAIRS):
            W[g, u], W[g, v] = 1.0, -1.0
        both = np.zeros(dw.L); both[list(dw.PAIRS[0])] = 1; both[dw.PAIRS[1, 0]] = 1; both[dw.PAIRS[2, 0]] = 1
        neither = np.zeros(dw.L); neither[dw.PAIRS[1, 0]] = 1; neither[dw.PAIRS[2, 0]] = 1
        self.assertTrue(np.allclose(W @ both, W @ neither))

    def test_loading(self):
        b = 0.5 * math.log2(1 + dw.K / (4 * dw.SIGMA ** 2))
        self.assertAlmostEqual(dw.loading(4), math.log2(1120) / (4 * b))
        self.assertAlmostEqual(dw.loading(4), 1.01, places=2)


if __name__ == "__main__":
    unittest.main()
