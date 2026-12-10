"""Tests for scripts/drop_difference_ci.py (difference between two models' drops)."""
from __future__ import annotations

import importlib.util
import os
import unittest

_REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_spec = importlib.util.spec_from_file_location(
    "drop_difference_ci", os.path.join(_REPO, "scripts", "drop_difference_ci.py"))
ddc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ddc)


class TestDropDifferenceCI(unittest.TestCase):
    def test_identical_models_give_zero(self):
        a_in, a_ood = [1, 0, 1, 1, 0, 1], [0, 1, 0, 0, 1]
        for scheme in ("paired", "unpaired"):
            obs, lo, hi = ddc.drop_difference_ci(a_in, a_ood, a_in, a_ood, scheme, iters=500)
            self.assertEqual(obs, 0.0)
            if scheme == "paired":           # same tasks drawn for both -> exactly 0 every time
                self.assertEqual((lo, hi), (0.0, 0.0))
            self.assertLessEqual(lo, 0.0)
            self.assertGreaterEqual(hi, 0.0)

    def test_observed_value_and_ordering(self):
        a_in, a_ood = [1] * 8 + [0] * 2, [1] * 2 + [0] * 8   # drop 0.6
        b_in, b_ood = [1] * 5 + [0] * 5, [1] * 5 + [0] * 5   # drop 0.0
        obs, lo, hi = ddc.drop_difference_ci(a_in, a_ood, b_in, b_ood, "paired", iters=1000)
        self.assertAlmostEqual(obs, 0.6)
        self.assertLessEqual(lo, obs)
        self.assertGreaterEqual(hi, obs)

    def test_deterministic_given_seed(self):
        a, b = [1, 0, 1, 0, 1], [0, 0, 1, 1, 1]
        r1 = ddc.drop_difference_ci(a, b, b, a, "paired", iters=300, seed=7)
        r2 = ddc.drop_difference_ci(a, b, b, a, "paired", iters=300, seed=7)
        self.assertEqual(r1, r2)

    def test_rejects_misaligned_splits(self):
        with self.assertRaises(ValueError):
            ddc.drop_difference_ci([1, 0], [1], [1, 0, 1], [0], "paired", iters=10)
        with self.assertRaises(ValueError):
            ddc.align({"t1": 1}, {"t2": 0})

    def test_committed_runs_reproduce_reported_numbers(self):
        """The numbers quoted in README / docs/paper/results.md come from this computation."""
        r = ddc.compute(iters=10000, seed=0)
        self.assertEqual((r["n_in"], r["n_ood"]), (64, 55))
        self.assertAlmostEqual(r["tsr"]["a_in"], 43 / 64)
        self.assertAlmostEqual(r["tsr"]["a_ood"], 18 / 55)
        self.assertAlmostEqual(r["tsr"]["b_in"], 33 / 64)
        self.assertAlmostEqual(r["tsr"]["b_ood"], 20 / 55)
        self.assertAlmostEqual(r["paired"]["diff_pts"], 19.26, places=2)
        lo, hi = r["paired"]["ci95_pts"]
        self.assertEqual((round(lo, 1), round(hi, 1)), (0.3, 38.2))
        lo, hi = r["unpaired"]["ci95_pts"]
        self.assertEqual((round(lo, 1), round(hi, 1)), (-4.7, 43.7))


if __name__ == "__main__":
    unittest.main()
