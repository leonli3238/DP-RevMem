"""Audit and ideal-bound tests against exact mechanism distributions."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dp_revmem.audit import audit_channel, ideal_bound
from dp_revmem.mechanisms import METHODS, build_channel
from dp_revmem.metrics import Observation, summarize

_BOUND_TOL = 1e-9
_LOG_TOL = 1e-9
PRIVATE_METHODS = tuple(method for method in METHODS if method != "non_private")


def _ideal_path(channel):
    k = channel.k
    return [
        Observation(k=k, truth=(a, b), pmf=channel.pmf(a, b)) for a in range(k) for b in range(k)
    ]


class IdealBoundTest(unittest.TestCase):
    def test_formula(self) -> None:
        k, epsilon, tau = 3, 1.5, 0.2
        scale = math.exp(epsilon)
        expected = min(
            scale / (scale + k * k - 1),
            scale * tau / (k * (k - 1)),
        )
        self.assertAlmostEqual(ideal_bound(k, epsilon, tau), expected)

    def test_rejects_invalid_arguments(self) -> None:
        with self.assertRaises(ValueError):
            ideal_bound(1, 1.0, 0.2)
        with self.assertRaises(ValueError):
            ideal_bound(2, -0.1, 0.2)
        with self.assertRaises(ValueError):
            ideal_bound(2, 1.0, 1.1)


class RevmemIdealPathTest(unittest.TestCase):
    def test_default_revmem_meets_bound_and_false_flip(self) -> None:
        for k in range(2, 7):
            for epsilon in (0.0, 0.7, 2.0, 8.0, 20.0):
                for tau in (0.05, 0.15, 0.5, 1.0):
                    with self.subTest(k=k, epsilon=epsilon, tau=tau):
                        channel = build_channel("revmem", k, epsilon, tau)
                        stats = summarize(_ideal_path(channel))
                        bound = ideal_bound(k, epsilon, tau)
                        self.assertAlmostEqual(stats["min_pair"], bound, delta=_BOUND_TOL)
                        self.assertAlmostEqual(stats["macro_min_pair"], bound, delta=_BOUND_TOL)
                        self.assertLessEqual(stats["macro_false_flip"], tau + _BOUND_TOL)
                        report = audit_channel(channel)
                        self.assertTrue(report["normalized"])
                        self.assertTrue(report["causal"])
                        self.assertTrue(report["private"])
                        self.assertLessEqual(report["max_log_ratio"], epsilon + _LOG_TOL)
                        self.assertEqual(report["full_read_epsilon"], report["max_log_ratio"])


class BaselineAuditTest(unittest.TestCase):
    def test_private_baselines_pass_exhaustive_audit(self) -> None:
        for method in PRIVATE_METHODS:
            for k in (2, 4, 6):
                for epsilon in (0.0, 1.3, 20.0):
                    kwargs = {"reads": 3} if method == "read_dp" else {}
                    with self.subTest(method=method, k=k, epsilon=epsilon):
                        channel = build_channel(method, k, epsilon, 0.25, default=k - 1, **kwargs)
                        report = audit_channel(channel)
                        self.assertTrue(report["normalized"], msg=method)
                        self.assertTrue(report["causal"], msg=method)
                        self.assertTrue(report["private"], msg=method)
                        self.assertTrue(math.isfinite(report["max_log_ratio"]))
                        stats = summarize(_ideal_path(channel))
                        self.assertEqual(stats["n_transitions"], k * k)
                        self.assertIsNotNone(stats["macro_min_pair"])

    def test_non_private_zero_versus_positive_mass(self) -> None:
        channel = build_channel("non_private", 3, 2.0, 0.2)
        report = audit_channel(channel)
        self.assertTrue(report["normalized"])
        self.assertTrue(report["causal"])
        self.assertFalse(report["private"])
        self.assertTrue(math.isinf(report["max_log_ratio"]))
        self.assertTrue(math.isinf(report["full_read_epsilon"]))
        self.assertEqual(channel.pmf(0, 0)[(0, 0)], 1.0)
        self.assertEqual(channel.pmf(1, 1)[(0, 0)], 0.0)

    def test_read_dp_charges_full_read_budget(self) -> None:
        for k, epsilon, reads in ((2, 1.2, 1), (3, 2.0, 4), (6, 8.0, 3)):
            with self.subTest(k=k, epsilon=epsilon, reads=reads):
                channel = build_channel("read_dp", k, epsilon, 0.3, reads=reads)
                report = audit_channel(channel)
                self.assertTrue(report["private"])
                self.assertAlmostEqual(report["max_log_ratio"], epsilon / reads, delta=_LOG_TOL)
                self.assertAlmostEqual(report["full_read_epsilon"], epsilon, delta=_LOG_TOL)
                self.assertAlmostEqual(
                    report["full_read_epsilon"],
                    report["max_log_ratio"] * reads,
                    delta=_LOG_TOL,
                )


if __name__ == "__main__":
    unittest.main()
