"""Tests for exact-distribution RevMem metrics."""

from __future__ import annotations

import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dp_revmem.metrics import Observation, summarize

REQUIRED_KEYS = {
    "n",
    "n_stable",
    "n_changed",
    "early",
    "final",
    "stable_pair",
    "changed_pair",
    "false_flip",
    "stale",
    "min_pair",
    "macro_stable_pair",
    "macro_changed_pair",
    "macro_false_flip",
    "macro_min_pair",
    "n_transitions",
}


def _obs(k: int, truth: tuple[int, int], pmf: dict[tuple[int, int], float]) -> Observation:
    return Observation(k=k, truth=truth, pmf=pmf)


def _assert_finite_or_none(test: unittest.TestCase, result: dict) -> None:
    test.assertEqual(set(result), REQUIRED_KEYS)
    for key, value in result.items():
        if isinstance(value, float):
            test.assertTrue(math.isfinite(value), msg=f"{key}={value}")
        elif value is not None:
            test.assertIsInstance(value, int)


class SummarizeMetricsTest(unittest.TestCase):
    def test_empty_observations(self) -> None:
        result = summarize([])
        _assert_finite_or_none(self, result)
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["n_stable"], 0)
        self.assertEqual(result["n_changed"], 0)
        self.assertEqual(result["n_transitions"], 0)
        for key in REQUIRED_KEYS - {"n", "n_stable", "n_changed", "n_transitions"}:
            self.assertIsNone(result[key])

    def test_single_stable_sparse_pmf(self) -> None:
        # P(u=0)=0.7, P(v=0)=0.8, P((u,v)=(0,0))=0.6, P(u!=v)=0.3
        obs = _obs(
            2,
            (0, 0),
            {
                (0, 0): 0.6,
                (0, 1): 0.1,
                (1, 0): 0.2,
                (1, 1): 0.1,
            },
        )
        result = summarize([obs])
        _assert_finite_or_none(self, result)
        self.assertEqual(result["n"], 1)
        self.assertEqual(result["n_stable"], 1)
        self.assertEqual(result["n_changed"], 0)
        self.assertAlmostEqual(result["early"], 0.7)
        self.assertAlmostEqual(result["final"], 0.8)
        self.assertAlmostEqual(result["stable_pair"], 0.6)
        self.assertIsNone(result["changed_pair"])
        self.assertAlmostEqual(result["false_flip"], 0.3)
        self.assertIsNone(result["stale"])
        self.assertIsNone(result["min_pair"])
        self.assertEqual(result["n_transitions"], 1)
        self.assertIsNone(result["macro_stable_pair"])
        self.assertIsNone(result["macro_changed_pair"])
        self.assertIsNone(result["macro_false_flip"])
        self.assertIsNone(result["macro_min_pair"])

    def test_omitted_zero_mass_is_not_silent_fill_of_incomplete_pmf(self) -> None:
        complete = _obs(2, (0, 0), {(0, 0): 1.0})
        result = summarize([complete])
        self.assertAlmostEqual(result["stable_pair"], 1.0)
        self.assertAlmostEqual(result["early"], 1.0)
        self.assertAlmostEqual(result["final"], 1.0)
        self.assertAlmostEqual(result["false_flip"], 0.0)

        incomplete = _obs(2, (0, 0), {(0, 0): 0.4})
        with self.assertRaises(ValueError):
            summarize([incomplete])

    def test_single_changed_metrics(self) -> None:
        # truth (0,1): P(u=0)=0.5, P(v=1)=0.7, P(pair)=0.4, P(v==a)=0.3
        obs = _obs(
            2,
            (0, 1),
            {
                (0, 0): 0.1,
                (0, 1): 0.4,
                (1, 0): 0.2,
                (1, 1): 0.3,
            },
        )
        result = summarize([obs])
        _assert_finite_or_none(self, result)
        self.assertEqual(result["n_changed"], 1)
        self.assertAlmostEqual(result["early"], 0.5)
        self.assertAlmostEqual(result["final"], 0.7)
        self.assertIsNone(result["stable_pair"])
        self.assertAlmostEqual(result["changed_pair"], 0.4)
        self.assertIsNone(result["false_flip"])
        self.assertAlmostEqual(result["stale"], 0.3)
        self.assertIsNone(result["min_pair"])

    def test_micro_averages_and_min_pair(self) -> None:
        observations = [
            _obs(2, (0, 0), {(0, 0): 1.0}),
            _obs(2, (0, 0), {(0, 0): 0.0, (1, 1): 1.0}),
            _obs(2, (0, 1), {(0, 1): 0.5, (0, 0): 0.5}),
        ]
        result = summarize(observations)
        _assert_finite_or_none(self, result)
        self.assertEqual(result["n"], 3)
        self.assertEqual(result["n_stable"], 2)
        self.assertEqual(result["n_changed"], 1)
        self.assertAlmostEqual(result["early"], (1.0 + 0.0 + 1.0) / 3)
        self.assertAlmostEqual(result["final"], (1.0 + 0.0 + 0.5) / 3)
        self.assertAlmostEqual(result["stable_pair"], 0.5)
        self.assertAlmostEqual(result["changed_pair"], 0.5)
        self.assertAlmostEqual(result["false_flip"], 0.0)
        self.assertAlmostEqual(result["stale"], 0.5)
        self.assertAlmostEqual(result["min_pair"], 0.5)
        self.assertEqual(result["n_transitions"], 2)

    def test_macro_requires_complete_groups_and_avoids_frequency_bias(self) -> None:
        # Stable (0,0) is oversampled; micro and macro must differ.
        observations = [
            _obs(2, (0, 0), {(0, 0): 1.0}),
            _obs(2, (0, 0), {(0, 0): 1.0}),
            _obs(2, (0, 0), {(0, 0): 1.0}),
            _obs(2, (1, 1), {(0, 1): 1.0}),
            _obs(2, (0, 1), {(0, 1): 1.0}),
            _obs(2, (1, 0), {(1, 0): 0.0, (0, 0): 1.0}),
        ]
        result = summarize(observations)
        _assert_finite_or_none(self, result)
        self.assertAlmostEqual(result["stable_pair"], 0.75)
        self.assertAlmostEqual(result["changed_pair"], 0.5)
        self.assertAlmostEqual(result["false_flip"], 0.25)
        self.assertAlmostEqual(result["min_pair"], 0.5)
        self.assertAlmostEqual(result["macro_stable_pair"], 0.5)
        self.assertAlmostEqual(result["macro_changed_pair"], 0.5)
        self.assertAlmostEqual(result["macro_false_flip"], 0.5)
        self.assertAlmostEqual(result["macro_min_pair"], 0.5)
        self.assertEqual(result["n_transitions"], 4)

    def test_incomplete_group_does_not_zero_fill_macro(self) -> None:
        observations = [
            _obs(2, (0, 0), {(0, 0): 1.0}),
            _obs(2, (0, 1), {(0, 1): 1.0}),
            _obs(2, (1, 0), {(1, 0): 1.0}),
        ]
        result = summarize(observations)
        self.assertIsNone(result["macro_stable_pair"])
        self.assertAlmostEqual(result["macro_changed_pair"], 1.0)
        self.assertIsNone(result["macro_false_flip"])
        self.assertIsNone(result["macro_min_pair"])

        missing_changed = [
            _obs(2, (0, 0), {(0, 0): 0.8, (1, 1): 0.2}),
            _obs(2, (1, 1), {(1, 1): 0.4, (0, 0): 0.6}),
            _obs(2, (0, 1), {(0, 1): 1.0}),
        ]
        result = summarize(missing_changed)
        self.assertAlmostEqual(result["macro_stable_pair"], 0.6)
        self.assertAlmostEqual(result["macro_false_flip"], 0.0)
        self.assertIsNone(result["macro_changed_pair"])
        self.assertIsNone(result["macro_min_pair"])

    def test_mixed_k_disables_all_macros(self) -> None:
        observations = [
            _obs(2, (0, 0), {(0, 0): 1.0}),
            _obs(2, (1, 1), {(1, 1): 1.0}),
            _obs(2, (0, 1), {(0, 1): 1.0}),
            _obs(2, (1, 0), {(1, 0): 1.0}),
            _obs(3, (0, 0), {(0, 0): 1.0}),
        ]
        result = summarize(observations)
        self.assertEqual(result["n_transitions"], 5)
        self.assertIsNone(result["macro_stable_pair"])
        self.assertIsNone(result["macro_changed_pair"])
        self.assertIsNone(result["macro_false_flip"])
        self.assertIsNone(result["macro_min_pair"])
        self.assertIsNotNone(result["stable_pair"])

    def test_k_one_has_no_changed_macros(self) -> None:
        result = summarize([_obs(1, (0, 0), {(0, 0): 1.0})])
        self.assertAlmostEqual(result["macro_stable_pair"], 1.0)
        self.assertAlmostEqual(result["macro_false_flip"], 0.0)
        self.assertIsNone(result["macro_changed_pair"])
        self.assertIsNone(result["macro_min_pair"])
        self.assertIsNone(result["changed_pair"])
        self.assertIsNone(result["min_pair"])

    def test_generator_input_and_thousands_of_samples(self) -> None:
        stable = [(0, 0), (1, 1), (2, 2)]
        changed = [(0, 1), (0, 2), (1, 0), (1, 2), (2, 0), (2, 1)]

        def stream():
            for i in range(2000):
                if i % 2 == 0:
                    a, b = stable[(i // 2) % 3]
                else:
                    a, b = changed[(i // 2) % 6]
                yield _obs(3, (a, b), {(a, b): 1.0})

        result = summarize(stream())
        _assert_finite_or_none(self, result)
        self.assertEqual(result["n"], 2000)
        self.assertEqual(result["n_stable"], 1000)
        self.assertEqual(result["n_changed"], 1000)
        self.assertEqual(result["n_transitions"], 9)
        self.assertAlmostEqual(result["early"], 1.0)
        self.assertAlmostEqual(result["final"], 1.0)
        self.assertAlmostEqual(result["min_pair"], 1.0)
        self.assertAlmostEqual(result["macro_min_pair"], 1.0)

    def test_invalid_k(self) -> None:
        pmf = {(0, 0): 1.0}
        for bad_k in (0, -1, True, 1.0, "2"):
            with self.subTest(k=bad_k), self.assertRaises(ValueError):
                summarize([Observation(k=bad_k, truth=(0, 0), pmf=pmf)])  # type: ignore[arg-type]

    def test_invalid_labels(self) -> None:
        cases = [
            Observation(k=2, truth=(0,), pmf={(0, 0): 1.0}),  # type: ignore[arg-type]
            Observation(k=2, truth=(0, 2), pmf={(0, 0): 1.0}),
            Observation(k=2, truth=(-1, 0), pmf={(0, 0): 1.0}),
            Observation(k=2, truth=(0, True), pmf={(0, 0): 1.0}),  # type: ignore[arg-type]
            Observation(k=2, truth=(0, 0), pmf={(2, 0): 1.0}),
            Observation(k=2, truth=(0, 0), pmf={(0, 0, 0): 1.0}),  # type: ignore[dict-item]
        ]
        for obs in cases:
            with self.subTest(obs=obs), self.assertRaises(ValueError):
                summarize([obs])

    def test_invalid_probabilities(self) -> None:
        cases = [
            {(0, 0): -0.1, (1, 1): 1.1},
            {(0, 0): float("nan")},
            {(0, 0): float("inf")},
            {(0, 0): 0.2, (1, 1): 0.2},
            {(0, 0): 0.7, (1, 1): 0.4},
            {},
            {(0, 0): True},
        ]
        for pmf in cases:
            with self.subTest(pmf=pmf), self.assertRaises(ValueError):
                summarize([_obs(2, (0, 0), pmf)])  # type: ignore[arg-type]

    def test_rejects_non_observation_items(self) -> None:
        with self.assertRaises(TypeError):
            summarize([{"k": 2, "truth": (0, 0), "pmf": {(0, 0): 1.0}}])  # type: ignore[list-item]


if __name__ == "__main__":
    unittest.main()
