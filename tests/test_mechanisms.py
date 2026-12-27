"""穷举校验两版记忆通道：行和、纯 DP、首版因果、边界与示例指标。"""

from __future__ import annotations

import math
import random
import sys
import unittest
from dataclasses import FrozenInstanceError
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dp_revmem.mechanisms import METHODS, Channel, Pending, build_channel

_SUM_TOL = 1e-12
_DP_TOL = 1e-12
_CAUSAL_TOL = 1e-12
_EMPIRICAL_TOL = 0.03

PRIVATE_METHODS = tuple(m for m in METHODS if m != "non_private")
EXAMPLE_K = 2
EXAMPLE_EPS = 2.0
EXAMPLE_TAU = 0.15
LARGE_EPS = 20.0


def _episodes(k: int) -> list[tuple[int, int]]:
    return [(a, b) for a in range(k) for b in range(k)]


def _outputs(k: int) -> list[tuple[int, int]]:
    return [(u, v) for u in range(k) for v in range(k)]


def _pair_prob(pmf: dict[tuple[int, int], float], a: int, b: int) -> float:
    return pmf[(a, b)]


def _false_flip(pmf: dict[tuple[int, int], float]) -> float:
    return sum(p for (u, v), p in pmf.items() if u != v)


def _first_marginal(pmf: dict[tuple[int, int], float], k: int) -> list[float]:
    return [sum(pmf[(u, v)] for v in range(k)) for u in range(k)]


def _assert_complete_pmf(
    test: unittest.TestCase, pmf: dict[tuple[int, int], float], k: int
) -> None:
    test.assertEqual(set(pmf), set(_outputs(k)))
    total = 0.0
    for key, prob in pmf.items():
        test.assertIsInstance(key, tuple)
        test.assertEqual(len(key), 2)
        test.assertTrue(math.isfinite(prob), msg=f"{key} -> {prob}")
        test.assertGreaterEqual(prob, -_SUM_TOL)
        total += prob
    test.assertAlmostEqual(total, 1.0, delta=_SUM_TOL)


def _assert_pure_dp(test: unittest.TestCase, channel: Channel, k: int, epsilon: float) -> None:
    bound = math.exp(epsilon)
    tables = {(a, b): channel.pmf(a, b) for a, b in _episodes(k)}
    for a, b in _episodes(k):
        for a2, b2 in _episodes(k):
            left = tables[(a, b)]
            right = tables[(a2, b2)]
            for out in _outputs(k):
                p = left[out]
                q = right[out]
                if p > bound * q + _DP_TOL:
                    test.fail(
                        f"{channel.method} k={k} eps={epsilon} 违反纯 DP: "
                        f"{(a, b)}/{(a2, b2)} {out} {p} > e^ε {q}"
                    )
                if channel.method != "non_private" and p > 0.0:
                    test.assertGreater(
                        q,
                        0.0,
                        msg=f"{channel.method} 在 eps={epsilon} 把可达输出质量打成 0",
                    )


class BuildChannelInterfaceTest(unittest.TestCase):
    def test_effective_fields_and_readonly_config(self) -> None:
        channel = build_channel("revmem", 2, 2.0, 0.15)
        self.assertEqual(channel.method, "revmem")
        self.assertEqual(channel.k, 2)
        self.assertEqual(channel.epsilon, 2.0)
        self.assertEqual(channel.tau, 0.15)
        self.assertEqual(channel.reads, 1)
        self.assertEqual(channel.default, 0)
        self.assertIsNone(channel.share)
        self.assertIsNone(channel.accept)
        expected_weight = min(1.0, 0.15 * (math.exp(2.0) + 3.0) / 2.0)
        self.assertAlmostEqual(channel.weight, expected_weight)
        self.assertEqual(channel.config.method, channel.method)
        self.assertEqual(channel.config.weight, channel.weight)
        mapping = channel.config.as_mapping()
        self.assertEqual(mapping["k"], 2)
        with self.assertRaises(TypeError):
            mapping["k"] = 3  # type: ignore[index]
        with self.assertRaises(FrozenInstanceError):
            channel.config.k = 3  # type: ignore[misc]

    def test_split_and_delta_defaults(self) -> None:
        split = build_channel("split", 2, 2.0, 0.15)
        self.assertEqual(split.share, 0.5)
        p = math.exp(1.0) / (math.exp(1.0) + 1.0)
        f0 = 1.0 - p * p - (1.0 - p) * (1.0 - p)
        self.assertAlmostEqual(split.accept, min(1.0, 0.15 / f0))

        delta = build_channel("delta", 2, 2.0, 0.15)
        eps1 = 2.0 - math.log((1.0 - 0.15) / 0.15)
        eps1 = min(max(eps1, 0.0), 1.0)
        self.assertAlmostEqual(delta.share, eps1 / 2.0)
        q = math.exp(2.0 - eps1) / (math.exp(2.0 - eps1) + 1.0)
        self.assertAlmostEqual(delta.accept, min(1.0, 0.15 / (1.0 - q)))

    def test_explicit_overrides(self) -> None:
        revmem = build_channel("revmem", 3, 1.5, 0.2, weight=0.4)
        self.assertEqual(revmem.weight, 0.4)
        split = build_channel("split", 3, 1.5, 0.2, share=0.2, accept=0.7)
        self.assertEqual(split.share, 0.2)
        self.assertEqual(split.accept, 0.7)
        delta = build_channel("delta", 3, 1.5, 0.2, share=0.1, accept=1.0)
        self.assertEqual(delta.share, 0.1)
        self.assertEqual(delta.accept, 1.0)
        cache = build_channel("cache", 3, 1.5, 0.2, reads=4, default=2)
        self.assertEqual(cache.reads, 4)
        self.assertEqual(cache.default, 2)

    def test_unrelated_overrides_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            build_channel("cache", 2, 1.0, 0.2, weight=0.3)
        with self.assertRaises(ValueError):
            build_channel("joint", 2, 1.0, 0.2, share=0.5)
        with self.assertRaises(ValueError):
            build_channel("revmem", 2, 1.0, 0.2, accept=0.4)
        with self.assertRaises(ValueError):
            build_channel("split", 2, 1.0, 0.2, weight=0.2)
        with self.assertRaises(ValueError):
            build_channel("delta", 2, 1.0, 0.2, weight=1.0)

    def test_delta_share_boundaries(self) -> None:
        high = build_channel("delta", 4, 2.0, 1.0)
        self.assertAlmostEqual(high.share, 0.5)
        low = build_channel("delta", 2, 0.2, 1e-12)
        self.assertAlmostEqual(low.share, 0.0)
        zero_tau = build_channel("delta", 2, 2.0, 0.0)
        self.assertAlmostEqual(zero_tau.share, 0.0)
        self.assertAlmostEqual(zero_tau.accept, 0.0)
        zero_budget = build_channel("delta", 2, 0.0, 0.15)
        self.assertAlmostEqual(zero_budget.share, 0.5)
        zero_budget_tau0 = build_channel("delta", 2, 0.0, 0.0)
        self.assertAlmostEqual(zero_budget_tau0.share, 0.5)


class ExhaustiveDistributionTest(unittest.TestCase):
    def test_row_sums_and_support_for_all_methods(self) -> None:
        for method in METHODS:
            for k in (2, 3):
                channel = build_channel(method, k, 1.3, 0.25, default=k - 1, reads=2)
                for a, b in _episodes(k):
                    with self.subTest(method=method, k=k, a=a, b=b):
                        pmf = channel.pmf(a, b)
                        _assert_complete_pmf(self, pmf, k)

    def test_pure_dp_under_episode_replacement(self) -> None:
        for method in PRIVATE_METHODS:
            for k, epsilon, tau in (
                (2, 0.0, 0.2),
                (2, 1.7, 0.0),
                (3, 0.8, 0.2),
                (2, LARGE_EPS, 0.15),
            ):
                channel = build_channel(method, k, epsilon, tau, reads=3)
                _assert_pure_dp(self, channel, k, epsilon)

    def test_non_private_is_not_dp(self) -> None:
        channel = build_channel("non_private", 2, 2.0, 0.15)
        p = channel.pmf(0, 0)[(0, 0)]
        q = channel.pmf(1, 1)[(0, 0)]
        self.assertEqual(p, 1.0)
        self.assertEqual(q, 0.0)

    def test_first_version_causality(self) -> None:
        for method in METHODS:
            channel = build_channel(method, 3, 1.1, 0.3, default=1)
            for a in range(3):
                marginals = [_first_marginal(channel.pmf(a, b), 3) for b in range(3)]
                for b in range(1, 3):
                    for u in range(3):
                        self.assertAlmostEqual(
                            marginals[0][u],
                            marginals[b][u],
                            delta=_CAUSAL_TOL,
                            msg=f"{method} 首版边缘依赖 b: a={a}",
                        )

    def test_named_mechanisms_match_definitions(self) -> None:
        k, eps = 3, 1.2
        no_memory = build_channel("no_memory", k, eps, 0.2, default=2)
        self.assertEqual(no_memory.pmf(0, 1)[(2, 2)], 1.0)
        self.assertEqual(no_memory.pmf(1, 1)[(0, 0)], 0.0)

        plain = build_channel("non_private", k, eps, 0.2)
        self.assertEqual(plain.pmf(2, 0)[(2, 0)], 1.0)

        cache = build_channel("cache", k, eps, 0.2)
        denom = math.expm1(eps) + k
        hit = (math.expm1(eps) + 1.0) / denom
        miss = 1.0 / denom
        pmf = cache.pmf(1, 2)
        self.assertAlmostEqual(pmf[(1, 1)], hit)
        self.assertAlmostEqual(pmf[(0, 0)], miss)
        self.assertEqual(pmf[(1, 0)], 0.0)
        self.assertAlmostEqual(sum(pmf[(u, u)] for u in range(k)), 1.0)

        last_only = build_channel("last_only", k, eps, 0.2, default=1)
        pmf = last_only.pmf(0, 2)
        self.assertAlmostEqual(pmf[(1, 2)], hit)
        self.assertEqual(pmf[(0, 2)], 0.0)

        joint = build_channel("joint", k, eps, 0.2)
        denom_joint = math.expm1(eps) + k * k
        pmf = joint.pmf(0, 1)
        self.assertAlmostEqual(pmf[(0, 1)], (math.expm1(eps) + 1.0) / denom_joint)
        self.assertAlmostEqual(pmf[(2, 2)], 1.0 / denom_joint)

        revmem = build_channel("revmem", k, eps, 0.2, weight=0.25)
        mixed = revmem.pmf(0, 1)
        cache_pmf = build_channel("cache", k, eps, 0.2).pmf(0, 1)
        joint_pmf = joint.pmf(0, 1)
        for out in _outputs(k):
            self.assertAlmostEqual(mixed[out], 0.25 * joint_pmf[out] + 0.75 * cache_pmf[out])

        read_dp = build_channel("read_dp", k, eps, 0.2, reads=2)
        each = eps / 4.0
        p = (math.expm1(each) + 1.0) / (math.expm1(each) + k)
        self.assertAlmostEqual(read_dp.pmf(0, 1)[(0, 1)], p * p)

    def test_large_epsilon_keeps_positive_miss_mass(self) -> None:
        k = 2
        cache = build_channel("cache", k, LARGE_EPS, 0.15)
        miss = 1.0 / (math.expm1(LARGE_EPS) + k)
        pmf = cache.pmf(0, 1)
        self.assertGreater(pmf[(1, 1)], 0.0)
        self.assertAlmostEqual(pmf[(1, 1)], miss)
        self.assertLess(pmf[(0, 0)], 1.0)

        joint = build_channel("joint", k, LARGE_EPS, 0.15)
        other = 1.0 / (math.expm1(LARGE_EPS) + k * k)
        joint_pmf = joint.pmf(0, 1)
        self.assertGreater(joint_pmf[(1, 0)], 0.0)
        self.assertAlmostEqual(joint_pmf[(1, 0)], other)
        self.assertLess(joint_pmf[(0, 1)], 1.0)

        last_only = build_channel("last_only", k, LARGE_EPS, 1.0)
        self.assertGreater(last_only.pmf(0, 0)[(0, 1)], 0.0)


class ExampleMetricTest(unittest.TestCase):
    def test_revmem_and_delta_example_numbers(self) -> None:
        revmem = build_channel("revmem", EXAMPLE_K, EXAMPLE_EPS, EXAMPLE_TAU)
        r_revmem = _pair_prob(revmem.pmf(0, 1), 0, 1)
        f_revmem = _false_flip(revmem.pmf(0, 0))
        self.assertAlmostEqual(r_revmem, 0.5541792, places=7)
        self.assertAlmostEqual(f_revmem, 0.15, places=12)

        delta = build_channel("delta", EXAMPLE_K, EXAMPLE_EPS, EXAMPLE_TAU)
        r_delta = _pair_prob(delta.pmf(0, 1), 0, 1)
        self.assertAlmostEqual(r_delta, 0.48106855, places=8)
        self.assertAlmostEqual(_pair_prob(delta.pmf(1, 1), 1, 1), r_delta, places=12)

    def test_tau_zero_defaults(self) -> None:
        revmem = build_channel("revmem", 2, 2.0, 0.0)
        self.assertEqual(revmem.weight, 0.0)
        self.assertAlmostEqual(_false_flip(revmem.pmf(0, 0)), 0.0)
        split = build_channel("split", 2, 2.0, 0.0)
        self.assertEqual(split.share, 0.5)
        self.assertEqual(split.accept, 0.0)


class SamplingProtocolTest(unittest.TestCase):
    def test_begin_does_not_need_b_and_finish_is_one_shot(self) -> None:
        channel = build_channel("delta", 2, 2.0, 0.15)
        pending = channel.begin(1, rng=random.Random(7))
        self.assertIsInstance(pending, Pending)
        self.assertIn(pending.first, (0, 1))
        published = pending.finish(0)
        self.assertIn(published, (0, 1))
        with self.assertRaises(RuntimeError):
            pending.finish(0)
        with self.assertRaises(RuntimeError):
            pending.finish(1)

    def test_pending_repr_hides_private_label_and_branch(self) -> None:
        joint = build_channel("joint", 2, 2.0, 0.15)
        pending = joint.begin(1, rng=random.Random(0))
        text = repr(pending)
        self.assertNotIn("truth", text)
        self.assertNotIn("uniform", text)
        self.assertNotIn("mode", text)
        self.assertNotRegex(text, r"\ba\b")
        self.assertIsNone(pending._a)
        pending.finish(0)
        self.assertNotIn("truth", repr(pending))
        self.assertIsNone(pending._a)
        self.assertEqual(pending._state, ())
        self.assertIsNone(pending._rng)

        delta = build_channel("delta", 2, 2.0, 0.15)
        held = delta.begin(1, rng=random.Random(3))
        self.assertEqual(held._a, 1)
        held.finish(0)
        self.assertIsNone(held._a)
        self.assertEqual(held._state, ())
        self.assertIsNone(held._rng)

    def test_default_system_random_and_injected_rng(self) -> None:
        channel = build_channel("cache", 2, 1.0, 0.2)
        pending = channel.begin(0)
        self.assertIn(pending.first, (0, 1))
        self.assertEqual(pending.finish(1), pending.first)

        rng = random.Random(123)
        firsts = [channel.begin(0, rng=random.Random(123)).first for _ in range(5)]
        self.assertEqual(len(set(firsts)), 1)
        replay = channel.begin(0, rng=rng)
        self.assertIn(replay.first, (0, 1))

    def test_sampling_matches_pmf(self) -> None:
        n = 4000
        for method_index, method in enumerate(METHODS):
            channel = build_channel(method, 2, 1.4, 0.2, reads=2, default=1)
            for a, b in ((0, 0), (0, 1)):
                counts = {out: 0 for out in _outputs(2)}
                rng = random.Random(1000 + 17 * method_index + 3 * a + b)
                for _ in range(n):
                    pending = channel.begin(a, rng=rng)
                    u = pending.first
                    v = pending.finish(b)
                    counts[(u, v)] += 1
                pmf = channel.pmf(a, b)
                for out, prob in pmf.items():
                    freq = counts[out] / n
                    self.assertAlmostEqual(
                        freq,
                        prob,
                        delta=_EMPIRICAL_TOL,
                        msg=f"{method} {(a, b)} {out}: freq={freq} pmf={prob}",
                    )

    def test_finish_validates_b_without_consuming_on_error(self) -> None:
        channel = build_channel("last_only", 2, 1.0, 0.2)
        pending = channel.begin(0, rng=random.Random(1))
        with self.assertRaises(ValueError):
            pending.finish(2)
        value = pending.finish(1)
        self.assertIn(value, (0, 1))
        self.assertIsNone(pending._a)


class ValidationBoundaryTest(unittest.TestCase):
    def test_rejects_unknown_method_and_bad_k(self) -> None:
        with self.assertRaises(ValueError):
            build_channel("Joint", 2, 1.0, 0.2)
        with self.assertRaises(ValueError):
            build_channel("cache", 1, 1.0, 0.2)
        with self.assertRaises(ValueError):
            build_channel("cache", True, 1.0, 0.2)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_channel("cache", 257, 1.0, 0.2)

    def test_rejects_bad_budget_weight_and_labels(self) -> None:
        with self.assertRaises(ValueError):
            build_channel("cache", 2, -0.1, 0.2)
        with self.assertRaises(ValueError):
            build_channel("cache", 2, math.inf, 0.2)
        with self.assertRaises(ValueError):
            build_channel("cache", 2, math.nan, 0.2)
        with self.assertRaises(ValueError):
            build_channel("cache", 2, 20.0001, 0.2)
        with self.assertRaises(ValueError):
            build_channel("cache", 2, 709.0, 0.2)
        with self.assertRaises(ValueError):
            build_channel("cache", 2, 1.0, -0.01)
        with self.assertRaises(ValueError):
            build_channel("cache", 2, 1.0, 1.1)
        with self.assertRaises(ValueError):
            build_channel("revmem", 2, 1.0, 0.2, weight=1.2)
        with self.assertRaises(ValueError):
            build_channel("split", 2, 1.0, 0.2, share=-0.01)
        with self.assertRaises(ValueError):
            build_channel("delta", 2, 1.0, 0.2, accept=1.01)
        with self.assertRaises(ValueError):
            build_channel("read_dp", 2, 1.0, 0.2, reads=0)
        with self.assertRaises(ValueError):
            build_channel("read_dp", 2, 1.0, 0.2, reads=True)  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            build_channel("no_memory", 2, 1.0, 0.2, default=2)

        channel = build_channel("joint", 2, 1.0, 0.2)
        with self.assertRaises(ValueError):
            channel.pmf(0, 2)
        with self.assertRaises(ValueError):
            channel.pmf(-1, 0)
        with self.assertRaises(ValueError):
            channel.begin(True)  # type: ignore[arg-type]
        with self.assertRaises(TypeError):
            channel.begin(0, rng="not-rng")  # type: ignore[arg-type]

    def test_zero_budget_tau_and_max_epsilon_are_allowed(self) -> None:
        channel = build_channel("joint", 2, 0.0, 0.5)
        pmf = channel.pmf(0, 1)
        for out in _outputs(2):
            self.assertAlmostEqual(pmf[out], 0.25)
        cache = build_channel("cache", 2, 0.0, 0.0)
        self.assertAlmostEqual(cache.pmf(0, 1)[(0, 0)], 0.5)
        self.assertAlmostEqual(cache.pmf(0, 1)[(1, 1)], 0.5)
        edge = build_channel("joint", 2, 20.0, 1.0)
        self.assertEqual(edge.epsilon, 20.0)
        self.assertGreater(edge.pmf(0, 0)[(1, 1)], 0.0)


if __name__ == "__main__":
    unittest.main()
