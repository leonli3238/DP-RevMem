"""Independent protocol checks for probability, calibration, and causal evaluation."""

import math
import random
import unittest
from decimal import Decimal, localcontext
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from dp_revmem.audit import audit_channel
from dp_revmem.experiments import ideal_rows
from dp_revmem.mechanisms import _UNIT, _extra_mass, build_channel
from dp_revmem.metrics import summarize
from dp_revmem.nli import HYPOTHESES, EntailmentMatcher
from dp_revmem.policies import FAMILIES, fit_other_users, fixed, safe
from dp_revmem.resources import USERS, trace_name
from dp_revmem.scoring import SLOTS, Case, collect
from dp_revmem.traces import LAST, Session
from dp_revmem.vocabulary import CHOICES
from dp_revmem.writer import Hit


class TestEvaluation(unittest.TestCase):
    def test_truth_is_loaded_only_after_all_estimates_are_frozen(self):
        matcher = Mock(return_value={"work_verbosity": Hit(1, 0.9)})
        masks = {trace_name("deepseek", user): frozenset() for user in USERS}

        def label(*args):
            self.assertEqual(matcher.call_count, len(USERS) * LAST)
            return dict.fromkeys(SLOTS, (0, 0))

        with (
            patch("dp_revmem.scoring.skip_masks", return_value=masks),
            patch("dp_revmem.scoring.sessions", return_value=[Session("work", ("hello",))] * LAST),
            patch("dp_revmem.scoring.targets", side_effect=label),
        ):
            cases, _ = collect(Path("."), "deepseek", matcher)
        self.assertEqual(len(cases), 112)
        self.assertEqual({c.estimate() for c in cases if c.slot == "work_verbosity"}, {(1, 1)})
        self.assertEqual({c.estimate() for c in cases if c.slot == "personal_verbosity"}, {(0, 0)})

    def test_no_memory_never_calls_the_estimator(self):
        case = Case("a", "work_verbosity", (0, 1), Hit(1, 0.99), Hit(0, 0.9))
        with patch.object(Case, "estimate", side_effect=AssertionError("unexpected history")):
            default = fixed("no_memory", 2, 2.0, 0.15, 10).observe(case)
            blind = fixed("no_memory_random", 2, 2.0, 0.15, 10).observe(case)
        self.assertEqual(default.pmf[(0, 0)], 1.0)
        self.assertAlmostEqual(blind.pmf[(0, 1)], 0.15 / 2)
        self.assertEqual(fixed("non_private", 2, 2.0, 0.15, 10).observe(case).pmf[1, 0], 1.0)

    def test_hypothesis_order_and_reranking(self):
        self.assertEqual(
            {k: len(v) for k, v in HYPOTHESES.items()}, {k: len(v) for k, v in CHOICES.items()}
        )
        match = EntailmentMatcher.__new__(EntailmentMatcher)
        match.labels = [("verbosity", 0), ("verbosity", 1)]
        match.retrieve = Mock(return_value=(["Example"], np.asarray([[0.8, 0.7]])))
        match._entails = Mock(return_value=np.asarray([0.03, 0.99]))
        session = Session("work", ("Example",))
        self.assertEqual(match(session)["work_verbosity"].value, 1)
        match._entails.return_value = np.asarray([0.85, 0.8])
        self.assertEqual(match(session), {})

    def test_no_cross_persona_calibration_leakage(self):
        dev = [
            Case("dev", "work_verbosity", (0, 0), Hit(0, 0.8), Hit(1, 0.43)),
            Case("dev", "work_verbosity", (1, 0), Hit(1, 0.7), Hit(0, 0.6)),
        ]
        for method in FAMILIES:
            with self.assertRaises(ValueError):
                fit_other_users(method, 2, 2, 0.15, dev, held_out="dev")
            policy = fit_other_users(method, 2, 2, 0.15, dev, held_out="test")
            metrics = summarize(policy.observe(c) for c in dev)
            self.assertLessEqual(metrics["false_flip"], 0.15 + 1e-12)
            self.assertTrue(audit_channel(policy.channel)["private"])

    def test_read_cost_is_split_while_cached_versions_do_not_change(self):
        for n in (1, 10, 100):
            cached = fixed("read_cached", 3, 2.0, 0.15, n).channel
            once = fixed("read_dp", 3, 2.0, 0.15, 1).channel
            resampled = fixed("read_dp", 3, 2.0, 0.15, n).channel
            self.assertEqual(cached.pmf(0, 2), once.pmf(0, 2))
            self.assertAlmostEqual(audit_channel(resampled)["full_read_epsilon"], 2.0)
            self.assertAlmostEqual(audit_channel(resampled)["max_log_ratio"], 2.0 / n)


class TestPrivacyAndStability(unittest.TestCase):
    def test_exact_sampler_odds_are_conservative(self):
        with localcontext(prec=90):
            for eps in (0.0, 1e-20, 0.2, 1.0, 2.0, 19.99, 20.0):
                odds = Decimal(_UNIT + _extra_mass(eps)) / _UNIT
                self.assertLessEqual(odds, Decimal.from_float(eps).exp())
                self.assertAlmostEqual(float(odds.ln()), eps, delta=1e-12)
        for name in ("cache", "split", "joint", "revmem", "delta", "read_dp"):
            ch = build_channel(name, 3, 0.0, 0.5)
            for seed in range(25):
                outputs = set()
                for a, b in product(range(3), repeat=2):
                    pending = ch.begin(a, random.Random(seed))
                    outputs.add((pending.first, pending.finish(b)))
                self.assertEqual(len(outputs), 1)

    def test_safe_variants_bound_flips_under_arbitrary_extractor_errors(self):
        for method, k, eps, tau in product(FAMILIES, (2, 3), (0, 1.5, 4), (0, 0.15, 1)):
            ch = safe(method, k, eps, tau).channel
            for a, b in product(range(k), repeat=2):
                flip = sum(p for (u, v), p in ch.pmf(a, b).items() if u != v)
                self.assertLessEqual(flip, tau + 1e-12)

    def test_closed_form_under_extraction_errors(self):
        for k in (2, 3):
            ch = build_channel("revmem", k, 2.0, 0.15)
            e = math.exp(2)
            d = e + k * k - 1
            for a, b in product(range(k), repeat=2):
                q = ch.pmf(a, b)
                flip = sum(p for (u, v), p in q.items() if u != v)
                self.assertAlmostEqual(flip, ch.weight * (k * (k - 1) + (e - 1) * (a != b)) / d)
                self.assertAlmostEqual(q[0, 1], ch.weight * (1 + (e - 1) * ((a, b) == (0, 1))) / d)

    def test_complete_transcript_two_windows_one_replacement(self):
        # The second window inherits only the previous published v and new input c.
        ch = build_channel("revmem", 2, 2, 0.15)
        for u, v, x, y in product(range(2), repeat=4):
            masses = {
                (a, b, c): ch.pmf(a, b)[u, v] * ch.pmf(v, c)[x, y]
                for a, b, c in product(range(2), repeat=3)
            }
            for first, second in product(masses, repeat=2):
                if first[:2] == second[:2] or first[2] == second[2]:
                    self.assertLessEqual(masses[first], math.exp(2) * masses[second] + 1e-12)

    def test_controlled_example_and_audit_guard(self):
        rows = ideal_rows()
        self.assertEqual(len(rows), 720)
        selected = {
            x["method"]: x
            for x in rows
            if x["k"] == 2
            and x["epsilon"] == 2
            and x["tau"] == 0.15
            and x["reads_per_version"] == 10
        }
        self.assertAlmostEqual(selected["revmem"]["changed_pair"], 0.5541792, places=7)
        self.assertAlmostEqual(selected["delta"]["changed_pair"], 0.48106855, places=8)
        self.assertTrue(selected["revmem"]["within_tau"])
        self.assertFalse(selected["joint"]["within_tau"])
        self.assertFalse(selected["non_private"]["private"])
        with self.assertRaises(ValueError):
            audit_channel(build_channel("cache", 256, 1.0, 0.15))
