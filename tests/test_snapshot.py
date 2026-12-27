"""Snapshot privacy and retrieval contracts, using no model assets or network."""

import math
import unittest
from itertools import product
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from dp_revmem.extraction import Phase
from dp_revmem.resources import USERS, trace_name
from dp_revmem.scoring import SLOTS
from dp_revmem.snapshot import (
    DESCRIPTIONS,
    KEYS,
    Budget,
    Router,
    SnapshotStore,
    freeze,
    prefixes,
    view_probs,
)
from dp_revmem.snapshot_eval import TICKS, History, cadence, histories, plans
from dp_revmem.traces import FIRST, LAST
from dp_revmem.vocabulary import CHOICES
from dp_revmem.writer import Hit, Release

KEY = "work_verbosity"
OTHER = "work_tone_formality"


class TestSnapshotStore(unittest.TestCase):
    def test_freeze_full_support_without_evidence(self):
        before = freeze(Phase({KEY: Hit(1, 0.45)}, 1, 1))
        after = freeze(Phase({KEY: Hit(0, 0.39), OTHER: Hit(2, 0.9)}, 1, 2), before)
        self.assertEqual(tuple(after), SLOTS)
        self.assertEqual((before[KEY], before[OTHER]), (1, 0))
        self.assertEqual((after[KEY], after[OTHER]), (1, 2))
        self.assertEqual(set(DESCRIPTIONS), set(CHOICES))

    def test_public_router_uses_neither_values_nor_probe_ids(self):
        embed = Mock(side_effect=[np.eye(14), np.eye(14)[1:2], np.eye(14)[1:2]])
        router = Router(embed)
        self.assertEqual(router.rank("work", "one")[0], KEY)
        self.assertEqual(router.rank("personal", "two")[0], "personal_verbosity")
        self.assertEqual(embed.call_args_list[0].args[0], list(DESCRIPTIONS.values()))
        self.assertEqual(embed.call_args_list[-1].args[0], ["two"])
        with self.assertRaises(ValueError):
            router.rank("unknown", "one")

    @patch("dp_revmem.snapshot.grr")
    def test_copy_and_cache_but_do_not_reset_account_on_install(self, channel):
        channel.return_value.begin.return_value.first = 1
        store = SnapshotStore(Budget(2, 2))
        raw = dict.fromkeys(KEYS, 0)
        store.install(raw)
        raw[KEY] = 1
        first = store.read(KEY)
        self.assertEqual(first, Release(KEY, 1, 1))
        channel.return_value.begin.assert_called_once_with(0)
        for _ in range(100):
            self.assertIs(store.read(KEY), first)
        self.assertEqual(store.charges, 1)
        store.install(raw)
        second = store.read(KEY)
        channel.return_value.begin.assert_called_with(1)
        self.assertEqual(second, Release(KEY, 2, 1))
        self.assertIsNone(store.read(OTHER))
        self.assertIs(store.read(KEY), second)
        store.install(raw)  # Unchanged content still advances the public version.
        self.assertIsNone(store.read(KEY))
        self.assertEqual(store.charges, 2)
        self.assertEqual(channel.call_count, 2)
        channel.assert_called_with(2, 1.0)

    def test_per_request_debits_and_shared_exhaustion(self):
        store = SnapshotStore(Budget(2, 2, memoize=False))
        store.install(dict.fromkeys(KEYS, 0))
        for _ in range(2):
            self.assertIsInstance(store.read(KEY), Release)
        self.assertEqual(store.charges, 2)
        self.assertIsNone(store.read(KEY))
        self.assertIsNone(store.read(OTHER))

    def test_invalid_inputs_and_missing_keys(self):
        for eps, limit in ((-1, 1), (21, 1), (math.nan, 1), (1, 0), (1, True), (1, 2.5)):
            with self.assertRaises(ValueError):
                Budget(eps, limit)
        store = SnapshotStore(Budget(1, 1))
        with self.assertRaises(RuntimeError):
            store.read(KEY)
        for broken in ({KEY: 0}, {**dict.fromkeys(KEYS, 0), KEY: 2}):
            with self.assertRaises(ValueError):
                store.install(broken)
        self.assertEqual(store.charges, 0)

    def test_adaptive_transcript_with_memoization_and_budget_fallback(self):
        # First a binary answer, repeat it, then request a ternary value or
        # a refreshed binary value depending only on the first public result.
        for eps in (0, 0.5, 2, 8):
            columns = {}
            for a, b, c in product(range(2), range(3), range(2)):
                mass = 0
                for u, first in enumerate(view_probs(KEY, a, eps / 2)):
                    probs = view_probs(OTHER, b, eps / 2) if u else view_probs(KEY, c, eps / 2)
                    for v, second in enumerate(probs):
                        p = first * second
                        columns.setdefault((u, u, v, None), []).append(p)
                        mass += p
                self.assertAlmostEqual(mass, 1)
            for column in columns.values():
                self.assertLessEqual(max(column), math.exp(eps) * min(column) + 1e-12)

    def test_all_histories_and_queries_are_fixed_before_scoring(self):
        stream = [Phase({}, 14, 0), Phase({KEY: Hit(1, 0.7)}, 85, 1)]
        masks = {trace_name("deepseek", u): frozenset() for u in USERS}
        calls = []

        def lookup(*args):
            self.assertEqual(calls, list(USERS))
            return {}

        def query(router, root, source, user):
            calls.append(user)
            return []

        with (
            patch("dp_revmem.snapshot_eval.skip_masks", return_value=masks),
            patch("dp_revmem.snapshot_eval.sessions", return_value=[]),
            patch("dp_revmem.snapshot_eval.phases", return_value=stream),
            patch("dp_revmem.snapshot_eval.probes", side_effect=query),
            patch("dp_revmem.snapshot_eval.probe_targets", side_effect=lookup),
            patch("dp_revmem.snapshot_eval.timeline_labels", side_effect=lookup),
        ):
            rows = histories(Path("."), "deepseek", Mock(), Mock())
        self.assertTrue(all(h.initial[KEY] == 0 and h.latest[KEY] == 1 for h in rows))


class TestPublicPlan(unittest.TestCase):
    def test_budget_units_and_repeated_access(self):
        keys = [KEY, OTHER, KEY]
        scheduled = {p.name: p for p in plans(keys, 2, 10, True)}
        self.assertAlmostEqual(scheduled["fresh"].budget.unit, 2 / 30)
        self.assertAlmostEqual(scheduled["cache_per_question"].budget.unit, 2 / 3)
        self.assertAlmostEqual(scheduled["memo_99"].budget.unit, 1)
        self.assertAlmostEqual(scheduled["precompute_28"].budget.unit, 2 / 28)
        one = {p.name: p for p in plans(keys, 2, 10, False)}
        self.assertAlmostEqual(one["fresh"].budget.unit, 0.2)
        self.assertAlmostEqual(one["memo_99"].budget.unit, 2)
        empty = History((), [], [], {})
        self.assertEqual(one["no_memory"].distribution(empty, KEY), {None: 1})
        self.assertEqual(one["blind"].distribution(empty, KEY), {0: 0.5, 1: 0.5})

    def test_online_plan_denies_before_reading_an_unavailable_value(self):
        plan = next(p for p in plans(list(KEYS), 2, 10, True) if p.name == "online_8")
        self.assertEqual(plan.allowed, KEYS[:8])
        self.assertEqual(plan.distribution(History((), [], [], {}), KEYS[8]), {None: 1})

    def test_current_and_old_snapshots_are_alternative_experiments(self):
        h = History(({KEY: 0}, {KEY: 1}), [], [], {})
        scheduled = {p.name: p for p in plans([KEY], 2, 1, True)}
        self.assertEqual(
            scheduled["memo_99"].distribution(h, KEY), scheduled["fresh"].distribution(h, KEY)
        )
        self.assertEqual(scheduled["blind"].distribution(h, KEY), {0: 0.5, 1: 0.5})
        self.assertAlmostEqual(
            scheduled["memo_14"].distribution(h, KEY)[0],
            scheduled["memo_99"].distribution(h, KEY)[1],
        )
        self.assertEqual(scheduled["raw_14"].distribution(h, KEY), {0: 1})
        self.assertEqual(scheduled["raw_99"].distribution(h, KEY), {1: 1})


class TestRefreshSchedule(unittest.TestCase):
    def test_no_read_ahead_and_same_writer_across_refresh_schedules(self):
        seen = []

        def stream():
            for i, (value, strength) in enumerate([(0, 0.9), (1, 0.7), (0, 0.6), (0, 0.7)]):
                seen.append(i)
                yield Phase({KEY: Hit(value, strength)}, 1, 1)

        checkpoints = prefixes(stream())
        first = next(checkpoints)
        self.assertEqual(seen, [0])
        second = next(checkpoints)
        self.assertEqual(seen, [0, 1])
        third, fourth = checkpoints
        self.assertEqual([m[KEY] for m in (first, second, third, fourth)], [0, 1, 1, 0])
        self.assertEqual(fourth, freeze(Phase({KEY: Hit(0, 0.7)}, 3, 3), first))

    def test_update_lag_and_cost_per_version(self):
        frames = tuple({KEY: int(i > 0), OTHER: 1} for i in range(TICKS))
        truth = {KEY: (0, 1, FIRST + 1), OTHER: (1, 1, LAST + 1)}
        data = [History(frames, [], [], truth)]
        table = cadence("unit", data, epsilon=2)
        for row in table:
            n = row["versions"]
            keys = 1 if row["scope"] == "one_slot" else 28
            self.assertAlmostEqual(row["unit"] * n * keys, 2)
            self.assertAlmostEqual(row["raw_after_change"], 1 - row["before_refresh"])
            self.assertLessEqual(row["stable_switches"], n - 1)
            if n == 1:
                self.assertEqual(row["before_refresh"], 1)
                self.assertEqual(row["raw_final"], 0.5)
            if n == 2:
                self.assertAlmostEqual(row["before_refresh"], 84 / 85)
            if n == TICKS:
                self.assertEqual(row["before_refresh"], 0)
                self.assertEqual(row["raw_mean"], 1)
        for row in cadence("unit", data, epsilon=0):
            self.assertAlmostEqual(row["stable_switches"], (row["versions"] - 1) * 2 / 3)
            self.assertAlmostEqual(row["memo_after_change"], 0.5)
