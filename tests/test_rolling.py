import math
import unittest
from itertools import product

from dp_revmem.extraction import Phase
from dp_revmem.policies import FAMILIES, fixed
from dp_revmem.rolling import SIZES, propagate, windows
from dp_revmem.scoring import Case
from dp_revmem.writer import Hit, SlotMemory, refresh_probability


class RollingTest(unittest.TestCase):
    def test_event_timing_is_evaluation_only(self):
        evidence = tuple(Phase({}, n, 0) for n in SIZES)
        for tick, expected in ((12, (1, 1)), (15, (0, 1)), (22, (0, 1)), (23, (0, 0))):
            cases = windows("a", "work_verbosity", evidence, (0, 1, tick))
            self.assertEqual(len(cases), 9)
            self.assertEqual(cases[1].truth, expected)
            self.assertEqual({c.estimate() for c in cases}, {(0, 0)})

    def test_exact_recurrence_matches_full_path_enumeration(self):
        cases = (
            Case("a", "work_verbosity", (0, 1), Hit(0, 0.9), Hit(1, 0.9)),
            Case("a", "work_verbosity", (1, 1), None, None),
        )
        for method in (*FAMILIES, "cache", "non_private"):
            policy = fixed(method, 2, 2.0, 0.15, 10)
            first, second = propagate(cases, policy)
            self.assertIsNone(first[1])
            expected = dict.fromkeys(product(range(2), repeat=2), 0.0)
            expected_boundary = 0
            for u, v, x, y in product(range(2), repeat=4):
                p = policy.channel.pmf(0, 1)[u, v] * policy.channel.pmf(v, v)[x, y]
                expected[x, y] += p
                if v != x:
                    expected_boundary += p
            self.assertAlmostEqual(second[1], expected_boundary)
            for path, probability in expected.items():
                self.assertAlmostEqual(second[0].pmf[path], probability)

    def test_no_cross_slot_or_persona_propagation(self):
        a = Case("a", "work_verbosity", (0, 1), None, None)
        for b in (
            Case("b", "work_verbosity", (0, 1), None, None),
            Case("a", "personal_verbosity", (0, 1), None, None),
        ):
            with self.assertRaises(ValueError):
                propagate((a, b), fixed("revmem", 2, 1.0, 0.15, 1))

    def test_carry_bounds_for_every_prior_and_every_label_pair(self):
        for name, k, eps, tau in product(FAMILIES, (2, 3), (0.5, 2.0, 4.0), (0, 0.15, 0.5)):
            ch = fixed(name, k, eps, tau, 10).channel
            rate = refresh_probability(ch)
            for prior in range(k):
                rows = []
                for a, b in product(range(k), repeat=2):
                    q = {key: rate * p for key, p in ch.pmf(a, b).items()}
                    q[prior, prior] += 1 - rate
                    rows.append(q)
                    self.assertAlmostEqual(sum(q.values()), 1.0)
                    within = sum(p for (u, v), p in q.items() if u != v)
                    across = sum(p for (u, _), p in q.items() if u != prior)
                    self.assertLessEqual(max(within, across), tau + 1e-12)
                for path in rows[0]:
                    col = [row[path] for row in rows]
                    self.assertLessEqual(max(col), math.exp(eps) * min(col) + 1e-12)

    def test_zero_tolerance_carries_but_keeps_every_public_tick(self):
        memory = SlotMemory("work_verbosity", 2, 0, cap_boundary=True)
        released = []
        for _ in range(8):
            view = memory.advance(Hit(1, 0.9))
            if view is not None:
                released.append((view.version, view.value))
        self.assertEqual(released, [(1, 0), (2, 0), (3, 0), (4, 0)])
        case = Case("a", "work_verbosity", (1, 1), Hit(1, 0.9), None)
        policy = fixed("revmem", 2, 2.0, 0.0, 1)
        outcomes = propagate((case, case), policy, refresh=refresh_probability(policy.channel))
        self.assertEqual(outcomes[-1][0].pmf[0, 0], 1)
        self.assertEqual(outcomes[-1][1], 0)
