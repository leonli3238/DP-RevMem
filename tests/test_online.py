"""Check the trusted-state/public-release boundary without depending on a model download."""

import unittest
from dataclasses import asdict
from unittest.mock import Mock, patch

import numpy as np

from dp_revmem.extraction import Matcher, phases
from dp_revmem.traces import FIRST, LAST, Session
from dp_revmem.writer import Hit, Release, SlotMemory, choices


class TestStream(unittest.TestCase):
    def test_first_phase_does_not_pull_future_events(self):
        log = []

        def stream():
            for i in range(LAST):
                log.append(i)
                yield Session("work", ("first" if i < FIRST else "later",))

        def match(s):
            return {"work_verbosity": Hit(int(s.messages[0] == "later"), 0.8)}

        it = phases(stream(), match)
        early = next(it)
        self.assertEqual(log, list(range(FIRST)))
        self.assertEqual(early.hits["work_verbosity"].value, 0)
        late = next(it)
        self.assertEqual(late.hits["work_verbosity"].value, 1)
        self.assertEqual(early.hits["work_verbosity"].value, 0)

    def test_empty_and_bad_length(self):
        model = Mock()
        early, late = phases([None] * LAST, model)
        self.assertEqual((early.hits, late.hits), ({}, {}))
        model.assert_not_called()
        for size in (LAST - 1, LAST + 1):
            with self.assertRaises(ValueError):
                list(phases([None] * size, model))

    def test_competing_values_abstain_and_context_is_respected(self):
        match = Matcher(lambda texts: np.zeros((len(texts), 2)))
        scores = np.zeros((2, len(match.labels)))
        scores[0, match.labels.index(("verbosity", 0))] = 0.80
        scores[0, match.labels.index(("verbosity", 1))] = 0.79
        scores[1, match.labels.index(("solution_breadth", 1))] = 0.60
        self.assertEqual(
            match.select("personal", scores), {"personal_solution_breadth": Hit(1, 0.60)}
        )


class TestSlotMemory(unittest.TestCase):
    def test_constant_public_clock_and_cached_reads(self):
        for evidence in (None, Hit(0, 0.1), Hit(1, 0.99)):
            writer = SlotMemory("work_verbosity", 2.0, 0.15, clock=(2, 5))
            self.assertIsNone(writer.read())
            actual = []
            for i in range(1, 11):
                release = writer.advance(evidence)
                if release is not None:
                    actual.append((i, release.version))
                    self.assertEqual(set(asdict(release)), {"slot", "version", "value"})
                    self.assertEqual(
                        release.instruction(), choices(release.slot)[release.value].instruction
                    )
                    for _ in range(100):
                        self.assertIs(writer.read(), release)
            self.assertEqual(actual, [(2, 1), (5, 2), (7, 3), (10, 4)])

    @patch("dp_revmem.writer.build_channel")
    def test_carry_only_released_value_between_windows(self, build):
        channel = build.return_value
        channel.k = 2
        pending = channel.begin.return_value
        pending.first = 0
        pending.finish.return_value = 0
        writer = SlotMemory("work_verbosity", 1, 0.15, clock=(2, 4))
        writer.advance(Hit(1, 0.95))
        self.assertEqual(writer.advance(Hit(0, 0.65)), Release("work_verbosity", 1, 0))
        channel.begin.assert_called_once_with(1)
        writer.advance(Hit(0, 0.10))
        writer.advance()
        # No valid correction: use initial local value 1 for b.
        pending.finish.assert_called_once_with(1)
        writer.advance()
        writer.advance()
        # New episode has no evidence: use the *published* 0, not the old 1.
        channel.begin.assert_called_with(0)

    @patch("dp_revmem.writer.build_channel")
    def test_late_feedback_is_accepted_only_at_scheduled_tick(self, build):
        channel = build.return_value
        channel.k = 2
        pending = channel.begin.return_value
        pending.first, pending.finish.return_value = 1, 0
        memory = SlotMemory("work_verbosity", 2, 0.15)
        early = memory.advance(Hit(1, 0.8))
        self.assertIsNone(memory.advance(Hit(0, 0.9)))
        self.assertIs(memory.read(), early)
        self.assertIsNone(memory.advance())
        pending.finish.assert_not_called()
        self.assertEqual(memory.advance(), Release("work_verbosity", 2, 0))
        pending.finish.assert_called_once_with(0)

    def test_invalid_public_inputs(self):
        for clock in ((0, 1), (1, 1), (2, 1), (True, 2)):
            with self.assertRaises(ValueError):
                SlotMemory("work_verbosity", 2, 0.15, clock=clock)
        with self.assertRaises(ValueError):
            SlotMemory("secret_name", 1, 0.15)
        with self.assertRaises(ValueError):
            SlotMemory("work_verbosity", 2, 0.15).advance(Hit(2, 0.6))
