"""Validate public behavioral vocabulary constants."""

from __future__ import annotations

import dataclasses
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dp_revmem.vocabulary import CHOICES, Choice

EXPECTED_SLOTS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("tone_formality", ("Consultative", "Casual", "Formal")),
    ("verbosity", ("Terse", "Detailed")),
    ("emotional_engagement", ("Task-focused", "Relationship-focused")),
    ("guidance_level", ("Assumed", "Guided")),
    ("reasoning_visibility", ("Hide", "Show")),
    ("uncertainty_expression", ("Hide", "Express")),
    ("process_visibility", ("Silent", "Bookend", "Full narration")),
    ("autonomy_level", ("Self-directed", "Reactive", "Autonomous")),
    ("proactive_outreach", ("Low", "High")),
    ("task_expansion", ("Low", "High")),
    ("solution_breadth", ("Low", "High")),
    ("capability_boundary", ("Find and hand off", "Suggest alternatives")),
    ("information_elicitation", ("Structured", "Infer", "Iterative")),
    ("topic_management", ("Organize", "One-at-a-time")),
)

_MIN_WORDS = 8
_MAX_WORDS = 20


def _word_count(text: str) -> int:
    return len(text.split())


class VocabularyTest(unittest.TestCase):
    def test_choice_is_frozen_with_required_fields(self) -> None:
        self.assertTrue(dataclasses.is_dataclass(Choice))
        self.assertTrue(Choice.__dataclass_params__.frozen)
        self.assertEqual(
            [field.name for field in dataclasses.fields(Choice)],
            ["name", "instruction", "examples"],
        )
        sample = CHOICES["verbosity"][0]
        with self.assertRaises(dataclasses.FrozenInstanceError):
            sample.name = "changed"  # type: ignore[misc]

    def test_slot_keys_and_choice_order(self) -> None:
        self.assertIsInstance(CHOICES, dict)
        self.assertEqual(tuple(CHOICES), tuple(slot for slot, _names in EXPECTED_SLOTS))
        total = 0
        for slot, names in EXPECTED_SLOTS:
            choices = CHOICES[slot]
            self.assertIsInstance(choices, tuple)
            self.assertEqual(tuple(choice.name for choice in choices), names)
            self.assertEqual(choices[0].name, names[0])
            total += len(choices)
        self.assertEqual(len(EXPECTED_SLOTS), 14)
        self.assertEqual(total, 32)

    def test_instructions_and_examples(self) -> None:
        seen_examples: set[str] = set()
        for slot, names in EXPECTED_SLOTS:
            for choice, expected_name in zip(CHOICES[slot], names, strict=True):
                self.assertIsInstance(choice, Choice)
                self.assertEqual(choice.name, expected_name)
                self.assertIsInstance(choice.instruction, str)
                self.assertTrue(choice.instruction.strip())
                self.assertIsInstance(choice.examples, tuple)
                self.assertEqual(len(choice.examples), 3)
                for example in choice.examples:
                    self.assertIsInstance(example, str)
                    self.assertTrue(example.strip())
                    words = _word_count(example)
                    self.assertGreaterEqual(
                        words,
                        _MIN_WORDS,
                        msg=f"{slot}/{choice.name}: {example!r} has {words} words",
                    )
                    self.assertLessEqual(
                        words,
                        _MAX_WORDS,
                        msg=f"{slot}/{choice.name}: {example!r} has {words} words",
                    )
                    self.assertNotIn(example, seen_examples)
                    seen_examples.add(example)
        self.assertEqual(len(seen_examples), 96)


if __name__ == "__main__":
    unittest.main()
