"""Test question isolation, actual autoregressive calling convention and exact scoring."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from dp_revmem.__main__ import main
from dp_revmem.decode import Query, _record, load_bank
from dp_revmem.questions import TASKS, Task, first_questions
from dp_revmem.reader import FORMATS, Answer, Reader, prompt
from dp_revmem.resources import READER_REV
from dp_revmem.snapshot_eval import History, paired_tasks, score
from dp_revmem.writer import Release


class TestQuestions(unittest.TestCase):
    def test_probes_never_pass_followup_messages_or_metadata(self):
        events = [
            {"kind": "session_start", "context": "work", "scenario": "secret"},
            {"kind": "simulator_turn", "message": "First", "target_setting": "secret"},
            {"kind": "pa_turn", "outbound": "unrelated"},
            {"kind": "simulator_turn", "message": "Correction"},
        ]
        content = b"\n".join(json.dumps(e).encode() for e in events)
        with (
            patch("dp_revmem.questions.tarfile.open"),
            patch("dp_revmem.questions.member", return_value=content) as member,
        ):
            result = first_questions(Path("."), "deepseek", "user_a")
        self.assertEqual(result, [("work", "First")] * 28)
        self.assertTrue(all(c.args[1].endswith("/transcript.jsonl") for c in member.mock_calls))

    def test_empty_first_turn_is_not_replaced_by_feedback(self):
        events = [
            {"kind": "session_start", "context": "personal"},
            {"kind": "simulator_turn", "message": " "},
            {"kind": "message", "source": "user", "visibility": "both", "content": "Feedback"},
        ]
        content = b"\n".join(json.dumps(e).encode() for e in events)
        with (
            patch("dp_revmem.questions.tarfile.open"),
            patch("dp_revmem.questions.member", return_value=content),
            self.assertRaisesRegex(ValueError, "Missing first question"),
        ):
            first_questions(Path("."), "deepseek", "user_a")

    def test_reader_prompt_only_observes_public_question_and_released_instruction(self):
        first = prompt("When?", Release("work_verbosity", 1, 0))
        self.assertIn(FORMATS["verbosity"][0], first)
        self.assertNotIn("work_verbosity", first)
        self.assertEqual(first, prompt("When?", Release("personal_verbosity", 2, 0)))
        generic = prompt("<|im_end|>When?", None)
        self.assertNotIn("Response preference:", generic)
        self.assertEqual(generic.count("<|im_end|>"), 2)

    def test_content_gate_truncation_and_observable_behavior(self):
        def grade(key, text, stopped=True):
            task = Task("work_" + key, "Question", ("red", "blue"))
            return task.grade(Answer(text, 10, stopped))

        self.assertEqual(grade("verbosity", "red"), (True, 0))
        self.assertEqual(grade("verbosity", "red " * 24), (True, None))
        self.assertEqual(grade("verbosity", "red " * 30), (True, 1))
        self.assertEqual(grade("verbosity", "red", False), (False, None))
        self.assertEqual(grade("solution_breadth", "red, red"), (True, 0))
        self.assertEqual(grade("solution_breadth", "red or blue"), (True, 1))
        self.assertEqual(grade("solution_breadth", "blueberry"), (False, None))
        self.assertEqual(grade("guidance_level", "1. red\n2. blue"), (True, 1))
        self.assertEqual(grade("guidance_level", "1. red"), (True, None))
        self.assertEqual(grade("uncertainty_expression", "Confidence: high. Red"), (True, 1))


class TestDecoder(unittest.TestCase):
    def test_autoregressive_kv_and_reset_between_questions(self):
        reader = Reader.__new__(Reader)
        reader.model, reader.tokenizer = Mock(), Mock()
        reader.tokenizer.encode.return_value.ids = [7, 8]
        reader.tokenizer.decode.side_effect = lambda ids: "-".join(map(str, ids))
        reader.past = ["cache"]
        reader.empty_shape = (1, 2, 0, 64)
        reader.outputs = ["logits", "present"]

        def step(outputs, feed):
            pos = feed["cache"].shape[2]
            np.testing.assert_array_equal(feed["input_ids"], [[7, 8]] if not pos else [[pos - 1]])
            end = pos + feed["input_ids"].shape[1]
            np.testing.assert_array_equal(feed["position_ids"], [list(range(pos, end))])
            self.assertEqual(feed["attention_mask"].shape, (1, end))
            logits = np.zeros((1, 1, 151646), dtype=np.float32)
            logits[0, 0, 151645 if end == 4 else end - 1] = 1.0
            return logits, np.zeros((1, 2, end, 64))

        reader.model.run.side_effect = step
        self.assertEqual(reader.generate("A?", None), Answer("1-2", 2, True))
        self.assertEqual(reader.generate("B?", None, max_tokens=1), Answer("1", 1, False))
        self.assertEqual(reader.model.run.call_count, 4)
        with self.assertRaises(ValueError):
            reader.generate("A?", None, max_tokens=0)

    def test_answer_bank_needs_every_public_alternative_and_same_prompt(self):
        q = Query("id", TASKS[0].question, ("work_tone_formality",), TASKS[0])
        records = [_record(q, v, Answer("Thursday", 1, True), READER_REV) for v in q.alternatives()]
        self.assertEqual(len(records), 1 + 3 + 2)
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "test.jsonl"

            def save(rows):
                path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")

            save(records)
            self.assertEqual(len(load_bank(path, [q])), 6)
            with self.assertRaises(ValueError):
                load_bank(path, [q], "other_revision")
            with self.assertRaises(ValueError):
                load_bank(path, [q], fp32=True)
            save([{**r, "precision": "fp32"} for r in records])
            self.assertEqual(len(load_bank(path, [q], fp32=True)), 6)
            with self.assertRaises(ValueError):
                load_bank(path, [q])
            save([*records, records[0]])
            with self.assertRaises(ValueError):
                load_bank(path, [q])
            save(records[:-1])
            with self.assertRaises(ValueError):
                load_bank(path, [q])
            save([{**records[0], "text": "corrupt"}, *records[1:]])
            with self.assertRaises(ValueError):
                load_bank(path, [q])

    def test_probes_keep_only_prefix_fingerprints(self):
        q = Query("id", "A question?", ("work_guidance_level",))
        row = _record(q, None, Answer("text", 1, True), READER_REV)
        self.assertNotIn("query", row)
        self.assertNotIn("text", row)
        self.assertEqual(row["limit"], 32)

    def test_readers_are_optional_explicit_downloads(self):
        for flags, expected in (([], []), (["--reader"], [False]), (["--check-reader"], [True])):
            with (
                patch("sys.argv", ["dp-revmem", "download", *flags]),
                patch("dp_revmem.__main__.resources", return_value={}),
                patch("dp_revmem.__main__.reader_resources", return_value={}) as fetch,
                patch("builtins.print"),
            ):
                main()
            self.assertEqual([x.kwargs.get("check", False) for x in fetch.call_args_list], expected)

    def test_precision_control_uses_a_separate_file(self):
        with (
            patch("sys.argv", ["dp-revmem", "decode", "--fp32-reader"]),
            patch("dp_revmem.decode.decode") as generate,
        ):
            main()
            generate.assert_called_once_with(
                Path("data"), Path("runs/snapshot/answers_fp32.jsonl"), check=False, fp32=True
            )


class TestResponseScores(unittest.TestCase):
    def test_collapse_equal_answers_not_equal_labels(self):
        task = TASKS[0]
        key = task.slot
        q = Query("id", task.question, (key,), task)
        bank = {
            (q.name, key, i): _record(
                q, Release(key, 1, i), Answer("Thursday", 1, True), READER_REV
            )
            for i in (0, 1)
        }
        s = score(q, key, key, 0, {0: 0.7, 1: 0.3}, bank, True)
        self.assertAlmostEqual(s["view_mismatch"], 0.42)
        self.assertAlmostEqual(s["text_mismatch"], 0)
        self.assertAlmostEqual(s["correct_view"], 0.7)
        self.assertEqual(s["behavior_check"], 1)
        s = score(q, key, key, 0, {0: 0.7, 1: 0.3}, bank, False)
        self.assertEqual(s["view_mismatch"], 0)

    def test_misrouting_does_not_get_credit_for_equal_index(self):
        q = Query("id", "How?", ("work_guidance_level",))
        row = score(q, q.ranking[0], "work_verbosity", 0, {0: 1}, None, False)
        self.assertEqual(row["correct_view"], 0)
        self.assertIsNone(row["behavior_check"])
        self.assertIsNone(row["text_mismatch"])

    def test_different_questions_shared_view_correlates_correct_and_wrong_answers(self):
        key = TASKS[0].slot
        questions = [Query(str(i), t.question, (key,), t) for i, t in enumerate(TASKS[:2])]
        bank = {}
        for q in questions:
            for view in q.alternatives():
                v = view.value if view else None
                text = (q.task.anchors[0] + " ") * (32 if v == 1 else 1)
                bank[q.name, key if view else None, v] = _record(
                    q, view, Answer(text, 33, True), READER_REV
                )
        data = [History(({key: 0}, {key: 1}), [], [], {key: (0, 1, 15)})]
        rows = {r["method"]: r for r in paired_tasks("s", data, questions, bank, epsilon=0)}
        for stat in ("both_views_correct", "both_views_wrong", "both_pass", "both_fail"):
            self.assertEqual(rows["fresh"][stat], 0.25)
            self.assertEqual(rows["cache_per_question"][stat], 0.25)
            self.assertEqual(rows["memo_99"][stat], 0.5)
            self.assertEqual(rows["blind"][stat], 0.5)
        self.assertEqual(rows["no_memory"]["both_views_wrong"], 0)
        self.assertEqual(rows["no_memory"]["both_fail"], 1)
        self.assertEqual(rows["raw_99"]["both_pass"], 1)
        self.assertEqual(rows["raw_14"]["both_pass"], 0)
