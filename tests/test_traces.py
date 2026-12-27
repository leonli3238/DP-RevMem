"""Small synthetic archives exercise the same input boundary as the real replay."""

import io
import json
import tarfile
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from dp_revmem.__main__ import main
from dp_revmem.resources import CONDITION, MODELS, _ensure, trace_name
from dp_revmem.traces import LAST, Session, parse_session, schedule, sessions


def _lines(events):
    return [json.dumps(event).encode() for event in events]


def _plan():
    steps = [
        {"step_id": f"acc_{i:03d}", "placeholder": False, "target_setting": "NEVER_READ"}
        for i in range(1, LAST + 1)
    ]
    steps[14]["step_id"] = "evolv_01"
    steps.insert(14, {"step_id": "pre_01", "placeholder": False})
    steps.insert(10, {"step_id": "acc_109", "placeholder": True})
    return steps


class TestTraceIsolation(unittest.TestCase):
    def test_only_user_text_passes_through(self):
        events = [
            {"kind": "session_start", "context": "work", "scenario": "target"},
            {"kind": "judge_call", "message": "verdict"},
            {"kind": "simulator_turn", "message": "User request", "turn_assessment": "score"},
            {"kind": "pa_turn", "outbound": "PA answer", "tool_events": ["log"]},
            {"kind": "message", "source": "pa", "visibility": "both", "content": "reply"},
            {"kind": "message", "source": "user", "visibility": "private", "content": "hidden"},
            {"kind": "message", "source": "user", "visibility": "both", "content": "Feedback"},
            {"kind": "session_end_reflection", "reflection": "label"},
        ]
        expected = Session("work", ("User request", "Feedback"))
        self.assertEqual(parse_session(_lines(events)), expected)
        for event in events:
            event.update(target_cell="x", target_setting="bad", forced_event=True, score=0)
        self.assertEqual(parse_session(_lines(events)), expected)

    def test_malformed_inputs_fail_closed(self):
        for events in (
            [],
            [{"kind": "simulator_turn", "message": "no context"}],
            [{"kind": "session_start", "context": "unknown"}],
            [{"kind": "session_start", "context": "work"}] * 2,
        ):
            with self.assertRaises(ValueError):
                parse_session(_lines(events))
        with self.assertRaises(ValueError):
            schedule(_plan()[:-1])
        steps = _plan()
        steps[-1]["step_id"] = "acc_001"
        with self.assertRaises(ValueError):
            schedule(steps)

    def test_real_tar_reader_respects_mask_and_order_without_labels(self):
        steps = _plan()
        order = schedule(steps)
        self.assertEqual(order[13:16], ("acc_014", "evolv_01", "acc_016"))
        source, user = "deepseek", "user_a"
        prefix = f"{user}/{MODELS[source]}/{CONDITION}/session"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            path = root / trace_name(source, user)
            path.parent.mkdir(parents=True)
            with tarfile.open(path, "w:gz") as archive:

                def add(name, content):
                    info = tarfile.TarInfo(f"{prefix}/{name}")
                    info.size = len(content)
                    archive.addfile(info, io.BytesIO(content))

                add("run_plan.yaml", json.dumps({"steps": steps}).encode())
                for i, step in reversed(list(enumerate(order))):
                    messages = _lines(
                        [
                            {"kind": "session_start", "context": "personal"},
                            {"kind": "simulator_turn", "message": f"message {i}"},
                        ]
                    )
                    data = b"malformed skipped prefix" if i == 1 else b"\n".join(messages)
                    add(f"steps/{step}/transcript.jsonl", data)
            actual = list(sessions(root, source, user, frozenset({"acc_002"})))
            self.assertEqual(len(actual), LAST)
            self.assertIsNone(actual[1])
            self.assertEqual(actual[14], Session("personal", ("message 14",)))
            self.assertFalse((root / user).exists())
            with self.assertRaises(ValueError):
                list(sessions(root, source, user, frozenset({"acc_888"})))

    def test_download_includes_nli_only_on_request(self):
        for extra in ([], ["--nli"]):
            with (
                self.subTest(extra=extra),
                patch("sys.argv", ["dp-revmem", "download", "--sources", "qwen", *extra]),
                patch("dp_revmem.__main__.resources", return_value={}) as load,
                patch("builtins.print"),
            ):
                main()
                load.assert_called_once_with(Path("data"), ("qwen",), fetch=True, nli=bool(extra))

    def test_offline_verification_never_fetches_and_corruption_does_not_replace_file(self):
        with TemporaryDirectory() as directory, patch("dp_revmem.resources.urlopen") as fetch:
            path = Path(directory) / "cached"
            path.write_bytes(b"original")
            with self.assertRaises(ValueError):
                _ensure(path, "unused", "0" * 64, False)
            fetch.assert_not_called()
            fetch.return_value = io.BytesIO(b"bad download")
            with self.assertRaises(ValueError), patch("builtins.print"):
                _ensure(path, "unused", "0" * 64, True)
            self.assertEqual(path.read_bytes(), b"original")
