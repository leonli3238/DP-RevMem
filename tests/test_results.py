"""Consistency checks on the shipped public results. No re-downloads or model calls."""

import csv
import json
import math
import unittest
from pathlib import Path

from dp_revmem.resources import MODELS, TRACE_REV, USERS, sha256

RESULTS = Path(__file__).resolve().parents[1] / "results"


def rows(path: str) -> list[dict[str, str]]:
    with (RESULTS / path).open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


class TestSnapshot(unittest.TestCase):
    def test_manifest_and_extraction_counts(self):
        for run in ("pilot", "exploratory-nli"):
            meta = json.loads((RESULTS / run / "metadata.json").read_text())
            self.assertEqual(meta["trace_revision"], TRACE_REV)
            self.assertEqual(meta["source_models"], MODELS)
            self.assertEqual(meta["clock"], [14, 99])
            self.assertEqual(meta["reranker"] is None, run == "pilot")
            counts = rows(f"{run}/coverage.csv")
            self.assertEqual(len(counts), len(USERS) * len(MODELS))
            self.assertEqual(sum(int(x["sessions"]) for x in counts), 1551)
            self.assertEqual(sum(int(x["messages"]) for x in counts), 6754)
            for x in counts:
                self.assertEqual(int(x["sessions"]) + int(x["skipped"]), 99)
                self.assertEqual(int(x["changed"]), 5)
                self.assertEqual(
                    int(x["stable_false_flips"]),
                    sum(
                        int(x[f"stable_{kind}"])
                        for kind in ("wrong_to_correct", "correct_to_wrong", "wrong_to_wrong")
                    ),
                )
            metrics = rows(f"{run}/metrics.csv")
            for source in MODELS:
                counts_for_source = [x for x in counts if x["source"] == source]
                group = {
                    x["method"]: x
                    for x in metrics
                    if x["source"] == source and x["budget_unit"] == "slot" and x["group"] == "all"
                }
                self.assertEqual(len(group), 17)
                raw = group["non_private"]
                self.assertAlmostEqual(
                    float(raw["changed_pair"]) * 20,
                    sum(int(x["changed_both_correct"]) for x in counts_for_source),
                )
                self.assertAlmostEqual(
                    float(raw["false_flip"]) * 92,
                    sum(int(x["stable_false_flips"]) for x in counts_for_source),
                )
                self.assertEqual(float(group["no_memory"]["changed_pair"]), 0.0)
                self.assertAlmostEqual(float(group["no_memory_random"]["changed_pair"]), 0.045)
                for x in group.values():
                    self.assertEqual((x["n"], x["n_stable"], x["n_changed"]), ("112", "92", "20"))
                    self.assertEqual(x["macro_min_pair"], "")
                    self.assertLessEqual(
                        float(x["stable_repair"]) + float(x["stable_regression"]),
                        float(x["false_flip"]) + 1e-9,
                    )

    def test_calibration_and_budget_limits(self):
        for run in ("pilot", "exploratory-nli"):
            fitted = rows(f"{run}/settings.csv")
            self.assertEqual(len(fitted), 96)
            for row in fitted:
                self.assertEqual(row["private"], "True")
                self.assertEqual(row["causal"], "True")
                self.assertLessEqual(float(row["dev_false_flip"]), 0.15 + 1e-9)
                self.assertEqual(int(row["dev_n"]), 60 if row["k"] == "2" else 24)
            for row in rows(f"{run}/metrics.csv"):
                if row["method"] == "non_private":
                    self.assertEqual(row["per_slot_cap"], "")
                    continue
                multiplier = 28 if row["budget_unit"] == "profile" else 1
                self.assertLessEqual(float(row["per_slot_cap"]) * multiplier, 2 + 1e-8)
                if row["method"].endswith("_safe"):
                    self.assertEqual(row["within_tau"], "True")

    def test_rolling_windows_are_not_independent_personas(self):
        budgets = {"one_window": 1, "slot_timeline": 9, "profile_timeline": 9 * 28}
        rolling = rows("rolling/rolling.csv")
        self.assertEqual(len(rolling), 4 * 3 * 17 * 5)
        for row in rolling:
            n = 4 if row["group"] == "all" else 1
            self.assertEqual(int(row["n"]), n * 28 * 9)
            self.assertEqual(int(row["n_changed"]), n * 5)
            self.assertEqual(int(row["n_stable_boundaries"]), n * 28 * 8)
            if row["per_slot_cap"]:
                total = float(row["per_slot_cap"]) * budgets[row["budget_unit"]]
                self.assertLessEqual(total, 2 + 2e-8)
            if row["method"].endswith("_carry"):
                self.assertEqual(row["both_within_tau"], "True")


class TestReleasedViews(unittest.TestCase):
    def test_generations_are_distinct_from_repetitions_and_scoring(self):
        folder = RESULTS / "snapshot"
        meta = json.loads((folder / "metadata.json").read_text())
        self.assertEqual(meta["trace_revision"], TRACE_REV)
        self.assertEqual(meta["clock"], [14, 99])
        self.assertEqual(meta["epsilon"], 2)
        self.assertEqual(set(meta["sources"]), set(MODELS))
        counts = meta["counts"]
        self.assertEqual(counts["prefixes"]["questions"], 112)
        for suffix, reader in (("", meta), ("_1.5b", meta["secondary"]), ("_fp32", meta["fp32"])):
            path = folder / f"answers{suffix}.jsonl"
            self.assertEqual(sha256(path), reader["bank_sha256"])
            records = [json.loads(line) for line in path.read_text().splitlines()]
            tasks = [x for x in records if "text" in x]
            self.assertEqual(len(tasks), counts["tasks" + suffix]["decodes"])
            self.assertEqual(len({x["question"] for x in tasks}), 16)
            self.assertEqual(
                len(records) - len(tasks), 0 if suffix else counts["prefixes"]["decodes"]
            )
            checks = rows(f"snapshot/reader_checks{suffix}.csv")
            self.assertEqual(len(checks), 16 * 3)
            self.assertEqual(sum(x["followed"] != "" for x in checks), 32)
            for x in checks:
                if x["followed"] == "True":
                    self.assertEqual(x["truncated"], "False")
                    self.assertEqual(x["content_check"], "True")

    def test_budget_sensitivity_reuses_decodes_and_control_groups(self):
        folder = RESULTS / "snapshot"
        base = json.loads((folder / "metadata.json").read_text())
        other = json.loads((folder / "epsilon8" / "metadata.json").read_text())
        self.assertEqual(other.pop("epsilon"), 8)
        base.pop("epsilon")
        self.assertEqual(base, other)
        for suffix in ("", "_1.5b", "_fp32"):
            base_scores = rows(f"snapshot/scores{suffix}.csv")
            other_scores = rows(f"snapshot/epsilon8/scores{suffix}.csv")
            for a, b in zip(base_scores, other_scores, strict=True):
                if a["method"] in ("no_memory", "blind", "raw_14", "raw_99"):
                    self.assertEqual(a, b)
                else:
                    self.assertEqual(float(b["epsilon_cap"]), 8)
                    self.assertLessEqual(float(b["mean_spend"]), 8)
                    for k in ("source", "workload", "scope", "method", "repeats", "mean_draws"):
                        self.assertEqual(a[k], b[k])

    def test_temporal_controls_match_the_original_protocol(self):
        pilot = {
            (x["source"], x["budget_unit"], x["method"]): x
            for x in rows("pilot/metrics.csv")
            if x["group"] == "all"
        }
        temporal = rows("snapshot/temporal.csv")
        self.assertEqual(len(temporal), len(MODELS) * 2 * 8)
        for x in temporal:
            unit = "slot" if x["scope"] == "one_slot" else "profile"
            if x["method"] == "raw_frozen":
                self.assertEqual(float(x["changed_pair"]), 0)
                self.assertEqual(float(x["false_flip"]), 0)
                continue
            reference = pilot[x["source"], unit, x["method"]]
            for k in ("early", "final", "changed_pair", "stale", "false_flip"):
                self.assertAlmostEqual(float(x[k]), float(reference[k]))
            self.assertAlmostEqual(
                float(x["final"]),
                (92 * float(x["final_stable"]) + 20 * float(x["final_changed"])) / 112,
            )

    def test_release_frequency_preserves_the_two_endpoint_controls(self):
        reference = {
            (x["source"], x["scope"], x["method"]): x for x in rows("snapshot/temporal.csv")
        }
        table = rows("snapshot/cadence.csv")
        self.assertEqual(len(table), len(MODELS) * 2 * 5)
        for x in table:
            source, scope, versions = x["source"], x["scope"], int(x["versions"])
            self.assertIn(versions, {1, 2, 6, 18, 86})
            self.assertEqual(x["ticks_per_key"], "86")
            self.assertAlmostEqual(
                float(x["unit"]) * versions * (1 if scope == "one_slot" else 28), 2, places=6
            )
            raw = reference[source, scope, "raw_frozen" if versions == 1 else "non_private"]
            self.assertEqual(x["raw_final"], raw["final"])
            if versions in (1, 2):
                dp = reference[source, scope, "cache" if versions == 1 else "read_cached"]
                self.assertEqual(x["memo_final"], dp["final"])
                self.assertEqual(x["stable_switches"], dp["false_flip"])
            if versions in (1, 86):
                self.assertEqual(float(x["before_refresh"]), float(versions == 1))

    def test_same_slot_same_budget_matches_precomputation(self):
        scores = rows("snapshot/scores.csv")
        for x in scores:
            if x["method"].startswith("raw_"):
                self.assertEqual((x["epsilon_cap"], x["mean_spend"]), ("", ""))
            else:
                self.assertLessEqual(float(x["mean_spend"]), float(x["epsilon_cap"]) + 1e-9)
            if x["method"] != "fresh" and x["repeats"] != "1":
                self.assertEqual(float(x["view_mismatch"]), 0)
                self.assertIn(x["text_mismatch"], ("", "0.0"))
        for source in MODELS:
            group = {
                x["method"]: x
                for x in scores
                if (x["source"], x["workload"], x["scope"], x["repeats"])
                == (source, "addresses", "batch", "10")
            }
            self.assertEqual(
                group["memo_99"]["correct_view"], group["precompute_28"]["correct_view"]
            )
            self.assertEqual(float(group["fresh"]["mean_draws"]), 280)
            self.assertEqual(float(group["memo_99"]["mean_draws"]), 28)
            self.assertAlmostEqual(float(group["online_8"]["served"]), 8 / 28)
            self.assertAlmostEqual(float(group["blind"]["correct_view"]), (80 / 2 + 32 / 3) / 112)

    def test_retrieval_and_different_question_pairs(self):
        retrieval = rows("snapshot/retrieval.csv")
        for x in retrieval:
            self.assertAlmostEqual(float(x["recall"]), int(x["hits"]) / int(x["n"]))
            for col in ("raw_correct_view", "memo_correct_view"):
                self.assertLessEqual(float(x[col]), float(x["recall"]))
        for suffix in ("", "_1.5b", "_fp32"):
            values = rows(f"snapshot/scores{suffix}.csv")
            addressed = {
                (x["source"], x["method"]): x
                for x in values
                if (x["workload"], x["scope"], x["repeats"]) == ("tasks_addressed", "batch", "10")
            }
            for x in rows(f"snapshot/pairs{suffix}.csv"):
                self.assertEqual(int(x["pairs"]), 32)
                y = addressed[x["source"], x["method"]]
                # P(both pass) - P(both fail) = P(pass A) + P(pass B) - 1.
                self.assertAlmostEqual(
                    float(x["both_pass"]) - float(x["both_fail"]),
                    2 * float(y["behavior_check"]) - 1,
                )
                if x["method"] in ("fresh", "cache_per_question"):
                    p = 1 / (1 + math.exp(-float(y["mean_unit"])))
                    self.assertAlmostEqual(
                        float(x["both_views_correct"]) + float(x["both_views_wrong"]),
                        p * p + (1 - p) ** 2,
                    )
                elif x["method"] != "no_memory":
                    self.assertAlmostEqual(float(x["both_views_correct"]), float(y["correct_view"]))
