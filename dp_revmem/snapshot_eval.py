"""Matched-budget, offline evaluation of retrieval, view release, and decoding."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import fmean

from .decode import PRIMARY, Query, load_bank, probes, tasks
from .extraction import Matcher, MiniLM, phases
from .metrics import Observation, summarize
from .policies import fixed, safe
from .questions import probe_targets
from .reader import Answer
from .resources import CHECK_REV, USERS, trace_name
from .scoring import timeline_labels
from .snapshot import KEYS, Budget, Router, prefixes, view_probs
from .traces import FIRST, LAST, sessions, skip_masks
from .vocabulary import CHOICES
from .writer import choices

REPEATS = (1, 10, 100)
ONLINE_LIMIT = 8
TICKS = LAST - FIRST + 1
INTERVALS = (TICKS, LAST - FIRST, 17, 5, 1)  # 1, 2, 6, 18 or 86 public versions.


@dataclass(frozen=True)
class History:
    """Local evaluation data. Not an input type accepted by the reader."""

    checkpoints: tuple[dict[str, int], ...]
    questions: list[Query]
    probe_keys: list[str]
    truth: dict[str, tuple[int, int, int]]

    @property
    def initial(self) -> dict[str, int]:
        return self.checkpoints[0]

    @property
    def latest(self) -> dict[str, int]:
        return self.checkpoints[-1]


def histories(root: Path, source: str, matcher: Matcher, router: Router) -> list[History]:
    masks = skip_masks(root)
    frozen = {}
    for user in USERS:
        stream = sessions(root, source, user, masks[trace_name(source, user)])
        stages = phases(stream, matcher, (FIRST,) + (1,) * (TICKS - 1))
        frozen[user] = tuple(prefixes(stages)), probes(router, root, source, user)
    # Neither target_cell nor a true preference can affect routing or snapshot construction.
    return [
        History(
            *frozen[user], probe_targets(root, source, user), timeline_labels(root, source, user)
        )
        for user in USERS
    ]


@dataclass(frozen=True)
class Plan:
    name: str
    budget: Budget | None
    allowed: tuple[str, ...] | None = None
    initial: bool = False

    def distribution(self, history: History, key: str) -> dict[int | None, float]:
        if self.allowed is not None and key not in self.allowed:
            return {None: 1.0}
        if self.budget is not None and self.budget.total == 0:
            k = len(choices(key))
            return dict.fromkeys(range(k), 1.0 / k)
        candidate = (history.initial if self.initial else history.latest)[key]
        if self.budget is None:
            return {candidate: 1.0}  # Non-private ablation only.
        return dict(enumerate(view_probs(key, candidate, self.budget.unit)))

    @property
    def cap(self) -> float | None:
        if self.budget is not None:
            return self.budget.total
        return 0.0 if self.name == "no_memory" else None


def plans(keys: list[str], epsilon: float, repeats: int, batch: bool) -> list[Plan]:
    """A batch is predeclared and public. A single-question row averages separate runs.

    For repeated identical questions, memoized methods draw once and reuse.
    The *same* cap covers every distinct key in a batch, not a cap per key.
    """
    distinct = tuple(dict.fromkeys(keys))
    n, d = (len(keys), len(distinct)) if batch else (1, 1)
    result = [
        Plan("no_memory", None, allowed=()),
        Plan("raw_14", None, initial=True),
        Plan("raw_99", None),
        Plan("blind", Budget(0, d)),
        Plan("fresh", Budget(epsilon, n * repeats, memoize=False)),
        Plan("memo_14", Budget(epsilon, d), initial=True),
        Plan("memo_99", Budget(epsilon, d)),
        Plan("precompute_28", Budget(epsilon, len(KEYS))),
    ]
    if batch:
        result += [
            Plan("cache_per_question", Budget(epsilon, n)),
            Plan("online_8", Budget(epsilon, ONLINE_LIMIT), allowed=distinct[:ONLINE_LIMIT]),
        ]
    return result


def disagreement(masses: dict) -> float:
    """Independent draws only. Group identical decoded strings before applying."""
    return max(0.0, 1 - sum(p * p for p in masses.values()))


def score(
    query: Query,
    key: str,
    target: str,
    truth: int,
    weights: dict[int | None, float],
    bank: dict | None,
    independent: bool,
) -> dict:
    """Expected one-turn utility, plus mismatch on an identical repeat if resampled."""
    row = {
        "served": 1.0 - weights.get(None, 0.0),
        "correct_view": weights.get(truth, 0.0) if key == target else 0.0,
        "view_mismatch": disagreement(weights) if independent else 0.0,
        "text_mismatch": None,
        "content_check": None,
        "behavior_check": None,
        "truncated": None,
    }
    if bank is None:
        return row
    texts = defaultdict(float)
    valid = matched = truncated = 0.0
    for value, prob in weights.items():
        result = bank[query.name, key if value is not None else None, value]
        texts[result["text_sha256"]] += prob
        if query.task:
            ans = Answer(result["text"], result["tokens"], result["stopped"])
            accepted, behavior = query.task.grade(ans)
            valid += prob * accepted
            matched += prob * (accepted and behavior == truth)
            truncated += prob * (not ans.stopped)
    row["text_mismatch"] = disagreement(texts) if independent else 0.0
    if query.task:
        row.update(content_check=valid, behavior_check=matched, truncated=truncated)
    return row


def workload(
    source: str,
    data: list[History],
    kind: str,
    tasks: list[Query],
    bank: dict,
    epsilon: float,
) -> list[dict]:
    grouped = defaultdict(list)
    for history in data:
        if kind == "addresses":
            # All public addresses once, no question router or LLM. Isolates the view channel.
            queries = [Query(k, "", (k,)) for k in KEYS]
            expected, decoded = KEYS, None
        elif kind == "probes":
            queries, expected = history.questions, history.probe_keys
            decoded = bank if source == PRIMARY else None
        elif kind in ("tasks", "tasks_addressed"):
            queries, expected, decoded = tasks, [q.task.slot for q in tasks], bank
        else:
            raise ValueError(kind)
        keys = [q.task.slot if kind == "tasks_addressed" else q.ranking[0] for q in queries]
        for batch in (False, True):
            for repeats in REPEATS:
                for plan in plans(keys, epsilon, repeats, batch):
                    budget = plan.budget
                    draws = budget.limit if budget else None
                    if plan.allowed is not None:
                        draws = len(plan.allowed)
                    group = grouped[
                        "batch" if batch else "one_question", repeats, plan.name, plan.cap
                    ]
                    for q, key, target in zip(queries, keys, expected, strict=True):
                        row = score(
                            q,
                            key,
                            target,
                            history.truth[target][1],
                            plan.distribution(history, key),
                            decoded,
                            independent=bool(budget and not budget.memoize),
                        )
                        if repeats == 1:
                            row.update(view_mismatch=None, text_mismatch=None)
                        row.update(
                            mean_draws=draws,
                            mean_unit=budget.unit if budget else None,
                            mean_spend=(
                                draws * budget.unit if budget else 0 if draws == 0 else None
                            ),
                        )
                        group.append(row)
    rows = []
    for (scope, repeats, name, cap), items in grouped.items():
        rows.append(
            {
                "source": source,
                "workload": kind,
                "scope": scope,
                "repeats": repeats,
                "method": name,
                "epsilon_cap": cap,
                "n": len(items),
                **{
                    k: fmean(x[k] for x in items) if v is not None else None
                    for k, v in items[0].items()
                },
            }
        )
    return rows


def retrieval(source: str, data: list[History], tasks: list[Query], epsilon: float) -> list[dict]:
    """Diagnostics for larger read sets. No generation or task-success claim for top-k."""
    rows = []
    for kind in ("probes", "tasks"):
        for k in (1, 3, 5, len(CHOICES)):
            size = hits = raw = 0
            distinct = []
            joint = 0.0
            for history in data:
                if kind == "probes":
                    queries, expected = history.questions, history.probe_keys
                else:
                    queries, expected = tasks, [q.task.slot for q in tasks]
                width = len({slot for q in queries for slot in q.ranking[:k]})
                distinct.append(width)
                size += len(queries)
                for q, key in zip(queries, expected, strict=True):
                    if key in q.ranking[:k]:
                        hits += 1
                        actual = history.truth[key][1]
                        raw += int(actual == history.latest[key])
                        joint += view_probs(key, history.latest[key], epsilon / width)[actual]
            rows.append(
                {
                    "source": source,
                    "workload": kind,
                    "k": k,
                    "n": size,
                    "hits": hits,
                    "recall": hits / size,
                    "uniform_recall": k / len(CHOICES),
                    "mean_distinct": fmean(distinct),
                    "raw_correct_view": raw / size,
                    "memo_correct_view": joint / size,
                    "batch_epsilon": epsilon,
                }
            )
    return rows


def temporal(source: str, data: list[History], epsilon: float) -> list[dict]:
    """Two public read epochs, even when nothing changes. Reuse the pilot channels."""
    rows = []
    for scope, slots in (("one_slot", 1), ("profile", len(KEYS))):
        for name in (
            "raw_frozen",
            "non_private",
            "cache",
            "read_dp",
            "read_cached",
            "revmem",
            "revmem_safe",
            "split_safe",
        ):
            method = "non_private" if name == "raw_frozen" else name
            cap = epsilon / slots
            channels = {
                k: (
                    safe(method.removesuffix("_safe"), k, cap, 0.15)
                    if method.endswith("_safe")
                    else fixed(method, k, cap, 0.15, 10)
                ).channel
                for k in (2, 3)
            }
            obs = []
            final_by_group = defaultdict(list)
            for h in data:
                for key in KEYS:
                    k = len(choices(key))
                    a, b = h.initial[key], h.latest[key]
                    pmf = channels[k].pmf(a, a if name == "raw_frozen" else b)
                    i, j, _ = h.truth[key]
                    obs.append(Observation(k, (i, j), pmf))
                    final_by_group[i != j].append(sum(p for (_, v), p in pmf.items() if v == j))
            stats = summarize(obs)
            rows.append(
                {
                    "source": source,
                    "scope": scope,
                    "method": name,
                    "epsilon_cap": epsilon if method != "non_private" else None,
                    "reads_per_epoch": 10,
                    **{
                        k: stats[k]
                        for k in (
                            "n",
                            "n_changed",
                            "early",
                            "final",
                            "changed_pair",
                            "stale",
                            "false_flip",
                        )
                    },
                    "final_stable": fmean(final_by_group[False]),
                    "final_changed": fmean(final_by_group[True]),
                }
            )
    return rows


def cadence(source: str, data: list[History], epsilon: float) -> list[dict]:
    """One addressed read at every tick, with different public refresh schedules.

    For all schedules the trusted writer has the same underlying sequence of
    estimates. Labels decide only the scoring strata, never when to refresh.
    """
    if any(len(h.checkpoints) != TICKS for h in data):
        raise ValueError("Missing snapshot prefix")
    rows = []
    for scope, slots in (("one_slot", 1), ("profile", len(KEYS))):
        for interval in INTERVALS:
            versions = len(range(0, TICKS, interval))
            unit = epsilon / (slots * versions)
            stats = defaultdict(list)
            for h in data:
                for key, (old, new, changed_at) in h.truth.items():
                    raw, private, stale = [], [], []
                    switches = 0.0
                    previous = None
                    for offset in range(0, TICKS, interval):
                        released_at = FIRST + offset
                        estimate = h.checkpoints[offset][key]
                        probs = view_probs(key, estimate, unit)
                        if previous is not None:
                            # Independent across versions, even for equal private values.
                            switches += 1 - sum(a * b for a, b in zip(previous, probs, strict=True))
                        previous = probs
                        for tick in range(released_at, min(released_at + interval, LAST + 1)):
                            actual = old if tick < changed_at else new
                            raw.append(float(estimate == actual))
                            private.append(probs[actual])
                            if tick >= changed_at:
                                stale.append(released_at < changed_at)
                    stats["raw_mean"].append(fmean(raw))
                    stats["memo_mean"].append(fmean(private))
                    stats["raw_final"].append(raw[-1])
                    stats["memo_final"].append(private[-1])
                    if old == new:
                        stats["stable_switches"].append(switches)
                    else:
                        start = changed_at - FIRST
                        stats["raw_after_change"].append(fmean(raw[start:]))
                        stats["memo_after_change"].append(fmean(private[start:]))
                        stats["before_refresh"].append(fmean(stale))
            rows.append(
                {
                    "source": source,
                    "scope": scope,
                    "versions": versions,
                    "ticks_per_key": TICKS,
                    "epsilon_cap": epsilon,
                    "unit": unit,
                    **{k: fmean(v) for k, v in stats.items()},
                }
            )
    return rows


def reader_checks(questions: list[Query], bank: dict) -> list[dict]:
    """Balanced reader diagnostic: did changing the public instruction change behavior?"""
    rows = []
    for q in questions:
        task = q.task
        assert task is not None
        for v in (None, 0, 1):
            r = bank[q.name, task.slot if v is not None else None, v]
            valid, observed = task.grade(Answer(r["text"], r["tokens"], r["stopped"]))
            rows.append(
                {
                    "task": q.name,
                    "target_key": task.slot,
                    "retrieved": q.ranking[0],
                    "requested_behavior": v,
                    "observed_behavior": observed,
                    "content_check": valid,
                    "followed": observed == v if v is not None else None,
                    "truncated": not r["stopped"],
                }
            )
    return rows


def paired_tasks(
    source: str, data: list[History], questions: list[Query], bank: dict, epsilon: float
) -> list[dict]:
    """Two different addressed questions about one preference, not two copies of a prompt.

    Track joint failures as well as joint successes. Reusing the same noisy
    label correlates the errors, so multiplying marginal accuracies is wrong.
    """
    by_key = defaultdict(list)
    for q in questions:
        by_key[q.task.slot].append(q)
    keys = [q.task.slot for q in questions]
    rows = []
    for plan in plans(keys, epsilon, repeats=10, batch=True):
        independent = plan.name in ("fresh", "cache_per_question")
        totals = dict.fromkeys(
            ("both_views_correct", "both_views_wrong", "both_pass", "both_fail"), 0.0
        )
        for h in data:
            for key, (left, right) in by_key.items():
                weights = plan.distribution(h, key)
                target = h.truth[key][1]
                passed = {}
                for q in (left, right):
                    for value in weights:
                        row = bank[q.name, key if value is not None else None, value]
                        ans = Answer(row["text"], row["tokens"], row["stopped"])
                        passed[q.name, value] = q.task.grade(ans) == (True, target)
                for u, p in weights.items():
                    conditional = weights if independent else {u: 1.0}
                    for v, conditional_prob in conditional.items():
                        mass = p * conditional_prob
                        if u is not None and v is not None:
                            totals["both_views_correct"] += mass * (u == v == target)
                            totals["both_views_wrong"] += mass * (u != target and v != target)
                        a, b = passed[left.name, u], passed[right.name, v]
                        totals["both_pass"] += mass * (a and b)
                        totals["both_fail"] += mass * (not a and not b)
        pairs = len(data) * len(by_key)
        rows.append(
            {
                "source": source,
                "method": plan.name,
                "epsilon_cap": plan.cap,
                "pairs": pairs,
                **{k: v / pairs for k, v in totals.items()},
            }
        )
    return rows


def evaluate(
    root: Path,
    path: Path,
    sources: tuple[str, ...],
    epsilon: float,
    check_path: Path | None = None,
    fp32_path: Path | None = None,
) -> tuple[dict, dict]:
    Budget(epsilon, 1)
    encoder = MiniLM(root / "encoder")
    router, matcher = Router(encoder), Matcher(encoder)
    questions = tasks(router)
    primary = [q for user in USERS for q in probes(router, root, PRIMARY, user)]
    bank = load_bank(path, [*questions, *primary])
    controls = {"": bank}
    if check_path is not None:
        controls["_1.5b"] = load_bank(check_path, questions, CHECK_REV)
    if fp32_path is not None:
        controls["_fp32"] = load_bank(fp32_path, questions, fp32=True)
    tables = {"retrieval": [], "temporal": [], "cadence": []}
    for suffix, responses in controls.items():
        tables["reader_checks" + suffix] = reader_checks(questions, responses)
        tables["scores" + suffix] = []
        tables["pairs" + suffix] = []
    for source in sources:
        print(f"Evaluating snapshots: {source}", flush=True)
        data = histories(root, source, matcher, router)
        tables["retrieval"].extend(retrieval(source, data, questions, epsilon))
        tables["temporal"].extend(temporal(source, data, epsilon))
        tables["cadence"].extend(cadence(source, data, epsilon))
        for kind in ("addresses", "probes"):
            tables["scores"].extend(workload(source, data, kind, questions, bank, epsilon))
        for suffix, responses in controls.items():
            tables["pairs" + suffix].extend(
                paired_tasks(source, data, questions, responses, epsilon)
            )
            for kind in ("tasks", "tasks_addressed"):
                tables["scores" + suffix].extend(
                    workload(source, data, kind, questions, responses, epsilon)
                )
    counts = {}
    groups = {"prefixes": [r for r in bank.values() if "text" not in r]}
    for suffix, responses in controls.items():
        groups["tasks" + suffix] = [r for r in responses.values() if "text" in r]
    for name, rows in groups.items():
        counts[name] = {
            "questions": len({r["question"] for r in rows}),
            "decodes": len(rows),
            "tokens_excluding_eos": sum(r["tokens"] for r in rows),
        }
    return tables, counts
