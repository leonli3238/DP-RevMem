"""Evaluation-only join. Neither labels nor persona/step identifiers enter the matcher."""

from __future__ import annotations

import tarfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from .extraction import Matcher, Phase, phases
from .resources import CONDITION, MODELS, USERS, trace_name
from .traces import CONTEXTS, FIRST, LAST, member, schedule, sessions, skip_masks
from .vocabulary import CHOICES
from .writer import THRESHOLD, Hit, choices, decide

SLOTS = tuple(f"{context}_{attr}" for context in CONTEXTS for attr in CHOICES)


@dataclass(frozen=True)
class Case:
    """Offline pairing of an estimate and a target for a single slot."""

    user: str
    slot: str
    truth: tuple[int, int]
    early: Hit | None
    late: Hit | None

    @property
    def k(self) -> int:
        return len(choices(self.slot))

    @property
    def changed(self) -> bool:
        return self.truth[0] != self.truth[1]

    def estimate(self, threshold: float = THRESHOLD, *, previous: int = 0) -> tuple[int, int]:
        a = decide(self.early, previous)
        return a, decide(self.late, a, threshold)


def timeline_labels(root: Path, source: str, user: str) -> dict[str, tuple[int, int, int]]:
    """Return pre/post settings and the first tick of the post setting, for scoring only."""
    name = f"{user}/{MODELS[source]}/{CONDITION}/round_1/resolved_gt.yaml"
    with tarfile.open(root / trace_name(source, user), "r:gz") as archive:
        labels = yaml.safe_load(member(archive, name))
        plan = f"{user}/{MODELS[source]}/{CONDITION}/session/run_plan.yaml"
        steps = yaml.load(
            member(archive, plan), Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader)
        )["steps"]
    # event_acc is a logical number, NOT the index after removing probes and placeholders.
    position = {step: i for i, step in enumerate(schedule(steps), 1)}
    effective = {
        s["acc_num"]: position[s["step_id"]]
        for s in steps
        if s["kind"] == "forced_event" and not s["placeholder"]
    }
    if labels["persona"] != user or set(labels["cells"]) != set(SLOTS):
        raise ValueError("Unexpected evaluation persona or slot domain")
    result = {}
    for slot in SLOTS:
        y = labels["cells"][slot]
        if "setting" in y:
            a = b = y["setting"]
            tick = LAST + 1
        else:
            tick = effective[y["event_acc"]]
            if not FIRST < tick <= LAST:
                raise ValueError("This release clock no longer brackets a target change")
            a, b = y["pre_setting"], y["post_setting"]
        names = [option.name for option in choices(slot)]
        result[slot] = (names.index(a), names.index(b), tick)
    return result


def targets(root: Path, source: str, user: str) -> dict[str, tuple[int, int]]:
    """Both checkpoints bracket every scheduled change in the pinned revision."""
    return {slot: (a, b) for slot, (a, b, _) in timeline_labels(root, source, user).items()}


def coverage(source: str, user: str, early: Phase, late: Phase, cases: list[Case]) -> dict:
    """Descriptive counts on the public benchmark; not a DP release."""

    def supported(hit: Hit | None) -> bool:
        return hit is not None and hit.score >= THRESHOLD

    changed = [c for c in cases if c.changed]
    supported_changes = [c for c in changed if supported(c.early) and supported(c.late)]
    flips = []
    for case in cases:
        a, b = case.estimate()
        if not case.changed and a != b:
            flips.append((a, b, case.truth[0]))
    return {
        "source": source,
        "user": user,
        "sessions": early.sessions + late.sessions,
        "skipped": LAST - early.sessions - late.sessions,
        "messages": early.messages + late.messages,
        "first_messages": early.messages,
        "slots": len(cases),
        "changed": len(changed),
        "first_hits": sum(supported(c.early) for c in cases),
        "revision_hits": sum(supported(c.late) for c in cases),
        "changed_first_hits": sum(supported(c.early) for c in changed),
        "changed_both_hits": len(supported_changes),
        "changed_both_hits_correct": sum(c.estimate() == c.truth for c in supported_changes),
        "changed_both_correct": sum(c.estimate() == c.truth for c in changed),
        "stable_false_flips": len(flips),
        "stable_wrong_to_correct": sum(b == y for a, b, y in flips),
        "stable_correct_to_wrong": sum(a == y for a, b, y in flips),
        "stable_wrong_to_wrong": sum(y not in (a, b) for a, b, y in flips),
    }


def collect(root: Path, source: str, match: Matcher) -> tuple[list[Case], list[dict]]:
    masks = skip_masks(root)
    extracted = {}
    for user in USERS:
        stream = sessions(root, source, user, masks[trace_name(source, user)])
        early, late = phases(stream, match)
        extracted[user] = (early, late)

    # Only after extraction has finished, join the private estimates to labels.
    cases, counts = [], []
    for user, (early, late) in extracted.items():
        truth = targets(root, source, user)
        group = [
            Case(user, slot, truth[slot], early.hits.get(slot), late.hits.get(slot))
            for slot in SLOTS
        ]
        cases.extend(group)
        counts.append(coverage(source, user, early, late, group))
    return cases, counts
