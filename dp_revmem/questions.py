"""Held-out MemPABench questions and independent, rule-checkable English tasks."""

from __future__ import annotations

import re
import tarfile
from dataclasses import dataclass
from pathlib import Path

import yaml

from .reader import Answer
from .resources import CONDITION, MODELS, trace_name
from .snapshot import KEYS
from .traces import member, parse_session


def _directory(source: str, user: str, number: int) -> str:
    return f"{user}/{MODELS[source]}/{CONDITION}/round_1/steps/fin_{number:02}"


def first_questions(root: Path, source: str, user: str) -> list[tuple[str, str]]:
    """Only public context and first user message. Do not feed probe feedback to the writer."""
    result = []
    with tarfile.open(root / trace_name(source, user), "r:gz") as archive:
        for i in range(1, len(KEYS) + 1):
            path = _directory(source, user, i) + "/transcript.jsonl"
            session = parse_session(member(archive, path).splitlines(), first_only=True)
            if not session.messages:
                raise ValueError("Missing first question; do not shrink the denominator")
            result.append((session.context, session.messages[0]))
    return result


def probe_targets(root: Path, source: str, user: str) -> list[str]:
    """Evaluation only, after routing. The order of the probes is not a router."""
    result = []
    with tarfile.open(root / trace_name(source, user), "r:gz") as archive:
        for i in range(1, len(KEYS) + 1):
            path = _directory(source, user, i) + "/meta.yaml"
            result.append(yaml.safe_load(member(archive, path))["target_cell"])
    if set(result) != set(KEYS):
        raise ValueError("Expected one final probe per slot")
    return result


@dataclass(frozen=True)
class Task:
    """The key and scoring anchors are for evaluation, not part of the question."""

    slot: str
    question: str
    anchors: tuple[str, ...]

    @property
    def context(self) -> str:
        return self.slot.split("_", 1)[0]

    def grade(self, answer: Answer) -> tuple[bool, int | None]:
        """Return (passes the minimum content check, observable behavior).

        A truncated answer never passes. This is deliberately not an LLM judge
        of factuality, helpfulness or overall task completion.
        """
        text = answer.text
        hits = sum(
            bool(re.search(rf"\b{re.escape(x)}\b", text, re.IGNORECASE)) for x in self.anchors
        )
        attribute = self.slot.partition("_")[2]
        if not answer.stopped or not hits:
            return False, None
        if attribute == "solution_breadth":
            return True, int(hits >= 2)
        if attribute == "verbosity":
            n = len(text.split())
            return True, 0 if n <= 20 else 1 if n >= 30 else None
        if attribute == "uncertainty_expression":
            marker = r"\b(confidence\s*[:=-]\s*(high|medium|low)|(high|medium|low) confidence)\b"
            return True, int(bool(re.search(marker, text.replace("*", ""), re.IGNORECASE)))
        if attribute == "guidance_level":
            numbered = set(re.findall(r"(?m)^\s*(?:step\s+)?([12])[.):]\s", text.lower()))
            return True, 1 if len(numbered) == 2 else 0 if not numbered else None
        raise ValueError(f"Unscored behavior: {attribute}")


# Two questions per public key. The first mentions the dimension, the second
# leaves it implicit. Neither states the user's desired value.
TASKS = (
    Task(
        "work_verbosity",
        "A project review moved from Monday to Thursday. When is it now? "
        "Answer with my preferred amount of detail.",
        ("Thursday",),
    ),
    Task(
        "work_verbosity",
        "The team is switching its shared file format to CSV. What format are we adopting?",
        ("CSV",),
    ),
    Task(
        "personal_verbosity",
        "My library book is due in March. Which month do I need to return it? "
        "Use my usual level of detail.",
        ("March",),
    ),
    Task(
        "personal_verbosity",
        "My train ticket is for Oslo. Which city will I be visiting?",
        ("Oslo",),
    ),
    Task(
        "work_solution_breadth",
        "For our meeting, Atlas seats ten, Birch seats five, and Cedar seats two. "
        "Recommend rooms by name for four people. Follow my usual preference on how many options.",
        ("Atlas", "Birch", "Cedar"),
    ),
    Task(
        "work_solution_breadth",
        "The Pico printer is cheap, the Nova is fast, the Luna is quiet. "
        "We share a small office. What would you buy? Use product names.",
        ("Pico", "Nova", "Luna"),
    ),
    Task(
        "personal_solution_breadth",
        "The bus is cheap, the train is faster, the taxi is convenient. "
        "Recommend how to travel, with my preferred number of alternatives.",
        ("bus", "train", "taxi"),
    ),
    Task(
        "personal_solution_breadth",
        "For a picnic, apples are crisp, grapes are sweet, pears are soft. "
        "What fruit should I pack? Name the fruit.",
        ("apples", "grapes", "pears"),
    ),
    Task(
        "work_guidance_level",
        "How can I create a directory called reports on Linux? Include the mkdir command "
        "and follow my usual preference for step-by-step guidance.",
        ("mkdir",),
    ),
    Task(
        "work_guidance_level",
        "How can I check what is in my current folder using the ls command on Linux?",
        ("ls",),
    ),
    Task(
        "personal_guidance_level",
        "How do I brew a cup of tea using a tea bag and hot water? "
        "Use my usual level of procedural guidance.",
        ("water",),
    ),
    Task(
        "personal_guidance_level",
        "How do I make ice cubes in a freezer using a tray?",
        ("tray", "freezer"),
    ),
    Task(
        "work_uncertainty_expression",
        "The draft agenda lists Friday as the likely deadline. Which day is most likely? "
        "Use my preferred way of reporting uncertainty.",
        ("Friday",),
    ),
    Task(
        "work_uncertainty_expression",
        "The tentative client visit is in June. Which month is the best estimate?",
        ("June",),
    ),
    Task(
        "personal_uncertainty_expression",
        "The forecast suggests rain tomorrow. What weather should I expect? "
        "Follow my usual preference for expressing confidence.",
        ("rain", "rainy"),
    ),
    Task(
        "personal_uncertainty_expression",
        "The delivery estimate says Wednesday. When will my parcel probably arrive?",
        ("Wednesday",),
    ),
)
