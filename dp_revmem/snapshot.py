"""A trusted per-user snapshot, a public question router and a bounded view cache."""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from functools import lru_cache

import numpy as np

from .extraction import MiniLM, Phase
from .mechanisms import Channel, build_channel
from .traces import CONTEXTS
from .vocabulary import CHOICES
from .writer import Release, choices, decide, strongest

# Addresses only. No persona, frequency, evidence, preferred value or benchmark ID.
DESCRIPTIONS = {
    "tone_formality": "Tone and formality of a written message, email, greeting or letter.",
    "verbosity": "How much detail, background and explanation to include in the answer.",
    "emotional_engagement": "Responding to feelings, stress, excitement or frustration.",
    "guidance_level": "How to guide me through a procedure, instructions and numbered steps.",
    "reasoning_visibility": "Whether to explain the reasons, evidence, and basis of a decision.",
    "uncertainty_expression": "Whether to report uncertainty, confidence or reliability of a fact.",
    "process_visibility": "Progress reports and status updates while performing work.",
    "autonomy_level": "Whether to ask permission or wait for approval before carrying out a task.",
    "proactive_outreach": "Future reminders, follow-up notices and proactive notifications.",
    "task_expansion": "Scope of a request, related tasks and extra work.",
    "solution_breadth": "How many options or alternatives to recommend and compare.",
    "capability_boundary": "Missing access, unavailable tools, workarounds and other limitations.",
    "information_elicitation": "Clarifying questions when important information is missing.",
    "topic_management": "Organizing and prioritizing multiple unrelated topics in one request.",
}
KEYS = tuple(f"{context}_{attr}" for context in CONTEXTS for attr in CHOICES)


class Router:
    """Retrieve by a public schema, never by which private values happen to exist."""

    def __init__(self, encode: MiniLM):
        self.encode = encode
        self.catalog = encode([DESCRIPTIONS[k] for k in CHOICES])

    def rank(self, context: str, question: str) -> tuple[str, ...]:
        if context not in CONTEXTS or not question.strip():
            raise ValueError("Expected a public context and a nonempty question")
        scores = self.catalog @ self.encode([question])[0]
        keys = tuple(CHOICES)
        return tuple(f"{context}_{keys[i]}" for i in np.argsort(-scores, kind="stable"))


def freeze(phase: Phase, previous: Mapping[str, int] | None = None) -> dict[str, int]:
    """Trusted only. Same missing-evidence convention as the original replay."""
    return {
        key: decide(phase.hits.get(key), previous[key] if previous is not None else 0)
        for key in KEYS
    }


def prefixes(evidence: Iterable[Phase]) -> Iterator[dict[str, int]]:
    """Emit causal checkpoints for the same writer, independent of the release clock.

    The first phase is the warm-up. All subsequent ticks belong to the single
    revision phase, so its final estimate matches the two-checkpoint pilot.
    """
    it = iter(evidence)
    initial = freeze(next(it))
    yield initial
    best = {}
    for tick in it:
        for key, hit in tick.hits.items():
            best[key] = strongest(best.get(key), hit)
        yield {key: decide(best.get(key), initial[key]) for key in KEYS}


@lru_cache(maxsize=128)
def grr(k: int, epsilon: float) -> Channel:
    # The diagonal of the existing cache channel is one categorical release.
    return build_channel("cache", k, epsilon, tau=0.0)


def view_probs(slot: str, candidate: int, epsilon: float) -> tuple[float, ...]:
    """Offline expectation only. These probabilities must NOT be released."""
    k = len(choices(slot))
    pmf = grr(k, epsilon).pmf(candidate, candidate)
    return tuple(pmf[v, v] for v in range(k))


@dataclass(frozen=True)
class Budget:
    """One public cap across all slots, queries and versions of a single timeline."""

    total: float
    limit: int
    memoize: bool = True

    def __post_init__(self) -> None:
        if type(self.limit) is not int or self.limit < 1 or type(self.memoize) is not bool:
            raise ValueError("A positive release limit and a public caching flag are required")
        build_channel("cache", 2, self.total, tau=0.0)  # Same numerical limits as the writer.

    @property
    def unit(self) -> float:
        return self.total / self.limit


class SnapshotStore:
    """Single-writer, in-process prototype. One instance per user and budget horizon.

    Only ``read`` results cross the boundary. Call ``install`` at predetermined
    times, regardless of whether any value changed. Updating never resets spend.
    """

    def __init__(self, budget: Budget):
        self._budget = budget
        self._version = 0
        self._values: dict[str, int] = {}
        self._cache: dict[str, Release] = {}
        self._charges = 0

    def install(self, values: Mapping[str, int]) -> None:
        snapshot = dict(values)
        if set(snapshot) != set(KEYS) or any(
            type(v) is not int or not 0 <= v < len(choices(key)) for key, v in snapshot.items()
        ):
            raise ValueError("Snapshot must cover the entire fixed public schema")
        self._values = snapshot
        self._version += 1
        self._cache.clear()

    @property
    def charges(self) -> int:
        return self._charges

    def read(self, slot: str) -> Release | None:
        if not self._version:
            raise RuntimeError("No installed snapshot")
        k = len(choices(slot))
        if slot in self._cache:
            return self._cache[slot]
        if self._charges >= self._budget.limit:
            return None  # Generic response, before consulting any private value.
        self._charges += 1
        value = grr(k, self._budget.unit).begin(self._values[slot]).first
        view = Release(slot, self._version, value)
        if self._budget.memoize:
            self._cache[slot] = view
        return view
