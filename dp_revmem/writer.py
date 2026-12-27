"""Trusted side and public view of a single, predeclared preference slot.

This module never needs the benchmark, its labels, the raw conversation or a
network client. A local extractor supplies at most one candidate per clock tick.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

from .mechanisms import Channel, Pending, build_channel
from .vocabulary import CHOICES, Choice

THRESHOLD = 0.40


def choices(slot: str) -> tuple[Choice, ...]:
    context, _, attribute = slot.partition("_")
    if context not in ("work", "personal") or attribute not in CHOICES:
        raise ValueError(f"Unknown public slot: {slot}")
    return CHOICES[attribute]


@dataclass(frozen=True, slots=True)
class Hit:
    """Private inference, never part of a release."""

    value: int
    score: float

    def __post_init__(self) -> None:
        if type(self.value) is not int or self.value < 0 or not math.isfinite(self.score):
            raise ValueError("Invalid evidence")


def strongest(old: Hit | None, new: Hit | None) -> Hit | None:
    """Keep one local statistic per phase; a tie goes to the later observation."""
    return new if new is not None and (old is None or new.score >= old.score) else old


def decide(hit: Hit | None, previous: int, threshold: float = THRESHOLD) -> int:
    return hit.value if hit is not None and hit.score >= threshold else previous


def refresh_probability(channel: Channel) -> float:
    """Public carry-over ablation: bound both within- and between-window flips.

    At most this fraction of windows use the base channel. The rest emit the
    previous public value twice. The choice is independent of the new evidence.
    """
    if channel.k > 6:
        raise ValueError("Use a small public domain for the exhaustive refresh bound")
    worst = 0.0
    for a in range(channel.k):
        for b in range(channel.k):
            pmf = channel.pmf(a, b)
            within = sum(p for (u, v), p in pmf.items() if u != v)
            first = [sum(p for (u, _), p in pmf.items() if u == z) for z in range(channel.k)]
            worst = max(worst, within, 1 - min(first))
    return 1.0 if worst <= channel.tau else channel.tau / worst


@dataclass(frozen=True, slots=True)
class Release:
    """Only this object may cross the trust boundary, not the writer or its logs."""

    slot: str
    version: int
    value: int

    def instruction(self) -> str:
        return choices(self.slot)[self.value].instruction


class SlotMemory:
    """A rolling two-release writer. Advance exactly once per public tick, even when empty.

    All decisions (including `weight`, clock and slot) are fixed before private
    data arrive. Fresh randomness is used for each non-overlapping window.
    """

    def __init__(
        self,
        slot: str,
        epsilon: float,
        tau: float,
        *,
        clock: tuple[int, int] = (1, 4),
        weight: float | None = None,
        revision_threshold: float = THRESHOLD,
        cap_boundary: bool = False,
    ) -> None:
        first, last = clock
        if type(first) is not int or type(last) is not int or not 0 < first < last:
            raise ValueError("Expected public ticks 0 < first < last")
        if not 0 <= revision_threshold <= 1:
            raise ValueError("Invalid revision threshold")
        self._slot = slot
        self._channel = build_channel("revmem", len(choices(slot)), epsilon, tau, weight=weight)
        self._refresh = refresh_probability(self._channel) if cap_boundary else 1.0
        self._carry: int | None = None
        self._clock = clock
        self._threshold = revision_threshold
        self._tick = self._version = self._previous = 0
        self._best: Hit | None = None
        self._pending: Pending | None = None
        self._view: Release | None = None

    def read(self) -> Release | None:
        """A pure read: no additional access to the sensitive input or fresh noise."""
        return self._view

    def advance(self, hit: Hit | None = None) -> Release | None:
        if hit is not None and hit.value >= self._channel.k:
            raise ValueError("Candidate outside the fixed domain")
        self._best = strongest(self._best, hit)
        self._tick += 1
        if self._tick not in self._clock:
            return None
        if self._tick == self._clock[0]:
            if self._refresh < 1 and random.SystemRandom().random() >= self._refresh:
                self._carry = self._previous
            self._previous = decide(self._best, self._previous)
            self._pending = self._channel.begin(self._previous)
            value = self._pending.first
        else:
            assert self._pending is not None
            b = decide(self._best, self._previous, self._threshold)
            value = self._pending.finish(b)
        if self._carry is not None:
            value = self._carry
        if self._tick == self._clock[1]:
            # Never carry an unperturbed value or branch across an episode boundary.
            self._previous = value
            self._pending = None
            self._carry = None
            self._tick = 0
        self._best = None
        self._version += 1
        self._view = Release(self._slot, self._version, value)
        return self._view
