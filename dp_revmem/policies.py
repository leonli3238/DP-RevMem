"""Budget-matched comparators and optional calibration on *other public personas*."""

from __future__ import annotations

from dataclasses import dataclass

from .mechanisms import METHODS, Channel, build_channel
from .metrics import Observation, summarize
from .scoring import Case
from .writer import THRESHOLD

FAMILIES = ("split", "delta", "revmem")
FIXED = (*METHODS, "read_cached", "no_memory_random")
THRESHOLDS = (THRESHOLD, 0.35, 0.45, 0.50, 0.55, 0.60)


@dataclass(frozen=True)
class Policy:
    channel: Channel
    threshold: float = THRESHOLD
    blind: bool = False

    def observe(self, case: Case) -> Observation:
        pair = (0, 0) if self.blind else case.estimate(self.threshold)
        return Observation(case.k, case.truth, self.channel.pmf(*pair))


def fixed(method: str, k: int, epsilon: float, tau: float, reads: int) -> Policy:
    if method == "no_memory_random":
        # Uniform first guess, public probability of a blind flip. A zero-budget
        # channel can score nonzero R by chance even though it sees no history.
        return Policy(build_channel("revmem", k, 0.0, tau), blind=True)
    if method == "read_cached":
        # Draw once per version at ε/2, then reuse the same draw for every read.
        return Policy(build_channel("split", k, epsilon, tau, share=0.5, accept=1.0))
    return Policy(build_channel(method, k, epsilon, tau, reads=reads), blind=method == "no_memory")


def _mix(
    method: str, k: int, epsilon: float, tau: float, gain: float, share: float | None
) -> Channel:
    if method == "revmem":
        return build_channel(method, k, epsilon, tau, weight=gain)
    if method in ("split", "delta"):
        return build_channel(method, k, epsilon, tau, share=share, accept=gain)
    raise ValueError(f"Not a tunable family: {method}")


def _cap(tau: float, flips: float) -> float:
    return 1.0 if flips <= tau else tau / flips


def safe(method: str, k: int, epsilon: float, tau: float) -> Policy:
    """Bound F even when the extractor flips every truly stable pair.

    At zero gain the two outputs coincide. For gain g, P(U!=V) is g times
    the full-gain flip probability, irrespective of the true underlying labels.
    """
    full = _mix(method, k, epsilon, tau, 1.0, None)
    worst = max(
        sum(p for (u, v), p in full.pmf(a, b).items() if u != v) for a in range(k) for b in range(k)
    )
    return Policy(_mix(method, k, epsilon, tau, _cap(tau, worst), None))


def fit_other_users(
    method: str, k: int, epsilon: float, tau: float, dev: list[Case], *, held_out: str
) -> Policy:
    """Maximize dev micro min(S,R) subject to dev F<=τ; no test-time refitting.

    The dev set must be public, from a single source and exclude the whole test
    persona. The main experiment also always reports the untuned policies.
    """
    if any(c.user == held_out or c.k != k for c in dev):
        raise ValueError("Calibration leakage or mixed candidate domains")
    if not any(c.changed for c in dev) or not any(not c.changed for c in dev):
        return safe(method, k, epsilon, tau)
    default = build_channel(method, k, epsilon, tau).share
    shares = [default]
    if method in ("split", "delta"):
        shares.extend(i / 8 for i in range(9) if i / 8 != default)
    best = None
    best_key = (-1.0, -1.0)
    for share in shares:
        reuse = _mix(method, k, epsilon, tau, 0.0, share)
        fresh = _mix(method, k, epsilon, tau, 1.0, share)
        old = Policy(reuse)
        s0 = summarize(old.observe(c) for c in dev)["stable_pair"]
        for threshold in THRESHOLDS:
            trial = Policy(fresh, threshold)
            metrics = summarize(trial.observe(c) for c in dev)
            s1, r1 = metrics["stable_pair"], metrics["changed_pair"]
            # S(g) = S0 + g(S1-S0), R(g) = gR1, F(g) = gF1. The optimum
            # is at the admissible endpoint or where the two lines cross.
            gain = _cap(tau, metrics["false_flip"])
            if s1 < s0 and s1 < r1:
                gain = min(gain, s0 / (r1 + s0 - s1))
            s, r = s0 + gain * (s1 - s0), gain * r1
            key = (min(s, r), s + r)
            if key > best_key:
                best_key = key
                best = Policy(_mix(method, k, epsilon, tau, gain, share), threshold)
    assert best is not None
    return best
