"""Exact-distribution metrics for paired memory-version outputs.

Expectations are computed from the provided joint PMF. No sampling is used.
Missing PMF keys are treated as probability 0 only after the distribution is
validated to be a complete, non-negative mass-1 assignment.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite

_PMF_SUM_TOL = 1e-9

_RESULT_KEYS = (
    "n",
    "n_stable",
    "n_changed",
    "early",
    "final",
    "stable_pair",
    "changed_pair",
    "false_flip",
    "stale",
    "min_pair",
    "macro_stable_pair",
    "macro_changed_pair",
    "macro_false_flip",
    "macro_min_pair",
    "n_transitions",
)


@dataclass(frozen=True)
class Observation:
    """One evaluated transition with an exact joint output distribution.

    ``pmf`` is the joint distribution of the two memory-version outputs
    ``(u, v)``. Zero-probability pairs may be omitted.
    """

    k: int
    truth: tuple[int, int]
    pmf: dict[tuple[int, int], float]


def summarize(observations: Iterable[Observation]) -> dict[str, int | float | None]:
    """Summarize exact expected metrics over ``observations``.

    Micro metrics average per observation. Macro metrics first average within
    each observed ``(k, a, b)`` transition, then average those transition means
    uniformly. A group macro value is reported only when every observation
    shares the same ``k`` and that group contains every possible transition
    (``K`` stable pairs, or ``K(K-1)`` changed pairs). Mixed ``k`` yields
    ``None`` for every macro metric. Empty groups yield ``None`` rather than 0.
    """

    n = 0
    n_stable = 0
    n_changed = 0
    sum_early = 0.0
    sum_final = 0.0
    sum_stable_pair = 0.0
    sum_changed_pair = 0.0
    sum_false_flip = 0.0
    sum_stale = 0.0

    # Per-transition accumulators: [count, pair_sum, false_flip_sum]
    transitions: dict[tuple[int, int, int], list[float]] = {}
    seen_k: set[int] = set()

    for obs in observations:
        k, a, b, pmf = _validated_observation(obs)
        p_early, p_final, p_pair, p_false_flip, p_stale = _event_probabilities(a, b, pmf)

        n += 1
        seen_k.add(k)
        sum_early += p_early
        sum_final += p_final

        key = (k, a, b)
        bucket = transitions.get(key)
        if bucket is None:
            bucket = [0.0, 0.0, 0.0]
            transitions[key] = bucket
        bucket[0] += 1.0
        bucket[1] += p_pair

        if a == b:
            n_stable += 1
            sum_stable_pair += p_pair
            sum_false_flip += p_false_flip
            bucket[2] += p_false_flip
        else:
            n_changed += 1
            sum_changed_pair += p_pair
            sum_stale += p_stale

    if n == 0:
        return _empty_result()

    early = sum_early / n
    final = sum_final / n
    stable_pair = (sum_stable_pair / n_stable) if n_stable else None
    changed_pair = (sum_changed_pair / n_changed) if n_changed else None
    false_flip = (sum_false_flip / n_stable) if n_stable else None
    stale = (sum_stale / n_changed) if n_changed else None
    min_pair = (
        min(stable_pair, changed_pair)
        if stable_pair is not None and changed_pair is not None
        else None
    )

    macro_stable_pair = None
    macro_changed_pair = None
    macro_false_flip = None
    macro_min_pair = None

    if len(seen_k) == 1:
        k = next(iter(seen_k))
        stable_keys = [(k, a, a) for a in range(k)]
        changed_keys = [(k, a, b) for a in range(k) for b in range(k) if a != b]
        if _group_complete(transitions, stable_keys):
            macro_stable_pair = _macro_mean(transitions, stable_keys, index=1)
            macro_false_flip = _macro_mean(transitions, stable_keys, index=2)
        if k >= 2 and _group_complete(transitions, changed_keys):
            macro_changed_pair = _macro_mean(transitions, changed_keys, index=1)
        if macro_stable_pair is not None and macro_changed_pair is not None:
            macro_min_pair = min(macro_stable_pair, macro_changed_pair)

    result: dict[str, int | float | None] = {
        "n": n,
        "n_stable": n_stable,
        "n_changed": n_changed,
        "early": early,
        "final": final,
        "stable_pair": stable_pair,
        "changed_pair": changed_pair,
        "false_flip": false_flip,
        "stale": stale,
        "min_pair": min_pair,
        "macro_stable_pair": macro_stable_pair,
        "macro_changed_pair": macro_changed_pair,
        "macro_false_flip": macro_false_flip,
        "macro_min_pair": macro_min_pair,
        "n_transitions": len(transitions),
    }
    _assert_no_nan(result)
    return result


def _empty_result() -> dict[str, int | float | None]:
    return {
        "n": 0,
        "n_stable": 0,
        "n_changed": 0,
        "early": None,
        "final": None,
        "stable_pair": None,
        "changed_pair": None,
        "false_flip": None,
        "stale": None,
        "min_pair": None,
        "macro_stable_pair": None,
        "macro_changed_pair": None,
        "macro_false_flip": None,
        "macro_min_pair": None,
        "n_transitions": 0,
    }


def _validated_observation(
    obs: Observation,
) -> tuple[int, int, int, Mapping[tuple[int, int], float]]:
    if not isinstance(obs, Observation):
        raise TypeError("each item must be an Observation")

    k = obs.k
    if type(k) is not int or k < 1:
        raise ValueError("k must be an integer >= 1")

    truth = obs.truth
    if type(truth) is not tuple or len(truth) != 2:
        raise ValueError("truth must be a tuple of two labels")
    a, b = truth
    _require_label(a, k, "truth[0]")
    _require_label(b, k, "truth[1]")

    pmf = obs.pmf
    if not isinstance(pmf, Mapping):
        raise TypeError("pmf must be a mapping of output pairs to probabilities")
    if not pmf:
        raise ValueError("pmf must be non-empty and sum to 1")

    total = 0.0
    for key, raw_p in pmf.items():
        if type(key) is not tuple or len(key) != 2:
            raise ValueError("pmf keys must be (u, v) label pairs")
        u, v = key
        _require_label(u, k, "pmf key u")
        _require_label(v, k, "pmf key v")
        p = _require_probability(raw_p)
        total += p

    if abs(total - 1.0) > _PMF_SUM_TOL:
        raise ValueError("pmf probabilities must sum to 1")
    return k, a, b, pmf


def _require_label(value: object, k: int, name: str) -> None:
    if type(value) is not int or value < 0 or value >= k:
        raise ValueError(f"{name} must be an integer in [0, {k})")


def _require_probability(value: object) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError("pmf probabilities must be finite numbers")
    p = float(value)
    if not isfinite(p) or p < 0.0:
        raise ValueError("pmf probabilities must be finite and non-negative")
    return p


def _event_probabilities(
    a: int, b: int, pmf: Mapping[tuple[int, int], float]
) -> tuple[float, float, float, float, float]:
    p_early = 0.0
    p_final = 0.0
    p_pair = 0.0
    p_false_flip = 0.0
    p_stale = 0.0
    for (u, v), raw_p in pmf.items():
        p = float(raw_p)
        if u == a:
            p_early += p
        if v == b:
            p_final += p
        if u == a and v == b:
            p_pair += p
        if u != v:
            p_false_flip += p
        if v == a:
            p_stale += p
    return p_early, p_final, p_pair, p_false_flip, p_stale


def _group_complete(
    transitions: Mapping[tuple[int, int, int], list[float]],
    required: list[tuple[int, int, int]],
) -> bool:
    return bool(required) and all(key in transitions for key in required)


def _macro_mean(
    transitions: Mapping[tuple[int, int, int], list[float]],
    keys: list[tuple[int, int, int]],
    index: int,
) -> float:
    total = 0.0
    for key in keys:
        count, *sums = transitions[key]
        total += sums[index - 1] / count
    return total / len(keys)


def _assert_no_nan(result: Mapping[str, int | float | None]) -> None:
    missing = [key for key in _RESULT_KEYS if key not in result]
    if missing:
        raise RuntimeError(f"missing metric keys: {missing}")
    for key, value in result.items():
        if isinstance(value, float) and not isfinite(value):
            raise RuntimeError(f"metric {key} is not finite")
