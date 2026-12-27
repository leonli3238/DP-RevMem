"""Exact audits for two-version categorical memory channels."""

from __future__ import annotations

import math
from collections.abc import Mapping

from .mechanisms import EPSILON_MAX, Channel

_TOL = 1e-12
_LOG_SLACK = 1e-10


def ideal_bound(k: int, epsilon: float, tau: float) -> float:
    """Return the default RevMem pair-accuracy ceiling for ``(k, ε, τ)``."""
    if type(k) is not int or k < 2:
        raise ValueError("k must be an integer >= 2")
    epsilon = _finite(epsilon, "epsilon")
    tau = _finite(tau, "tau")
    if not 0 <= epsilon <= EPSILON_MAX or not 0 <= tau <= 1:
        raise ValueError(f"epsilon must be in [0, {EPSILON_MAX}] and tau must be in [0, 1]")
    scale = math.exp(epsilon)
    return min(scale / (scale + k * k - 1), scale * tau / (k * (k - 1)))


def audit_channel(channel: Channel) -> dict[str, float | bool]:
    """Enumerate every episode/output and check normalization, causality, DP.

    ``read_dp.pmf`` is only the two designated-read marginals; remaining reads
    are charged in ``full_read_epsilon``. Privacy uses exact zeros: a 0 versus
    positive mass fails, and ratios are compared in log space.
    """
    if not isinstance(channel, Channel):
        raise TypeError("channel must be a Channel")

    k = channel.k
    if k > 6:
        raise ValueError("Exhaustive O(k^4) audit is restricted to 2 <= k <= 6")
    outputs = [(u, v) for u in range(k) for v in range(k)]
    tables: dict[tuple[int, int], dict[tuple[int, int], float]] = {}
    normalized = True
    causal = True

    for a in range(k):
        first_margs: list[list[float]] = []
        for b in range(k):
            cleaned, ok = _complete_pmf(channel.pmf(a, b), outputs)
            normalized = normalized and ok
            tables[(a, b)] = cleaned
            first_margs.append([sum(cleaned[(u, v)] for v in range(k)) for u in range(k)])
        ref = first_margs[0]
        if any(abs(x - y) > _TOL for marg in first_margs[1:] for x, y in zip(ref, marg)):
            causal = False

    max_log_ratio = 0.0
    private = normalized
    epsilon = channel.epsilon
    for uv in outputs:
        masses = [tables[(a, b)][uv] for a in range(k) for b in range(k)]
        if any((not math.isfinite(mass)) or mass < 0.0 for mass in masses):
            private = False
            break
        lo = min(masses)
        hi = max(masses)
        if hi == 0.0:
            continue
        if lo == 0.0:
            private = False
            break
        log_ratio = math.log(hi) - math.log(lo)
        max_log_ratio = max(max_log_ratio, log_ratio)
    if not private:
        max_log_ratio = math.inf
    full_read_epsilon = max_log_ratio * (channel.reads if channel.method == "read_dp" else 1)
    return {
        "normalized": normalized,
        "causal": causal,
        "private": full_read_epsilon <= epsilon + _LOG_SLACK,
        "max_log_ratio": max_log_ratio,
        "full_read_epsilon": full_read_epsilon,
    }


def _finite(value: object, name: str) -> float:
    if type(value) is bool or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite real number")
    number = float(value)
    if not math.isfinite(number):
        raise ValueError(f"{name} must be a finite real number")
    return number


def _complete_pmf(
    pmf: object, outputs: list[tuple[int, int]]
) -> tuple[dict[tuple[int, int], float], bool]:
    cleaned = {uv: 0.0 for uv in outputs}
    if not isinstance(pmf, Mapping) or set(pmf) != set(outputs):
        return cleaned, False
    total = 0.0
    ok = True
    for uv in outputs:
        raw = pmf[uv]
        if type(raw) is bool or not isinstance(raw, (int, float)):
            return cleaned, False
        mass = float(raw)
        cleaned[uv] = mass
        if (not math.isfinite(mass)) or mass < 0.0:
            ok = False
        total += mass
    if abs(total - 1.0) > _TOL:
        ok = False
    return cleaned, ok
