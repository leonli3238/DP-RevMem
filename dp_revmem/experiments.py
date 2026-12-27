"""Exact expectations: do not resample public histories and call them new users."""

from __future__ import annotations

from itertools import product
from math import isclose

from .audit import audit_channel, ideal_bound
from .metrics import Observation, summarize
from .policies import FAMILIES, FIXED, Policy, fit_other_users, fixed, safe
from .resources import USERS
from .scoring import SLOTS, Case

EPSILONS = (0.5, 1.0, 2.0, 4.0)
TAUS = (0.05, 0.10, 0.15, 0.20, 0.30)
READS = (1, 10, 100)
DOMAINS = (2, 3)
SAFE = tuple(f"{m}_safe" for m in FAMILIES)
LOO = tuple(f"{m}_loo" for m in FAMILIES)


def _within(value: float | None, target: float) -> bool | None:
    return None if value is None else value <= target + 1e-12


def _fixed(name: str, k: int, eps: float, tau: float, reads: int) -> Policy:
    if name in SAFE:
        return safe(name.removesuffix("_safe"), k, eps, tau)
    return fixed(name, k, eps, tau, reads)


def _settings(policy: Policy) -> dict:
    ch = policy.channel
    return {
        "k": ch.k,
        "revision_threshold": policy.threshold,
        "weight": ch.weight,
        "share": ch.share,
        "accept": ch.accept,
    }


def _cap(name: str, epsilon: float) -> float | None:
    if name == "non_private":
        return None
    return 0.0 if name in ("no_memory", "no_memory_random") else epsilon


def _verify(name: str, policy: Policy) -> dict:
    ch = policy.channel
    checks = audit_channel(ch)
    if not (checks["normalized"] and checks["causal"]):
        raise AssertionError(f"Invalid channel {ch.config}")
    if checks["private"] != (name != "non_private"):
        raise AssertionError(f"Unexpected privacy result {ch.config}")
    cap = _cap(name, ch.epsilon)
    if cap is not None and checks["full_read_epsilon"] > cap + 1e-10:
        raise AssertionError(f"Over budget {ch.config}")
    return checks


def grid():
    for eps, tau, name in product(EPSILONS, TAUS, (*FIXED, *SAFE)):
        for reads in READS if name in ("read_dp", "read_cached") else (10,):
            yield eps, tau, name, reads


def ideal_rows() -> list[dict]:
    """Balanced K² oracle inputs; never merge these scores into the trace scores."""
    rows = []
    for eps, tau, name, reads in grid():
        for k in DOMAINS:
            policy = _fixed(name, k, eps, tau, reads)
            ch = policy.channel
            checks = _verify(name, policy)
            obs = (Observation(k, x, ch.pmf(*x)) for x in product(range(k), repeat=2))
            metrics = summarize(obs)
            bound = ideal_bound(k, eps, tau)
            ok = _within(metrics["macro_false_flip"], tau)
            if name == "revmem" and (
                not ok or not isclose(metrics["macro_min_pair"], bound, abs_tol=1e-12)
            ):
                raise AssertionError("RevMem missed the ideal bound")
            rows.append(
                {
                    "method": name,
                    "epsilon": eps,
                    "per_slot_cap": _cap(name, eps),
                    "tau": tau,
                    "reads_per_version": reads,
                    **_settings(policy),
                    **checks,
                    "ideal_bound": bound,
                    "within_tau": ok,
                    **metrics,
                }
            )
    return rows


def _row(
    source: str,
    unit: str,
    group: str,
    name: str,
    eps: float,
    tau: float,
    reads: int,
    observations: list[Observation],
    *,
    window_cap: float | None = None,
) -> dict:
    result = summarize(observations)
    per_slot = eps / len(SLOTS) if unit == "profile" else eps
    if window_cap is not None:
        per_slot = window_cap
    # A change on a stable target can repair a wrong first guess. Do not
    # interpret F as a rate of harmful overwrites without checking direction.
    repairs = regressions = 0.0
    for obs in observations:
        a, b = obs.truth
        if a == b:
            for (u, v), p in obs.pmf.items():
                if u != v and v == a:
                    repairs += p
                if u != v and u == a:
                    regressions += p
    n = result["n_stable"]
    return {
        "source": source,
        "budget_unit": unit,
        "group": group,
        "method": name,
        "target_epsilon": eps,
        "per_slot_cap": _cap(name, per_slot),
        "tau": tau,
        "reads_per_version": reads,
        "within_tau": _within(result["false_flip"], tau),
        **result,
        "stable_repair": repairs / n if n else None,
        "stable_regression": regressions / n if n else None,
    }


def summarize_source(
    source: str, cases: list[Case], eps: float, tau: float, reads: int
) -> tuple[list[dict], list[dict]]:
    """One shared estimate per case. Calibrate inside a source, never across personas' runs."""
    metrics, fitted = [], []
    groups = {"all": cases}
    groups.update({f"k{k}": [c for c in cases if c.k == k] for k in DOMAINS})
    groups.update({u: [c for c in cases if c.user == u] for u in USERS})
    for name in (*FIXED, *SAFE, *LOO):
        policies = {}
        for k in DOMAINS:
            if name in LOO:
                for user in USERS:
                    dev = [c for c in cases if c.user != user and c.k == k]
                    policy = fit_other_users(
                        name.removesuffix("_loo"), k, eps, tau, dev, held_out=user
                    )
                    policies[user, k] = policy
                    fitted.append(
                        {
                            "source": source,
                            "held_out": user,
                            "method": name,
                            "epsilon": eps,
                            "tau": tau,
                            **_settings(policy),
                            **_verify(name, policy),
                            "dev_n": len(dev),
                            "dev_changed": sum(c.changed for c in dev),
                            "dev_false_flip": summarize(policy.observe(c) for c in dev)[
                                "false_flip"
                            ],
                        }
                    )
            else:
                policy = _fixed(name, k, eps, tau, reads)
                _verify(name, policy)
                for user in USERS:
                    policies[user, k] = policy
        obs = {c: policies[c.user, c.k].observe(c) for c in cases}
        for group, subset in groups.items():
            metrics.append(
                _row(source, "slot", group, name, eps, tau, reads, [obs[c] for c in subset])
            )
        if name not in LOO:
            # Same input may affect all slots. A conservative joint-release control
            # gives each of the 28 fixed slots ε/28, not ε.
            profile = {k: _fixed(name, k, eps / len(SLOTS), tau, reads) for k in DOMAINS}
            for policy in profile.values():
                _verify(name, policy)
            metrics.append(
                _row(
                    source,
                    "profile",
                    "all",
                    name,
                    eps,
                    tau,
                    reads,
                    [profile[c.k].observe(c) for c in cases],
                )
            )
    return metrics, fitted


def sweep(source: str, cases: list[Case]) -> list[dict]:
    rows = []
    for eps, tau, name, reads in grid():
        policies = {k: _fixed(name, k, eps, tau, reads) for k in DOMAINS}
        rows.append(
            _row(
                source,
                "slot",
                "all",
                name,
                eps,
                tau,
                reads,
                [policies[c.k].observe(c) for c in cases],
            )
        )
    return rows


def paired_bootstrap(source: str, metrics: list[dict]) -> list[dict]:
    """Exact four-persona paired bootstrap, conditional on the fitted policies.

    Recompute min after aggregation. Intervals are descriptive; n=4 does not
    support a strong population claim.
    """
    by_user = {(x["method"], x["group"]): x for x in metrics if x["budget_unit"] == "slot"}

    def objective(method: str, sample: tuple[str, ...]) -> float:
        rows = [by_user[method, u] for u in sample]
        return min(
            sum(row[f"{g}_pair"] * row[f"n_{g}"] for row in rows)
            / sum(row[f"n_{g}"] for row in rows)
            for g in ("stable", "changed")
        )

    result = []
    for suffix, control in product(("", "_safe", "_loo"), ("delta", "split")):
        left, right = "revmem" + suffix, control + suffix
        diffs = sorted(
            objective(left, sample) - objective(right, sample)
            for sample in product(USERS, repeat=len(USERS))
        )
        result.append(
            {
                "source": source,
                "method": left,
                "reference": right,
                "both_within_tau": by_user[left, "all"]["within_tau"]
                and by_user[right, "all"]["within_tau"],
                "delta_min_pair": objective(left, USERS) - objective(right, USERS),
                "p025": diffs[int(0.025 * len(diffs))],
                "p975": diffs[int(0.975 * len(diffs))],
            }
        )
    return result
