"""Nine disjoint windows on the same 99 ticks: 18 observable releases per slot."""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path

from .experiments import DOMAINS, SAFE, _fixed, _row, _verify
from .extraction import Matcher, Phase, phases
from .metrics import Observation
from .policies import FAMILIES, FIXED, Policy
from .resources import USERS, trace_name
from .scoring import SLOTS, Case, timeline_labels
from .traces import LAST, sessions, skip_masks
from .writer import refresh_probability

WINDOW = 11
WINDOWS = LAST // WINDOW
SIZES = (1, WINDOW - 1) * WINDOWS
CARRY = tuple(f"{name}_carry" for name in FAMILIES)


def windows(
    user: str, slot: str, evidence: tuple[Phase, ...], label: tuple[int, int, int]
) -> tuple[Case, ...]:
    """Apply the public clock first; a label change does not create a window."""
    if len(evidence) != 2 * WINDOWS:
        raise ValueError("Incomplete set of fixed checkpoints")
    old, new, change_at = label
    cases = []
    for i in range(WINDOWS):
        t1, t2 = i * WINDOW + 1, (i + 1) * WINDOW
        truth = (old if t1 < change_at else new, old if t2 < change_at else new)
        cases.append(
            Case(
                user,
                slot,
                truth,
                evidence[2 * i].hits.get(slot),
                evidence[2 * i + 1].hits.get(slot),
            )
        )
    return tuple(cases)


def propagate(
    cases: tuple[Case, ...], policy: Policy, *, refresh: float = 1.0
) -> list[tuple[Observation, float | None]]:
    """Marginalize over the *published* previous V, never over the unprotected estimate.

    For every previous v compute Q(u',v' | v, new observations). The next
    state is its marginal on v'. Independent fresh noise is used per window.
    """
    if not 0 <= refresh <= 1:
        raise ValueError("Refresh probability must be in [0,1]")
    k = policy.channel.k
    state = [1.0] + [0.0] * (k - 1)
    prev_truth = None
    outputs = []
    for case in cases:
        if case.k != k or case.user != cases[0].user or case.slot != cases[0].slot:
            raise ValueError("Do not carry a state across users or slots")
        pmf = {(u, v): 0.0 for u in range(k) for v in range(k)}
        next_state = [0.0] * k
        boundary_flip = 0.0
        for previous, prob in enumerate(state):
            if prob == 0.0:
                continue
            pair = (0, 0) if policy.blind else case.estimate(policy.threshold, previous=previous)
            pmf[previous, previous] += prob * (1 - refresh)
            next_state[previous] += prob * (1 - refresh)
            for (u, v), p in policy.channel.pmf(*pair).items():
                mass = prob * refresh * p
                pmf[u, v] += mass
                next_state[v] += mass
                if u != previous:
                    boundary_flip += mass
        # Targets are used for stratification only, after this transition is fixed.
        boundary = boundary_flip if case.truth[0] == prev_truth else None
        outputs.append((Observation(k, case.truth, pmf), boundary))
        state, prev_truth = next_state, case.truth[1]
    return outputs


def rolling_rows(
    root: Path, source: str, match: Matcher, epsilon: float, tau: float, reads: int
) -> list[dict]:
    masks = skip_masks(root)
    inputs = {}
    for user in USERS:
        stream = sessions(root, source, user, masks[trace_name(source, user)])
        inputs[user] = tuple(phases(stream, match, SIZES))
    histories = []
    for user, evidence in inputs.items():
        labels = timeline_labels(root, source, user)
        histories.extend(windows(user, s, evidence, labels[s]) for s in SLOTS)

    budgets = {
        "one_window": epsilon,
        "slot_timeline": epsilon / WINDOWS,
        "profile_timeline": epsilon / (WINDOWS * len(SLOTS)),
    }
    rows = []
    for unit, cap in budgets.items():
        for name in (*FIXED, *SAFE, *CARRY):
            base = name.removesuffix("_carry")
            policies = {k: _fixed(base, k, cap, tau, reads) for k in DOMAINS}
            refresh = {
                k: refresh_probability(p.channel) if name in CARRY else 1.0
                for k, p in policies.items()
            }
            for policy in policies.values():
                _verify(name, policy)
            groups = defaultdict(list)
            for history in histories:
                first = history[0]
                results = propagate(history, policies[first.k], refresh=refresh[first.k])
                groups["all"].extend(results)
                groups[first.user].extend(results)
            for group, items in groups.items():
                obs = [x for x, _ in items]
                boundary = [f for _, f in items if f is not None]
                row = _row(source, unit, group, name, epsilon, tau, reads, obs, window_cap=cap)
                row["n_stable_boundaries"] = len(boundary)
                row["stable_boundary_flip"] = sum(boundary) / len(boundary) if boundary else None
                row["refresh_k2"], row["refresh_k3"] = refresh[2], refresh[3]
                row["both_within_tau"] = row["within_tau"] and (
                    row["stable_boundary_flip"] is None
                    or row["stable_boundary_flip"] <= tau + 1e-12
                )
                rows.append(row)
    return rows
