"""Read only the user-visible part of MemPABench's session phase.

The archive adapter owns the schedule and quality mask. Its consumer gets only
an ordered stream of (public context, user texts), never a step ID or metadata.
"""

from __future__ import annotations

import json
import re
import tarfile
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as pq
import yaml

from .resources import CONDITION, MODELS, trace_name

FIRST = 14
LAST = 99
CONTEXTS = ("work", "personal")


@dataclass(frozen=True, slots=True)
class Session:
    context: str
    messages: tuple[str, ...]


def skip_masks(root: Path) -> dict[str, frozenset[str]]:
    """Use only official skip flags. The three probe rows share one history."""
    rows = pq.read_table(root / "index.parquet", columns=["archive", "session_skipped_steps"])
    masks: dict[str, frozenset[str]] = {}
    for row in rows.to_pylist():
        archive = row["archive"]
        skipped = frozenset(row["session_skipped_steps"])
        if masks.setdefault(archive, skipped) != skipped:
            raise ValueError(f"Inconsistent skip lists across rounds: {archive}")
    return masks


def schedule(steps: list[dict]) -> tuple[str, ...]:
    """Ignore placeholders and probes. The two publication ticks are public constants."""
    names = tuple(
        s["step_id"]
        for s in steps
        if not s["placeholder"] and re.fullmatch(r"acc_\d{3}|evolv_\d{2}", s["step_id"])
    )
    prefix = tuple(f"acc_{i:03d}" for i in range(1, FIRST + 1))
    if len(names) != LAST or len(set(names)) != LAST or names[:FIRST] != prefix:
        raise ValueError("Unexpected MemPABench timeline or duplicate step")
    return names


def parse_session(lines: Iterable[bytes], *, first_only: bool = False) -> Session:
    """Allowlist the two encodings of user utterances. Never ingest PA/tool/judge text."""
    context = None
    messages: list[str] = []
    for line in lines:
        event = json.loads(line)
        kind = event["kind"]
        if kind == "session_start":
            if context is not None or event["context"] not in CONTEXTS:
                raise ValueError("Duplicate session header or unknown context")
            context = event["context"]
            continue
        if kind == "simulator_turn":
            text = event["message"]
        elif (
            kind == "message"
            and event.get("source") == "user"
            and event.get("visibility") == "both"
        ):
            text = event["content"]
        else:
            continue
        if context is None or not isinstance(text, str):
            raise ValueError("Malformed user turn")
        if text.strip():
            messages.append(text.strip())
        if first_only:
            break  # Never substitute later feedback for an empty opening turn.
    if context is None:
        raise ValueError("Missing session header")
    return Session(context, tuple(messages))


def member(archive: tarfile.TarFile, name: str) -> bytes:
    """Never extract arbitrary paths, directories or links onto the filesystem."""
    item = archive.getmember(name)
    if not item.isfile() or item.size > 16 * 1024 * 1024:
        raise ValueError(f"Invalid trace member: {name}")
    with archive.extractfile(item) as stream:
        return stream.read()


def sessions(
    root: Path, source: str, user: str, skipped: frozenset[str]
) -> Iterator[Session | None]:
    """Skipped attempts are empty clock ticks, not partially recorded evidence."""
    path = root / trace_name(source, user)
    base = f"{user}/{MODELS[source]}/{CONDITION}/session"
    with tarfile.open(path, "r:gz") as archive:
        plan = yaml.load(
            member(archive, f"{base}/run_plan.yaml"),
            Loader=getattr(yaml, "CSafeLoader", yaml.SafeLoader),
        )
        order = schedule(plan["steps"])
        del plan
        if not skipped.issubset(order):
            raise ValueError("Skip list does not belong to this timeline")
        for step in order:
            if step in skipped:
                yield None
            else:
                content = member(archive, f"{base}/steps/{step}/transcript.jsonl")
                yield parse_session(content.splitlines())
