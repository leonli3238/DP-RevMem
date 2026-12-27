"""Decode all *public* prompt alternatives once, independently of history and labels.

We can integrate a randomized response exactly instead of giving one lucky
sample to a method. An evaluation bank is not a published user transcript.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

from .extraction import MiniLM
from .questions import TASKS, Task, first_questions
from .reader import MAX_TOKENS, Answer, Reader, prompt
from .resources import CHECK_REV, READER_REV, USERS, reader_resources, resources
from .snapshot import Router
from .writer import Release, choices

PRIMARY = "deepseek"
PREFIX = 32  # Only compare prefixes of the tool-dependent benchmark prompts.


@dataclass(frozen=True)
class Query:
    name: str
    text: str
    ranking: tuple[str, ...]
    task: Task | None = None

    @property
    def limit(self) -> int:
        return MAX_TOKENS if self.task is not None else PREFIX

    def alternatives(self):
        yield None
        keys = [self.ranking[0]]
        if self.task is not None and self.task.slot != keys[0]:
            keys.append(self.task.slot)  # Public addressed-route ablation only.
        for key in keys:
            for value in range(len(choices(key))):
                yield Release(key, 1, value)


def tasks(router: Router) -> list[Query]:
    return [
        Query(f"task_{i:02}", t.question, router.rank(t.context, t.question), t)
        for i, t in enumerate(TASKS, 1)
    ]


def probes(router: Router, root: Path, source: str, user: str) -> list[Query]:
    return [
        Query(f"{source}/{user}/fin_{i:02}", text, router.rank(context, text))
        for i, (context, text) in enumerate(first_questions(root, source, user), 1)
    ]


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _record(
    query: Query, view: Release | None, answer: Answer, revision: str, *, fp32: bool = False
) -> dict:
    result = {
        "question": query.name,
        "slot": view.slot if view else None,
        "value": view.value if view else None,
        "prompt_sha256": _digest(prompt(query.text, view)),
        "reader_revision": revision,
        "limit": query.limit,
        "tokens": answer.tokens,
        "stopped": answer.stopped,
        "text_sha256": _digest(answer.text),
    }
    if fp32:
        # Both 0.5B exports have the same repository revision.
        result["precision"] = "fp32"
    if query.task:
        result.update(query=query.text, text=answer.text)
    return result


def decode(root: Path, out: Path, *, check: bool = False, fp32: bool = False) -> None:
    resources(root, (PRIMARY,))
    reader_resources(root, check=check, fp32=fp32)
    router = Router(MiniLM(root / "encoder"))
    reader = Reader(root / ("reader_check" if check else "reader"), fp32=fp32)
    queries = tasks(router)
    if not (check or fp32):
        for user in USERS:
            queries.extend(probes(router, root, PRIMARY, user))
    out.parent.mkdir(parents=True, exist_ok=True)
    count = tokens = 0
    with out.open("w", encoding="utf-8") as f:
        for i, query in enumerate(queries, 1):
            for view in query.alternatives():
                answer = reader.generate(query.text, view, max_tokens=query.limit)
                row = _record(query, view, answer, CHECK_REV if check else READER_REV, fp32=fp32)
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                count += 1
                tokens += answer.tokens
            f.flush()
            if i % 8 == 0 or i == len(queries):
                print(f"{i}/{len(queries)} questions, {count} decodes, {tokens} tokens", flush=True)


def load_bank(
    path: Path, queries: list[Query], revision: str = READER_REV, *, fp32: bool = False
) -> dict:
    """Fail on missing, duplicated or stale alternatives; never fall back to targets."""
    with path.open(encoding="utf-8") as f:
        records = [json.loads(line) for line in f]
    bank = {(r["question"], r["slot"], r["value"]): r for r in records}
    if len(bank) != len(records):
        raise ValueError("Duplicate answer in decoding bank")
    expected = 0
    for q in queries:
        for view in q.alternatives():
            key = (q.name, view.slot, view.value) if view else (q.name, None, None)
            row = bank.get(key)
            if row is None:
                raise ValueError(f"Missing answer for {key!r}")
            if (
                row["reader_revision"] != revision
                or row.get("precision", "int8") != ("fp32" if fp32 else "int8")
                or row["limit"] != q.limit
                or row["prompt_sha256"] != _digest(prompt(q.text, view))
                or not 0 <= row["tokens"] <= q.limit
                or type(row["stopped"]) is not bool
                or row["stopped"] != (row["tokens"] < q.limit)
                or len(row["text_sha256"]) != 64
                or (
                    q.task
                    and (row["query"] != q.text or row["text_sha256"] != _digest(row["text"]))
                )
                or (not q.task and ("text" in row or "query" in row))
            ):
                raise ValueError(f"Wrong reader, prompt or answer for {key!r}")
            expected += 1
    if expected != len(bank):
        raise ValueError("Unexpected answers in decoding bank")
    return bank
