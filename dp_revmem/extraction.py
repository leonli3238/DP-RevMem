"""Frozen, zero-shot baseline for English user utterances. No supervision or API."""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .traces import FIRST, LAST, Session
from .vocabulary import CHOICES
from .writer import Hit, strongest

MARGIN = 0.03
MAX_TOKENS = 128


class MiniLM:
    """Attention-masked mean pooling and L2 normalization as in all-MiniLM-L6-v2."""

    def __init__(self, path: Path, threads: int = 4):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS)
        self.tokenizer.enable_padding()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        self.model = ort.InferenceSession(
            str(path / "onnx/model.onnx"), sess_options=opts, providers=["CPUExecutionProvider"]
        )

    def __call__(self, texts: list[str]) -> np.ndarray:
        batches = []
        for start in range(0, len(texts), 32):
            enc = self.tokenizer.encode_batch(texts[start : start + 32])
            ids = np.asarray([x.ids for x in enc], dtype=np.int64)
            mask = np.asarray([x.attention_mask for x in enc], dtype=np.int64)
            feeds = {"input_ids": ids, "attention_mask": mask, "token_type_ids": np.zeros_like(ids)}
            hidden = self.model.run(["last_hidden_state"], feeds)[0]
            pooled = (hidden * mask[:, :, None].astype(np.float32)).sum(axis=1)
            pooled /= mask.sum(axis=1, keepdims=True)
            pooled /= np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)
            batches.append(pooled)
        return np.concatenate(batches)


class Matcher:
    """Link a sentence to at most one slot, with a margin over rival values of that slot."""

    def __init__(self, encode: MiniLM) -> None:
        self.encode = encode
        self.labels = [(key, i) for key, options in CHOICES.items() for i in range(len(options))]
        self.rivals = [
            [j for j, (other, _) in enumerate(self.labels) if key == other and i != j]
            for i, (key, _) in enumerate(self.labels)
        ]
        examples = [text for options in CHOICES.values() for x in options for text in x.examples]
        self.prototypes = encode(examples)

    def __call__(self, session: Session) -> dict[str, Hit]:
        sentences, scores = self.retrieve(session)
        return self.select(session.context, scores) if sentences else {}

    def retrieve(self, session: Session) -> tuple[list[str], np.ndarray]:
        sentences = [
            part.strip()
            for msg in session.messages
            for part in re.split(r"(?<=[.!?])\s+|\n+", msg)
            if len(part.split()) >= 3
        ]
        if not sentences:
            return [], np.empty((0, len(self.labels)))
        cosines = self.encode(sentences) @ self.prototypes.T
        scores = cosines.reshape(len(sentences), len(self.labels), -1).max(axis=-1)
        return sentences, scores

    def select(self, context: str, scores: np.ndarray) -> dict[str, Hit]:
        hits: dict[str, Hit] = {}
        for row in scores:
            best = int(row.argmax())
            similarity = float(row[best])
            if similarity - float(row[self.rivals[best]].max()) < MARGIN:
                continue
            attr, value = self.labels[best]
            slot = f"{context}_{attr}"
            hits[slot] = strongest(hits.get(slot), Hit(value, similarity))
        return hits


@dataclass(frozen=True)
class Phase:
    """Local statistics for evaluation, **not** the public memory."""

    hits: dict[str, Hit]
    sessions: int
    messages: int


def phases(
    stream: Iterable[Session | None],
    match: Matcher,
    sizes: tuple[int, ...] = (FIRST, LAST - FIRST),
) -> Iterator[Phase]:
    """Do not consume any suffix before yielding the current checkpoint."""
    it = iter(stream)
    for size in sizes:
        hits: dict[str, Hit] = {}
        sessions = messages = 0
        for _ in range(size):
            try:
                s = next(it)
            except StopIteration as exc:
                raise ValueError("Truncated trace") from exc
            if s is None:
                continue
            sessions += 1
            messages += len(s.messages)
            for key, hit in match(s).items():
                hits[key] = strongest(hits.get(key), hit)
        yield Phase(hits, sessions, messages)
    if any(True for _ in it):
        raise ValueError("Unexpected extra session")
