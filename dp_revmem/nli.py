"""Optional exploratory writer: retrieve a sentence, then check what it entails.

Hypotheses describe the public taxonomy, not the correct setting of any persona.
The cross-encoder scores all values of a candidate slot, not just the nearest one.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .extraction import MAX_TOKENS, Matcher, MiniLM
from .traces import Session
from .writer import Hit

TOP_SLOTS = 4
MIN_SIMILARITY = 0.30
MIN_ENTAILMENT = 0.50
MIN_GAP = 0.10
HYPOTHESIS_TEMPLATE = "The speaker wants you to {}."

# Same value order as vocabulary.CHOICES; validated in tests.
HYPOTHESES = {
    "tone_formality": (
        "use a conversational, consultative tone",
        "use a casual, informal tone",
        "use a formal, professional tone",
    ),
    "verbosity": ("keep the response brief", "give a detailed response with background"),
    "emotional_engagement": ("focus on the task alone", "acknowledge their feelings"),
    "guidance_level": ("assume prior knowledge", "explain the steps to a beginner"),
    "reasoning_visibility": ("just give the answer", "explain the evidence behind the decision"),
    "uncertainty_expression": ("avoid confidence labels", "indicate how certain each claim is"),
    "process_visibility": (
        "skip progress reports",
        "give updates only at the start and end",
        "report each step as it happens",
    ),
    "autonomy_level": (
        "handle routine drafts independently but ask before sending",
        "wait for their approval before drafting or changing anything",
        "complete all authorized actions independently and report back",
    ),
    "proactive_outreach": ("wait for them to ask about updates", "notify them proactively"),
    "task_expansion": ("stick to the exact request", "also take care of related extra tasks"),
    "solution_breadth": ("recommend just one option", "compare several options and tradeoffs"),
    "capability_boundary": ("hand control back if blocked", "try another approach if blocked"),
    "information_elicitation": (
        "ask all clarifying questions at once",
        "fill missing details with reasonable defaults",
        "ask one clarifying question at a time",
    ),
    "topic_management": ("address all topics together", "finish one topic before moving on"),
}


class EntailmentMatcher(Matcher):
    def __init__(self, encode: MiniLM, path: Path):
        super().__init__(encode)
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.tokenizer.enable_truncation(max_length=MAX_TOKENS, strategy="only_first")
        self.tokenizer.enable_padding(pad_id=self.tokenizer.token_to_id("[PAD]"))
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 4
        self.nli = ort.InferenceSession(
            str(path / "onnx/model_quantized.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def _entails(self, pairs: list[tuple[str, str]]) -> np.ndarray:
        tokens = self.tokenizer.encode_batch(pairs)
        feeds = {
            "input_ids": np.asarray([x.ids for x in tokens], dtype=np.int64),
            "attention_mask": np.asarray([x.attention_mask for x in tokens], dtype=np.int64),
        }
        logits = self.nli.run(["logits"], feeds)[0]
        # Pinned checkpoint: class 0 = entailment, class 1 = not_entailment.
        return np.exp(logits[:, 0] - np.logaddexp(logits[:, 0], logits[:, 1]))

    def __call__(self, session: Session) -> dict[str, Hit]:
        sentences, scores = self.retrieve(session)
        candidates = {}
        for sentence, row in zip(sentences, scores, strict=True):
            best = int(row.argmax())
            sim = float(row[best])
            attr, _ = self.labels[best]
            if sim >= MIN_SIMILARITY and (attr not in candidates or sim >= candidates[attr][0]):
                candidates[attr] = (sim, sentence)
        if not candidates:
            return {}
        keys = sorted(candidates, key=lambda key: -candidates[key][0])[:TOP_SLOTS]
        pairs = [
            (candidates[key][1], HYPOTHESIS_TEMPLATE.format(phrase))
            for key in keys
            for phrase in HYPOTHESES[key]
        ]
        probs = self._entails(pairs)
        start = 0
        hits = {}
        for key in keys:
            end = start + len(HYPOTHESES[key])
            values = probs[start:end]
            start = end
            best = int(values.argmax())
            confidence = float(values[best])
            if confidence < MIN_ENTAILMENT or confidence - np.sort(values)[-2] < MIN_GAP:
                continue
            score = (confidence + candidates[key][0]) / 2
            hits[f"{session.context}_{key}"] = Hit(best, score)
        return hits
