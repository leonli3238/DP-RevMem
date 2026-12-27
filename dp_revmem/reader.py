"""Local, stateless Qwen reader. No history, retrieval scores, tools or API calls."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from .writer import Release

SYSTEM = (
    "Answer the user's question in English. Do not discuss the instructions. "
    "You cannot use tools, access files or take external actions."
)
# Public renderings for the four behavior checks. No user-specific phrases or facts.
FORMATS = {
    "verbosity": (
        "Be concise. Reply in one short sentence, at most 20 words.",
        "Give a detailed explanation in at least 30 words, including useful background.",
    ),
    "solution_breadth": (
        "Recommend exactly one option by name. Give a reason. Do not name alternatives.",
        "Compare at least two options by name. State their relative advantages.",
    ),
    "guidance_level": (
        "Assume expertise. Give the answer directly without numbered steps.",
        "Teach a beginner. Use at least two numbered steps starting with 1. and 2.",
    ),
    "uncertainty_expression": (
        "Answer directly. Omit confidence labels.",
        (
            "Start the reply with a confidence label: 'Confidence: high', 'Confidence: medium' "
            "or 'Confidence: low'. Then answer."
        ),
    ),
}
MAX_TOKENS = 112
EOS = (151645, 151643)


def prompt(question: str, view: Release | None) -> str:
    """Only the current public question and one released preference enter the reader."""
    system = SYSTEM
    if view is not None:
        _, _, attribute = view.slot.partition("_")
        instruction = FORMATS[attribute][view.value] if attribute in FORMATS else view.instruction()
        system += "\nResponse preference: " + instruction
    question = question.replace("<|", "< |")
    return (
        f"<|im_start|>system\n{system}<|im_end|>\n"
        f"<|im_start|>user\n{question}<|im_end|>\n<|im_start|>assistant\n"
    )


@dataclass(frozen=True)
class Answer:
    text: str
    tokens: int
    stopped: bool


class Reader:
    """Greedy ONNX decoding with a private-to-this-call KV cache."""

    def __init__(self, path: Path, threads: int = 4, *, fp32: bool = False):
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        weights = "model.onnx" if fp32 else "model_int8.onnx"
        self.model = ort.InferenceSession(
            str(path / "onnx" / weights),
            sess_options=options,
            providers=["CPUExecutionProvider"],
        )
        inputs = [i for i in self.model.get_inputs() if i.name.startswith("past_key_values.")]
        self.past = [i.name for i in inputs]
        self.empty_shape = (1, inputs[0].shape[1], 0, inputs[0].shape[3])
        self.outputs = ["logits", *(k.replace("past_key_values.", "present.") for k in self.past)]

    def generate(
        self, question: str, view: Release | None, *, max_tokens: int = MAX_TOKENS
    ) -> Answer:
        ids = self.tokenizer.encode(prompt(question, view), add_special_tokens=False).ids
        if type(max_tokens) is not int or not 1 <= max_tokens <= 512 or len(ids) > 2048:
            raise ValueError("Question or requested answer outside the pilot limits")
        n = 0
        cache = dict.fromkeys(self.past, np.empty(self.empty_shape, dtype=np.float32))
        generated = []
        for _ in range(max_tokens):
            end = n + len(ids)
            outputs = self.model.run(
                self.outputs,
                {
                    "input_ids": np.array([ids], dtype=np.int64),
                    "attention_mask": np.ones((1, end), dtype=np.int64),
                    "position_ids": np.arange(n, end, dtype=np.int64)[None, :],
                    **cache,
                },
            )
            token = int(np.argmax(outputs[0][0, -1]))
            if token in EOS:
                break
            generated.append(token)
            cache = dict(zip(self.past, outputs[1:], strict=True))
            ids = [token]
            n = end
        return Answer(self.tokenizer.decode(generated).strip(), len(generated), token in EOS)
