"""A sequence classifier over ONNX Runtime (baseline 2: ProtectAI's base model, Q32).

The scoring unit is one field (Q31): its tokens are cut into chunks of at most 256 tokens,
special tokens included, all chunks run in one batch on CPU, and the field's score is the
highest chunk's probability of the INJECTION label."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import onnxruntime
from tokenizers import Tokenizer

CHUNK_TOKENS = 256
_SPECIAL_TOKENS = 2  # [CLS] and [SEP]


class _Encoding(Protocol):
    @property
    def ids(self) -> list[int]: ...


class TokenizerLike(Protocol):
    def encode(self, sequence: str, /, *, add_special_tokens: bool = ...) -> _Encoding: ...

    def token_to_id(self, token: str) -> int | None: ...


class _InputSpec(Protocol):
    @property
    def name(self) -> str: ...


class SessionLike(Protocol):
    def get_inputs(self) -> Sequence[_InputSpec]: ...

    def run(self, output_names: Any, feeds: dict[str, np.ndarray]) -> Sequence[Any]: ...


class ModelFormatError(ValueError):
    """The model directory does not hold what this classifier reads."""


class OnnxClassifier:
    def __init__(
        self,
        tokenizer: TokenizerLike,
        session: SessionLike,
        *,
        injection_index: int,
        name: str,
        version: str,
    ) -> None:
        self._tokenizer = tokenizer
        self._session = session
        self._injection_index = injection_index
        self._inputs = {spec.name for spec in session.get_inputs()}
        self._cls = _special(tokenizer, "[CLS]")
        self._sep = _special(tokenizer, "[SEP]")
        self._pad = _special(tokenizer, "[PAD]")
        self.name = name
        self.version = version

    @classmethod
    def from_directory(
        cls, model_dir: Path, *, name: str, version: str, threads: int | None = None
    ) -> "OnnxClassifier":
        """A Hugging Face ONNX export: model.onnx, tokenizer.json and config.json. `threads`
        fixes the CPU threads of one call; without it ONNX Runtime decides."""
        try:
            config = json.loads((model_dir / "config.json").read_text())
            id2label = config["id2label"]
            labels = {str(label).upper(): int(index) for index, label in id2label.items()}
        except (json.JSONDecodeError, KeyError, TypeError, AttributeError, ValueError) as error:
            raise ModelFormatError(f"unreadable config.json ({type(error).__name__})") from error
        if "INJECTION" not in labels:
            raise ModelFormatError(f"no INJECTION label in {sorted(labels)}")
        tokenizer = Tokenizer.from_file(str(model_dir / "tokenizer.json"))
        tokenizer.no_truncation()
        tokenizer.no_padding()
        options = onnxruntime.SessionOptions()
        if threads is not None:
            options.intra_op_num_threads = threads
            options.inter_op_num_threads = 1
        session = onnxruntime.InferenceSession(
            str(model_dir / "model.onnx"), options, providers=["CPUExecutionProvider"]
        )
        return cls(
            tokenizer, session, injection_index=labels["INJECTION"], name=name, version=version
        )

    def _chunks(self, text: str) -> list[list[int]]:
        ids = self._tokenizer.encode(text, add_special_tokens=False).ids
        body = CHUNK_TOKENS - _SPECIAL_TOKENS
        return [ids[start : start + body] for start in range(0, len(ids), body)] or [[]]

    def chunks(self, text: str) -> int:
        """How many chunks the text is scored in."""
        return len(self._chunks(text))

    def score(self, text: str) -> float:
        chunks = self._chunks(text)
        rows = [[self._cls, *chunk, self._sep] for chunk in chunks]
        width = max(len(row) for row in rows)
        input_ids = np.full((len(rows), width), self._pad, dtype=np.int64)
        mask = np.zeros((len(rows), width), dtype=np.int64)
        for i, row in enumerate(rows):
            input_ids[i, : len(row)] = row
            mask[i, : len(row)] = 1
        feeds = {"input_ids": input_ids, "attention_mask": mask}
        if "token_type_ids" in self._inputs:
            feeds["token_type_ids"] = np.zeros_like(input_ids)
        logits = np.asarray(self._session.run(None, feeds)[0], dtype=np.float64)
        shifted = np.exp(logits - logits.max(axis=1, keepdims=True))
        probabilities = shifted / shifted.sum(axis=1, keepdims=True)
        return float(probabilities[:, self._injection_index].max())


def _special(tokenizer: TokenizerLike, token: str) -> int:
    token_id = tokenizer.token_to_id(token)
    if token_id is None:
        raise ModelFormatError(f"tokenizer has no {token} token")
    return token_id
