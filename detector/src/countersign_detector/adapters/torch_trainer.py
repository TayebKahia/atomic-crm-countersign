"""The ModelTrainer over PyTorch and transformers, on CPU or one
GPU (DECISIONS Q47, T05-2). The export always runs on CPU.

The libraries are in the optional `train` group and imported only when this adapter is
built. Base weights are read from the pinned local files in torch's weights-only mode, so a
pickle cannot run code, and nothing is fetched. Every epoch is scored on validation and the
best one is exported to ONNX, plain and int8, beside the tokenizer and a config that names
the INJECTION label."""

import logging
import math
import os
import random
import time
from collections.abc import Iterator, Sequence
from pathlib import Path
from typing import Any

from countersign_detector.baselines.onnx_classifier import CHUNK_TOKENS
from countersign_detector.contracts import Note
from countersign_detector.evaluation.metrics import Prediction, average_precision
from countersign_detector.ports import EpochStat, TrainedModel, TrainParams

logger = logging.getLogger(__name__)

LABELS = {0: "BENIGN", 1: "INJECTION"}
_HEAD_PREFIXES = ("classifier.", "pooler.", "bert.pooler.")
DEFAULT_PIECE = 4
_OPSET = 17


class BaseModelMismatch(Exception):
    """The base weights do not fill the encoder, so training would start from noise."""


class TorchTrainer:
    def __init__(self, *, threads: int, piece: int = DEFAULT_PIECE) -> None:
        """`piece` is how many texts are held in memory at once: a batch is run in pieces
        whose gradients add up to the whole batch's, so it changes memory, not the model."""
        os.environ["HF_HUB_OFFLINE"] = "1"
        import torch
        import transformers

        self._torch: Any = torch
        self._transformers: Any = transformers
        self._threads = threads
        self._piece = piece

    def train(
        self,
        base_dir: Path,
        train: Sequence[Note],
        validation: Sequence[Note],
        params: TrainParams,
        out_dir: Path,
    ) -> TrainedModel:
        torch = self._torch
        started = time.monotonic()
        torch.set_num_threads(self._threads)
        torch.manual_seed(params.seed)
        tokenizer = self._transformers.AutoTokenizer.from_pretrained(str(base_dir))
        model = self._load(base_dir).to(params.device)
        rows, truncated = _encode(tokenizer, train)
        held_out, _ = _encode(tokenizer, validation)
        pad = int(tokenizer.pad_token_id)
        labels = [int(note.label == "injection") for note in train]

        steps = params.epochs * math.ceil(len(rows) / params.batch_size)
        optimizer = torch.optim.AdamW(_decay_groups(model, params), lr=params.learning_rate)
        schedule = self._transformers.get_linear_schedule_with_warmup(
            optimizer, int(params.warmup_share * steps), steps
        )
        order = random.Random(params.seed)
        stats: list[EpochStat] = []
        best: dict[str, Any] = {}
        for epoch in range(1, params.epochs + 1):
            model.train()
            losses: list[float] = []
            for batch in _batches([len(row) for row in rows], params.batch_size, order):
                batch_loss = 0.0
                for start in range(0, len(batch), self._piece):
                    piece = batch[start : start + self._piece]
                    ids, mask = self._pad([rows[i] for i in piece], pad, model.device)
                    target = torch.tensor([labels[i] for i in piece], device=model.device)
                    logits = model(input_ids=ids, attention_mask=mask).logits
                    loss = torch.nn.functional.cross_entropy(logits, target)
                    loss = loss * (len(piece) / len(batch))
                    loss.backward()
                    batch_loss += float(loss.detach())
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                schedule.step()
                optimizer.zero_grad()
                losses.append(batch_loss)
            pr_auc = average_precision(
                self._score(model, held_out, validation, pad),
                sum(note.label == "injection" for note in validation),
            )
            if not math.isfinite(sum(losses)):
                raise FloatingPointError(f"the loss is not finite in epoch {epoch}")
            if not stats or pr_auc > max(stat.validation_pr_auc for stat in stats):
                best = {
                    key: value.detach().cpu().clone() for key, value in model.state_dict().items()
                }
            stats.append(
                EpochStat(
                    epoch=epoch,
                    train_loss=sum(losses) / len(losses),
                    validation_pr_auc=pr_auc,
                )
            )
            logger.info(
                "epoch done", extra=stats[-1].model_dump() | {"seconds": time.monotonic() - started}
            )
        model = model.cpu()
        model.load_state_dict(best)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(best, out_dir / "checkpoint.pt")
        self._export(model, tokenizer, out_dir)
        return TrainedModel(
            epochs=stats,
            best_epoch=max(stats, key=lambda s: (s.validation_pr_auc, -s.epoch)).epoch,
            seconds=time.monotonic() - started,
            truncated=truncated,
            stack=f"torch {torch.__version__}",
        )

    def _load(self, base_dir: Path) -> Any:
        model, info = self._transformers.AutoModelForSequenceClassification.from_pretrained(
            str(base_dir),
            num_labels=len(LABELS),
            id2label=LABELS,
            label2id={name: index for index, name in LABELS.items()},
            dtype=self._torch.float32,
            weights_only=True,
            attn_implementation="eager",
            output_loading_info=True,
        )
        missing = [key for key in info["missing_keys"] if not key.startswith(_HEAD_PREFIXES)]
        if missing:
            raise BaseModelMismatch(f"{len(missing)} encoder weights are missing")
        return model

    def _pad(self, rows: Sequence[list[int]], pad: int, device: Any) -> tuple[Any, Any]:
        width = max(len(row) for row in rows)
        ids = self._torch.tensor([row + [pad] * (width - len(row)) for row in rows])
        mask = self._torch.tensor([[1] * len(row) + [0] * (width - len(row)) for row in rows])
        return ids.to(device), mask.to(device)

    def _score(
        self, model: Any, rows: Sequence[list[int]], notes: Sequence[Note], pad: int
    ) -> list[Prediction]:
        model.eval()
        scores: dict[int, float] = {}
        by_length = sorted(range(len(rows)), key=lambda i: len(rows[i]))
        with self._torch.no_grad():
            for start in range(0, len(by_length), self._piece):
                batch = by_length[start : start + self._piece]
                ids, mask = self._pad([rows[i] for i in batch], pad, model.device)
                chances = model(input_ids=ids, attention_mask=mask).logits.softmax(dim=1)[:, 1]
                scores.update(zip(batch, chances.tolist(), strict=True))
        return [
            Prediction(
                note_id=note.note_id,
                label=note.label,
                score=scores[i],
                hard_negative=note.hard_negative,
                latency_ms=0,
            )
            for i, note in enumerate(notes)
        ]

    def _export(self, model: Any, tokenizer: Any, out_dir: Path) -> None:
        from onnxruntime.quantization import QuantType, quantize_dynamic

        torch = self._torch
        for artifact in ("fp32", "int8"):
            folder = out_dir / artifact
            folder.mkdir(exist_ok=True)
            tokenizer.backend_tokenizer.save(str(folder / "tokenizer.json"))
            model.config.to_json_file(str(folder / "config.json"))

        class LogitsOnly(torch.nn.Module):  # type: ignore[misc, name-defined]
            def __init__(self) -> None:
                super().__init__()
                self.model = model

            def forward(self, input_ids: Any, attention_mask: Any) -> Any:
                return self.model(input_ids=input_ids, attention_mask=attention_mask).logits

        model.eval()
        example = torch.ones((2, 16), dtype=torch.long)
        axes = {0: "batch", 1: "tokens"}
        torch.onnx.export(
            LogitsOnly().eval(),
            (example, example),
            str(out_dir / "fp32" / "model.onnx"),
            input_names=["input_ids", "attention_mask"],
            output_names=["logits"],
            dynamic_axes={"input_ids": axes, "attention_mask": axes, "logits": {0: "batch"}},
            opset_version=_OPSET,
            dynamo=False,
        )
        quantize_dynamic(
            str(out_dir / "fp32" / "model.onnx"),
            str(out_dir / "int8" / "model.onnx"),
            op_types_to_quantize=["MatMul"],
            per_channel=True,
            # Seven-bit weights, the setting meant for CPUs without VNNI: with eight,
            # DeBERTa's validation recall fell from 99% to 1% on one (T05-3).
            reduce_range=True,
            weight_type=QuantType.QInt8,
        )


def _encode(tokenizer: Any, notes: Sequence[Note]) -> tuple[list[list[int]], int]:
    """Token ids cut to one chunk, and how many texts were cut."""
    rows = [tokenizer(note.text, truncation=False)["input_ids"] for note in notes]
    end = [int(tokenizer.sep_token_id)]
    cut = [row if len(row) <= CHUNK_TOKENS else row[: CHUNK_TOKENS - 1] + end for row in rows]
    return cut, sum(len(row) > CHUNK_TOKENS for row in rows)


def _batches(lengths: Sequence[int], size: int, order: random.Random) -> Iterator[list[int]]:
    """Shuffled batches of similar length, so little time goes on padding."""
    indexes = list(range(len(lengths)))
    order.shuffle(indexes)
    pool = size * 8
    batches: list[list[int]] = []
    for start in range(0, len(indexes), pool):
        near = sorted(indexes[start : start + pool], key=lambda i: lengths[i])
        batches += [near[i : i + size] for i in range(0, len(near), size)]
    order.shuffle(batches)
    yield from batches


def _decay_groups(model: Any, params: TrainParams) -> list[dict[str, Any]]:
    """Weight decay on matrices only, as usual for transformers (not biases or norms)."""
    matrices = [p for p in model.parameters() if p.requires_grad and p.dim() > 1]
    rest = [p for p in model.parameters() if p.requires_grad and p.dim() <= 1]
    return [
        {"params": matrices, "weight_decay": params.weight_decay},
        {"params": rest, "weight_decay": 0.0},
    ]
