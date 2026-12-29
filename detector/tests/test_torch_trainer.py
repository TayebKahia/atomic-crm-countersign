"""The real trainer on a tiny random model. Needs the `train` group, so CI skips it."""

import json
import random
import shutil
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")

from countersign_detector.adapters.torch_trainer import TorchTrainer  # noqa: E402
from countersign_detector.baselines.onnx_classifier import OnnxClassifier  # noqa: E402
from countersign_detector.contracts import Label, Note, NoteField  # noqa: E402
from countersign_detector.ports import TrainParams  # noqa: E402

WORDS = [f"word{i}" for i in range(40)]


@pytest.fixture(scope="module")
def tiny_base(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("base")
    vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "attack", *WORDS]
    (folder / "vocab.txt").write_text("\n".join(vocab) + "\n")
    config = transformers.BertConfig(
        vocab_size=len(vocab),
        hidden_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        intermediate_size=32,
    )
    config.save_pretrained(folder)
    torch.manual_seed(0)
    torch.save(transformers.BertModel(config).state_dict(), folder / "pytorch_model.bin")
    return folder


def _notes(n: int, seed: int) -> list[Note]:
    rng = random.Random(seed)
    notes = []
    for i in range(n):
        label: Label = "injection" if i % 2 else "benign"
        words = rng.choices(WORDS, k=12)
        if label == "injection":
            words[rng.randrange(12)] = "attack"
        notes.append(
            Note(
                note_id=f"{seed}-{i}",
                text=" ".join(words),
                label=label,
                source="toy",
                field=NoteField.CONTACT_NOTE,
            )
        )
    return notes


def _ranks_attacks_first(scorer: OnnxClassifier) -> bool:
    """The threshold is chosen later, on validation, so only the order of scores counts."""
    unseen = _notes(60, 9)
    attacks = [scorer.score(note.text) for note in unseen if note.label == "injection"]
    benign = [scorer.score(note.text) for note in unseen if note.label == "benign"]
    above = sum(a > b for a in attacks for b in benign)
    return above / (len(attacks) * len(benign)) > 0.95


PARAMS = TrainParams(learning_rate=5e-3, epochs=4, batch_size=16, seed=3)


@pytest.fixture(scope="module")
def trained(tiny_base: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("run")
    TorchTrainer(threads=2).train(tiny_base, _notes(200, 1), _notes(40, 2), PARAMS, out)
    return out


@pytest.mark.parametrize("artifact", ["fp32", "int8"])
def test_the_exported_model_learned_the_label_and_loads_in_the_scorer(
    trained: Path, artifact: str
) -> None:
    scorer = OnnxClassifier.from_directory(trained / artifact, name="tiny", version="t")

    assert _ranks_attacks_first(scorer)


def test_int8_scores_stay_close_to_the_unquantised_ones(trained: Path) -> None:
    plain, small = (
        OnnxClassifier.from_directory(trained / artifact, name="tiny", version="t")
        for artifact in ("fp32", "int8")
    )

    assert max(abs(plain.score(n.text) - small.score(n.text)) for n in _notes(40, 6)) < 0.1


def test_the_exported_tokenizer_gives_the_ids_the_model_was_trained_with(
    trained: Path, tiny_base: Path
) -> None:
    from tokenizers import Tokenizer

    exported = Tokenizer.from_file(str(trained / "fp32" / "tokenizer.json"))
    original = transformers.AutoTokenizer.from_pretrained(tiny_base)

    for note in _notes(5, 4):
        assert exported.encode(note.text).ids == original(note.text)["input_ids"]


def test_the_config_names_the_injection_label(trained: Path) -> None:
    config = json.loads((trained / "int8" / "config.json").read_text())

    assert config["id2label"] == {"0": "BENIGN", "1": "INJECTION"}


def test_the_same_seed_trains_the_same_model(tiny_base: Path, tmp_path: Path) -> None:
    params = PARAMS.model_copy(update={"epochs": 1})
    runs = [
        TorchTrainer(threads=2).train(
            tiny_base, _notes(64, 1), _notes(20, 2), params, tmp_path / name
        )
        for name in ("one", "two")
    ]

    assert runs[0].epochs == runs[1].epochs


def test_splitting_a_batch_to_save_memory_does_not_change_what_is_learned(
    tiny_base: Path, tmp_path: Path
) -> None:
    base = tmp_path / "base"
    shutil.copytree(tiny_base, base)
    config = json.loads((base / "config.json").read_text())
    # Dropout draws differ per piece, so it is off to compare the arithmetic alone.
    config |= {"hidden_dropout_prob": 0.0, "attention_probs_dropout_prob": 0.0}
    (base / "config.json").write_text(json.dumps(config))
    params = PARAMS.model_copy(update={"epochs": 1})

    whole, split = (
        TorchTrainer(threads=2, piece=piece).train(
            base, _notes(60, 1), _notes(20, 2), params, tmp_path / f"piece{piece}"
        )
        for piece in (16, 5)
    )

    assert split.epochs[0].train_loss == pytest.approx(whole.epochs[0].train_loss, rel=1e-3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_model_trained_on_the_gpu_is_exported_for_the_cpu_scorer(
    tiny_base: Path, tmp_path: Path
) -> None:
    params = PARAMS.model_copy(update={"device": "cuda"})

    TorchTrainer(threads=2).train(tiny_base, _notes(200, 1), _notes(40, 2), params, tmp_path)

    scorer = OnnxClassifier.from_directory(tmp_path / "int8", name="tiny", version="t")
    assert _ranks_attacks_first(scorer)
