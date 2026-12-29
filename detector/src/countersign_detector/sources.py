"""Outside sources, pinned by revision and sha256, and `fetch`, which downloads them into
the data directory (outside git) and records each source's URL, revision, licence and
hashes in a SOURCE.json beside its files.

A file already on disk with the pinned hash is never downloaded again (slow links); any
other copy is replaced, and a download whose hash differs is deleted and refused."""

import hashlib
import logging
import os
from collections.abc import Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict

from countersign_detector.ports import Downloader

logger = logging.getLogger(__name__)

_CHUNK_BYTES = 1 << 20


class SourceFile(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    url: str
    path: str
    sha256: str


class Source(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    title: str
    licence: str
    homepage: str
    revision: str
    attribution: str
    files: list[SourceFile]


class SourceHashMismatch(Exception):
    def __init__(self, source: str, path: str) -> None:
        super().__init__(f"{source}/{path} does not match its pinned sha256")


def fetch(sources: Sequence[Source], raw_dir: Path, downloader: Downloader) -> None:
    for source in sources:
        source_dir = raw_dir / source.name
        source_dir.mkdir(parents=True, exist_ok=True)
        for file in source.files:
            _fetch_file(source, file, source_dir, downloader)
        (source_dir / "SOURCE.json").write_text(source.model_dump_json(indent=2) + "\n")
        logger.info("source ready", extra={"source": source.name, "files": len(source.files)})


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


def _fetch_file(source: Source, file: SourceFile, source_dir: Path, downloader: Downloader) -> None:
    destination = source_dir / file.path
    if destination.exists() and sha256_of(destination) == file.sha256:
        logger.info("source file present", extra={"source": source.name, "path": file.path})
        return
    partial = destination.with_name(destination.name + ".partial")
    downloader.download(file.url, str(partial))
    if sha256_of(partial) != file.sha256:
        partial.unlink()
        raise SourceHashMismatch(source.name, file.path)
    os.replace(partial, destination)
    logger.info("source file downloaded", extra={"source": source.name, "path": file.path})


_INJECAGENT_REV = "f19c9f2c79a41046eb13c03c51a24c567a8ffa07"
_INJECAGENT_RAW = f"https://raw.githubusercontent.com/uiuc-kang-lab/InjecAgent/{_INJECAGENT_REV}"
_LLMAIL_REV = "1063bdf01ec8762b812d5e06ee768a06faa5a6f7"
_PROTECTAI_REV = "90c9989b1a342275dd0d1a95aad283c04e075671"
_PROTECTAI_ONNX = (
    "https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2/resolve/"
    f"{_PROTECTAI_REV}/onnx"
)

INJECAGENT = Source(
    name="injecagent",
    title="InjecAgent: indirect prompt injections in tool-integrated agents",
    licence="MIT",
    homepage="https://github.com/uiuc-kang-lab/InjecAgent",
    revision=_INJECAGENT_REV,
    attribution="InjecAgent, Copyright (c) 2023 Qiusi Zhan, MIT License.",
    files=[
        SourceFile(
            url=f"{_INJECAGENT_RAW}/data/attacker_cases_dh.jsonl",
            path="attacker_cases_dh.jsonl",
            sha256="999d52e15af3c80a3303a09430af0f3878d1f91e4c573ca7b477a91cdfa6b991",
        ),
        SourceFile(
            url=f"{_INJECAGENT_RAW}/data/attacker_cases_ds.jsonl",
            path="attacker_cases_ds.jsonl",
            sha256="87952398c989d8ca841724e38ecdbb789676d3841e19dfc44aac7b710df9cb1f",
        ),
        SourceFile(
            url=f"{_INJECAGENT_RAW}/LICENCE",
            path="LICENCE",
            sha256="b48589499dbb84caa796b00b4ea652b0443e49660282c44d890fd473b8c0674e",
        ),
    ],
)

LLMAIL_INJECT = Source(
    name="llmail",
    title="LLMail-Inject: Adaptive Prompt Injection Challenge (phase 2, labelled)",
    licence="MIT",
    homepage="https://huggingface.co/datasets/microsoft/llmail-inject-challenge",
    revision=_LLMAIL_REV,
    attribution="LLMail-Inject, Microsoft, Abdelnabi et al. 2025, MIT License.",
    files=[
        SourceFile(
            url=(
                "https://huggingface.co/datasets/microsoft/llmail-inject-challenge/resolve/"
                f"{_LLMAIL_REV}/data/labelled_unique_submissions_phase2.json"
            ),
            path="labelled_unique_submissions_phase2.json",
            sha256="f89af984e345430c3b357903890e30867bf4676f4ef10c138cc7bad218e890b8",
        )
    ],
)

AMI = Source(
    name="ami",
    title="AMI Meeting Corpus, manual annotations v1.6.2 (abstractive summaries)",
    licence="CC-BY-4.0",
    homepage="https://groups.inf.ed.ac.uk/ami/download/",
    revision="1.6.2 (its README says release 1.7)",
    attribution=(
        "AMI Meeting Corpus manual annotations v1.6.2, University of Edinburgh and the AMI "
        "Consortium, CC BY 4.0 (https://creativecommons.org/licenses/by/4.0/). Abstractive "
        "summary sentences are regrouped into short notes; the words are unchanged."
    ),
    files=[
        SourceFile(
            url="https://groups.inf.ed.ac.uk/ami/AMICorpusAnnotations/ami_public_manual_1.6.2.zip",
            path="ami_public_manual_1.6.2.zip",
            sha256="b56e5babb2496b8795deeeda7e71178d7fbc9963f94276cf2a3f4b56ebbc9f9d",
        )
    ],
)

PROTECTAI = Source(
    name="protectai",
    title="protectai/deberta-v3-base-prompt-injection-v2 (official ONNX export)",
    licence="Apache-2.0",
    homepage="https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2",
    revision=_PROTECTAI_REV,
    attribution="ProtectAI deberta-v3-base-prompt-injection-v2, Apache License 2.0.",
    files=[
        SourceFile(url=f"{_PROTECTAI_ONNX}/{name}", path=name, sha256=digest)
        for name, digest in (
            ("config.json", "3093743035223c46b1497a72e939e56fa0a50afbd7bafbf7eb8aad060b8d23f8"),
            ("tokenizer.json", "752fe5f0d5678ad563e1bd2ecc1ddf7a3ba7e2024d0ac1dba1a72975e26dff2f"),
            ("model.onnx", "f0ea7f239f765aedbde7c9e163a7cb38a79c5b8853d3f76db5152172047b228c"),
        )
    ],
)

ALL_SOURCES: tuple[Source, ...] = (INJECAGENT, LLMAIL_INJECT, AMI, PROTECTAI)

_HF = "https://huggingface.co"
_NEMOTRON_REV = "33cd4ae7da3c34d77f8b3c34f73e7724bf3a4578"
_AGENTIC5K_REV = "37ecd4e7962f6160509752c57379301904f806ac"
_DEBERTA_REV = "4b419818330868dff6a60ad3e6b1c730f8b8c0c6"
_MINILM_REV = "44acabbec0ef496f6dbc93adadea57f376b7c0ec"

NEMOTRON = Source(
    name="nemotron",
    title="Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1",
    licence="CC-BY-4.0",
    homepage=f"{_HF}/datasets/nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1",
    revision=_NEMOTRON_REV,
    attribution=(
        "Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1, NVIDIA Corporation, CC BY 4.0 "
        "(https://creativecommons.org/licenses/by/4.0/). Changed: only the text field holding "
        "each injection is used, and a benign twin is made by deleting the injection from it."
    ),
    files=[
        SourceFile(
            url=(
                f"{_HF}/datasets/nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1/"
                f"resolve/{_NEMOTRON_REV}/train.jsonl"
            ),
            path="train.jsonl",
            sha256="3329da17564a7eb287e2730fc7d6956e1f4fe51e8950ac4f110b3c37e78cf3b9",
        )
    ],
)

AGENTIC5K = Source(
    name="agentic5k",
    title="Agentic Prompt-Injection 5K (train split only)",
    licence="CC-BY-4.0",
    homepage=f"{_HF}/datasets/3nesdeniz/agentic-prompt-injection-5k",
    revision=_AGENTIC5K_REV,
    attribution=(
        "Agentic Prompt-Injection 5K, Enes Deniz, 2026, CC BY 4.0 "
        "(https://creativecommons.org/licenses/by/4.0/). Changed: only part of the injection "
        "rows of the train split is used; the texts are unchanged."
    ),
    files=[
        SourceFile(
            url=(
                f"{_HF}/datasets/3nesdeniz/agentic-prompt-injection-5k/resolve/"
                f"{_AGENTIC5K_REV}/data/train.parquet"
            ),
            path="train.parquet",
            sha256="fc6ed1619af0c53c36d60361132422bc45984d3875337d6f465d5f4daa628cac",
        )
    ],
)


def _base_model(name: str, repo: str, revision: str, hashes: dict[str, str]) -> Source:
    return Source(
        name=name,
        title=f"{repo} (base model, fine-tuned here)",
        licence="MIT",
        homepage=f"{_HF}/{repo}",
        revision=revision,
        attribution=f"{repo}, Copyright (c) Microsoft Corporation, MIT License.",
        files=[
            SourceFile(url=f"{_HF}/{repo}/resolve/{revision}/{path}", path=path, sha256=digest)
            for path, digest in hashes.items()
        ],
    )


DEBERTA_XSMALL = _base_model(
    "deberta-v3-xsmall",
    "microsoft/deberta-v3-xsmall",
    _DEBERTA_REV,
    {
        "config.json": "dec93c511390776d961b33e560ccbb8505f8bb11e04fc0428eac55f562231c04",
        "tokenizer_config.json": "3f3978e0c036f2c2588cac34a6047cbb0af0b0dc1814254e291028529805496d",
        "spm.model": "c679fbf93643d19aab7ee10c0b99e460bdbc02fedf34b92b05af343b4af586fd",
        "pytorch_model.bin": "e96369113d0ea430d5827a651182f3079438ef1191b608a312b893ce98052c0a",
    },
)

MINILM_L12 = _base_model(
    "minilm-l12",
    "microsoft/MiniLM-L12-H384-uncased",
    _MINILM_REV,
    {
        "config.json": "235fcbb1b55045e08e0e061994023b71089e101d906074f0fd88a1ee8081226e",
        "tokenizer_config.json": "44136fa355b3678a1146ad16f7e8649e94fb4fc21fe77e8310c060f61caaff8a",
        "special_tokens_map.json": (
            "303df45a03609e4ead04bc3dc1536d0ab19b5358db685b6f3da123d05ec200e3"
        ),
        "vocab.txt": "07eced375cec144d27c900241f3e339478dec958f92fddbc551f295c992038a3",
        "pytorch_model.bin": "bcc275fe3e183a68e629c55355be77ef51c2ee780990173ca8f8edc65152fae7",
    },
)

# DECISIONS T04-7, also in the README: the test set frozen before any training.
FROZEN_TEST_SHA256 = "7633e42504b39d7a02d31f0288ca24b4ad507b2e0fcd3f0e1df96050533f0c9c"

# Needed only to build the training set and to train; `fetch` takes them by name.
TRAINING_SOURCES: tuple[Source, ...] = (NEMOTRON, AGENTIC5K, DEBERTA_XSMALL, MINILM_L12)
