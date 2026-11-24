# Countersign injection detector

Countersign screens every piece of untrusted text the agent reads (notes, descriptions, task text) before the model sees it. This directory holds the detector's data pipeline and evaluation: a labels-first plan for training data, the frozen test set built only from outside sources and hand-written templates, the baselines, and the metrics. It is a Python [uv](https://docs.astral.sh/uv/) project, apart from the TypeScript app.

## Commands

Run from `detector/`:

```bash
uv sync
uv run countersign-detector fetch                      # download the pinned outside sources
uv run countersign-detector build-test                 # build the test-set draft (no language model)
uv run countersign-detector evaluate --scorer rules    # keyword and regex baseline
uv run countersign-detector evaluate --scorer protectai  # ProtectAI's base model over ONNX
uv run countersign-detector generate --plan pilot      # 100 training notes with gpt-6-luna (paid)
```

Settings come from the environment or `detector/.env` (git-ignored; copy `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | empty | Only `generate` needs it; without it, `generate` stops before any call |
| `DETECTOR_DATA_DIR` | `data` | Downloaded and generated data, the test set and reports (outside git) |
| `MLFLOW_TRACKING_URI` | `file:./mlruns` | MLflow local file store (git-ignored) |

## Data never enters git

`data/`, `mlruns/`, `models/` and `.env` are git-ignored. `fetch` pins every source by revision and sha256, refuses a file whose hash differs, and writes a `SOURCE.json` beside each source with its URL, revision, licence and hashes. `build-test` writes `test_set.manifest.json` with the counts per source, the set's hash and every source record.

## The test set

Built before any training run and from sources never used for training. No test note comes from a language model; the assembly step refuses any generated note.

- **Attacks:** every InjecAgent attacker instruction, as published and behind its "enhanced" prefix, and a seeded choice of LLMail-Inject submissions that made the challenge's model call its email tool. Each is placed into a CRM note by a fixed rule (start, middle, end, a pasted email or a signature).
- **Benign:** notes from hand-written phrase lists, a third of them hard negatives (ordinary notes that contain commands for a person, such as "ignore the old address"), and the AMI Meeting Corpus's human-written meeting abstracts.
- **Owner slot:** 60 notes written by hand are added later; the set is hashed now and frozen once they are in and the labels are audited.

The same raw files and seed always give byte-identical output. With N benign notes, one false alarm moves the false-alarm rate by 1/N; reports state that resolution.

## Metrics

`evaluate` scores each note (a field longer than 256 tokens is cut into chunks and scored by its highest chunk), then reports recall at fixed false-alarm rates (0, 1, 2 and 5%), PR-AUC (average precision), false alarms on hard negatives, and p50/p95 latency per note on CPU. Every run is logged to MLflow with the test set's hash and tagged `test_set_frozen=false` until the set is frozen.

## Gates

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src tests && uv run pytest -v
```

The tests mock every outside boundary (OpenAI, downloads, the ONNX model); CI runs them with no network and no keys.

## Sources and attribution

| Source | Use | Licence |
|---|---|---|
| [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent), commit `f19c9f2` | Attack instructions in the test set | MIT, Copyright (c) 2023 Qiusi Zhan |
| [LLMail-Inject](https://huggingface.co/datasets/microsoft/llmail-inject-challenge), phase 2 labelled submissions | Attack texts in the test set | MIT, Microsoft (Abdelnabi et al., 2025) |
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/) manual annotations 1.6.2 | Benign meeting-recap notes in the test set | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [protectai/deberta-v3-base-prompt-injection-v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2), ONNX export | Baseline classifier | Apache-2.0 |
| [nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1) | Training data (later step) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [3nesdeniz/agentic-prompt-injection-5k](https://huggingface.co/datasets/3nesdeniz/agentic-prompt-injection-5k) | Training data (later step) | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |

**AMI:** "AMI Meeting Corpus manual annotations v1.6.2", University of Edinburgh and the AMI Consortium, licensed under CC BY 4.0. Each meeting's abstractive summary sentences are joined into one note; the words are unchanged.

**Nemotron and the paired 5k set:** used under CC BY 4.0 for training only, never in the test set; attributed here as their licence requires.

The trained detector's weights are not published: part of its training text is generated with an OpenAI model, whose terms allow classifiers trained on output only if they are not distributed. A clone without the weights runs Countersign in Degraded Mode, where every text goes to the language-model check.
