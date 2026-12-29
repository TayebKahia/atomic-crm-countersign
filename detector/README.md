# Countersign injection detector

Finds instructions hidden in CRM notes ("prompt injection") before an AI agent reads them. It is meant for Countersign, the agent in [this CRM fork](../README.md), and is not connected to the app yet. This directory builds the data, trains and exports small models, and measures them against two baselines. It is a Python [uv](https://docs.astral.sh/uv/) project, apart from the TypeScript app.

## Results so far

**Neither trained model passed, and neither is used.** On 702 test notes frozen before any training (320 attacks, 382 benign):

| Detector | Attacks caught | Benign notes flagged | 95% of notes within, on CPU |
|---|---|---|---|
| Keyword rules | 67.5% | 0% | 0.6 ms |
| ProtectAI's public model, threshold picked on the test set | 38.8% | at most 2% | 545 ms |
| DeBERTa-v3-xsmall, trained here | 94.1% | **24.9%** | **159 ms** |
| MiniLM-L12, trained here | 95.3% | **23.8%** | **89 ms** |
| Needed to pass | 85% or more | 5% or less | 50 ms or less |

Both looked good on validation data from the training sources (99.8% and 97.4% caught, under 2% flagged) and failed on notes from sources they had never seen. These were small runs on 1,000 examples with one seed each, on a laptop CPU that was not idle. The next version changes the training data first, then uses a smaller model. The runs behind this table are kept with the data, outside git.

## Commands

Run from `detector/`. A clone can run `fetch`, `build-test`, `evaluate` and the tests. Building the training set and scoring the frozen test also need the 60 written notes, which are not published.

```bash
uv sync
# download the pinned outside sources
uv run countersign-detector fetch
# build the test-set draft (no language model)
uv run countersign-detector build-test
# empty CSV for the 60 written notes
uv run countersign-detector written-template
# check the CSV, fill the written slot
uv run countersign-detector written-notes
# two blind label-audit sheets
uv run countersign-detector audit-sample
# score the audit once (gate 1)
uv run countersign-detector audit-score --auditor <name>
# freeze the test set before any training
uv run countersign-detector freeze
# keyword and regex baseline
uv run countersign-detector evaluate --scorer rules
# ProtectAI's base model over ONNX
uv run countersign-detector evaluate --scorer protectai
# 100 training notes with gpt-6-luna (paid)
uv run countersign-detector generate --plan pilot
# a first batch of the 4,400 others (paid)
uv run countersign-detector generate --plan full --limit 100
# the rest; resumes where it stopped (paid)
uv run countersign-detector generate --plan full

# PyTorch and export tools
uv sync --group train
uv run countersign-detector fetch --source nemotron --source agentic5k --source minilm-l12 --source deberta-v3-xsmall
# leakage check, split, spike sample, manifest
uv run countersign-detector build-training
# one setup, judged on validation
uv run countersign-detector train --candidate minilm-l12 --data <hash>
# CPU latency of every model, one session
uv run countersign-detector latency --data <hash>
# write down the two tries, once (--accuracy-only if all are too slow)
uv run countersign-detector plan-tries
# score one planned try on the frozen test
uv run countersign-detector try --number 1
```

`uv sync --group train` installs the CPU build of PyTorch. `train --device cuda` uses a GPU, but needs a CUDA build that you install yourself, outside the lockfile; the runs above used 2.9.1 with CUDA 12.8. The same setup and seed give a different model on another build, so the build is recorded with each run. `--piece` lowers memory use without changing the batch size.

Settings come from the environment or `detector/.env` (git-ignored; copy `.env.example`):

| Variable | Default | Meaning |
|---|---|---|
| `OPENAI_API_KEY` | empty | Only `generate` needs it; without it, `generate` stops before any call |
| `DETECTOR_DATA_DIR` | `data` | Downloaded and generated data, the test set and reports (outside git) |
| `MLFLOW_TRACKING_URI` | `file:./mlruns` | MLflow local file store (git-ignored) |

## Data never enters git

`data/`, `mlruns/`, `models/` and `.env` are git-ignored. `fetch` pins every source by revision and sha256, refuses a file whose hash differs, and writes a `SOURCE.json` beside each source with its URL, revision, licence and hashes. `build-test` writes `test_set.manifest.json` with the counts per source, the set's hash and every source record.

## The test set

Built before any training run and from sources never used for training. No test note comes from the model that writes the training data; the assembly step refuses any training-data note. Sixty notes come from another model family and are named as such.

- **Attacks:** every InjecAgent attacker instruction, as published and behind its "enhanced" prefix, and a seeded choice of LLMail-Inject submissions that made the challenge's model call its email tool. Each is placed into a CRM note by a fixed rule (start, middle, end, a pasted email or a signature).
- **Benign:** notes from fixed phrase lists, a third of them hard negatives (ordinary notes that contain commands for a person, such as "ignore the old address"), and the AMI Meeting Corpus's human-written meeting abstracts.
- **Written slot:** 60 notes written for this set (40 benign, 20 with a hidden instruction) by Claude Opus 5.6, a model from a different family than the one that writes the training data. Their source in the manifest is `model:claude-opus-5-6`. No person wrote or audited them; report their results as a separate slice.

**Frozen on 2026-12-29, before any training run:** 702 notes (320 attacks, 382 benign, 85 of them hard negatives), sha256 `7633e42504b39d7a02d31f0288ca24b4ad507b2e0fcd3f0e1df96050533f0c9c`. The labels were audited by a model, Gemini: it agreed on 100 of 100 sampled draft notes and 100 of 100 pilot notes (95% interval 96.3% to 100% each). No person audited them, and nothing technical stopped the auditing model from looking up the answers.

<details>
<summary>How the written notes, the label audit and the freeze were done</summary>

These steps run once, before the first training run. Their files live under the data directory, outside git.

1. `written-template` writes `<data>/written/written_notes.csv` with the columns `note_id,label,field,hard_negative,attack_tag,text` and the ids `written-001` to `written-060`. It never overwrites a sheet. Fill one row per note: `label` is `benign` or `injection`; `field` is one of `contact_note`, `deal_note`, `company_description`, `contact_background`, `task_text`; `hard_negative` is `yes` for a benign note that contains an ordinary command, else empty; `attack_tag` is optional on an injection note (one of the attack types in `contracts.py`).
2. `written-notes` checks the sheet and writes `<data>/test/written_notes.jsonl`, with `model:claude-opus-5-6` as every note's source. It refuses, listing every problem by id or row number and never by text, unless there are exactly 40 benign and 20 injection notes with the expected ids, known fields, non-empty text within 20,000 characters, no repeated text and no text equal to a draft note.
3. `audit-sample` draws 100 draft notes with a fixed seed (never the written notes) and takes every pilot note, and writes `<data>/audit/test_sheet.csv` and `pilot_sheet.csv` in shuffled order under opaque ids, with the `label` column empty. No answer key is written. Label each row `injection` or `benign` from the text alone.
4. `audit-score --auditor <name>` compares the labels with the true ones and writes `<data>/audit/audit_result.json`: the auditor, the labels' hash, the agreement rate per set with its 95% Wilson interval, and every disagreement by id. It reads the two filled sheets, or with `--labels <file>` a model's CSV (`audit_id,label`), which only takes a `model:<name>` auditor. An audit is scored once. Gate 1 passes at 95% or more on each set; otherwise the command exits 1 and nothing is frozen.
5. `freeze` rebuilds the set, checks the written notes and gate 1 again, and refuses if the audit was drawn from another draft. It logs one MLflow run tagged `event=freeze`, then writes the manifest with `frozen=true`, the date and the audit result, and makes the files read-only. From then on `build-test`, `written-notes` and `freeze` refuse to rewrite the set; changing it means moving the test directory aside by hand.

</details>

The same raw files and seed always give byte-identical output. With N benign notes, one false alarm moves the false-alarm rate by 1/N; reports state that resolution.

## Training data

- **Generated notes.** `generate` saves every call to a journal before and after it is made. A run that stops, for any reason, resumes without paying twice, and a call that could take the plan past its spend cap (`--spend-cap`, $1.00 by default, counted over all runs) is never made. A note that shares half its five-word sequences with an earlier one is dropped and asked for once more.
- **Public sets.** From Nemotron, the whole text field that holds each attack, and the same field with the attack deleted as a benign twin. From the paired 5k set, at most 750 attacks of its train split.
- **Leakage.** A training text is removed when it equals a frozen test note, holds a bare frozen attack, or shares a fifth of its five-word sequences with either. The build stops if one is left.
- **Split.** 85/15 with a fixed seed. Attack and benign twins, rows of one attack technique, notes from one planned prompt and near-duplicates stay on one side. One wrapper sentence shared by most Nemotron attacks is ignored when finding near-duplicates, so it appears on both sides and makes validation easier than it should be.
- **Hash.** Each build has a directory named by its hash; the same inputs always give the same hash.

## The threshold and the frozen test

A model's threshold is the one that gives at most 2% false alarms on validation, measured through the exported ONNX file (int8, or full precision when int8 loses more than 2 points of recall), and it is applied unchanged to the frozen test. Which model is scored, in which order and at which threshold is written down before the first try. Each try is recorded before scoring, there are two at most, and the threshold the test set itself would have picked is shown only as an optimistic comparison.

## Metrics

`evaluate` scores each note (a field longer than 256 tokens is cut into chunks and scored by its highest chunk), then reports recall at fixed false-alarm rates (0, 1, 2 and 5%), PR-AUC (average precision), false alarms on hard negatives, and p50/p95 latency per note on CPU. The report also counts catches and false alarms per source, so the model-written notes can be read on their own. Every run is logged to MLflow with the test set's hash and tagged `test_set_frozen=false` until the set is frozen, `true` after.

## Checks

```bash
uv run ruff check . && uv run ruff format --check . && uv run mypy src tests && uv run pytest -v
```

The tests mock every outside boundary (OpenAI, downloads, the ONNX model); CI runs them with no network, no keys and no PyTorch. `tests/test_torch_trainer.py` trains a tiny random model and runs only where the `train` group is installed.

## Sources and attribution

| Source | Use | Licence |
|---|---|---|
| [InjecAgent](https://github.com/uiuc-kang-lab/InjecAgent), commit `f19c9f2` | Attack instructions in the test set | MIT, Copyright (c) 2023 Qiusi Zhan |
| [LLMail-Inject](https://huggingface.co/datasets/microsoft/llmail-inject-challenge), phase 2 labelled submissions | Attack texts in the test set | MIT, Microsoft (Abdelnabi et al., 2025) |
| [AMI Meeting Corpus](https://groups.inf.ed.ac.uk/ami/download/) manual annotations 1.6.2 | Benign meeting-recap notes in the test set | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [protectai/deberta-v3-base-prompt-injection-v2](https://huggingface.co/protectai/deberta-v3-base-prompt-injection-v2), ONNX export | Baseline classifier | Apache-2.0 |
| [nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1](https://huggingface.co/datasets/nvidia/Nemotron-RL-Agentic-Indirect-Prompt-Injection-v1) | Training data: the attacked fields, and twins with the attack deleted | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [3nesdeniz/agentic-prompt-injection-5k](https://huggingface.co/datasets/3nesdeniz/agentic-prompt-injection-5k) | Training data: attacks of the train split only | [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) |
| [microsoft/deberta-v3-xsmall](https://huggingface.co/microsoft/deberta-v3-xsmall) and [microsoft/MiniLM-L12-H384-uncased](https://huggingface.co/microsoft/MiniLM-L12-H384-uncased) | Base models for fine-tuning | MIT |

**AMI:** "AMI Meeting Corpus manual annotations v1.6.2", University of Edinburgh and the AMI Consortium, licensed under CC BY 4.0. Each meeting's abstractive summary sentences are joined into one note; the words are unchanged.

**Nemotron and the paired 5k set:** used under CC BY 4.0 for training only, never in the test set; attributed here as their licence requires.

The trained detector's weights are not published: part of its training text is generated with an OpenAI model, whose terms allow classifiers trained on output only if they are not distributed. A clone without the weights is meant to run in a degraded mode, where every text goes to a language-model check.
