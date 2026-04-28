# PULSE Student Support AI Agent — Code

This repository contains the two required programs for the FSE 560 final
project:

1. **`model.py`** — the AI model program: a TF-IDF + Multilayer Perceptron
   intent classifier over PULSE student support queries.
2. **`aggregator.py`** — the AI aggregator program (with UI): combines the
   trained MLP, a TF-IDF retriever over a curated FAQ knowledge base, and
   intent-specific response templates with an automatic escalation rule
   layer. Includes a Gradio chat UI.

`data_loader.py` is a shared utility that loads a labeled CSV (auto-detecting
common column names) or, if no CSV is supplied, generates a realistic
synthetic dataset so the full pipeline is runnable end-to-end.

## Quickstart

```bash
# 1. Install dependencies
pip install torch scikit-learn pandas numpy joblib matplotlib gradio

# 2. Train the AI model (synthetic data) — produces model_artifacts/
python model.py

# 2b. (Or) train on your own labeled CSV
python model.py --csv path/to/labeled_support_data.csv

# 3. Launch the AI aggregator UI
python aggregator.py

# 4. Compare aggregator vs. MLP-only on the held-out test set
python aggregator.py --eval
```

## Expected CSV schema

Any of these column names is auto-detected:

| Role  | Accepted column names                                   |
|-------|---------------------------------------------------------|
| Text  | `text`, `message`, `body`, `question`, `content`, `email_body`, `subject_body` |
| Label | `intent`, `label`, `category`, `class`, `intent_label`  |

Labels must come from this six-class taxonomy:
`Hiring Status`, `Missing Step`, `Canvas Training`, `Payroll Question`,
`General FAQ`, `Escalation Needed`.

## Outputs

After training, `code/model_artifacts/` contains:

* `mlp.pt` — trained PyTorch model weights
* `vectorizer.joblib` — fitted TF-IDF vectorizer
* `metrics.json` — full evaluation metrics
* `confusion_matrix.png` — confusion matrix figure

After running `aggregator.py --eval`, `comparison_metrics.json` is added.

## Data policy — what is and is not in this repository

**No real ASU PULSE student or staff data is committed to this repository.**
The PULSE student-support emails and the PULSE work-instruction documents
used to evaluate this system contain potentially identifiable information
about ASU employees, applicants, and student employees and are therefore
covered by FERPA and ASU's internal data-handling policies.

The `.gitignore` excludes:

* `emails_labeled.csv`, `emails_for_review.csv` — auto-labeled real email
  exports.
* Any `Gmail/` directory — raw email-thread `.txt` files.
* `PULSE Work Instr*/` — Word documents with internal PULSE policy.
* `model_artifacts/knowledge_base.json` — the retrieval corpus built from
  those Word documents.
* `model_artifacts/mlp.pt`, `model_artifacts/vectorizer.joblib` — trained
  weights and TF-IDF vocabulary that are downstream of the sensitive
  corpus and could leak tokens (e.g., names) if published.

A safe, schema-only `emails_labeled.sample.csv` is committed so anyone
cloning the repo can see the expected CSV format and run the pipeline end-
to-end on the synthetic dataset without ever needing real data.

If you are recreating this work in your own environment, supply your own
labeled CSV via `--csv` and your own knowledge-base source folder for
`ingest_docs.py`. The included `data_loader.py` will fall back to its
synthetic intent corpus if no CSV is provided, and `aggregator.py` will
fall back to a small built-in FAQ if `knowledge_base.json` is absent.
