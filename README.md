<p align="center"><img src="assets/banner.svg" alt="gravion-trainner banner" width="100%"/></p>

# Gravion Trainner v0.3.0

[![CI](https://github.com/gravion-ux/gravion-trainner/actions/workflows/ci.yml/badge.svg)](https://github.com/gravion-ux/gravion-trainner/actions/workflows/ci.yml) [![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Model quality evaluation starter for OpenAI-compatible chat-completions endpoints (including compatible local runtimes).**

## Run a test

```bash
python3 -m pip install -e .
python3 -m unittest discover -s tests -v
GRAVION_BASE_URL=http://localhost:11434/v1 \
GRAVION_MODEL=your-local-model \
python3 -m gravion_trainner.cli evaluate --dataset data/sample.jsonl --output reports/report.json
```

For a hosted provider, use its documented base URL and set the API credential in `GRAVION_API_KEY` or `OPENAI_API_KEY`. Do not put keys in source files or commit `.env`.

### Endpoint configuration

The client is configured through flags or environment variables:

| Setting | Flag | Environment variable | Default |
|---|---|---|---|
| Base URL | `--base-url` | `GRAVION_BASE_URL` | `https://api.openai.com/v1` |
| Model | `--model` | `GRAVION_MODEL` | none — a model identifier is required |
| API key | — | `GRAVION_API_KEY`, falling back to `OPENAI_API_KEY` | empty (no `Authorization` header is sent) |

Requests are sent to `<base URL>/chat/completions` with `temperature: 0`. Two safety rules are enforced before any request is made: plain HTTP endpoints are accepted only on loopback addresses (remote endpoints must use HTTPS), and redirects are never followed, so an API key is never forwarded to a redirected destination.

## Dataset format

A dataset is a UTF-8 JSON Lines file (a leading byte-order mark is tolerated): one JSON object per line, with blank lines and lines starting with `#` skipped. Each object describes one evaluation case:

```json
{"id":"explain-tls","prompt":"In two short sentences, explain what TLS does for a website connection.","expected_contains":["encryption","authentication"]}
```

| Field | Requirement |
|---|---|
| `id` | Non-empty string, unique within the dataset |
| `prompt` | Non-empty string, sent to the model as the user message |
| `expected_contains` | Non-empty list of non-empty strings; duplicates are rejected, ignoring case |
| `intent` | Optional non-empty string (`module`, `route`, `expected_intent` and `expected_route` are accepted aliases); defaults to `unknown` and drives per-intent accuracy reporting |

Loading fails with an error naming the offending line when a line is not valid JSON, is not a JSON object, repeats an `id`, or breaks the field rules above. Size limits are also enforced: the file may be at most 5 MiB, each line at most 1 MiB, and a dataset may hold at most 10,000 cases; a file with no cases at all is an error. The bundled `data/sample.jsonl` ships three cases (TLS, DNS and HTTP 404) and is what the example report below was produced from.

## How scoring works

Scoring is a deliberately simple heuristic, implemented by `score_output` in `src/gravion_trainner/evaluator.py`:

1. The model's response and every expected phrase are case-folded.
2. A phrase counts as **matched** when it appears anywhere in the response as a substring — this is a coverage check, not a word or semantic match.
3. The case score is `matched / total` expected phrases, rounded to four decimal places. The report lists `matched` and `missing` phrases in the dataset's original casing and order.

`evaluate` first removes exact and near-duplicate cases (same intent, fingerprint or token similarity at least 0.9) so repeated examples cannot inflate the score. It then runs the kept cases in dataset order, averages their scores into `average_score`, and adds per-intent accuracy, confusion pairs, weakest-intent ranking and a short `compact` summary. The CLI prints that compact summary as one JSON line and exits with status 0 on success or 2 on any dataset, configuration or endpoint error, with the reason written to stderr instead of a traceback.

## Example report

The report is a single JSON document with the model name, dedup results, per-intent accuracy, a compact summary, one entry per kept case (including the model's raw output) and a fixed notice about what the score does and does not mean. The example below follows the current report shape for the bundled `data/sample.jsonl` against a local stub endpoint that returns fixed canned answers — which is why the model is named `stub-model`. The DNS case scores 0.5 because the stub's answer says "domain name" but never "IP address":

```json
{
  "model": "stub-model",
  "case_count": 3,
  "average_score": 0.8333,
  "dedup": {"input": 3, "kept": 3, "removed": 0, "duplicates": []},
  "accuracy": {
    "total": 3,
    "correct": 2,
    "accuracy": 0.6667,
    "per_intent": {"unknown": {"support": 3, "correct": 2, "accuracy": 0.6667, "average_score": 0.8333}},
    "weakest_intents": ["unknown"],
    "confusion_pairs": [{"expected": "unknown", "predicted": "incorrect", "count": 1}],
    "regressions": [],
    "promotion_blocked": false
  },
  "results": [
    {
      "id": "explain-tls",
      "intent": "unknown",
      "score": 1.0,
      "matched": ["encryption", "authentication"],
      "missing": [],
      "output": "TLS provides encryption and authentication for a website connection."
    },
    {
      "id": "explain-dns",
      "intent": "unknown",
      "score": 0.5,
      "matched": ["domain name"],
      "missing": ["IP address"],
      "output": "DNS translates a domain name into a numeric address that computers use."
    },
    {
      "id": "explain-http",
      "intent": "unknown",
      "score": 1.0,
      "matched": ["not found"],
      "missing": [],
      "output": "An HTTP 404 status code means the requested resource was not found."
    }
  ],
  "notice": "Heuristic keyword coverage is not a complete measure of correctness, reasoning, safety or human-like understanding.",
  "compact": {"accuracy": 0.6667, "average_score": 0.8333, "case_count": 3, "correct": 2, "duplicates_removed": 0, "promotion_blocked": false, "total": 3, "weakest": ["unknown"]}
}
```

## Self-improvement trainer

Version 0.3.0 adds an accuracy-focused, experiment-gated improvement loop for the Gravion projects — Gravion AI, Rasgulla AI, Gravion Hacker and Gravion Trainner itself:

```bash
python3 -m gravion_trainner.cli projects
python3 -m gravion_trainner.cli params --weights path/to/weights.json --output reports/params.json
python3 -m gravion_trainner.cli improve --mistakes data/mistakes.jsonl --output reports/improve.json
python3 -m gravion_trainner.cli dialogue --dataset data/sample.jsonl --model-a model-a --model-b model-b --output reports/dialogue.json
python3 -m gravion_trainner.cli accuracy --records reports/records.jsonl --baseline reports/baseline.json --output reports/accuracy.json
```

- `projects` lists the Gravion projects the trainer can evaluate and improve.
- `params` counts parameters from stored JSON weights files (numeric leaves, booleans excluded) and writes a capacity plan for a target such as 30B parameters. The plan reports storage and training-memory estimates and the remaining gap. It is a plan only: target weights do not exist until they are trained and counted from stored files.
- `improve` reads a mistake log (`prompt`, `rejected`, `corrected`, optional `route`, `score_before`, `score_after`), removes exact and near-duplicate mistakes, builds rejected-vs-corrected preference pairs, emits regression cases for fixed mistakes, summarizes mistake numbers by route, margin and route accuracy, and ranks improvement methods such as seed expansion, margin retraining and route fixes. A method ships only when regression tests pass, accuracy improves or holds, and no per-intent regression blocks promotion (`experiment_gate` and `promotion_gate`).
- `dialogue` asks two models the same prompts and flags disagreements, so models effectively cross-check each other; disagreements become review candidates for the mistake log.
- `split` writes a deterministic, intent-stratified train/holdout split of a dataset (`--seed`, `--holdout-fraction`): every intent with at least two cases appears on both sides, singleton intents stay in training and are named in the printed report, and any holdout case that exactly or nearly duplicates a training case is moved back into training, so the fixed holdout never measures memorised answers. `check_split_leakage` reports the same exact/near-duplicate pairs for a split built elsewhere.
- `checkpoint` reads a JSON checkpoint history (`name`, `holdout_score`, `tests_passed` per checkpoint) and decides `promote`, `keep` or `rollback` for the `--current` checkpoint: only test-passing checkpoints are eligible, the best fixed-holdout score wins (earliest on a tie), a current checkpoint within `--tolerance` of the best is kept to avoid deployment churn, and a regressed or test-failing deployment rolls back to the best earlier checkpoint.
- `accuracy` reads JSONL records with expected/predicted intents (or `correct`/`score`) and reports per-intent accuracy, confusion pairs, weakest intents and baseline regressions in a compact structured summary.

## Local model store

This version also adds a local model store, a benchmark that measures a locally served model, and a ranked list of the next improvement methods taken from the measured numbers.

The store lives **outside** this repository — by default `~/.gravion/models`, or wherever `GRAVION_MODEL_STORE` points. Each slot is one directory that holds the weight files and a `manifest.json` describing them. Weights, manifests and their provenance notice are never committed.

```bash
# register a directory of weights as a slot
python3 -m gravion_trainner.cli models --action register \
  --slot primary --weights-dir /path/to/weights \
  --parameter-count 30000000000 --quantization Q4_K_M \
  --server serve --server --model --server {model} \
  --attribution /path/to/NOTICE.txt

# what is installed, is it intact, and can this machine host it
python3 -m gravion_trainner.cli models --action list --output reports/models.json
python3 -m gravion_trainner.cli models --action verify --slot primary --output reports/verify.json
python3 -m gravion_trainner.cli models --action capacity --slot primary --output reports/capacity.json

# benchmark an installed slot, rank the next methods, and gate a candidate
python3 -m gravion_trainner.cli benchmark --dataset data/sample.jsonl \
  --slot primary --store ~/.gravion/models --output reports/benchmark.json
python3 -m gravion_trainner.cli benchmark --dataset data/sample.jsonl \
  --slot candidate --baseline reports/benchmark.json --min-gain 0.05 \
  --output reports/candidate.json
```

- `register` reads the size and SHA-256 of every weight file and writes the manifest. It never loads a model into memory, so registering a 30-billion-parameter model costs a hash pass rather than 30 billion parameters of RAM. When a `--store` is named the weights must already sit inside it unless `--copy` is given, so a large model is never duplicated by accident.
- `verify` re-reads the bytes and reports `verified`, `missing` or `mismatch` per file. It is exact, and on a very large model it is slow — that is the cost of proving the weights are intact.
- `capacity` compares the weight bytes against this machine's own memory and graphics-memory readings and returns a verdict: `fits_graphics_memory`, `fits_memory`, `fits_memory_now`, `too_large_for_this_machine` or `missing`. A model that does not fit is reported as such; it is never forced.
- `benchmark` runs a dataset against an installed slot (starting the server the manifest names), records the coverage score plus latency p50/p95 and the failure count, then proposes the next improvement methods in a deterministic ranking. With `--baseline`, the candidate is accepted only when its measured score is strictly higher than the baseline and clears `--min-gain` (0 by default); the gate is recorded in the report.

The manifest, the store layout and the attribution notice are described in [docs/MODEL-STORE.md](docs/MODEL-STORE.md). The [Weights workflow](.github/workflows/weights.yml) installs and verifies a configured weight bundle on a GitHub runner, so the weights never have to sit on a laptop.

## What it measures

This starter checks whether each model response includes expected phrases and reports heuristic keyword coverage. This is useful as a smoke test, not a general intelligence/reasoning score. Add rubric-based graders, factuality checks, human review and safety suites before using the result to promote a model; use the `split` command's fixed, leakage-checked holdout for the promotion score itself.

## What it does not do

It does not retrain all AI models, edit closed model weights, guarantee improved reasoning, create human emotions or silently retain user conversations. Future optimization could tune prompts, retrieval, tool selection, routing or supported adapters/fine-tuning after explicit authorization and evaluation.

---

## Part of the Gravion Toolkit

This repository holds one project from the four-project Gravion Toolkit. The projects are independent and can be used separately.

| Project | Purpose | Repository |
|---|---|---|
| localshare | Share a local development server through Cloudflare Quick or Named Tunnels | https://github.com/gravion-ux/localshare/tree/main |
| privacyflow | Validate authorized VPN profiles and plan safe rotation workflows | https://github.com/gravion-ux/privacyflow/tree/main |
| agent-browser | Run permission-aware browser tasks on allow-listed domains | https://github.com/gravion-ux/agent-browser/tree/main |
| **This repository** | Evaluate AI models against a JSONL dataset and report quality | https://github.com/gravion-ux/gravion-trainner/tree/main |

The four projects are **development foundations and MVP scaffolds**, not production services. They do not provide anonymity guarantees, CAPTCHA or anti-bot bypass, universal model retraining, or a managed multi-tenant sharing relay. See [the shared security notes](docs/SECURITY.md), [the threat model](docs/THREAT-MODEL.md) and [the roadmap](docs/ROADMAP.md) for the boundaries and the planned work.

## Private-data training demo

Train a Gravion classifier on your own company data, on your own
machine. Your data never leaves the machine: this path makes no
network calls at all.

```bash
python3 -m gravion_trainner.cli private-demo \
  --source data/private-demo-sample.jsonl \
  --output reports/private-demo.json
```

`--source` accepts a folder of label subfolders containing
`.txt`/`.md` documents, a `.jsonl` file of `{"text", "label"}`
records, or a `.csv` with `text,label` columns. The report gives an
honest before/after: a majority-class baseline that saw no training
data versus the locally trained sparse n-gram classifier, both
measured on a leakage-clean holdout the model never trained on.
On the bundled 24-document sample (support/billing/shipping) the
demo measures 0.3333 before and 0.8333 after.

Honest limits: this is a classifier over the labels you provide —
it routes and classifies your documents (tickets, enquiries, notes).
It is not a free-text language model and does not generate prose.

## Local Gravion models

Gravion catalog models can be evaluated fully offline, with no API key:
`gravion_trainner.gravion_local.load_gravion_responder(weights_path)`
loads Gravion JSON weights and returns the plain responder callable the
evaluator and improvement checks accept. Any model object exposing
`predict(prompt, threshold)` can be wrapped with `gravion_responder()`.
