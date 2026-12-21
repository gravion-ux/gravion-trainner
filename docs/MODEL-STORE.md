# The Gravion local model store

The model store is where local models live. It is deliberately **outside every
Gravion repository**: the weights, the manifests and the notice that credits
the weights are all local files. Nothing in this repository contains a model,
a provider name, an endpoint or a credential.

The store answers four questions, and every answer is a measurement:

1. **What is installed?** — `models --action list`
2. **Is it intact?** — `models --action verify`
3. **Can this machine host it?** — `models --action capacity`
4. **How well does it answer, and what should be tried next?** — `benchmark`

## Layout

```
<store root>/
  <slot name>/
    manifest.json      the description of the slot
    <weight files>     the weights themselves
```

The store root is the `--store` flag, or the `GRAVION_MODEL_STORE` environment
variable, or `~/.gravion/models` when neither is given.

## The manifest

`manifest.json` is a small JSON document. It is written by `register_slot`, and
it is read back by `load_manifest`, which rejects anything that does not match
this contract.

| Field | Requirement |
|---|---|
| `slot` | Name of the slot; letters, digits, dots, dashes and underscores |
| `display_name` | Optional human-readable name |
| `format` | `gguf` or `safetensors` |
| `parameter_count` | Number of parameters in the model, as a non-negative integer |
| `quantization` | Optional quantization label, for example `Q4_K_M` |
| `context_length` | Context window in tokens, as a non-negative integer |
| `files` | Non-empty list of `{name, bytes, sha256}`; `name` is a plain file name |
| `server` | The command that serves the slot, as a list of strings |
| `attribution` | Path of the NOTICE file that credits the weights |

### Server placeholders

The `server` list is the command line that serves the slot. Four placeholders
are filled in when the server starts:

| Placeholder | Becomes |
|---|---|
| `{model}` | The path of the first weight file |
| `{weights_dir}` | The slot directory |
| `{host}` | The loopback address the server binds to |
| `{port}` | The port the server listens on |

Because the command lives in the manifest and not in the source, the runtime
that serves a given model is a local choice. This repository never names it.

### Attribution

`attribution` points at a NOTICE file kept next to the weights and outside the
repository. The manifest records where the credit is; the notice itself is not
committed. Keeping provenance out of the repository keeps the weights' origin
attributable without putting a third party's name in the source tree.

## Registering weights

```bash
python3 -m gravion_trainner.cli models --action register \
  --slot primary \
  --weights-dir /path/to/weights \
  --parameter-count 30000000000 \
  --quantization Q4_K_M \
  --context-length 8192 \
  --server serve --server --model --server {model} \
  --attribution /path/to/NOTICE.txt
```

Registering reads the size and SHA-256 of every weight file. It never loads a
model into memory, so a 30-billion-parameter model costs a hash pass rather
than 30 billion parameters of RAM.

If `--store` is given, the weights must already be inside that store. Adding
`--copy` copies them in first. The copy is explicit on purpose: a large model
should never be duplicated by accident.

## Checking what a machine can host

`models --action capacity` compares the weight bytes against the machine's own
readings and returns a verdict:

| Verdict | Meaning |
|---|---|
| `fits_graphics_memory` | The weights fit in the graphics memory |
| `fits_memory` | The weights fit in the installed memory |
| `fits_memory_now` | The weights fit in the memory that is free right now |
| `too_large_for_this_machine` | The weights do not fit here |
| `missing` | The weight files are not on disk |

The report also lists the reasons, so "too large" always comes with the
numbers behind it. A model that does not fit is reported as such and is never
forced onto the machine.

The graphics-memory reading comes from the operating system's own inventory of
display adapters, so it needs no device tool and names no vendor. Two details
are worth knowing:

- The reading can lag behind a change of hardware, so it is cached for thirty
  seconds.
- On some systems that inventory counts graphics memory in 32 bits, so an
  adapter with more than 4 GB is reported at that ceiling. The answer then
  errs low. If you know the real number, state it:

  ```bash
  export GRAVION_VRAM_TOTAL_BYTES=6442450944   # total graphics memory
  export GRAVION_VRAM_FREE_BYTES=4294967296    # free graphics memory
  ```

  The stated numbers are used as they are given. A machine that reports
  nothing at all reports zero rather than a guess, and the capacity verdict
  falls back to system memory.

## Benchmarking and ranking the next methods

```bash
python3 -m gravion_trainner.cli benchmark \
  --dataset data/sample.jsonl --slot primary \
  --store ~/.gravion/models --output reports/benchmark.json
```

The benchmark starts the server the manifest names, asks every case in the
dataset and records the coverage score, the latency percentiles, the throughput
and the number of failures. From those numbers it ranks the next improvement
methods — seed expansion when cases score zero, prompt repair when cases miss
part of the expected answer, context and quantization reviews when answers are
slow — always in the same order for the same run, so two runs can be compared.

With `--baseline`, the candidate report is compared against a baseline report
and the candidate is accepted only when its measured score is strictly higher
than the baseline and clears `--min-gain` (0 by default). A candidate that
merely holds the baseline score is rejected: it would put the same model back
under a new name. The decision is written into the report as `gate`.

## Installing and verifying weights on a GitHub runner

[`.github/workflows/weights.yml`](../.github/workflows/weights.yml) installs a
configured weight bundle on a runner, verifies it, measures its capacity and
uploads the reports as an artifact. The bundle URL and its expected digest are
read from repository variables, so the download address is never committed
either. The point of the workflow is that the weights are fetched, checked and
measured where the hardware is, and never have to sit on a laptop.

## Safety rules

- Plain HTTP is accepted only on the loopback interface; a remote endpoint must use HTTPS.
- Redirects are never followed, so a credential is never forwarded to a redirected address.
- The trainer starts a local server as a child process and always stops it again, including after a failure.
- No weight file is ever loaded into the trainer process, and no weight file is ever written into the repository.

## What this does not do

It does not download weights, judge a model's reasoning, or decide that a
model is good enough to ship. It measures, compares and proposes; the decision
to promote a model stays with a human reading the numbers.
