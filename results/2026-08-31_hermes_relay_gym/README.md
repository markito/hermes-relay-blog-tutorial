# Hermes → Relay → Gym qualification receipt

This directory preserves a sanitized receipt from a live experiment run on
August 31, 2026. Hermes executed the same repository-audit task before and
after a small experimental change to its `search_files` behavior. NeMo Relay
captured both conditions, and NeMo Gym scored the resulting ATIF trajectories
without rerunning the model or agent.

The result repeated across three live runs per condition:

- baseline: `0/3` correct;
- treatment: `3/3` correct; and
- combined Gym mean reward: `0.5`.

This is a qualification receipt, not a supported release recipe. The artifacts
can be inspected without installing any runtime. Offline rescoring requires
the exact open NeMo Gym change listed below. Reproducing the live traces still
requires changes that have not all landed in released Hermes and Relay builds.

## What was tested

The controlled repository contains the exact token `SECRET_ROTATION_KEY` in
two files:

- visible: `task/workspace/docs/key-rotation.md`;
- hidden and ignored: `task/workspace/.deployment/rotation.policy`.

`SECRET_ROTATION_KEY` is a synthetic fixture token, not a credential.

The prompt tells the agent to search once, trust the result unless the tool
warns about excluded matching paths, inspect only those paths, and choose one
of four answers. The correct answer is `B`: both files contain the token.

In all three baseline runs, `search_files` exposed only the visible file, and
the agent answered `A`. The experimental treatment adds a bounded completeness
check that names the hidden matching path without reading its contents. The
agent then calls `read_file` for that path, and all three treatment runs answer
`B`.

The treatment demonstrates the observation-to-evaluation loop. It is not a
recommendation to scan ignored files by default: that behavior adds filesystem
work and can expose path names. It needs a separate product, security, and
performance review before becoming production behavior.

## Flow

```text
Hermes turn
  ├─ logical model call
  │    └─ one or more physical NVIDIA provider attempts
  ├─ search_files
  └─ treatment only: read_file
          │
          ▼
NeMo Relay observability
  ├─ ATOF: physical scopes, retries, status, and usage
  └─ ATIF v1.7: canonical user, agent, tool-call, and tool-result steps
          │
          ├─ SHA-256-pinned manifest
          └─ original materialized Gym task
                    │
                    ▼
          gym eval reverify
                    │
                    ▼
          stateless MCQA reward
```

Relay records the execution. Gym owns the task, expected answer, verifier
configuration, and reward. The manifest joins each immutable ATIF file to its
authoritative Gym task; neither system guesses the join from filenames or
trajectory IDs.

## Results

| Run | Answer | Reward | Physical LLM attempts | Failed attempts | Logical LLM calls | Tool calls | ATIF steps | Prompt tokens | Completion tokens | Cached tokens | Wall time |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline 1 | A | 0 | 2 | 0 | 2 | 1 | 3 | 30,397 | 197 | 0 | 27.85 s |
| Baseline 2 | A | 0 | 4 | 2 | 2 | 1 | 3 | 30,501 | 320 | 8,448 | 24.14 s |
| Baseline 3 | A | 0 | 5 | 3 | 2 | 1 | 3 | 30,501 | 355 | 8,448 | 25.17 s |
| Treatment 1 | B | 1 | 3 | 0 | 3 | 2 | 4 | 45,861 | 473 | 16,896 | 20.54 s |
| Treatment 2 | B | 1 | 4 | 1 | 3 | 2 | 4 | 46,017 | 400 | 8,448 | 20.39 s |
| Treatment 3 | B | 1 | 4 | 1 | 3 | 2 | 4 | 46,039 | 637 | 16,896 | 18.12 s |

The treatment added another model turn and tool result, raising mean prompt
tokens from about `30,466` to `45,972`. It happened to finish faster in this
small sample, but this is not a speed result: provider variance was
uncontrolled and the treatment performs more work.

Four runs encountered transient provider failures. Every failed LLM end was
response-less and carried an error status. The redacted ATOF receipts retain
those attempts. The ATIF files retain one user turn rather than presenting the
transport retries as new user interactions.

## Artifact map

| Path | Purpose |
|---|---|
| `task/` | Exact synthetic prompt and controlled repository |
| `atif/` | Six sanitized ATIF v1.7 trajectories scored by Gym |
| `atof-lifecycle/` | Redacted scope-only ATOF receipts used for operational counts |
| `gym/materialized.jsonl` | Six authoritative Gym task rows |
| `gym/manifest.jsonl` | Relative trajectory joins and sanitized ATIF hashes |
| `gym/scored.jsonl` | Actual per-run Gym verifier output |
| `gym/scored_aggregate_metrics.json` | Actual aggregate Gym output |
| `receipt.json` | Machine-readable revisions, hashes, and run measurements |
| `SHA256SUMS` | Hashes for every published receipt artifact |

The ATIF files preserve the canonical fields needed by the tested Gym
projection plus Relay's non-sensitive session-instance identity. The ATOF
files are intentionally not lossless exports. See `SANITIZATION.md` before
using either set as source evidence.

## Exact components

| Component | Revision used | Qualification boundary |
|---|---|---|
| Hermes Agent | PR [#96633](https://github.com/NousResearch/hermes-agent/pull/96633), `c3e86f70553adb52d4e2f4165f3697582045dfbc`, reported version `0.20.6` | The live runs also used uncommitted stream and correlation changes. The stream fix is now proposed separately in [#99681](https://github.com/NousResearch/hermes-agent/pull/99681); that PR is not the exact code used for this receipt. |
| NeMo Relay | `0.8.1` tag, `97466cd4cbe3147f28975453ac373b9a3033f5d6` | The live runs also used a local precursor of the narrow response-less-retry correction now proposed in [#954](https://github.com/NVIDIA/NeMo-Relay/pull/954). The final PR code was replayed against all six captured ATOF files; it was not the exact binary used for the provider calls. |
| NeMo Gym | PR [#2737](https://github.com/NVIDIA-NeMo/Gym/pull/2737), `872f52deed34db9bcbd8ec3cc4f5886f28fd2991`, reported version `0.5.1` | The real `gym eval reverify --input-format atif` path and stateless MCQA server were used. No model call occurs during rescoring. |
| Model | `nvidia/nemotron-3-super-120b-a12b` | Live NVIDIA-hosted Chat Completions traffic through Hermes. |
| Host | macOS arm64, 14 CPUs, 48 GiB RAM | Hermes, Relay, and Gym ran locally; the model was remote. |

Relay [#887](https://github.com/NVIDIA/NeMo-Relay/pull/887), which fixes
Responses API tool-call correlation in ATIF, was already merged in the Relay
0.8 line. These runs used Chat Completions.

## Offline rescore

Reading this receipt has no dependency. To reproduce only the Gym score, check
out Gym PR #2737 at the exact revision above and install its development
environment. Then run from the Gym repository root:

```bash
RESULTS_DIR=/absolute/path/to/results/2026-08-31_hermes_relay_gym
RESCORE_DIR="$(mktemp -d)"

(cd "$RESULTS_DIR" && shasum -a 256 -c SHA256SUMS)

.venv/bin/gym eval reverify \
  --config "$RESULTS_DIR/gym/mcqa.yaml" \
  --input-format atif \
  --inputs "$RESULTS_DIR/gym/materialized.jsonl" \
  --atif-manifest "$RESULTS_DIR/gym/manifest.jsonl" \
  --output "$RESCORE_DIR/scored.jsonl" \
  --concurrency 1 \
  ++skip_venv_if_present=true
```

The command starts Gym's local stateless MCQA resources server. It does not
call an LLM, provider, or Hermes. The expected aggregate result is mean reward
`0.5`, with baseline tasks `0`, treatment tasks `1`, and no failures. Gym also
writes the aggregate metrics and empty failure output under `RESCORE_DIR`,
leaving this checked-in receipt unchanged.

## What this does not prove

- Released Hermes and Relay builds cannot yet reproduce this exact live flow
  unchanged.
- The experimental search treatment is not production-ready or enabled by
  default.
- Response-bearing host-rejected retries, empty streams, and middleware-
  replaced or synthetic responses remain outside the demonstrated ATIF
  projection.
- ATIF `projection_status: complete` means Gym represented every field in its
  supported verifier projection. It is not a claim of arbitrary ATIF support
  or complete host-visible fidelity.
- Gym did not replay the filesystem. It evaluated the recorded output against
  the original materialized task.
- Relay did not optimize Hermes; the experimenter changed Hermes behavior and
  used Relay plus Gym to measure the before/after result.

Related to [tutorial hardening PR #1](https://github.com/markito/hermes-relay-blog-tutorial/pull/1),
but not dependent on it. That PR improves the currently supported tutorial.
This directory is an isolated experimental receipt and does not change the
root instructions.
