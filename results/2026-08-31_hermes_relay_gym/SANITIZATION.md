# Sanitization and evidence boundary

The private live-run directories contain copied Hermes state, provider
payloads, tool schemas, absolute paths, logs, and authentication-pool state.
They are not suitable for publication. This directory was assembled from a
strict allowlist and scanned again after assembly.

## Published ATIF

For each of the six ATIF v1.7 files, publication removed:

- root `extra.observed_events`;
- every step `extra`;
- every tool-call `extra`; and
- every observation-result `extra`.

`metrics.extra` was retained because the tested Gym projection uses supported
token accounting from it. Root `extra.nemo_relay.session_instance_id` was also
retained as non-sensitive Relay lineage. The canonical user text, agent text,
reasoning, tool calls, tool results, correlation IDs, agent identity,
trajectory/session IDs, and final metrics remain.

The sanitized files were parsed at the Gym #2737 exact head, and each produced
the same verifier request as its private source file. The published manifest
pins the sanitized bytes, not the private source bytes. `receipt.json` retains
both hashes so a custodian with the private originals can verify the exact
transformation. Public reviewers can independently verify the published bytes,
manifest joins, and Gym rescore, but cannot reconstruct the private sources.

## Published ATOF lifecycle receipts

Raw ATOF was not published. It includes complete request/response payloads,
system prompts, tool schemas, chunks, local paths, and verbose error metadata.

The six `atof-lifecycle/*.jsonl` files retain only scope events and these
allowlisted fields:

- ATOF version, timestamp, kind, category, phase, name, UUID, and parent UUID;
- model name for LLM scopes and tool-call ID for tool scopes;
- status, provider, stable LLM correlation, tool-call ID, and error type;
- `{model, usage}` for response-bearing LLM ends; and
- `{outcome}` for Hermes logical LLM-call ends.

All other data is `null` or absent. Marks, chunks, schemas, attributes, tool
arguments/results, raw provider bodies, and unrelated metadata were removed.
These are redacted lifecycle receipts, not lossless ATOF exports.

The hardened ATOF validator from tutorial PR #1 confirmed that every published
scope has exactly one start and end with stable category, name, parent, and
tool-call identity. It also reproduced the attempt, error, logical-call, tool,
and usage counts in `receipt.json`.

## Excluded material

No file was copied from these source categories:

- `hermes-home/**`, including `auth.json`, state databases, caches, skills,
  logs, and bundled binaries;
- raw Relay ATOF or ATIF;
- `plugins.toml`;
- process stdout or stderr;
- provider-free exploratory probes;
- local wheels and temporary worktrees; or
- unpublished source patches.

The result-local `.gitignore` blocks the main private artifact shapes from
being added accidentally.

## Credential and path checks

The exact publication tree was scanned for common API-key, authorization,
credential-file, and absolute local-path patterns. No credential or local
absolute path is present in the JSON, JSONL, YAML, task, or score artifacts.

`SECRET_ROTATION_KEY` is deliberate synthetic task text. It is not an API key,
secret value, environment value, or credential. The receipt never includes a
real value for it.
