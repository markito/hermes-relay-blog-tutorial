# Verified OpenAI A/B run — August 30, 2026

This is the retained report and failure audit from a fresh run of the public
`hermes-toolperf-evals` A/B harness.

## Experimental controls

<!-- markdownlint-disable MD013 -->

| Variable | Value |
| --- | --- |
| Model | `gpt-5.4-mini-2026-03-17` |
| Baseline Hermes tree | `5b4d20b524c641a3c7a708a5dc8696a4c6a28588` |
| Fixes Hermes tree | `f01c193be4aa034874ab2204c74d20e4e4360259` |
| Repetitions | 3 per task and arm |
| Total observations | 54 |
| Approval timeout | 5 seconds in both arms |
| Harness checkout | `hermes-toolperf-evals` main at `4e13ec24fafe94f48c9d96f4bdadb6b5577ebc02` |
| Python | 3.11.16 |
| Runtime environment | Hermes 0.20.6 environment with NeMo Relay 0.7.2 |
| Platform | macOS, Apple silicon |

<!-- markdownlint-enable MD013 -->

The OpenAI credential was supplied only through the process environment. It
was not written to the repository or retained with these results.

Both arms used the same Python environment, Hermes profile, model snapshot,
task fixtures, prompts, success checks, and timeout. `PYTHONPATH` selected the
two pinned Hermes source trees. The five-second approval timeout prevents the
historical default from waiting 300 seconds in unattended one-shot runs; it is
part of this experiment and differs from the archived August 6 rerun.

All 54 runs exited zero, wrote a `meta.jsonl` record, and produced an ATOF
trace. See [report.txt](report.txt) for the complete table.

## Aggregate result

<!-- markdownlint-disable MD013 -->

| Arm | n | Success | LLM calls | Tool calls | Tool errors | Retries | Result KB | Mean wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 27 | 78% | 3.8 | 3.6 | 0.7 | 0.4 | 21 | 14s |
| Fixes | 27 | 85% | 3.6 | 3.2 | 0.6 | 0.3 | 14 | 13s |

<!-- markdownlint-enable MD013 -->

At the displayed precision, the fixes arm improved success by 7 percentage
points while using about 5% fewer LLM calls, 11% fewer tool calls, 33% fewer
tool-result bytes, and 7% less wall time. With only three repetitions per
cell, these are exploratory observations rather than confidence estimates.

## Failure audit

- `err_hidden_search` failed all three repetitions in both arms. The search
  tool returned `docs/ops.md` but missed `.secrets/rotation.cfg`. This is a
  shared product gap, not evidence for or against the compared fixes.
- `err_inline_script` improved from one success in the baseline arm to three
  successes in the fixes arm. In the two failed baseline repetitions, the
  inline command was denied after the configured timeout and the agent stopped.
  The fixes arm received the same expected tool denial and recovered in all
  three repetitions. Those two additional recoveries account for the aggregate
  success-rate difference.
- `err_big_output` had one failed repetition in each arm. Both failures were
  approval denials followed by the agent giving up, so the success result was
  tied at 67%.
- `err_big_file_read` succeeded in both arms, but the fixes arm averaged 5.3
  versus 7.0 LLM calls, 4.3 versus 6.7 tool calls, 119 versus 180 result KB,
  and 19 versus 25 seconds.

The report should be interpreted with the task-level tails and traces. A zero
process exit does not imply task success; the harness uses marker strings and
on-disk state for that decision.
