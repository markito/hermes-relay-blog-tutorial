# Trace and evaluate a Hermes agent with NVIDIA NeMo Relay

This repository is a reproducible companion tutorial for collecting a Hermes
Agent trajectory with NVIDIA NeMo Relay and turning trace observations into a
controlled A/B evaluation.

You will:

1. run one deterministic Hermes tool-use task;
2. export raw Agent Trajectory Observability Format (ATOF) events and a
   completed Agent Trajectory Interchange Format (ATIF) trajectory;
3. validate the result mechanically; and
4. reproduce a pinned before/after tool-performance benchmark.

Relay records what the agent did. It does not decide whether the task
succeeded or whether a change improved the agent. The examples therefore
combine Relay events with an exact output check, on-disk checks, and wall-clock
timing.

## Verified versions

The commands in the first half were verified on August 30, 2026 with:

- Hermes Agent 0.20.6 (upstream commit `4f225435`)
- NeMo Relay 0.7.2, installed as a Hermes runtime dependency
- Python 3.11.16 for Hermes and Python 3.13.3 for the helper scripts
- OpenAI model snapshot `gpt-5.4-mini-2026-03-17`
- macOS on Apple silicon

Hermes 0.20.6 owns Relay in its native runtime. Do **not** enable the removed
Hermes `observability/nemo_relay` plugin for the current one-shot tutorial.
Selecting `HERMES_NEMO_RELAY_PLUGINS_TOML` activates the Relay configuration.
The historical A/B revisions predate that cutover and are called out
separately.

## Prerequisites

- macOS or Linux on a platform for which NeMo Relay publishes a native wheel
- Python 3.11 or newer for this repository's helper scripts
- `curl` and Git
- Hermes Agent 0.20.6 or newer
- either an OpenAI API key or an NVIDIA API key with access to the selected
  model

Install Hermes if necessary:

```bash
curl -fsSL https://hermes-agent.nousresearch.com/install.sh | bash
hash -r
hermes --version
python3 --version
```

The exact commands require Hermes 0.20.6 or newer. Hermes 0.19.x used a
different Relay plugin lifecycle and does not support every guardrail used
below.

Run all remaining commands from this repository's root unless a step says
otherwise:

```bash
git clone https://github.com/markito/hermes-relay-blog-tutorial.git
cd hermes-relay-blog-tutorial
export TUTORIAL_ROOT="$PWD"
```

## 1. Create an isolated Hermes profile

Use a disposable profile so the tutorial does not alter your normal Hermes
configuration:

```bash
export HERMES_HOME=/tmp/hermes-relay-eval-home
mkdir -p "$HERMES_HOME"
```

`HERMES_HOME` isolates Hermes configuration and state. It does not sandbox the
directory where the agent executes tools. The included sample project is
intentionally disposable.

## 2. Select one inference provider

The tutorial works with either endpoint. Keep credentials in the environment;
do not write them to `config.yaml`, `plugins.toml`, or the repository.

### Option A: OpenAI

Use a dated model snapshot when you want the most reproducible comparison:

```bash
export OPENAI_API_KEY="<your OpenAI API key>"
export PROVIDER=openai-api
export MODEL=gpt-5.4-mini-2026-03-17
export MODEL_BASE_URL=https://api.openai.com/v1
```

Test the credential, route, and model independently of Hermes and Relay:

```bash
test -n "${OPENAI_API_KEY:-}" || {
  echo "OPENAI_API_KEY is not set"
  exit 1
}

curl --fail-with-body --show-error --max-time 45 \
  "$MODEL_BASE_URL/responses" \
  -H "Authorization: Bearer $OPENAI_API_KEY" \
  -H "Content-Type: application/json" \
  -d "$(printf \
    '{"model":"%s","input":"Reply exactly READY","max_output_tokens":16}' \
    "$MODEL")" \
  | python3 -c '
import json, sys
d = json.load(sys.stdin)
print(next(
    part["text"]
    for item in d["output"] if item.get("type") == "message"
    for part in item["content"] if part.get("type") == "output_text"
))'
```

The command must print `READY`.

### Option B: NVIDIA API Catalog

```bash
export NVIDIA_API_KEY="<your NVIDIA API key>"
export PROVIDER=nvidia
export MODEL=nvidia/nemotron-3-super-120b-a12b
export MODEL_BASE_URL=https://integrate.api.nvidia.com/v1
```

Test the endpoint before involving Hermes:

```bash
test -n "${NVIDIA_API_KEY:-}" || {
  echo "NVIDIA_API_KEY is not set"
  exit 1
}

curl --fail-with-body --show-error --max-time 45 \
  "$MODEL_BASE_URL/chat/completions" \
  -H "Authorization: Bearer $NVIDIA_API_KEY" \
  -H "Content-Type: application/json" \
  -d "$(printf \
    '{"model":"%s","messages":[{"role":"user",'\
'"content":"Reply exactly READY"}],"max_tokens":16}' \
    "$MODEL")" \
  | python3 -c '
import json, sys
print(json.load(sys.stdin)["choices"][0]["message"]["content"])
'
```

An HTTP 401 or 403 points to the credential or model entitlement. An HTTP 404
usually points to the base URL or model ID. A timeout is an endpoint or network
problem; Relay cannot make a provider respond.

## 3. Configure Hermes and Relay

Write only non-secret provider settings to the isolated profile:

```bash
hermes config set model.provider "$PROVIDER"
hermes config set model.default "$MODEL"
hermes config set model.base_url "$MODEL_BASE_URL"
hermes config set auxiliary.title_generation.enabled false
```

The last setting avoids an auxiliary title-generation request, keeping the
trace focused on the task.

Render a Relay configuration with absolute output paths and the selected model
ID:

```bash
python3 scripts/render_relay_config.py \
  --output "$HERMES_HOME/plugins.toml" \
  --output-directory "$HERMES_HOME" \
  --model-name "$MODEL"

export HERMES_NEMO_RELAY_PLUGINS_TOML="$HERMES_HOME/plugins.toml"
```

The generated configuration:

- writes ATOF JSONL to `$HERMES_HOME/atof/run.jsonl`;
- writes completed ATIF trajectories to `$HERMES_HOME/atif/`;
- uses `mode = "overwrite"` so one tutorial run produces one unambiguous ATOF
  stream; and
- disables optional full LLM payload capture.

The renderer uses observability config version 3 because Hermes 0.20.6 pins
NeMo Relay to the 0.7 release line. Relay 0.7 rejects the newer version 4
schema before creating exporters.

ATOF and ATIF can still contain tool arguments, tool results, paths, model
output, and other application data. Inspect the capture policy and resulting
files before using Relay with private source code, credentials, or user data.

The renderer is preferable to a checked-in static `plugins.toml`: a static
file can silently write to the wrong profile or stamp the wrong provider model
into ATIF metadata.

## 4. Run the deterministic task

The program always prints `VALUE=42`. The prompt asks for one exact command so
the task measures agent tool use rather than open-ended repository discovery.

```bash
cd "$TUTORIAL_ROOT/sample-project"

QUERY='Run exactly `python3 sample.py` in the current directory.'
QUERY="$QUERY Reply with only the exact output line."

RUN_OUTPUT="$(hermes chat \
  --oneshot \
  --provider "$PROVIDER" \
  --model "$MODEL" \
  --toolsets terminal \
  --query "$QUERY" \
  --max-turns 4 \
  --run-budget 120 \
  --accept-hooks \
  --quiet)"

printf '%s\n' "$RUN_OUTPUT"
printf '%s\n' "$RUN_OUTPUT" | grep -q '^VALUE=42$'

cd "$TUTORIAL_ROOT"
```

`grep` is the mechanical success check. The command exits nonzero if Hermes
does not return the expected line. `--max-turns` bounds model/tool iterations;
`--run-budget` bounds wall time, including a stale provider request.

## 5. Validate and summarize the trace

Confirm Relay wrote valid output:

```bash
test -s "$HERMES_HOME/atof/run.jsonl"
head -n 1 "$HERMES_HOME/atof/run.jsonl" | python3 -m json.tool
test -n "$(find "$HERMES_HOME/atif" -name 'trajectory-*.json' -print -quit)"
```

Summarize the ATOF stream:

```bash
python3 scripts/summarize_atof.py "$HERMES_HOME/atof/run.jsonl"
```

The summarizer reports ATOF versions, completed LLM scopes, tool calls, tool
failures, tool-end OpenTelemetry statuses, common lifecycle shapes, and scope
correlation fields. A tool scope can close successfully while its result
contains a blocked command or nonzero exit code, so the script checks both the
scope status and result payload.

Our verified OpenAI run returned `VALUE=42` and produced:

```text
events: 65
ATOF version 0.1: 65
completed LLM scopes: 2
tool calls: 1
tool errors: 0
```

Exact event and chunk counts vary by provider, model, and Hermes version. The
portable assertions are the exact task result, at least one completed LLM
scope, at least one tool call, and a completed ATIF file.

## 6. Read the trajectory

ATOF represents nested work with lifecycle events:

- `kind`, `category`, and `scope_category` identify the event and its start or
  end phase;
- `name` identifies the Hermes, provider, or tool operation;
- `uuid` and `parent_uuid` form the scope tree;
- `metadata.tool_call_id` correlates tool start/end activity;
- `metadata["otel.status_code"]` describes scope completion; and
- `data` contains the captured payload allowed by the privacy configuration.

ATIF is the completed trajectory assembled from that event stream. Verify that
its agent metadata names the model you selected:

```bash
python3 - "$HERMES_HOME/atif" "$MODEL" <<'PY'
import json
from pathlib import Path
import sys

directory = Path(sys.argv[1])
expected = sys.argv[2]
path = max(directory.glob("trajectory-*.json"), key=lambda item: item.stat().st_mtime)
trajectory = json.loads(path.read_text(encoding="utf-8"))
actual = trajectory["agent"]["model_name"]
print(f"{path.name}: {actual}")
raise SystemExit(0 if actual == expected else 1)
PY
```

## 7. From one trace to an A/B evaluation

A trace is diagnostic evidence, not a benchmark by itself. To evaluate a
change, hold constant the model snapshot, provider, tasks, prompts,
repetitions, profile, success checks, and timeout. Change only the Hermes
source revision.

A practical optimization loop is:

1. collect representative ATOF traces with full-payload settings appropriate
   for the data policy;
2. use the scope tree and tool-call IDs to find repeated errors, retries,
   oversized results, or unnecessary model turns;
3. turn one observed behavior into a deterministic fixture and mechanical
   success check;
4. make one narrow tool, prompt, or agent-runtime change; and
5. compare task success and trace-derived efficiency across pinned revisions.

The public
[`hermes-toolperf-evals`](https://github.com/NousResearch/hermes-toolperf-evals)
repository contains nine error-inducing cases and the ATOF-scored harness used
for the August 2026 core-toolset comparison.

### Inspect the archived comparison without API calls

```bash
git clone https://github.com/NousResearch/hermes-toolperf-evals.git
cd hermes-toolperf-evals
export TOOLPERF_REPO="$PWD"

test -x "$TOOLPERF_REPO/abeval/run_all.sh"
bash -n "$TOOLPERF_REPO/abeval/run_all.sh"
sed -n '1,220p' "$TOOLPERF_REPO/results/2026-08-06_rerun/report.txt"
tar tzf "$TOOLPERF_REPO/results/2026-08-06_rerun/atof-traces.tgz" | head
```

The canonical August 6 rerun contains 27 observations per arm and model:

| Model | Arm | Success | LLM calls | Tool calls | Result KB | Mean wall |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Claude Sonnet 4.5 | baseline | 89% | 2.9 | 2.2 | 17 | 16s |
| Claude Sonnet 4.5 | fixes | 85% | 2.8 | 2.1 | 17 | 22s |
| Qwen3 Coder 30B | baseline | 70% | 3.8 | 2.8 | 16 | 27s |
| Qwen3 Coder 30B | fixes | 81% | 4.9 | 3.9 | 33 | 42s |

Those results show why success and efficiency must be read together. Several
fixes let the weaker model recover and succeed by spending more turns. At only
three repetitions per cell, a one-run success difference is not strong
statistical evidence.

The trace archive can reproduce trace-derived metrics. Some success checks
also inspect files in the original run sandbox; those sandboxes are not in the
archive, so `report.txt` remains the canonical success readout.

### Re-run the comparison with a pinned OpenAI model

Return to the tool-performance repository root. The historical harness loads
two Hermes trees by changing `PYTHONPATH`. The exact revisions are:

- baseline: `5b4d20b524c641a3c7a708a5dc8696a4c6a28588`
- fixes: `f01c193be4aa034874ab2204c74d20e4e4360259`

Create detached worktrees from the Hermes clone made by the standard
installer:

```bash
export HERMES_SOURCE="$HOME/.hermes/hermes-agent"
export BASELINE_TREE=/tmp/hermes-toolperf-baseline
export FIXES_TREE=/tmp/hermes-toolperf-fixes

git -C "$HERMES_SOURCE" fetch origin \
  5b4d20b524c641a3c7a708a5dc8696a4c6a28588 \
  f01c193be4aa034874ab2204c74d20e4e4360259

git -C "$HERMES_SOURCE" worktree add --detach \
  "$BASELINE_TREE" 5b4d20b524c641a3c7a708a5dc8696a4c6a28588
git -C "$HERMES_SOURCE" worktree add --detach \
  "$FIXES_TREE" f01c193be4aa034874ab2204c74d20e4e4360259

git -C "$BASELINE_TREE" rev-parse HEAD
git -C "$FIXES_TREE" rev-parse HEAD
```

If a worktree path exists, verify and reuse it instead of running `worktree
add` again.

Configure an isolated evaluation profile. Keep `OPENAI_API_KEY` exported from
step 2; do not put it in the profile:

```bash
export PYTHON="$HERMES_SOURCE/venv/bin/python3"
test -x "$PYTHON"

export MODEL=gpt-5.4-mini-2026-03-17
export ABEVAL_ROOT=/tmp/abeval-openai-gpt54mini-20260317-timeout5
export ABEVAL_HOME=/tmp/hermes-toolperf-openai-home
mkdir -p "$ABEVAL_HOME"

unset HERMES_NEMO_RELAY_PLUGINS_TOML

HERMES_HOME="$ABEVAL_HOME" hermes config set model.provider openai-api
HERMES_HOME="$ABEVAL_HOME" hermes config set model.default "$MODEL"
HERMES_HOME="$ABEVAL_HOME" hermes config set \
  model.base_url https://api.openai.com/v1
HERMES_HOME="$ABEVAL_HOME" hermes config set \
  auxiliary.title_generation.enabled false
HERMES_HOME="$ABEVAL_HOME" hermes config set approvals.timeout 5

PYTHONPATH="$BASELINE_TREE" HERMES_HOME="$ABEVAL_HOME" \
  "$PYTHON" -m hermes_cli.main plugins enable observability/nemo_relay
```

This plugin command is intentionally limited to the two pinned historical
revisions. Their harness sets per-run `HERMES_NEMO_RELAY_ATOF_*` variables;
current Hermes ignores those legacy exporter variables.

The five-second approval timeout is also an experimental control. Two trap
tasks intentionally propose commands that require approval. Without a user in
the one-shot harness, the historical default can wait 300 seconds before
returning the denial to the agent. Use the same value in both arms and record
it with the results.

Smoke-test one case per arm:

```bash
"$PYTHON" "$TOOLPERF_REPO/abeval/ab_eval.py" run \
  --arm baseline --model "$MODEL" --reps 1 \
  --pythonpath "$BASELINE_TREE" --only err_python_env

"$PYTHON" "$TOOLPERF_REPO/abeval/ab_eval.py" run \
  --arm fixes --model "$MODEL" --reps 1 \
  --pythonpath "$FIXES_TREE" --only err_python_env

"$PYTHON" "$TOOLPERF_REPO/abeval/ab_eval.py" report --models "$MODEL"
```

Then run the full 54-observation comparison:

```bash
"$TOOLPERF_REPO/abeval/run_all.sh" \
  "$BASELINE_TREE" "$FIXES_TREE" 3 "$MODEL"
```

The count is `2 arms × 9 tasks × 3 repetitions = 54`. Completed run IDs are
skipped, so the launcher is resume-safe. Each run has a 600-second timeout and
hosted inference can consume meaningful time and API quota.

### Verified OpenAI result

The full command above was run on August 30, 2026 with the documented model
snapshot and five-second approval timeout. All 54 observations wrote metadata
and ATOF traces:

| Arm | n | Success | LLM calls | Tool calls | Result KB | Mean wall |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 27 | 78% | 3.8 | 3.6 | 21 | 14s |
| Fixes | 27 | 85% | 3.6 | 3.2 | 14 | 13s |

The fixes arm recovered from all three blocked inline-script attempts, while
the baseline recovered once. Both arms still missed hidden-directory search
matches, and each had one failed large-output repetition. Read the complete
[report and failure audit](results/2026-08-30_openai_gpt54mini/README.md)
before using the aggregate numbers in a blog post.

When interpreting the output:

- use exact model snapshots and full Git SHAs;
- inspect every sub-100% cell and any provider/startup failure;
- treat `n=3` as an exploratory regression signal, not a confidence claim;
- compare task success before celebrating lower latency or fewer calls; and
- retain `meta.jsonl`, ATOF files, prompts, fixtures, and environment details.

## Troubleshooting

### No ATOF file appears

Check all three conditions:

```bash
hermes --version
test -f "$HERMES_NEMO_RELAY_PLUGINS_TOML"
python3 -c 'import sys, tomllib; tomllib.load(open(sys.argv[1], "rb"))' \
  "$HERMES_NEMO_RELAY_PLUGINS_TOML"
```

Do not use `--safe-mode`; it disables custom plugin configuration. On current
Hermes, do not run `hermes plugins enable observability/nemo_relay`.

### Hermes reaches the turn limit without `VALUE=42`

Use the exact prompt in step 4. An open-ended request such as “inspect the
project and follow the README” gives the model freedom to explore unrelated
files and can turn a one-command task into many calls. Summarize the resulting
trace to see whether the failure was a provider stall, blocked tool call, or
agent behavior.

### The ATOF file exists but ATIF is missing

ATIF is written when the top-level agent scope closes and subscribers flush.
Let the one-shot command exit normally. If it was interrupted, rerun it and
check `$HERMES_HOME/logs/agent.log` for Relay configuration errors.

### A provider request hangs

Repeat the direct endpoint test from step 2. If it fails, fix the provider
path first. Retain `--run-budget 120` so a stale request cannot hold the
tutorial indefinitely.

## Run repository checks

These checks use synthetic events and do not need Hermes or an API key:

```bash
python3 -m unittest discover -s tests -v
python3 -m py_compile \
  sample-project/sample.py \
  scripts/render_relay_config.py \
  scripts/summarize_atof.py
```

## References

- [NVIDIA NeMo Relay overview](https://docs.nvidia.com/nemo/relay/about-nemo-relay/overview)
- [NeMo Relay observability configuration](https://docs.nvidia.com/nemo/relay/configure-plugins/observability/configuration)
- [ATOF core specification](https://docs.nvidia.com/nemo/relay/latest/reference/atof-event-format)
- [Hermes Agent](https://github.com/NousResearch/hermes-agent)
- [Hermes tool-performance evaluation harness](https://github.com/NousResearch/hermes-toolperf-evals)
- [OpenAI API authentication](https://developers.openai.com/api/reference/overview#authentication)
