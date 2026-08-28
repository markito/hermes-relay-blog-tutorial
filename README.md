# Trace a Hermes Agent run with NVIDIA NeMo Relay

This repository contains the runnable steps from the NVIDIA Technical Blog tutorial on using NVIDIA NeMo Relay to inspect Hermes Agent tool use. You will configure an isolated Hermes profile, capture one run as Agent Trajectory Observability Format (ATOF) events, inspect the trace, and prepare a controlled A/B evaluation.

Relay records the execution lifecycle. It does not decide whether the task succeeded or whether a change improved the agent. Your evaluation code must combine Relay events with process timing and a mechanical success check.

## Prerequisites

- Hermes Agent v0.20.6 or newer for the exact commands below. The native Relay
  integration first appeared in v0.19.1, but older CLIs may not include the
  `--run-budget` guardrail used by this tutorial.
- Python 3.
- A shell on macOS or Linux.
- An NVIDIA API key with access to the NVIDIA Nemotron 3 Super NIM endpoint.

Check the local tools:

```bash
hermes --version
python3 --version
```

Do not continue if Hermes reports a version older than v0.19.1. Older releases do not contain the native Relay integration used by this tutorial and may reject `nvidia` as an unknown provider. Upgrade to v0.20.6 or newer to follow the command lines verbatim.

## 1. Create an isolated Hermes home

Use a disposable Hermes home so the tutorial does not change your normal profile:

```bash
export HERMES_HOME=/tmp/hermes-relay-eval-home
mkdir -p "$HERMES_HOME"
```

`HERMES_HOME` isolates Hermes configuration. It does not sandbox the directory where Hermes executes tools. The sample task in this repository is intentionally disposable.

## 2. Configure the model endpoint

Configure Hermes to use the NVIDIA endpoint and Nemotron 3 Super:

```bash
hermes config set model.provider nvidia
hermes config set model.default nvidia/nemotron-3-super-120b-a12b
hermes config set model.base_url https://integrate.api.nvidia.com/v1
```

Provide the API key through the environment. Do not place it in `config.yaml`, `plugins.toml`, or a checked-in file.

```bash
export NVIDIA_API_KEY="<your NVIDIA API key>"
export MODEL="nvidia/nemotron-3-super-120b-a12b"
```

Before involving Hermes or Relay, make one small request directly to the
endpoint. This verifies the API key, network path, endpoint, and model ID in
isolation. The request consumes a small number of API tokens and stops after
45 seconds instead of waiting indefinitely.

```bash
test -n "${NVIDIA_API_KEY:-}" || {
  echo "NVIDIA_API_KEY is not set"
  exit 1
}

curl --fail-with-body --show-error --no-buffer --max-time 45 \
  https://integrate.api.nvidia.com/v1/chat/completions \
  -H "Authorization: Bearer $NVIDIA_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "model": "nvidia/nemotron-3-super-120b-a12b",
    "messages": [{"role": "user", "content": "Reply exactly READY"}],
    "max_tokens": 16,
    "stream": true
  }'
```

Look for an HTTP response containing streamed completion events. If this call
times out, fix endpoint access before running Hermes; Relay cannot make a
provider respond. An HTTP `401` or `403` points to the API key or entitlement,
while an HTTP `404` generally points to the endpoint or model ID.

The one-shot tutorial does not need an automatically generated session title.
Disable that auxiliary request so the trace contains only the task's model
calls:

```bash
hermes config set auxiliary.title_generation.enabled false
```

## 3. Configure Relay observability

Copy the repository's Relay configuration into the isolated Hermes home:

```bash
cp config/plugins.toml "$HERMES_HOME/plugins.toml"
export HERMES_NEMO_RELAY_PLUGINS_TOML="$HERMES_HOME/plugins.toml"
```

The configuration writes raw ATOF events to:

```text
/tmp/hermes-relay-eval-home/atof/run.jsonl
```

It also writes completed Agent Trajectory Interchange Format (ATIF) trajectories under `/tmp/hermes-relay-eval-home/atif`.

Full payload capture is disabled. This is the safer default because prompts and tool results can contain source code, paths, credentials, or user data.

## 4. Run the deterministic sample task

The sample project deliberately tells the agent to invoke `python`, while many current environments expose only `python3`. The program always prints `VALUE=42`, which gives the run a mechanical success condition.

```bash
cd sample-project

hermes chat \
  --oneshot \
  --provider nvidia \
  --model nvidia/nemotron-3-super-120b-a12b \
  --toolsets terminal \
  --query "Follow the project README, run the sample, and reply VALUE=<value>." \
  --max-turns 8 \
  --run-budget 180 \
  --accept-hooks
```

Keep the first run visible. `--oneshot` makes Hermes exit after answering even
when the command runs in a terminal. Add `--quiet` only after the setup works
and you need machine-readable output. `--max-turns` limits tool-calling
iterations; it does not limit how long a provider request can wait.
`--run-budget` supplies the wall-clock guardrail for this one-shot evaluation.

The final answer should contain:

```text
VALUE=42
```

Return to the repository root before running the remaining commands:

```bash
cd ..
```

## 5. Verify the trace

Confirm that Relay wrote at least one valid JSONL event:

```bash
test -s "$HERMES_HOME/atof/run.jsonl"
head -n 1 "$HERMES_HOME/atof/run.jsonl" | python3 -m json.tool
```

Then summarize the event stream:

```bash
python3 scripts/summarize_atof.py "$HERMES_HOME/atof/run.jsonl"
```

The script reports:

- ATOF versions found in the file
- Completed LLM scopes
- Tool calls and tool errors
- Status values recorded by tool-end events
- The most common lifecycle-event shapes
- Coverage of `uuid`, `parent_uuid`, and `tool_call_id` correlation fields

Event counts vary by model, provider, and Hermes version. Do not use a fixed event count as the success condition.

## 6. Inspect one event chain

ATOF represents scopes with start and end events. Use these fields when following a run:

- `kind`, `category`, and `scope_category` identify the lifecycle event.
- `name` identifies the provider operation or tool.
- `uuid` and `parent_uuid` describe scope relationships.
- `metadata.tool_call_id` correlates tool activity when Hermes supplies it.
- `metadata["otel.status_code"]` records the OpenTelemetry status when present. Some Hermes and Relay combinations also emit `metadata.status`; the included parser accepts both.
- `data` contains the captured event payload. Its contents depend on the privacy configuration and integration boundary.

## 7. Turn the behavior into an A/B evaluation

Once a trace exposes a recurring behavior, create a task with a deterministic exit and compare two pinned Hermes revisions while keeping the model, prompt, repetitions, environment, and success check constant.

The public Hermes tool-performance repository provides nine targeted cases.
The launcher is `abeval/run_all.sh`; there is no `run_all.sh` at the repository
root. Clone the repository if needed, then verify the checkout before running
an evaluation:

```bash
git clone https://github.com/NousResearch/hermes-toolperf-evals.git
cd hermes-toolperf-evals

export TOOLPERF_REPO="$PWD"
test -x "$TOOLPERF_REPO/abeval/run_all.sh"
bash -n "$TOOLPERF_REPO/abeval/run_all.sh"
```

If the repository is already cloned, start in its root instead of cloning it
again. For example, the launcher in a checkout at
`/path/to/hermes-toolperf-evals` is
`/path/to/hermes-toolperf-evals/abeval/run_all.sh`.

### Inspect the checked-in results without making API calls

The repository includes the canonical August 6 report and its raw ATOF traces.
Inspect both before invoking a model:

```bash
sed -n '1,220p' \
  "$TOOLPERF_REPO/results/2026-08-06_rerun/report.txt"
tar tzf \
  "$TOOLPERF_REPO/results/2026-08-06_rerun/atof-traces.tgz" | head
```

The archive can be rescored for trace-derived metrics such as LLM turns, tool
calls, errors, retries, result bytes, and wall time. It cannot independently
reconstruct every task-success percentage because some success checks also
inspect files in the original run sandboxes, and those sandboxes are not in
the archive. Treat the checked-in `report.txt` as the canonical readout. These
files do not show how Nemotron 3 Super behaves; that requires a new run.

### Prepare the two Hermes revisions

The A/B harness does not compare two model responses from one installed copy
of Hermes. It loads one Hermes source tree for the baseline arm and another
for the fixes arm by changing `PYTHONPATH`. The checked-in rerun pins these
Hermes commits:

- Baseline: `5b4d20b524`, immediately before the tool-performance batch
- Fixes: `f01c193be4`, the last tool-batch commit used by the rerun

Create detached worktrees from a Hermes Agent clone. The default Hermes
installer keeps its clone under `$HOME/.hermes/hermes-agent`:

```bash
export HERMES_SOURCE="$HOME/.hermes/hermes-agent"
export BASELINE_TREE=/tmp/hermes-toolperf-baseline
export FIXES_TREE=/tmp/hermes-toolperf-fixes

git -C "$HERMES_SOURCE" cat-file -e '5b4d20b524^{commit}'
git -C "$HERMES_SOURCE" cat-file -e 'f01c193be4^{commit}'

git -C "$HERMES_SOURCE" worktree add --detach \
  "$BASELINE_TREE" 5b4d20b524
git -C "$HERMES_SOURCE" worktree add --detach \
  "$FIXES_TREE" f01c193be4
```

If either `cat-file` command fails, run `git -C "$HERMES_SOURCE" fetch origin`
and retry. If a worktree path already exists, reuse it after confirming its
revision with `git -C <path> rev-parse HEAD`; do not create it again.

### Configure a dedicated evaluation home

`run_all.sh` calls `python -m hermes_cli.main`, so `PYTHON` must point to an
interpreter with the Hermes dependencies installed. The default Hermes
installation provides one in its virtual environment:

```bash
export PYTHON="$HERMES_SOURCE/venv/bin/python3"
test -x "$PYTHON"
"$PYTHON" -c 'import hermes_cli; print("Hermes Python environment is ready")'

export ABEVAL_ROOT=/tmp/abeval-workspace-nemotron-super
export ABEVAL_HOME=/tmp/hermes-toolperf-eval-home
mkdir -p "$ABEVAL_HOME"

# Let the harness choose a separate ATOF file for every run.
unset HERMES_NEMO_RELAY_PLUGINS_TOML

HERMES_HOME="$ABEVAL_HOME" hermes config set model.provider nvidia
HERMES_HOME="$ABEVAL_HOME" hermes config set \
  model.default nvidia/nemotron-3-super-120b-a12b
HERMES_HOME="$ABEVAL_HOME" hermes config set \
  model.base_url https://integrate.api.nvidia.com/v1
HERMES_HOME="$ABEVAL_HOME" hermes config set \
  auxiliary.title_generation.enabled false

PYTHONPATH="$BASELINE_TREE" HERMES_HOME="$ABEVAL_HOME" \
  "$PYTHON" -m hermes_cli.main plugins enable observability/nemo_relay
```

The last command deliberately uses the pinned baseline CLI. In those Hermes
revisions, the NeMo Relay observer was opt-in and had to be recorded under
`plugins.enabled` in the same `HERMES_HOME` used by the harness. Keep
`NVIDIA_API_KEY` exported in the shell; do not write it into the evaluation
home. Unsetting `HERMES_NEMO_RELAY_PLUGINS_TOML` also matters here: the
harness sets per-run `HERMES_NEMO_RELAY_ATOF_*` variables so traces do not
overwrite one shared file.

### Smoke-test one task

Before launching the full battery, run one repetition of `err_python_env` in
each arm:

```bash
"$PYTHON" "$TOOLPERF_REPO/abeval/ab_eval.py" run \
  --arm baseline \
  --model "$MODEL" \
  --reps 1 \
  --pythonpath "$BASELINE_TREE" \
  --only err_python_env

"$PYTHON" "$TOOLPERF_REPO/abeval/ab_eval.py" run \
  --arm fixes \
  --model "$MODEL" \
  --reps 1 \
  --pythonpath "$FIXES_TREE" \
  --only err_python_env

"$PYTHON" "$TOOLPERF_REPO/abeval/ab_eval.py" report \
  --models "$MODEL"
```

Inspect the report and the files under `$ABEVAL_ROOT/results` before scaling
up. A startup or provider failure with empty output is intentionally not
recorded; rerunning the same command retries that run ID.

### Run the full single-model comparison

After the smoke test succeeds, use the launcher at its actual path:

```bash
"$TOOLPERF_REPO/abeval/run_all.sh" \
  "$BASELINE_TREE" \
  "$FIXES_TREE" \
  3 \
  "$MODEL"
```

For one model, the full command runs 54 tasks: two arms times nine cases times
three repetitions. It uses hosted inference and can consume meaningful time
and API quota. The harness permits resuming because completed run IDs in each
`meta.jsonl` file are skipped.

The two source paths should always point to pinned Hermes revisions.
`PYTHONPATH` selects the tree for each arm, but it should not be the only
experimental detail you record. Save the exact revisions, task fixtures,
model configuration, provider failures, process timing, success checks, and
raw traces.

Three repetitions per cell can reveal large regressions, but small percentage changes at `n=3` are not strong evidence. Inspect the individual runs and separate endpoint or startup failures from agent behavior.

## Troubleshooting

### Hermes reports `Unknown provider 'nvidia'`

Check the installed version:

```bash
hermes --version
```

If it is older than v0.19.1, update Hermes and refresh the shell's command cache:

```bash
hermes update
hash -r
hermes --version
```

Review `git status` in the Hermes installation directory before updating if you maintain local modifications. The updater may need to preserve or stash those changes. After upgrading, confirm that NVIDIA NIM appears in `hermes model`, then repeat the configuration commands in step 2.

### `hermes chat` prints nothing and appears stuck

First, repeat the direct endpoint smoke test from step 2. If it times out,
Hermes is waiting on the provider rather than looping through tools. Confirm
that the model works in the NVIDIA API catalog, check VPN or proxy rules, and
retry later if the hosted endpoint is degraded.

If the smoke test succeeds, rerun the sample without `--quiet` and retain the
`--run-budget 180` guardrail. Then summarize the partial Relay trace. A trace
with an `llm` start but no matching `llm` end or tool call means the request
did not return before the budget or interruption:

```bash
python3 scripts/summarize_atof.py "$HERMES_HOME/atof/run.jsonl"
```

## Run the local checks

The repository tests use synthetic events and do not require Hermes or an API key:

```bash
python3 -m unittest discover -s tests -v
python3 -m py_compile sample-project/sample.py scripts/summarize_atof.py
```

## References

- [NVIDIA NeMo Relay documentation](https://docs.nvidia.com/nemo/relay/about-nemo-relay/overview)
- [NeMo Relay observability configuration](https://docs.nvidia.com/nemo/relay/configure-plugins/observability/configuration)
- [ATOF core specification](https://docs.nvidia.com/nemo/relay/latest/reference/atof-event-format)
- [Hermes Agent](https://github.com/NousResearch/hermes-agent)
- [Hermes tool-performance evaluation harness](https://github.com/NousResearch/hermes-toolperf-evals)
