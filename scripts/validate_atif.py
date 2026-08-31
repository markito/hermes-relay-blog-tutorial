#!/usr/bin/env python3
"""Validate the bounded ATIF contract exercised by this tutorial."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

Trajectory = dict[str, Any]


def select_trajectory(path: Path) -> Path:
    if path.is_file():
        return path
    if not path.is_dir():
        raise ValueError(f"{path}: expected an ATIF file or directory")

    candidates = sorted(path.glob("trajectory-*.json"))
    if len(candidates) != 1:
        raise ValueError(
            f"{path}: expected exactly one trajectory-*.json file, "
            f"found {len(candidates)}"
        )
    return candidates[0]


def load_trajectory(path: Path) -> Trajectory:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path}: invalid JSON: {exc.msg}") from exc
    if not isinstance(value, dict):
        raise TypeError(f"{path}: expected a JSON object")
    return value


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_trajectory(
    trajectory: Trajectory,
    *,
    expected_model: str,
    expected_output: str,
    expected_query: str | None = None,
    require_tool: bool = False,
) -> dict[str, int]:
    errors: list[str] = []

    if trajectory.get("schema_version") != "ATIF-v1.7":
        errors.append(
            "schema_version must be exactly 'ATIF-v1.7', found "
            f"{trajectory.get('schema_version')!r}"
        )
    for field in ("session_id", "trajectory_id"):
        if not _nonempty_string(trajectory.get(field)):
            errors.append(f"{field} must be a non-empty string")

    agent = trajectory.get("agent")
    if not isinstance(agent, dict):
        errors.append("agent must be an object")
    elif agent.get("model_name") != expected_model:
        errors.append(
            f"agent.model_name is {agent.get('model_name')!r}; "
            f"expected {expected_model!r}"
        )

    steps = trajectory.get("steps")
    if not isinstance(steps, list) or not steps:
        errors.append("steps must be a non-empty array")
        steps = []

    step_ids: list[int] = []
    user_messages: list[str] = []
    call_ids: dict[str, int] = {}
    result_ids: dict[str, int] = {}

    for index, step in enumerate(steps, start=1):
        if not isinstance(step, dict):
            errors.append(f"step {index} must be an object")
            continue

        step_id = step.get("step_id")
        if not isinstance(step_id, int) or isinstance(step_id, bool):
            errors.append(f"step {index}: step_id must be an integer")
        else:
            step_ids.append(step_id)

        if step.get("source") == "user" and isinstance(step.get("message"), str):
            user_messages.append(step["message"])

        tool_calls = step.get("tool_calls")
        if tool_calls is not None and not isinstance(tool_calls, list):
            errors.append(f"step {index}: tool_calls must be an array or null")
            tool_calls = []
        for call in tool_calls or []:
            if not isinstance(call, dict):
                errors.append(f"step {index}: each tool call must be an object")
                continue
            call_id = call.get("tool_call_id")
            if not _nonempty_string(call_id):
                errors.append(f"step {index}: tool call is missing tool_call_id")
                continue
            call_ids[str(call_id)] = call_ids.get(str(call_id), 0) + 1

        observation = step.get("observation")
        if observation is None:
            continue
        if not isinstance(observation, dict):
            errors.append(f"step {index}: observation must be an object or null")
            continue
        results = observation.get("results")
        if not isinstance(results, list):
            errors.append(f"step {index}: observation.results must be an array")
            continue
        for result in results:
            if not isinstance(result, dict):
                errors.append(f"step {index}: each tool result must be an object")
                continue
            source_call_id = result.get("source_call_id")
            if not _nonempty_string(source_call_id):
                errors.append(f"step {index}: tool result is missing source_call_id")
                continue
            result_ids[str(source_call_id)] = (
                result_ids.get(str(source_call_id), 0) + 1
            )

    if step_ids and step_ids != list(range(1, len(steps) + 1)):
        errors.append("step_id values must be unique and sequential starting at 1")

    if len(user_messages) != 1:
        errors.append(f"expected exactly one user step, found {len(user_messages)}")
    elif expected_query is not None and user_messages[0] != expected_query:
        errors.append("the ATIF user message does not match the executed query")

    final_step = steps[-1] if steps else None
    if not isinstance(final_step, dict) or final_step.get("source") != "agent":
        errors.append("the final ATIF step must come from the agent")
    elif final_step.get("message") != expected_output:
        errors.append("the final ATIF message does not match Hermes stdout")

    if require_tool and not call_ids:
        errors.append("expected at least one correlated tool call")
    duplicate_calls = sorted(call_id for call_id, count in call_ids.items() if count != 1)
    duplicate_results = sorted(
        call_id for call_id, count in result_ids.items() if count != 1
    )
    missing_results = sorted(set(call_ids) - set(result_ids))
    orphan_results = sorted(set(result_ids) - set(call_ids))
    if duplicate_calls:
        errors.append(f"duplicate tool_call_id values: {duplicate_calls}")
    if duplicate_results:
        errors.append(f"duplicate tool results: {duplicate_results}")
    if missing_results:
        errors.append(f"tool calls without results: {missing_results}")
    if orphan_results:
        errors.append(f"tool results without calls: {orphan_results}")

    if errors:
        detail = "\n".join(f"  - {error}" for error in errors)
        raise ValueError(f"invalid tutorial ATIF trajectory:\n{detail}")

    return {
        "steps": len(steps),
        "tool_calls": len(call_ids),
        "tool_results": len(result_ids),
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate the ATIF-v1.7 trajectory emitted by the tutorial."
    )
    parser.add_argument("path", type=Path, help="ATIF file or output directory")
    parser.add_argument("--expected-model", required=True)
    parser.add_argument(
        "--expected-output-file",
        required=True,
        type=Path,
        help="file containing the exact Hermes stdout, without an added newline",
    )
    parser.add_argument(
        "--expected-query-file",
        type=Path,
        help="optional file containing the exact query passed to Hermes",
    )
    parser.add_argument(
        "--require-tool",
        action="store_true",
        help="require at least one exactly correlated tool call and result",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        path = select_trajectory(args.path)
        trajectory = load_trajectory(path)
        expected_output = args.expected_output_file.read_text(encoding="utf-8")
        expected_query = (
            args.expected_query_file.read_text(encoding="utf-8")
            if args.expected_query_file is not None
            else None
        )
        counts = validate_trajectory(
            trajectory,
            expected_model=args.expected_model,
            expected_output=expected_output,
            expected_query=expected_query,
            require_tool=args.require_tool,
        )
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"trajectory: {path}")
    print(f"sha256: {sha256(path)}")
    print(f"steps: {counts['steps']}")
    print(f"correlated tool calls: {counts['tool_calls']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
