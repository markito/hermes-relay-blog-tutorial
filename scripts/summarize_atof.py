#!/usr/bin/env python3
"""Validate and summarize a NeMo Relay ATOF JSONL event stream."""

from __future__ import annotations

import argparse
import collections
import json
import os
import sys
from collections.abc import Iterable
from pathlib import Path
from typing import Any

Event = dict[str, Any]
SUPPORTED_ATOF_VERSIONS = {"0.1"}


def default_trace_path() -> Path | None:
    relay_output_root = os.environ.get("RELAY_OUTPUT_ROOT")
    if relay_output_root:
        return Path(relay_output_root) / "atof" / "run.jsonl"
    hermes_home = os.environ.get("HERMES_HOME")
    if not hermes_home:
        return None
    return Path(hermes_home) / "atof" / "run.jsonl"


def load_events(path: Path) -> list[Event]:
    events: list[Event] = []

    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            if not line.strip():
                continue
            try:
                event = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"{path}:{line_number}: invalid JSON: {exc.msg}"
                ) from exc
            if not isinstance(event, dict):
                raise TypeError(
                    f"{path}:{line_number}: expected a JSON object"
                )
            events.append(event)

    if not events:
        raise ValueError(f"{path}: no ATOF events found")

    validate_events(events, path)
    return events


def _nonempty_string(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def validate_events(events: list[Event], path: Path | None = None) -> None:
    """Validate the lifecycle invariants used by this tutorial.

    This is intentionally narrower than a general ATOF schema validator. It
    verifies the ATOF version and the balanced scope lifecycle needed to make
    the tutorial's attempt and tool counts meaningful.
    """
    errors: list[str] = []
    scopes: dict[str, list[tuple[int, Event]]] = collections.defaultdict(list)
    source = str(path) if path is not None else "ATOF stream"

    for line_number, event in enumerate(events, start=1):
        prefix = f"event {line_number}"
        version = event.get("atof_version")
        if version not in SUPPORTED_ATOF_VERSIONS:
            errors.append(
                f"{prefix}: unsupported or missing atof_version {version!r}"
            )
        if not _nonempty_string(event.get("kind")):
            errors.append(f"{prefix}: kind must be a non-empty string")
        if not _nonempty_string(event.get("name")):
            errors.append(f"{prefix}: name must be a non-empty string")
        event_uuid = event.get("uuid")
        if not _nonempty_string(event_uuid):
            errors.append(f"{prefix}: uuid must be a non-empty string")

        if event.get("kind") != "scope":
            continue
        if not _nonempty_string(event.get("category")):
            errors.append(f"{prefix}: scope category must be a non-empty string")
        if event.get("scope_category") not in {"start", "end"}:
            errors.append(f"{prefix}: scope_category must be start or end")
        if _nonempty_string(event_uuid):
            scopes[str(event_uuid)].append((line_number, event))

    for event_uuid, records in scopes.items():
        starts = [record for record in records if record[1].get("scope_category") == "start"]
        ends = [record for record in records if record[1].get("scope_category") == "end"]
        if len(starts) != 1 or len(ends) != 1:
            errors.append(
                f"scope {event_uuid}: expected one start and one end, "
                f"found {len(starts)} start and {len(ends)} end"
            )
            continue

        start_line, start = starts[0]
        end_line, end = ends[0]
        if start_line >= end_line:
            errors.append(f"scope {event_uuid}: end precedes start")
        for field in ("category", "name", "parent_uuid"):
            if start.get(field) != end.get(field):
                errors.append(
                    f"scope {event_uuid}: {field} differs between start and end"
                )
        start_call_id = metadata(start).get("tool_call_id")
        end_call_id = metadata(end).get("tool_call_id")
        if start_call_id != end_call_id and (start_call_id or end_call_id):
            errors.append(
                f"scope {event_uuid}: tool_call_id differs between start and end"
            )

    if errors:
        detail = "\n".join(f"  - {error}" for error in errors[:20])
        if len(errors) > 20:
            detail += f"\n  - {len(errors) - 20} additional error(s)"
        raise ValueError(f"{source}: invalid ATOF lifecycle:\n{detail}")


def metadata(event: Event) -> dict[str, Any]:
    value = event.get("metadata")
    return value if isinstance(value, dict) else {}


def status_value(event: Event) -> str | None:
    event_metadata = metadata(event)
    value = event_metadata.get("otel.status_code")
    if value is None:
        value = event_metadata.get("status")
    return str(value) if value is not None else None


def is_scope(event: Event, category: str, phase: str) -> bool:
    return (
        event.get("kind") == "scope"
        and event.get("category") == category
        and event.get("scope_category") == phase
    )


def is_error_status(value: str | None) -> bool:
    if value is None:
        return False
    return value.strip().upper() not in {"OK", "SUCCESS", "UNSET"}


def event_data(event: Event) -> Any:
    value = event.get("data")
    if isinstance(value, str):
        try:
            return json.loads(value)
        except json.JSONDecodeError:
            return value
    return value


def tool_payload_failed(event: Event) -> bool:
    """Heuristically detect failures reported in a tool result payload.

    This is not a universal tool-result schema. It recognizes the common
    Hermes fields used by the tutorial and reports the result separately from
    Relay's OpenTelemetry scope status.
    """
    data = event_data(event)
    if not isinstance(data, dict):
        return False

    if data.get("error") not in (None, "", False):
        return True
    exit_code = data.get("exit_code")
    if (
        isinstance(exit_code, int)
        and not isinstance(exit_code, bool)
        and exit_code != 0
    ):
        return True
    if data.get("success") is False:
        return True
    payload_status = str(data.get("status", "")).strip().lower()
    return payload_status in {"blocked", "error", "failed", "failure", "timeout"}


def tool_event_failed(event: Event) -> bool:
    return is_error_status(status_value(event)) or tool_payload_failed(event)


def llm_usage(event: Event) -> dict[str, Any]:
    data = event_data(event)
    if not isinstance(data, dict):
        return {}
    usage = data.get("usage")
    return usage if isinstance(usage, dict) else {}


def integer_metric(value: Any) -> int:
    return value if isinstance(value, int) and not isinstance(value, bool) else 0


def cached_tokens(usage: dict[str, Any]) -> int:
    direct = integer_metric(usage.get("cached_tokens"))
    details = usage.get("prompt_tokens_details")
    if isinstance(details, dict):
        return max(direct, integer_metric(details.get("cached_tokens")))
    return direct


def event_shape(event: Event) -> tuple[Any, Any, Any, Any]:
    return (
        event.get("kind"),
        event.get("category"),
        event.get("scope_category"),
        event.get("name"),
    )


def count_present(events: Iterable[Event], field: str) -> int:
    return sum(event.get(field) is not None for event in events)


def summarize(events: list[Event]) -> dict[str, Any]:
    tool_end_events = [event for event in events if is_scope(event, "tool", "end")]
    llm_start_events = [event for event in events if is_scope(event, "llm", "start")]
    llm_end_events = [event for event in events if is_scope(event, "llm", "end")]
    response_bearing_llm_ends = [
        event for event in llm_end_events if event_data(event) is not None
    ]
    llm_usages = [llm_usage(event) for event in response_bearing_llm_ends]
    statuses = collections.Counter(
        status
        for event in tool_end_events
        if (status := status_value(event)) is not None
    )

    tool_call_ids = sum(
        event.get("tool_call_id") is not None
        or metadata(event).get("tool_call_id") is not None
        for event in events
    )

    return {
        "event_count": len(events),
        "versions": collections.Counter(
            str(event.get("atof_version", "missing")) for event in events
        ),
        "llm_attempts_started": len(llm_start_events),
        "llm_attempts_ended": len(llm_end_events),
        "llm_response_bearing_ends": len(response_bearing_llm_ends),
        "llm_error_ends": sum(
            is_error_status(status_value(event)) for event in llm_end_events
        ),
        "llm_response_less_error_ends": sum(
            is_error_status(status_value(event)) and event_data(event) is None
            for event in llm_end_events
        ),
        "logical_llm_calls_started": sum(
            is_scope(event, "function", "start")
            and event.get("name") == "hermes.logical_llm_call"
            for event in events
        ),
        "logical_llm_calls_ended": sum(
            is_scope(event, "function", "end")
            and event.get("name") == "hermes.logical_llm_call"
            for event in events
        ),
        "tool_calls": sum(is_scope(event, "tool", "start") for event in events),
        "tool_errors": sum(
            tool_event_failed(event) for event in tool_end_events
        ),
        "tool_scope_errors": sum(
            is_error_status(status_value(event)) for event in tool_end_events
        ),
        "tool_payload_failures": sum(
            tool_payload_failed(event) for event in tool_end_events
        ),
        "prompt_tokens": sum(
            integer_metric(usage.get("prompt_tokens")) for usage in llm_usages
        ),
        "completion_tokens": sum(
            integer_metric(usage.get("completion_tokens")) for usage in llm_usages
        ),
        "cached_tokens": sum(cached_tokens(usage) for usage in llm_usages),
        "models": collections.Counter(
            str(data["model"])
            for event in response_bearing_llm_ends
            if isinstance((data := event_data(event)), dict) and data.get("model")
        ),
        "providers": collections.Counter(
            str(provider)
            for event in llm_end_events
            if (provider := metadata(event).get("hermes.provider"))
        ),
        "statuses": statuses,
        "shapes": collections.Counter(event_shape(event) for event in events),
        "uuid_count": count_present(events, "uuid"),
        "parent_uuid_count": count_present(events, "parent_uuid"),
        "tool_call_id_count": tool_call_ids,
    }


def print_summary(path: Path, summary: dict[str, Any], limit: int) -> None:
    print(f"trace: {path}")
    print(f"events: {summary['event_count']}")
    print("ATOF versions:")
    for version, count in summary["versions"].most_common():
        print(f"  {version}: {count}")

    print(
        "physical LLM attempts: "
        f"{summary['llm_attempts_started']} started / "
        f"{summary['llm_attempts_ended']} ended"
    )
    print(f"LLM ends with responses: {summary['llm_response_bearing_ends']}")
    print(f"LLM ends with error status: {summary['llm_error_ends']}")
    print(
        "response-less LLM errors: "
        f"{summary['llm_response_less_error_ends']}"
    )
    print(
        "logical LLM calls: "
        f"{summary['logical_llm_calls_started']} started / "
        f"{summary['logical_llm_calls_ended']} ended"
    )
    print(f"tool calls: {summary['tool_calls']}")
    print(f"tool failures (combined heuristic): {summary['tool_errors']}")
    print(f"  Relay scope errors: {summary['tool_scope_errors']}")
    print(f"  payload failure signals: {summary['tool_payload_failures']}")
    print("LLM usage from response-bearing ends:")
    print(f"  prompt tokens: {summary['prompt_tokens']}")
    print(f"  completion tokens: {summary['completion_tokens']}")
    print(f"  cached tokens: {summary['cached_tokens']}")

    print("observed providers and models:")
    if summary["providers"] or summary["models"]:
        for provider, count in summary["providers"].most_common():
            print(f"  provider {provider}: {count}")
        for model, count in summary["models"].most_common():
            print(f"  model {model}: {count}")
    else:
        print("  none recorded")

    print("tool-end statuses:")
    if summary["statuses"]:
        for status, count in summary["statuses"].most_common():
            print(f"  {status}: {count}")
    else:
        print("  none recorded")

    print("correlation fields present:")
    print(f"  uuid: {summary['uuid_count']}")
    print(f"  parent_uuid: {summary['parent_uuid_count']}")
    print(f"  tool_call_id: {summary['tool_call_id_count']}")

    print("most common event shapes:")
    for shape, count in summary["shapes"].most_common(limit):
        print(f"  {count:>4}  {shape}")


def parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate and summarize a NeMo Relay ATOF JSONL trace."
    )
    parser.add_argument(
        "path",
        nargs="?",
        type=Path,
        default=default_trace_path(),
        help=(
            "ATOF JSONL path; defaults to $RELAY_OUTPUT_ROOT/atof/run.jsonl "
            "or the legacy $HERMES_HOME/atof/run.jsonl"
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=12,
        help="maximum number of event shapes to print (default: 12)",
    )
    args = parser.parse_args(argv)

    if args.path is None:
        parser.error("provide a trace path or set HERMES_HOME")
    if args.limit < 1:
        parser.error("--limit must be at least 1")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        events = load_events(args.path)
    except (OSError, TypeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print_summary(args.path, summarize(events), args.limit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
