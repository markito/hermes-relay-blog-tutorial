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


def default_trace_path() -> Path | None:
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

    return events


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


def tool_event_failed(event: Event) -> bool:
    """Detect failures reported by either the scope or the tool payload.

    OpenTelemetry status describes whether the tool scope itself completed.
    Hermes can therefore record ``otel.status_code=OK`` while the tool result
    contains a blocked command, non-zero exit code, or explicit error.
    """
    if is_error_status(status_value(event)):
        return True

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
        "completed_llm_scopes": sum(
            is_scope(event, "llm", "end") for event in events
        ),
        "tool_calls": sum(is_scope(event, "tool", "start") for event in events),
        "tool_errors": sum(
            tool_event_failed(event) for event in tool_end_events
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

    print(f"completed LLM scopes: {summary['completed_llm_scopes']}")
    print(f"tool calls: {summary['tool_calls']}")
    print(f"tool errors: {summary['tool_errors']}")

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
        help="ATOF JSONL path; defaults to $HERMES_HOME/atof/run.jsonl",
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
