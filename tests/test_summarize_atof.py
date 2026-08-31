import json
import tempfile
import unittest
from pathlib import Path

from scripts.summarize_atof import load_events, summarize


class SummarizeAtofTests(unittest.TestCase):
    def test_summarizes_lifecycle_events(self) -> None:
        events = [
            {
                "atof_version": "0.1",
                "kind": "scope",
                "category": "agent",
                "scope_category": "start",
                "name": "hermes.session",
                "uuid": "session",
            },
            {
                "atof_version": "0.1",
                "kind": "scope",
                "category": "function",
                "scope_category": "start",
                "name": "hermes.logical_llm_call",
                "uuid": "logical",
                "parent_uuid": "session",
            },
            {
                "atof_version": "0.1",
                "kind": "scope",
                "category": "llm",
                "scope_category": "start",
                "name": "openai.chat_completions",
                "uuid": "llm",
                "parent_uuid": "logical",
                "metadata": {"hermes.provider": "openai-api"},
            },
            {
                "atof_version": "0.1",
                "kind": "scope",
                "category": "llm",
                "scope_category": "end",
                "name": "openai.chat_completions",
                "uuid": "llm",
                "parent_uuid": "logical",
                "metadata": {
                    "hermes.provider": "openai-api",
                    "otel.status_code": "OK",
                },
                "data": {
                    "model": "gpt-test",
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 2,
                        "prompt_tokens_details": {"cached_tokens": 4},
                    },
                },
            },
            {
                "atof_version": "0.1",
                "kind": "scope",
                "category": "function",
                "scope_category": "end",
                "name": "hermes.logical_llm_call",
                "uuid": "logical",
                "parent_uuid": "session",
            },
            {
                "atof_version": "0.1",
                "kind": "scope",
                "category": "tool",
                "scope_category": "start",
                "name": "terminal",
                "uuid": "tool",
                "parent_uuid": "session",
                "metadata": {"tool_call_id": "call-1"},
            },
            {
                "atof_version": "0.1",
                "kind": "scope",
                "category": "tool",
                "scope_category": "end",
                "name": "terminal",
                "uuid": "tool",
                "parent_uuid": "session",
                "metadata": {
                    "tool_call_id": "call-1",
                    "otel.status_code": "OK",
                },
            },
            {
                "atof_version": "0.1",
                "kind": "scope",
                "category": "agent",
                "scope_category": "end",
                "name": "hermes.session",
                "uuid": "session",
            },
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            summary = summarize(load_events(path))

        self.assertEqual(summary["event_count"], 8)
        self.assertEqual(summary["llm_attempts_started"], 1)
        self.assertEqual(summary["llm_attempts_ended"], 1)
        self.assertEqual(summary["llm_response_bearing_ends"], 1)
        self.assertEqual(summary["llm_error_ends"], 0)
        self.assertEqual(summary["logical_llm_calls_ended"], 1)
        self.assertEqual(summary["tool_calls"], 1)
        self.assertEqual(summary["tool_errors"], 0)
        self.assertEqual(summary["statuses"]["OK"], 1)
        self.assertEqual(summary["tool_call_id_count"], 2)
        self.assertEqual(summary["prompt_tokens"], 10)
        self.assertEqual(summary["completion_tokens"], 2)
        self.assertEqual(summary["cached_tokens"], 4)
        self.assertEqual(summary["providers"]["openai-api"], 1)
        self.assertEqual(summary["models"]["gpt-test"], 1)

    def test_accepts_legacy_status_field(self) -> None:
        summary = summarize(
            [
                {
                    "kind": "scope",
                    "category": "tool",
                    "scope_category": "end",
                    "metadata": {"status": "error"},
                }
            ]
        )

        self.assertEqual(summary["tool_errors"], 1)
        self.assertEqual(summary["statuses"]["error"], 1)

    def test_detects_failed_tool_payload_when_scope_status_is_ok(self) -> None:
        summary = summarize(
            [
                {
                    "kind": "scope",
                    "category": "tool",
                    "scope_category": "end",
                    "metadata": {"otel.status_code": "OK"},
                    "data": {
                        "exit_code": -1,
                        "error": "command blocked",
                        "status": "blocked",
                    },
                }
            ]
        )

        self.assertEqual(summary["tool_errors"], 1)
        self.assertEqual(summary["statuses"]["OK"], 1)

    def test_rejects_invalid_json(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text("not-json\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "invalid JSON"):
                load_events(path)

    def test_rejects_object_that_is_not_an_atof_event(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text("{}\n", encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "invalid ATOF lifecycle"):
                load_events(path)

    def test_classifies_response_less_failed_attempt_separately(self) -> None:
        summary = summarize(
            [
                {
                    "kind": "scope",
                    "category": "llm",
                    "scope_category": "end",
                    "metadata": {"otel.status_code": "ERROR"},
                    "data": None,
                },
                {
                    "kind": "scope",
                    "category": "llm",
                    "scope_category": "end",
                    "metadata": {"otel.status_code": "OK"},
                    "data": {"model": "gpt-test"},
                },
            ]
        )

        self.assertEqual(summary["llm_attempts_ended"], 2)
        self.assertEqual(summary["llm_response_bearing_ends"], 1)
        self.assertEqual(summary["llm_error_ends"], 1)
        self.assertEqual(summary["llm_response_less_error_ends"], 1)


if __name__ == "__main__":
    unittest.main()
