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
                "category": "llm",
                "scope_category": "end",
                "name": "openai.chat_completions",
                "uuid": "llm",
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
        ]

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "events.jsonl"
            path.write_text(
                "\n".join(json.dumps(event) for event in events) + "\n",
                encoding="utf-8",
            )
            summary = summarize(load_events(path))

        self.assertEqual(summary["event_count"], 4)
        self.assertEqual(summary["completed_llm_scopes"], 1)
        self.assertEqual(summary["tool_calls"], 1)
        self.assertEqual(summary["tool_errors"], 0)
        self.assertEqual(summary["statuses"]["OK"], 1)
        self.assertEqual(summary["tool_call_id_count"], 2)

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


if __name__ == "__main__":
    unittest.main()
