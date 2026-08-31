import json
import tempfile
import unittest
from pathlib import Path

from scripts.validate_atif import (
    select_trajectory,
    validate_trajectory,
)


def trajectory() -> dict:
    return {
        "schema_version": "ATIF-v1.7",
        "session_id": "session-1",
        "trajectory_id": "trajectory-1",
        "agent": {"name": "Hermes Agent", "model_name": "model-1"},
        "steps": [
            {"step_id": 1, "source": "user", "message": "Run the sample."},
            {
                "step_id": 2,
                "source": "agent",
                "message": "",
                "tool_calls": [
                    {
                        "function_name": "terminal",
                        "arguments": {"command": "python3 sample.py"},
                        "tool_call_id": "call-1",
                    }
                ],
                "observation": {
                    "results": [
                        {
                            "source_call_id": "call-1",
                            "content": "VALUE=42",
                        }
                    ]
                },
            },
            {"step_id": 3, "source": "agent", "message": "VALUE=42"},
        ],
    }


class ValidateAtifTests(unittest.TestCase):
    def test_validates_expected_output_query_and_tool_correlation(self) -> None:
        counts = validate_trajectory(
            trajectory(),
            expected_model="model-1",
            expected_output="VALUE=42",
            expected_query="Run the sample.",
            require_tool=True,
        )

        self.assertEqual(counts, {"steps": 3, "tool_calls": 1, "tool_results": 1})

    def test_rejects_truncated_final_message(self) -> None:
        value = trajectory()
        value["steps"][-1]["message"] = "VALUE="

        with self.assertRaisesRegex(ValueError, "does not match Hermes stdout"):
            validate_trajectory(
                value,
                expected_model="model-1",
                expected_output="VALUE=42",
            )

    def test_rejects_uncorrelated_tool_result(self) -> None:
        value = trajectory()
        value["steps"][1]["observation"]["results"][0][
            "source_call_id"
        ] = "call-other"

        with self.assertRaisesRegex(ValueError, "tool calls without results"):
            validate_trajectory(
                value,
                expected_model="model-1",
                expected_output="VALUE=42",
                require_tool=True,
            )

    def test_directory_must_contain_exactly_one_current_trajectory(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for name in ("trajectory-1.json", "trajectory-2.json"):
                (root / name).write_text(json.dumps(trajectory()), encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "expected exactly one"):
                select_trajectory(root)


if __name__ == "__main__":
    unittest.main()
