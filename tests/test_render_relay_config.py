import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import tomllib

from scripts.render_relay_config import main, render_config


class RenderRelayConfigTests(unittest.TestCase):
    def test_renders_absolute_provider_aware_paths(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory) / "relay output"
            document = tomllib.loads(render_config(root, "gpt-5.4-mini"))

        config = document["components"][0]["config"]
        self.assertEqual(config["version"], 3)
        self.assertFalse(config["enable_full_payloads"])
        self.assertEqual(
            config["atof"]["sinks"][0]["output_directory"],
            str(root.resolve() / "atof"),
        )
        self.assertEqual(config["atif"]["model_name"], "gpt-5.4-mini")
        self.assertEqual(
            config["atif"]["output_directory"],
            str(root.resolve() / "atif"),
        )

    def test_main_writes_loadable_toml(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output = root / "config" / "plugins.toml"
            with redirect_stdout(StringIO()):
                result = main(
                    [
                        "--output",
                        str(output),
                        "--output-directory",
                        str(root / "traces"),
                        "--model-name",
                        "nvidia/nemotron-3-super-120b-a12b",
                    ]
                )
            document = tomllib.loads(output.read_text(encoding="utf-8"))

        self.assertEqual(result, 0)
        self.assertEqual(
            document["components"][0]["config"]["atif"]["model_name"],
            "nvidia/nemotron-3-super-120b-a12b",
        )


if __name__ == "__main__":
    unittest.main()
