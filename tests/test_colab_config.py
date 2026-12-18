import json
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


class WrapperConfigTests(unittest.TestCase):
    def test_template_is_scoped_and_uses_locked_project(self):
        config = json.loads((ROOT / "config/colab.sandbox.jsonc").read_text())
        overlay = config["$piExtensionKit"]["projectOverlays"][0]
        project = "/absolute/path/to/harvests"
        self.assertEqual(overlay["when"]["path"], project)
        wrapper = overlay["config"]["stdinExecTools"][0]
        self.assertEqual(wrapper["name"], "colab")
        self.assertEqual(
            wrapper["command"],
            ["uv", "run", "--locked", "--project", project, "colab"],
        )
        self.assertEqual(wrapper["argsParam"], "args")
        self.assertIs(wrapper["sandbox"], False)
        self.assertFalse((ROOT / ".pi/sandbox.jsonc").exists())
