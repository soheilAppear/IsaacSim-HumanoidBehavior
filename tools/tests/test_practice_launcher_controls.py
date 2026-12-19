"""Run the warehouse launch chain on Windows with a stand-in for the Isaac executable."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(os.name == "nt", "The launchers require cmd.exe")
class TestPracticeLauncher(unittest.TestCase):
    def test_recorder_and_kit_arguments_reach_installed_launcher(self):
        tools = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="g1 practice ") as tmp:
            root = Path(tmp)
            stub_tools = root / "tools"
            stub_tools.mkdir()
            for name in ("warehouse_delivery", "facial_walking", "gaze_walking", "isaac_vr"):
                shutil.copyfile(tools / f"launch_{name}.bat", stub_tools / f"launch_{name}.bat")
            config = root / "source/extensions/isaacsim.robot.policy.examples/config"
            config.mkdir(parents=True)
            (config / "extension.toml").touch()
            (root / "isaac-sim.xr.vr.bat").write_text(
                "@echo off\necho RECORD=[%G1_RECORD_BEHAVIOR%]\necho PREVIEW=%G1_GAZE_PREVIEW%\n"
                "echo KIT_ARGS=%*\nexit /b 19\n",
                encoding="ascii",
            )
            env = dict(os.environ, ISAAC_DIR=str(root))
            env.pop("G1_RECORD_BEHAVIOR", None)
            cmd = env.get("COMSPEC", "cmd.exe")
            for options, recording, verbose in [
                ([], "", False),
                (["--no-recording"], "0", False),
                (["--no-recording", "--xr-verbose"], "0", True),
                (["--xr-verbose", "--no-recording"], "0", True),
            ]:
                with self.subTest(options=options):
                    launcher = stub_tools / "launch_warehouse_delivery.bat"
                    tail = subprocess.list2cmdline(["--move", *options, "--/app/title=two words"])
                    result = subprocess.run(
                        f'"{cmd}" /d /s /c ""{launcher}" {tail}"',
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=10,
                    )
                    self.assertEqual(result.returncode, 19, result.stderr)
                    self.assertIn(f"RECORD=[{recording}]", result.stdout)
                    self.assertIn("PREVIEW=0", result.stdout)
                    self.assertIn("LIVE WALK", result.stdout)  # This launcher always gets --move first.
                    self.assertNotIn("Practice mode", result.stdout)  # Recording off must not imply preview.
                    self.assertEqual("Recording off." in result.stdout, recording == "0")  # Separate notices.
                    args = next(line for line in result.stdout.splitlines() if line.startswith("KIT_ARGS="))
                    self.assertIn('"--/app/title=two words"', args)
                    self.assertEqual("/xr/openxr/verbose/instanceCreation=true" in args, verbose)
                    self.assertNotIn("--no-recording", args)
