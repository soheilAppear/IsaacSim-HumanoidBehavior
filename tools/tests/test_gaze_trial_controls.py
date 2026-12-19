# SPDX-License-Identifier: Apache-2.0

"""Protect the isolated camera and gaze-trial CLI without starting a simulator or reading headset data."""

import asyncio
import io
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from humanoid_test_support import Usd  # Use the same in-memory USD bindings as the other offline scene tests.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import validate_gaze_walking as trial  # Keep native Kit startup inside main().


class TestGazeTrialControls(unittest.TestCase):
    """Capture-only and mixed input protocols must not silently become ordinary movement trials."""

    def test_invalid_trial_combinations_exit_before_kit_startup(self) -> None:
        move = ["--mode", "move", "--control-mode", "hold"]
        switch = ["--check-switches", "pivot"]
        for options, message in (
            (["--capture-actions"], "--capture-actions requires"),
            (["--early-stop-damping"], "--early-stop-damping requires"),
            (["--control-mode", "hold", *switch], "--check-switches requires"),
            ([*move, *switch, "--capture-actions"], "--check-switches requires"),
            ([*move, *switch, "--dwell-s", "0.3"], "--check-switches requires"),
        ):
            args = ["validate_gaze_walking.py", "--output-dir", ".", *options]
            with self.subTest(options=options), patch.object(sys, "argv", args), patch(
                "sys.stderr", io.StringIO()
            ) as err:
                with self.assertRaises(SystemExit) as failure:
                    trial.main()  # Argument validation must run before creating the output directory or a scene.
                self.assertEqual(failure.exception.code, 2)
                self.assertIn(message, err.getvalue())

    def test_camera_exposure_restores_the_viewport_and_removes_only_the_temporary_camera(self) -> None:
        stage = Usd.Stage.CreateInMemory()  # No test assets or running Isaac session are needed.
        stage.DefinePrim("/World/Original", "Camera")
        viewport = SimpleNamespace(camera_path="/World/Original")
        utility = SimpleNamespace(get_active_viewport=lambda: viewport)
        usd = SimpleNamespace(get_context=lambda: SimpleNamespace(get_stage=lambda: stage))
        modules = {
            "omni": SimpleNamespace(usd=usd),
            "omni.usd": usd,
            "omni.kit.viewport.utility": utility,
        }
        original = stage.GetRootLayer().ExportToString()  # Authoring a view must never modify the source layer.
        pose = {"position_m": (1.0, 0.0, 0.75)}
        for fail in (False, True):
            cameras = []

            async def capture(proxy: object, path: Path, failure: bool = fail, seen: list = cameras) -> dict:
                viewport.camera_path = proxy._head_camera_path  # A real exposure switches the active viewport.
                seen.append(viewport.camera_path)
                self.assertEqual(stage.GetPrimAtPath(viewport.camera_path).GetTypeName(), "Camera")
                if failure:
                    raise RuntimeError("simulated render failure")
                return {"path": str(path)}

            with self.subTest(fail=fail), patch.dict(sys.modules, modules), patch.object(
                trial, "_capture_camera", capture
            ):
                attempt = trial._capture_stride(Path("frame.png"), pose, "turn_left")
                if fail:
                    with self.assertRaisesRegex(RuntimeError, "render failure"):
                        asyncio.run(attempt)
                else:
                    self.assertEqual(asyncio.run(attempt)["path"], "frame.png")
                self.assertEqual(len(cameras), 1)
                self.assertFalse(stage.GetPrimAtPath(cameras[0]))  # No orphan cameras after success or failure.
                self.assertEqual(stage.GetRootLayer().ExportToString(), original)
                self.assertEqual(viewport.camera_path, "/World/Original")
                self.assertTrue(stage.GetPrimAtPath(viewport.camera_path))


if __name__ == "__main__":
    unittest.main()
