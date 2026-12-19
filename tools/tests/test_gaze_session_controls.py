# SPDX-License-Identifier: Apache-2.0

"""Check one-shot gaze diagnosis in memory, without opening Kit or accessing a real server."""

from __future__ import annotations

import io
import json
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import check_gaze_session as cli  # Import exactly the script an operator runs.


class TestGazeSession(unittest.TestCase):
    """Exercise the local command with the same getter that runs in Kit."""

    def setUp(self) -> None:
        self.status = dict(
            enabled=True,
            robot_locomotion="policy",
            fault=None,
            eye_valid=True,
            state="idle",
            detail="Ready",
            target=None,
            last_action="forward",
            activation_count=1,
            hybrid={"source": "gaze"},
        )
        self.xr = Mock()
        self.xr.get_current_profile.return_value.get_name.return_value = "VR"
        self.sample = SimpleNamespace(
            g1=object(),
            _physics_ready=True,
            _timeline_stopped=False,
            _xr_core=self.xr,
            _eye_gaze_tracker=object(),  # No eye or camera getter is available.
            _gaze_locomotion=SimpleNamespace(config=SimpleNamespace(preview=False, control_mode="hold")),
            gaze_locomotion_status=Mock(return_value=self.status),
            _get_g1_base_pose_for_arms=Mock(return_value=((0.5, -1, 1.2), 0.2)),
        )

    def test_initialization_and_faults_skip_native_calls(self) -> None:
        self.assertEqual(cli._diagnose(cli._snapshot(None, False))[0], "unloaded")
        self.assertEqual(cli._snapshot(SimpleNamespace(g1=None), True), {"loaded": False})
        for expected, playing, ready, enabled, fault in (
            ("disabled", True, True, False, None),
            ("paused", False, True, True, None),
            ("physics", True, False, True, None),
            ("fault", False, False, True, "private fault details"),
        ):
            with self.subTest(expected=expected):
                self.sample._physics_ready = ready
                self.status.update(enabled=enabled, fault=fault)
                data = cli._snapshot(self.sample, playing)
                self.assertEqual(cli._diagnose(data)[0], expected)
                self.assertNotIn("private", str(data))  # Never echo raw fault text or logs.
        self.xr.get_current_profile.assert_not_called()
        self.sample._get_g1_base_pose_for_arms.assert_not_called()

    def test_preview_and_face_use_the_correct_base(self) -> None:
        self.status.update(preview=True, source="face", state="preview", hybrid={"source": "controller"})
        self.assertEqual(cli._diagnose(cli._snapshot(self.sample, True))[0], "face")  # FACE-only preview.
        self.sample._gaze_locomotion.config.preview = True  # A fixed gaze base cannot be disarmed in place.
        diagnosis, guidance = cli._diagnose(cli._snapshot(self.sample, True))
        self.assertEqual(diagnosis, "preview")
        self.assertIn("launch_facial_walking.bat --move --no-recording", guidance)

    def test_xr_and_ownership_precede_missing_eye(self) -> None:
        self.status.update(state="unavailable", eye_valid=False)
        data = cli._snapshot(self.sample, True)
        for changes, expected in (
            ({"enabled": False}, "xr_session"),
            ({"profile": False}, "xr_session"),
            ({"display": False, "viewport": False}, "xr_display_viewport"),
            ({"display": False}, "xr_display"),
            ({"viewport": False}, "xr_viewport"),
            ({"tracker": False}, "tracker"),
            ({}, "eye"),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(cli._diagnose({**data, "xr": {**data["xr"], **changes}})[0], expected)
        self.xr.get_current_profile.side_effect = RuntimeError()
        self.assertEqual(cli._diagnose(cli._snapshot(self.sample, True))[0], "xr_unavailable")

    def test_controller_transitions_and_secondary_blockers(self) -> None:
        data = cli._snapshot(self.sample, True)
        for expected, changes in (
            ("sticks", {"owner": "controller", "eye_valid": False}),
            ("sticks", {"owner": "none", "state": "controller_wait"}),
            ("rearm", {"owner": "none", "state": "awaiting_release"}),
            ("dwell", {"state": "dwelling"}),
            ("requested", {"state": "active", "mode": "step", "target": "turn_left", "eye_valid": False}),
            ("stopping", {"state": "stopping"}),
            ("ready", {}),  # Previous Forward is never promoted to an active request.
            ("unavailable", {"state": "unavailable"}),
        ):
            with self.subTest(expected=expected):
                self.assertEqual(cli._diagnose({**data, **changes})[0], expected)
        for detail, expected in (
            ("Unknown gaze button; look outside the buttons to rearm", "blocked"),
            ("Gaze button unavailable or occluded", "blocked"),
            ("Backward movement is disabled", "back_disabled"),
        ):
            self.status.update(state="unavailable", detail=detail)
            self.assertEqual(cli._diagnose(cli._snapshot(self.sample, True))[0], expected)

    def test_cli_uses_one_loopback_call_and_separates_history_from_pose(self) -> None:
        def fake_kit(code: str, host: str, port: int, timeout: float) -> int:
            self.assertEqual((host, port, timeout), ("127.0.0.1", 8226, 5.0))
            # Run only the project's fixed probe on a fake timeline and sample, without an XR runtime.
            timeline = SimpleNamespace(get_timeline_interface=lambda: SimpleNamespace(is_playing=lambda: True))
            modules = {"omni": SimpleNamespace(timeline=timeline), "omni.timeline": timeline}
            with patch.dict(sys.modules, modules):
                exec(code, {"EX": self.sample})
            return 0

        self.status.update(state="dwelling", target="turn_left")
        output = io.StringIO()
        with patch.object(cli.kit_exec, "execute", side_effect=fake_kit) as call, redirect_stdout(output):
            self.assertEqual(cli.main(["--json"]), 0)
        call.assert_called_once()
        result = json.loads(output.getvalue())
        self.assertEqual(result["diagnosis"], "dwell")
        self.assertEqual(result["session"]["root_xyz_m_yaw_rad"], [0.5, -1.0, 1.2, 0.2])
        self.assertEqual(result["session"]["target"], "turn_left")
        self.assertEqual(result["session"]["last_action"], "forward")

    def test_cli_rejects_bad_frames_and_connection_failure_without_retry(self) -> None:
        for text, result in (("private log", 2), ("private log", 0), ("{}", 0), ('{"loaded":true}', 0)):
            with self.subTest(result=result, text=text):
                output = io.StringIO()
                with patch.object(cli.kit_exec, "execute") as call, redirect_stdout(output):
                    call.side_effect = lambda *_, body=text, code=result: print(body) or code
                    self.assertEqual(cli.main(["--json"]), 1)
                self.assertEqual(json.loads(output.getvalue())["diagnosis"], "read_error")
                self.assertNotIn("private", output.getvalue())
                call.assert_called_once()

    def test_terminal_preserves_diagnosis_if_root_pose_is_missing_or_invalid(self) -> None:
        self.sample._get_g1_base_pose_for_arms.side_effect = (RuntimeError(), ((float("nan"), 0, 0), 0), None)
        self.xr.is_xr_display_enabled.return_value = False
        self.xr.is_xr_viewport_enabled.return_value = False
        for _ in range(3):
            data = cli._snapshot(self.sample, True)
            self.assertNotIn("root_xyz_m_yaw_rad", data)
            output = io.StringIO()
            with patch.object(cli, "_read_session", return_value=data), redirect_stdout(output):
                self.assertEqual(cli.main([]), 0)
            terminal = output.getvalue()
            self.assertIn("Start XR", terminal)
            self.assertIn("Target - | Last action forward | Selections 1", terminal)
            self.assertNotIn("Single root pose", terminal)  # Never invent a zero pose.
