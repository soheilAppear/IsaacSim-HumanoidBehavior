# SPDX-License-Identifier: Apache-2.0

"""Check the six native split-packet scenarios without Kit, hardware or a socket."""

import io  # Suppress the intentionally rejected command lines.
import socket  # Fail the test if the synthetic decoder ever opens a socket.
import sys  # Isolate the tools search path and native CLI arguments.
import unittest  # Remain discoverable by the standard control runner.
from contextlib import redirect_stderr  # Capture argparse errors before any startup.
from dataclasses import replace  # Inject a broken command or counter without mutating production state.
from pathlib import Path  # Locate the checkout regardless of the caller's working directory.
from unittest.mock import patch  # Keep all fault injections local to their tests.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import validate_facial_walking as validator  # Import the actual native fixture, without launching Kit.
    from gesture_lab.engine import STARTER  # Use the same hold, preview and squint settings.
    from gesture_lab.runtime import FacialLocomotion  # Exercise the production confirmation logic.
    from gesture_lab.runtime.eye_packet_timing import EyePacketTiming  # Read each decoded sample once.
    from gesture_lab.runtime.face_tracking_input import EXPRESSION_NAMES, SteamLinkFaceInput  # Actual OSC parser.


class TestSplitPreview(unittest.TestCase):
    """Assert independent eye deadlines and delayed face completion in both directions and Forward."""

    def setUp(self) -> None:
        self.decoder = SteamLinkFaceInput(require_squint=True)  # No start() call or real device.
        self.report = {}  # Preserve the same result structure as a native run.
        self.replay = validator._SplitReplay(self.decoder, EXPRESSION_NAMES, self.report)
        self.controller = FacialLocomotion(STARTER)  # Start each test disarmed.

    def test_six_cases_use_eye_duration_and_require_fresh_full_completion(self) -> None:
        dt = 0.009999999776482582  # Typical float32 representation of one 100 Hz anchored interval.
        timing = EyePacketTiming()  # Count receipt order independently of the programmed expectations.
        with patch.object(socket, "socket", side_effect=AssertionError("Unexpected OSC socket")):
            for tick in range(411):  # Bound the entire replay, including arming and release polls.
                now = round((tick + 36) * dt, 6)  # Start after ordinary arming and remove float32 clock noise.
                sample = self.replay.poll(now)  # Feed the real parser with the scripted bundles.
                timing.observe(sample, now)  # Use the same decoded frame as the controller.
                command = self.controller.update(
                    sample=sample, now_s=now, dt=dt, pose=None, linear_speed_m_s=0.0, yaw_speed_rad_s=0.0
                )
                self.replay.observe(command, dt)  # Verify every command and both region counters.
        self.assertTrue(self.replay.done)  # All six final releases must have been observed.
        timing.finish()  # Freeze all six gaps, including the final right turn.
        expected = dict(full=399, together=392, delayed=6, unknown=1, upper_only=0, max_delay_ms=20)
        self.assertEqual(timing.status(), expected)  # Never count the intervening six repeated polls.
        rows = self.report["split_checks"]  # Compare with fixed numbers independent of the fixture generator.
        self.assertEqual([r["eye_ms"] for r in rows], [340, 350, 170, 180, 240, 250])
        self.assertEqual([r["completion_ms"] for r in rows], [360, 370, 190, 200, 260, 270])
        self.assertEqual([r["observed"] for r in rows], [None, "forward", None, "turn_left", None, "turn_right"])
        self.assertEqual([r["eye_sequence"] for r in rows], [70, 146, 204, 263, 328, 394])  # No extra eye on mouth.
        self.assertEqual(self.replay.full_count, 399)  # Six eye-only and six duplicate polls add no full face.
        self.controller.reset()  # The normal fixture must not inherit a command from the replay.
        self.assertEqual(self.controller.command.activation_count, 0)
        self.assertFalse(self.controller.command.neutral_ready)  # Require ordinary rearming before other checks.

    def test_reject_counter_drift_wrong_clock_and_movement(self) -> None:
        sample = self.replay.poll(0.01)  # Begin from a fully decoded neutral face.
        with patch.object(self.decoder, "snapshot", return_value=replace(sample, eye_sequence=1, sequence=2)):
            with self.assertRaisesRegex(RuntimeError, "counter"):
                self.replay.poll(0.02)  # A complete fresh face must refresh eyes too.
        with self.assertRaisesRegex(RuntimeError, "100 Hz"):
            self.replay.observe(self.controller.command, 0.005)  # A walking-rate run changes all timing.
        moving = replace(self.controller.command, velocity=(0.1, 0, 0))  # A preview velocity must always be zero.
        with self.assertRaisesRegex(RuntimeError, "moved"):
            self.replay.observe(moving, 0.01)
        early = replace(self.controller.command, activated_action="forward")  # A premature activation is fatal.
        with self.assertRaisesRegex(RuntimeError, "activation"):
            self.replay.observe(early, 0.01)

    def test_reject_incompatible_profiles_before_startup(self) -> None:
        conflicts = (
            ("--mode", "move"),  # No physical walking.
            ("--forward-gesture", "jaw"),  # The regional counter requires the two tighteners.
            ("--control-mode", "step"),  # These six cases test hold confirmation only.
            ("--retry-preview",),  # Do not mix in other synthetic exercises.
            ("--study-preview",),
            ("--verify-turns",),  # Retain ordinary recognition timing.
            ("--follow-up",),
        )
        for conflict in conflicts:
            args = ["validate_facial_walking.py", "--output-dir", ".", "--split-preview", *conflict]
            blocked = patch.dict(sys.modules, isaacsim=None)  # Fail safely if argument validation regresses.
            with patch.object(sys, "argv", args), blocked, redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as rejected:
                    validator.main()  # No native imports or files should be necessary for an invalid CLI.
                self.assertEqual(rejected.exception.code, 2)
