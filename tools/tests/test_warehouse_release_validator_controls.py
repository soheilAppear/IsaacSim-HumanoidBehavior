# SPDX-License-Identifier: Apache-2.0

"""Replay the native release fixture through the real observer without starting Kit."""

import io  # Capture CLI errors without starting a native application.
import json  # Check the aggregate report survives strict JSON serialization.
import sys  # Limit the tools import path to this validator.
import unittest  # Use the existing offline control suite.
from pathlib import Path  # Resolve imports independently of the launch directory.
from unittest.mock import patch  # Restore the test runner's search path.

import test_warehouse_delivery_controls as warehouse  # Reuse its isolated USD stage and controller dependencies.
from humanoid_test_support import FACIAL_INPUT, FACIAL_LOCOMOTION  # Use the actual FACE sample and recognizer.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import validate_warehouse_delivery as validator  # No native application imports at module scope.
    from gesture_lab.runtime.carry_eye_study import CarryEyeStudy  # Same observer study, without startup imports.


class TestWarehouseReleaseValidator(unittest.TestCase):
    """Drive both scoring rounds and ensure the validator catches misleading results."""

    def setUp(self) -> None:
        self.fixture = warehouse.TestWarehouseDeliveryObserver()  # Share the production observer setup only.
        self.addCleanup(self.fixture.doCleanups)  # Remove callbacks and test doubles even after a failed check.
        self.fixture.setUp()  # Prepare a real observer against the in-memory shelf.
        self.observer = self.fixture.round  # Preserve the observer's own pose window and supported-lift rules.
        self.proxy = validator._ReleaseCheck(
            self.fixture.host, self.fixture.CARTON, self.fixture.monitor, warehouse.GRASP.ContactSample
        )
        self.observer.host = self.proxy  # The independent host must never receive synthetic contacts.
        self.addCleanup(setattr, self.observer, "host", self.fixture.host)  # Restore before observer cleanup.
        self.eyes = None  # Ordinary replay tests continue to run without any eye study.
        self.clock = 0.0  # Keep one simulated eye clock across the two rounds.

    def _tick(self, position: tuple, held: bool, dt: float) -> None:
        """Mirror native order zero input followed by order one observation."""
        status = self.observer.status()  # Read the prior completed pose.
        sign = self.observer.markers.update.call_args.kwargs.get("hint") or "none"  # Inspect actual sign requests.
        self.proxy.observe(self.observer.task.elapsed_s, status, sign)  # Repeated polls must not earn time.
        self.proxy.drive(dt, held, position)  # Use the real contact monitor, including dwell and signal loss.
        if self.eyes is not None:
            self.clock += dt  # Supply a poll even between fresh 25 Hz pairs.
            self.eyes.tick(self.observer.eye_study, self.clock, dt)  # Produce isolated FACE evidence before scoring.
        self.fixture.host._get_object_world_pose.return_value = (position, warehouse.Gf.Quatd(1))  # Upright.
        self.observer.update(dt)  # Run the observer's own contact aggregation and scoring code.

    def test_two_rounds_require_both_blocks_and_a_new_settle(self) -> None:
        self._two_rounds()  # Verify the release-only path still works with no FACE study.

    def test_eye_preview_reverses_dropout_without_changing_release(self) -> None:
        self.eyes = validator._EyeReplay(FACIAL_LOCOMOTION, FACIAL_INPUT.FaceTrackingSample)  # No device.
        self.observer.eye_study = CarryEyeStudy()  # Attach once and require normal observer reset between trials.
        self._two_rounds()  # Exercise fresh and cached eyes alongside both contact failures.
        self.assertFalse(self.observer.status()["carry_eyes"]["rows"])  # A reset clears the prior round.

    def _two_rounds(self) -> None:
        """Keep release verification identical with and without the extra preview."""
        start, end = self.observer.task.pickup_center, self.observer.task.target_center  # Use the authored geometry.
        for number, dt in enumerate((0.005, 0.01), 1):  # Exercise nonintegral 30 Hz sampling at both rates.
            result = self.proxy.begin(number)  # Keep each round's observations distinct.
            if self.eyes is not None:
                duration = self.eyes.schedule(self.clock, drop=number == 2)  # Second free squint loses its ray.
                for _ in range(round(duration / dt)):
                    self._tick(start, False, dt)  # Both palms remain empty throughout the initial preview.
            for _ in range(32):
                self._tick(start, True, dt)  # Cross the opposed-contact dwell at the pickup shelf.
            self.assertTrue(self.proxy._bimanual_grasp_result.contact_supported)  # Confirm genuine qualification.
            high = max(start[2], end[2]) + 0.1  # Lift before moving across the bay.
            current = start  # Never jump vertically between shelves of different height.
            for target in ((*start[:2], high), (*end[:2], high), end):  # Lift, cross and lower in order.
                for i in range(1, 401):
                    point = tuple(a + (b - a) * i / 400 for a, b in zip(current, target, strict=True))
                    self._tick(point, True, dt)  # Traverse using bounded supported displacements.
                current = target  # Continue from the last supported position.
                if self.eyes is not None and target == (*start[:2], high):
                    duration = self.eyes.schedule(self.clock, drop=number == 1)  # Reverse the supported condition.
                    for _ in range(round(duration / dt)):
                        self._tick(current, True, dt)  # Both palms support the lifted carton.
            for _ in range(20):
                self._tick(end, True, dt)  # Complete the set-down before removing support.
            for _ in range(int(3 / dt)):
                self._tick(end, False, dt)  # The fixture changes contacts while the carton stays on the shelf.
            self.assertTrue(result["passed"], result)  # Check every stage before resetting the observer.
            windows = result["windows"]  # Report counts must refer to scoring poses, never physics polls.
            for stage, hint in (("palm", "hands"), ("fault", "contact")):
                window = windows[stage]  # Both independent negative controls must block a complete dwell.
                self.assertEqual(window["hint"], hint)  # Check distinct diagnostics at the same pose.
                self.assertGreater(window["blocked_s"], 0.60)  # Time starts at the first sign-confirmed sample.
                sample_s = 0.035 if dt < 0.01 else 0.04  # The observer reads at most 30 poses per second.
                self.assertAlmostEqual(window["blocked_s"], (window["hint_samples"] - 1) * sample_s)
            self.assertGreaterEqual(result["interrupted_progress"], 0.25)  # A partial dwell actually existed.
            self.assertGreaterEqual(windows["released"]["span_s"] + 1e-9, 0.60)  # A new interval then completed.
            self.assertEqual(self.observer.completed_deliveries, number)  # Never double score a latched delivery.
            self.assertNotIn("point_world", json.dumps(result, allow_nan=False))  # No raw contact payloads.
            self.assertEqual(self.fixture.host._latest_hand_contacts, {"left": [], "right": []})  # No host mutation.
            self.assertFalse(self.fixture.host._bimanual_grasp_result.contact_supported)  # No support leakage.
            if self.eyes is not None:
                score = self.observer.status()["carry_eyes"]  # Use the mission's final aggregate.
                self.eyes.verify(score, number)  # Require independent Forward recognition with or without the ray.
                with self.assertRaisesRegex(RuntimeError, "Wrong ray count"):
                    self.eyes.verify(score, 3 - number)  # Swapping the round labels must fail the validator.
            self.observer.reset()  # Preserve the best score while resetting the observation clock.

    def test_reject_stale_sign_reused_settling_and_false_clearance(self) -> None:
        result = self.proxy.begin(1)  # Supply deliberately inconsistent observer responses to the audit only.
        state = dict(phase="carry", release_gate="hand_contact", placement_hint="hands", settle_progress=0.0)
        self.proxy.drive(0.01, True, (0, 0, 1))  # Begin a supported input sequence.
        self.proxy.drive(0.01, False, (0, 0, 1))  # Leave a single loaded palm.
        with self.assertRaisesRegex(RuntimeError, "hint mismatch"):
            self.proxy.observe(0.1, state, "none")  # The scene failed to display the expected action.
        with self.assertRaisesRegex(RuntimeError, "expected hand_contact"):
            self.proxy.observe(0.2, dict(state, release_gate="clear"), "hands")  # Clearance despite the 2 N palm.
        self.proxy._stage = "released"  # Isolate the independent timing assertion.
        state.update(phase="settling", release_gate="clear", placement_hint=None, settle_progress=0.25)
        with self.assertRaisesRegex(RuntimeError, "reused time"):
            self.proxy.observe(0.3, state, "none")  # The first healthy observation must start at zero.
        self.assertFalse(result["passed"])  # No failed check can set a success flag.

    def test_check_eyes_requires_release_before_native_startup(self) -> None:
        args = ["validate_warehouse_delivery.py", "--output-dir", ".", "--check-eyes"]  # Omit the required switch.
        errors = io.StringIO()  # Check that the CLI explains the exact dependency.
        blocked = patch.dict(sys.modules, isaacsim=None)  # Fail safely on an unexpected native import.
        with patch.object(sys, "argv", args), patch.object(sys, "stderr", errors), blocked:
            with self.assertRaises(SystemExit) as refused:
                validator.main()  # Parser rejection must precede any import of the native application.
        self.assertEqual(refused.exception.code, 2)  # Standard invalid-option exit status.
        self.assertIn("--check-eyes requires --check-release", errors.getvalue())
