# SPDX-License-Identifier: Apache-2.0

"""Check transitions from fast braking to owner-specific acceleration in moving G1 profiles."""

from __future__ import annotations  # Match the bundled Isaac test environment.

import math  # Compute independent exponential reference values.
import unittest  # Reuse the offline integration fixtures with real controller and tensor code.

import test_facial_integration_controls as face_tests  # Supply deterministic full-face packets.
import test_gaze_integration_controls as gaze_tests  # Dispatch actual gaze requests without XR.
from pxr import Gf  # Introduce a measured heading error after the translation starts.


def _advance(host: object, axis: int, *intervals: float) -> float:
    """Hold the current operator request over one or more input intervals."""
    for elapsed in intervals:  # The production filter uses input time while dynamics uses physics time.
        host._teleop_input_dt = elapsed  # Cover slow and fast control callbacks.
        host._smooth_base_command(host._controller_command, 0.005)  # Use the actual moving profile.
    return float(host._base_command[axis])  # Inspect the filtered request sent to the walking policy.


class TestCommandReversal(unittest.TestCase):
    """A residual from a released gesture must not make an opposite request accelerate faster."""

    def setUp(self) -> None:
        self.gaze = gaze_tests.TestGazeIntegrationControls()  # The fixture reports real actions at zero dwell.
        self.gaze.setUp()  # Supply a ready session and stationary measured pose.
        self.gaze._use_fast_hold_profile()  # The faster launcher scales the attack time to 900 ms.
        self.host = self.gaze.ex  # Keep the same filtered command across selections.
        self.gaze.tick()  # Look away once before selecting any action.

    def test_tiny_previous_motion_cannot_skip_the_gaze_start_ramp(self) -> None:
        for start, end, axis in (("forward", "back", 0), ("turn_right", "turn_left", 2)):
            for interval in (0.005, 0.016, 0.05):  # Compare several input rates at the same gesture boundaries.
                with self.subTest(start=start, interval=interval):
                    self.host._base_command.zero_()  # Recreate the same motion from rest.
                    self.gaze.tick(start)  # Use the selected forward or yaw request.
                    _advance(self.host, axis, *([0.05] * 20))  # One second of operator intent.
                    self.gaze.tick()  # A normal look-away releases through the fast filter.
                    residue = _advance(self.host, axis, *([0.05] * 18))  # 900 ms leaves a tiny signed value.
                    self.assertTrue(0 < abs(residue) < 1e-6)  # Exercise the sign change, never an exact zero.
                    target = self.gaze.tick(end).velocity[axis]  # Start the opposite direction.
                    result = _advance(self.host, axis, interval)  # Inspect its very first filtered command.
                    from_rest = target * (1 - math.exp(-interval / 0.90))  # Independent ordinary attack.
                    self.assertAlmostEqual(result, from_rest, delta=1e-6)  # No large first-frame jump.

    def test_direct_reversal_brakes_to_zero_then_accelerates_independently_of_partition(self) -> None:
        self.gaze.tick("forward")  # Acquire a valid action before the direct gaze switch.
        self.host._base_command[0] = 0.6  # A substantial current request takes time to stop.
        start = float(self.host._base_command[0])  # Use the exact representable tensor value at the boundary.
        self.gaze.tick("back")  # No intermediate look-away clears the forward request.
        target = float(self.host._controller_command[0])  # Back is capped independently of Forward.
        crossing = 0.06 * math.log((start - target) / -target)  # First zero of the original release curve.
        for elapsed in (0.01, crossing - 1e-6, crossing, crossing + 1e-6, 0.05):
            with self.subTest(elapsed=elapsed):
                self.host._base_command[0] = start  # Sample each time from exactly the same initial state.
                if elapsed < crossing:
                    expected = target + (start - target) * math.exp(-elapsed / 0.06)  # Preserve hard braking.
                else:
                    expected = target * (1 - math.exp(-(elapsed - crossing) / 0.90))  # Accelerate from zero.
                self.assertAlmostEqual(_advance(self.host, 0, elapsed), expected, delta=1e-7)
        for intervals in ((0.05, 0.05, 0.02), (0.005,) * 24, (0.013, 0.047, 0.035, 0.025)):
            with self.subTest(intervals=intervals):
                self.host._base_command[0] = start  # Different subdivisions of the same 120 ms request.
                expected = target * (1 - math.exp(-(0.12 - crossing) / 0.90))  # One analytic reference.
                self.assertAlmostEqual(_advance(self.host, 0, *intervals), expected, delta=2e-7)

    def test_heading_reversal_uses_the_faster_yaw_correction(self) -> None:
        self.gaze.tick("forward")  # Establish the initial heading.
        self.host._get_g1_base_pose_for_arms.return_value = (Gf.Vec3d(0, 0, 0.8), 0.10)  # Simulate a drift.
        for _ in range(12):
            self.gaze.tick("forward")  # Let the controller observe the sustained heading error.
        correction = float(self.host._controller_command[2])  # Correct the positive drift with negative yaw.
        self.assertLess(correction, -0.1)  # Require a meaningful opposing request.
        self.host._base_command[2] = 0.05  # The previous heading correction still has the opposite sign.
        remaining = 0.05 - 0.06 * math.log1p(0.05 / abs(correction))  # Exclude braking from the new ramp.
        expected = correction * (1 - math.exp(-remaining / 0.10))  # At 3x speed, heading uses 100 ms.
        self.assertAlmostEqual(_advance(self.host, 2, 0.05), expected, delta=1e-7)

    def test_face_reversal_respects_custom_attack_after_natural_release(self) -> None:
        face = face_tests.TestFacialIntegrationControls()  # Use the production facial dispatch and command writer.
        face.setUp()  # Start armed with synthetic, independently timed facial samples.
        face.use_fast_profile()  # Match the moving profile's 750 mrad/s explicit turns.
        face.ex._facial_input.command_attack_s = 0.65  # Distinguish facial onset from gaze or heading feedback.
        face.activate(EyesClosedR=0.9)  # Confirm an initial right turn.
        _advance(face.ex, 2, 0.05)  # Leave a real filtered command.
        face.tick()  # Relax completely so this is a naturally smoothed release.
        _advance(face.ex, 2, 0.05)  # Begin braking.
        for _ in range(2):
            face.tick(EyesClosedL=0.9)  # Left wink needs its own confirmation interval.
            _advance(face.ex, 2, 0.05)  # Continue braking until the new action appears.
        old = float(face.ex._base_command[2])  # Preserve the signed residual at the last pending sample.
        self.assertLess(old, 0.0)  # An immediate stop would hide the sign change.
        target = face.tick(EyesClosedL=0.9).velocity[2]  # Confirm the opposite voluntary turn.
        self.assertGreater(target, 0.0)  # Require a successful new activation.
        remaining = 0.05 - 0.06 * math.log1p(-old / target)  # Only the final fraction accelerates to the left.
        expected = target * (1 - math.exp(-remaining / 0.65))  # Use the owner's configured attack.
        self.assertAlmostEqual(_advance(face.ex, 2, 0.05), expected, delta=1e-7)

    def test_stick_ownership_keeps_its_existing_response_and_brake(self) -> None:
        self.host._hybrid_locomotion.select(  # Deliberately transfer ownership to the controller.
            controller_present=True, controller_valid=True, controller_state="active", sticks_deflected=True
        )
        self.host._base_command[0] = 0.05  # A small positive request predates the reversal.
        self.host._controller_command[0] = -0.35  # Use the unscaled stick reversal.
        expected = -0.35 + 0.4 * math.exp(-0.05 / 0.06)  # The legacy stick filter is unchanged.
        self.assertAlmostEqual(_advance(self.host, 0, 0.05), expected, delta=1e-7)
        self.host._locomotion_brake = True  # An explicit brake must still bypass every ramp.
        self.assertEqual(_advance(self.host, 0, 0.005), 0.0)  # Translation stops on this callback.
