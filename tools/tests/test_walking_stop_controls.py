# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check support-based physical-stop commands without simulator dependencies."""

from __future__ import annotations

import importlib.util
import math
import unittest
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid"
    / "walking_stop.py"
)
SPEC = importlib.util.spec_from_file_location("walking_stop_under_test", MODULE_PATH)
STOP = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(STOP)


class TestWalkingStopControls(unittest.TestCase):
    def setUp(self) -> None:
        self.regulator = STOP.WalkingStopRegulator()

    def tick(self, **overrides):
        values = dict(
            dt=0.05,
            operator_command=(0.0, 0.0, 0.0),
            filtered_command=(0.0, 0.0, 0.0),
            support_pose=(0.0, 0.0, 0.0),
            yaw=0.0,
        )
        values.update(overrides)
        return self.regulator.update(**values)

    def prime(self, pose=(0.0, 0.0, 0.0)):
        for _ in range(21):
            self.tick(support_pose=pose)
        self.assertEqual(self.regulator.status["support_anchor"], pose)

    def hold(self, pose, **kwargs):
        for _ in range(30):
            result = self.tick(support_pose=pose, **kwargs)
        return result

    def test_unassisted_braking_captures_delayed_support_anchor(self):
        for index in range(1, 20):
            pose = (index * 0.005, 0.0, 0.0)
            self.assertEqual(self.tick(support_pose=pose), (0.0, 0.0, 0.0))
            self.assertIsNone(self.regulator.status["support_anchor"])
        self.tick(support_pose=(0.1, 0.0, 0.0))
        self.assertEqual(self.regulator.status["support_anchor"], (0.1, 0.0, 0.0))
        self.hold((0.12, 0.0, 0.0))
        self.assertEqual(self.regulator.status["support_anchor"], (0.1, 0.0, 0.0))

    def test_nonzero_intent_passes_operator_filter_and_resets_anchor(self):
        self.prime()
        self.assertLess(self.hold((0.1, 0.0, 0.0))[0], 0.0)
        for requested in ((0.4, 0, 0), (0, -0.2, 0), (0, 0, 0.4)):
            filtered = tuple(v * 0.5 for v in requested)
            self.assertEqual(
                self.tick(operator_command=requested, filtered_command=filtered, support_pose=None, yaw=math.nan),
                filtered,
            )
            self.assertIsNone(self.regulator.status["support_anchor"])
            self.assertFalse(self.regulator.status["active"])
            self.assertEqual(self.regulator.status["elapsed_s"], 0.0)
        self.prime((0.1, 0.0, 0.0))
        self.assertEqual(self.tick(support_pose=(0.1, 0.0, 0.0)), (0.0, 0.0, 0.0))

    def test_filtered_command_tail_does_not_capture_an_early_anchor(self):
        for tail in ((0.021, 0, 0), (0.015, 0.015, 0), (0, 0, -0.021)):
            self.assertEqual(self.tick(filtered_command=tail), tail)
            self.assertEqual(self.regulator.status["phase"], "command_tail")
            self.assertIsNone(self.regulator.status["support_anchor"])
        self.prime()
        self.assertLess(self.hold((0.1, 0, 0), filtered_command=(0.019, 0, 0))[0], 0.0)
        self.assertEqual(self.regulator.status["effective"], self.regulator.status["correction"])

    def test_stationary_feet_produce_zero_despite_changing_root_heading(self):
        self.prime()
        for index in range(100):
            self.assertEqual(self.tick(yaw=0.3 * math.sin(index * 0.4)), (0.0, 0.0, 0.0))
        self.assertEqual(self.regulator.status["filtered_world_velocity"], (0.0, 0.0))

    def test_support_position_error_remains_after_velocity_returns_to_zero(self):
        self.prime()
        result = self.hold((0.1, 0.0, 0.0))
        self.assertAlmostEqual(self.regulator.status["filtered_world_velocity"][0], 0.0)
        self.assertAlmostEqual(result[0], -1.5 * (0.1 - 0.02), places=4)
        self.assertEqual(self.regulator.status["support_anchor"], (0.0, 0.0, 0.0))

    def test_support_velocity_window_interpolates_irregular_simulation_steps(self):
        elapsed = 0.0
        for dt in (0.07, 0.09, 0.13, 0.06, 0.12, 0.08, 0.11, 0.14, 0.15, 0.13, 0.12):
            elapsed += dt
            self.tick(dt=dt, support_pose=(0.1 * elapsed, -0.05 * elapsed, 0.2 * elapsed))
        status = self.regulator.status
        self.assertAlmostEqual(status["filtered_world_velocity"][0], 0.1)
        self.assertAlmostEqual(status["filtered_world_velocity"][1], -0.05)
        self.assertAlmostEqual(status["filtered_yaw_rate"], 0.2)
        self.assertLess(len(self.regulator._samples), 8)

    def test_return_at_drift_boundary_targets_guard_stance(self):
        # Repeat the measured 12 cm separation between early and guarded stances.
        # The isolated trace tests corrective commands, without moving a robot.
        for tick in range(1, 426):
            elapsed = tick * 0.01
            if elapsed <= 1.0:
                x = 0.12
            elif elapsed <= 1.5:
                x = 0.12 * (1.5 - elapsed) / 0.5
            elif elapsed <= 2.5:
                x = 0.36 * (elapsed - 1.5)
            else:
                x = 0.36 - 0.12 * (elapsed - 2.5)
            guarded = (0.0, 0.0, 0.0) if elapsed >= 1.5 else None
            actor = self.tick(dt=0.01, support_pose=(x, 0.0, 0.0), guard_anchor=guarded)
        self.assertAlmostEqual(x, 0.15)
        self.assertEqual(self.regulator.status["support_anchor"], guarded)
        self.assertAlmostEqual(self.regulator.status["filtered_world_velocity"][0], -0.12)
        self.assertLess(actor[0], 0.0)
        self.assertEqual(self.regulator.status["requested"], (0.0, 0.0, 0.0))

    def test_correction_rotates_world_support_error_into_body_axes(self):
        for yaw, expected in ((0, (-0.2, 0)), (math.pi / 2, (0, 0.2)), (-math.pi / 2, (0, -0.2)), (math.pi, (0.2, 0))):
            with self.subTest(yaw=yaw):
                self.setUp()
                self.prime()
                result = self.hold((1.0, 0.0, 0.0), yaw=yaw)
                for actual, wanted in zip(result[:2], expected):
                    self.assertAlmostEqual(actual, wanted, places=4)

    def test_vector_and_yaw_caps_bound_filtered_corrections(self):
        for sign in (-1, 1):
            self.setUp()
            self.prime()
            result = self.hold((sign, sign, sign))
            self.assertLessEqual(math.hypot(*result[:2]), 0.2 + 1e-12)
            self.assertGreater(math.hypot(*result[:2]), 0.19)
            self.assertAlmostEqual(result[0], result[1])
            self.assertLess(result[0] * sign, 0)
            self.assertLessEqual(abs(result[2]), 0.3)
            self.assertLess(result[2] * sign, -0.29)

    def test_yaw_wrap_preserves_short_error_and_signed_sole_velocity(self):
        self.prime((0.0, 0.0, math.radians(179)))
        result = self.hold((0.0, 0.0, math.radians(-171)))
        self.assertAlmostEqual(self.regulator.status["heading_error_rad"], -math.radians(10))
        self.assertAlmostEqual(self.regulator.status["filtered_yaw_rate"], 0.0)
        self.assertLess(result[2], 0.0)
        self.assertGreater(result[2], -0.3)

    def test_guard_heading_across_wrap_and_reference_release_on_new_intent(self):
        self.prime()
        guard = (0.0, 0.0, math.radians(-173))
        actor = self.hold((0.0, 0.0, math.radians(177)), guard_anchor=guard)
        self.assertAlmostEqual(self.regulator.status["heading_error_rad"], math.radians(10))
        self.assertGreater(actor[2], 0.0)
        self.assertLessEqual(actor[2], self.regulator.max_yaw_speed)
        self.tick(operator_command=(0.4, 0, 0), guard_anchor=guard)
        self.assertIsNone(self.regulator.status["support_anchor"])

    def test_slow_small_support_changes_stay_inside_continuous_deadbands(self):
        self.prime()
        for index in range(1, 21):
            pose = (0.01 * index / 20, 0.0, 0.02 * index / 20)
            self.assertEqual(self.tick(support_pose=pose), (0.0, 0.0, 0.0))
        self.assertEqual(self.hold((0.01, 0.0, 0.02)), (0.0, 0.0, 0.0))
        result = self.hold((0.021, 0.0, 0.051))
        self.assertLess(result[0], 0.0)
        self.assertLess(result[2], 0.0)
        self.assertLess(max(abs(v) for v in result), 0.003)

    def test_lifecycle_and_invalid_input_clear_prior_feedback(self):
        invalid = (
            {"dt": 0},
            {"dt": math.nan},
            {"operator_command": (False, 0, 0)},
            {"filtered_command": (0, math.inf, 0)},
            {"support_pose": None},
            {"support_pose": (0, 0)},
            {"support_pose": (0, 0, math.inf)},
            {"guard_anchor": (0, math.nan, 0)},
            {"yaw": True},
            {"ready": 1},
        )
        for values in invalid:
            self.setUp()
            self.prime()
            self.hold((0.1, 0.0, 0.0))
            with self.subTest(values=values), self.assertRaises(ValueError):
                self.tick(**values)
            self.assertEqual(self.regulator.status["effective"], (0.0, 0.0, 0.0))
            self.assertIsNone(self.regulator.status["support_anchor"])
        self.prime()
        self.hold((0.1, 0.0, 0.0))
        self.assertEqual(self.tick(ready=False, support_pose=None), (0.0, 0.0, 0.0))
        self.assertIsNone(self.regulator.status["support_anchor"])

    def test_early_damping_opposes_only_signed_coast_and_fades_before_the_anchor(self) -> None:
        for sign in (1, -1):  # Run the same trace walking forward and backward at a rotated heading.
            self.regulator = STOP.WalkingStopRegulator.from_settings({"G1_GAZE_EARLY_STOP": "on"})
            move = (sign * 0.8, 0.0, 0.02)  # Small heading assistance must not be replayed as a turn.
            self.assertEqual(self.tick(operator_command=move, filtered_command=move, gaze_owner=True), move)
            braking = []
            for index in range(1, 21):  # At 50 ms, the first complete 0.4 s window ends on sample nine.
                pose = (0.01 * index, sign * 0.04 * index, 0.0)  # World Y is forward, X is lateral sway.
                actor = self.tick(support_pose=pose, yaw=math.pi / 2, gaze_owner=True)
                status = self.regulator.status  # The actor and operator are deliberately different during braking.
                if index < 9:
                    self.assertEqual(actor, STOP.ZERO_COMMAND)
                elif index < 20:
                    self.assertEqual(status["phase"], "damping_coast")
                    self.assertIsNone(status["support_anchor"])  # Do not pull toward the feet at release.
                    self.assertEqual(status["requested"], STOP.ZERO_COMMAND)
                    self.assertEqual(status["filtered"], STOP.ZERO_COMMAND)
                    self.assertEqual(actor[1:], (0.0, 0.0))  # No early steering or lateral intervention.
                    self.assertAlmostEqual(status["correction_world"][0], 0.0)  # Body X is world Y in this trial.
                    self.assertAlmostEqual(status["correction_world"][1], actor[0])
                    braking.append(-sign * actor[0])
                else:
                    self.assertEqual(status["phase"], "regulating")  # Original anchor timing is unchanged.
                    self.assertEqual(status["support_anchor"], pose)
            self.assertTrue(all(0.0 < speed <= 0.20 for speed in braking))
            self.assertLess(braking[-1], max(braking))  # Correction tapers before handing off to the normal loop.

    def test_early_stop_requires_an_eligible_continuous_owner_and_forward_motion(self) -> None:
        for reason in ("off", "stick", "handover", "turn", "reverse", "sideways", "slow", "tail", "reset"):
            with self.subTest(reason=reason):
                self.regulator = STOP.WalkingStopRegulator(early_stop_damping=reason != "off")
                move = (0.0, 0.0, 0.5) if reason == "turn" else (1.0, 0.0, 0.0)
                self.tick(operator_command=move, filtered_command=move, gaze_owner=reason != "stick")
                if reason == "reset":
                    self.regulator.reset()  # A scene change cannot reuse the previous movement.
                speed = {"reverse": -0.5, "sideways": 0.0, "slow": 0.09}.get(reason, 0.6)
                for index in range(1, 19):
                    tail = (0.03, 0.0, 0.0) if reason == "tail" else STOP.ZERO_COMMAND
                    actor = self.tick(
                        support_pose=(speed * index * 0.05, 0.04 * index, 0.0),
                        gaze_owner=not (reason == "handover" and index == 3),  # One lost tick cancels the stop.
                        filtered_command=tail,
                    )
                    self.assertEqual(actor, tail)

    def test_coast_correction_disarms_on_rebound_and_never_exceeds_prior_request(self) -> None:
        self.regulator = STOP.WalkingStopRegulator(early_stop_damping=True, window_s=0.1)
        move = (0.04, 0.0, 0.0)  # A short fixation only accelerated the filter to 4 cm/s.
        self.tick(operator_command=move, filtered_command=move, gaze_owner=True)
        for x in (0.0, 0.05, 0.1, 0.15, 0.20, 0.25):
            result = self.tick(support_pose=(x, 0.0, 0.0), gaze_owner=True)
            self.assertTrue(-0.04 <= result[0] <= 0.0)
        self.assertLess(result[0], 0.0)
        for x in (0.12, 0.0, 0.1, 0.2, 0.3):  # Rebound cancels the correction for the rest of this stop.
            self.assertEqual(self.tick(support_pose=(x, 0.0, 0.0), gaze_owner=True), STOP.ZERO_COMMAND)

    def test_early_damping_switches_reject_ambiguous_values(self) -> None:
        self.assertFalse(STOP.WalkingStopRegulator.from_settings({}).early_stop_damping)
        with self.assertRaises(ValueError):
            STOP.WalkingStopRegulator.from_settings({"G1_GAZE_EARLY_STOP": "sometimes"})
        with self.assertRaises(ValueError):
            STOP.WalkingStopRegulator(early_stop_damping="0")
        with self.assertRaises(ValueError):
            self.tick(gaze_owner=1)
        self.assertEqual(self.regulator.status["phase"], "invalid")

    def test_configuration_validation_and_defensive_status(self):
        for field in (
            "linear_gain",
            "yaw_gain",
            "linear_damping",
            "yaw_damping",
            "braking_s",
            "window_s",
            "filter_s",
            "max_linear_speed",
            "max_yaw_speed",
            "position_deadband",
            "heading_deadband",
            "linear_deadband",
            "yaw_deadband",
            "tail_threshold",
        ):
            for value in (-0.1, math.nan, math.inf, True, None):
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    STOP.WalkingStopRegulator(**{field: value})
        for field in ("filter_s", "window_s"):
            with self.assertRaises(ValueError):
                STOP.WalkingStopRegulator(**{field: 0})
        self.prime()
        result = self.hold((0.1, 0.0, 0.0))
        status = self.regulator.status
        self.assertEqual(status["requested"], (0.0, 0.0, 0.0))
        self.assertEqual(status["filtered"], (0.0, 0.0, 0.0))
        self.assertEqual(status["correction"], result)
        status["support_anchor"] = (9, 9, 9)
        self.assertEqual(self.regulator.status["support_anchor"], (0.0, 0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
