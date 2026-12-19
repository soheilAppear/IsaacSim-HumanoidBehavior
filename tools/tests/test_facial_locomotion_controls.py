# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise face recognition and measured motion without a headset or Kit."""

from __future__ import annotations

import importlib.util
import math
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

DIRECTORY = (
    Path(__file__).resolve().parents[2]
    / "source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid"
)
DEPENDENCY_NAME = "isaacsim.robot.policy.examples.interactive.humanoid.gaze_locomotion"
PREVIOUS_DEPENDENCY = sys.modules.get(DEPENDENCY_NAME)
GAZE_SPEC = importlib.util.spec_from_file_location(DEPENDENCY_NAME, DIRECTORY / "gaze_locomotion.py")
GAZE = importlib.util.module_from_spec(GAZE_SPEC)
sys.modules[DEPENDENCY_NAME] = GAZE
GAZE_SPEC.loader.exec_module(GAZE)
SPEC = importlib.util.spec_from_file_location("facial_locomotion_under_test", DIRECTORY / "facial_locomotion.py")
FACE = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = FACE
SPEC.loader.exec_module(FACE)
if PREVIOUS_DEPENDENCY is not None:
    sys.modules[DEPENDENCY_NAME] = PREVIOUS_DEPENDENCY
else:
    del sys.modules[DEPENDENCY_NAME]

EXPRESSIONS = {
    "forward": {"JawDrop": 0.9},
    "back": {"LipPuckerL": 0.9, "LipPuckerR": 0.9},
    "strafe_left": {"MouthLeft": 0.9},
    "strafe_right": {"MouthRight": 0.9},
    "turn_left": {"EyesClosedL": 0.9},
    "turn_right": {"EyesClosedR": 0.9},
}
SQUINT = {"LidTightenerL": 0.8, "LidTightenerR": 0.8, "EyesClosedL": 0.3, "EyesClosedR": 0.3}


class TestFacialLocomotionControls(unittest.TestCase):
    def setUp(self) -> None:
        self.config = FACE.FacialLocomotionConfig(preview=False)
        self.controller = FACE.FacialLocomotion(self.config)
        self.time = 0.0
        self.sequence = 0
        self.pose = (0.0, 0.0, 0.0)

    def tick(self, expression=None, *, wall_dt=0.05, fresh=True, valid=True, sample_changes=None, **kwargs):
        self.time += wall_dt
        self.sequence += int(fresh)
        values = dict.fromkeys(FACE.REQUIRED_WEIGHTS + FACE.SQUINT_WEIGHTS, 0.0)
        if isinstance(expression, str):
            values.update(EXPRESSIONS[expression])
        elif expression is not None:
            values.update(expression)
        sample = SimpleNamespace(
            weights=values,
            valid=valid,
            reason="",
            received_at=self.time,
            age_s=0.0,
            sequence=self.sequence,
        )
        for name, value in (sample_changes or {}).items():
            setattr(sample, name, value)
        arguments = dict(
            sample=sample,
            now_s=self.time,
            dt=0.05,
            pose=self.pose,
            linear_speed_m_s=0.0,
            yaw_speed_rad_s=0.0,
        )
        arguments.update(kwargs)
        return self.controller.update(**arguments)

    def neutral(self):
        result = None
        for _ in range(6):
            result = self.tick()
        self.assertTrue(result.neutral_ready)
        return result

    def activate(self, action):
        self.neutral()
        result = None
        for _ in range(5):
            result = self.tick(action)
        if self.config.control_mode == "step" and action.startswith("turn"):
            self.assertEqual(result.state, "wink_release")
            result = self.tick()
        self.assertEqual(result.activated_action, action)
        return result

    def use_config(self, **kwargs):
        self.config = replace(self.config, **kwargs)
        self.controller = FACE.FacialLocomotion(self.config)

    def diagnose(self, expression=None, *, age_s=0.0, valid=True):
        """Read current gates from a synthetic sample without advancing recognition."""
        values = dict.fromkeys(FACE.REQUIRED_WEIGHTS + FACE.SQUINT_WEIGHTS, 0.0)
        values.update(expression or {})
        sample = SimpleNamespace(
            weights=values,
            valid=valid,
            received_at=self.time - age_s,
            age_s=age_s,
            sequence=self.sequence,
        )
        return self.controller.recognition_diagnostics(sample, now_s=self.time)

    def activate_squint(self):
        self.use_config(forward_gesture="squint")
        self.neutral()
        for _ in range(11):
            result = self.tick(SQUINT)
        self.assertEqual(result.activated_action, "forward")
        return result

    def eye_tick(self, expression=None, **options):
        """Emit a fresh upper-face sample with no inferred lower-face values."""
        weights = dict.fromkeys(FACE.EYE_WEIGHTS, 0.0)
        weights.update(expression or {})
        sample = dict(weights=weights, confidence_upper=1.0, eye_only=True)
        sample.update(options)
        return self.tick(sample_changes=sample)

    def test_eye_only_squint_and_both_winks_in_preview_and_movement(self) -> None:
        for mode in ("hold", "step"):
            for preview in (False, True):
                for action in ("turn_left", "turn_right", "forward"):
                    with self.subTest(mode=mode, preview=preview, action=action):
                        self.use_config(forward_gesture="squint", control_mode=mode, preview=preview)
                        for _ in range(6):
                            neutral = self.eye_tick()
                        self.assertTrue(neutral.neutral_ready)
                        expression = SQUINT if action == "forward" else EXPRESSIONS[action]
                        for _ in range(11):
                            result = self.eye_tick(expression)
                        if mode == "step" and action.startswith("turn"):
                            result = self.eye_tick()
                        self.assertEqual(result.last_action, action)
                        self.assertEqual(result.activation_count, 1)
                        self.assertEqual(any(result.velocity), not preview)
                        if not preview:
                            if action == "turn_right":
                                self.assertLess(result.velocity[2], 0)
                            elif action == "turn_left":
                                self.assertGreater(result.velocity[2], 0)
                            else:
                                self.assertGreater(result.velocity[0], 0)

    def test_eye_only_drops_mouth_commands_and_recovery_requires_new_neutral(self) -> None:
        self.use_config(forward_gesture="squint")
        self.assertEqual(self.activate("strafe_right").activated_action, "strafe_right")
        stopped = self.eye_tick(EXPRESSIONS["strafe_right"], sequence=1)
        self.assertTrue(stopped.stop_immediately)
        self.assertFalse(stopped.neutral_ready)
        for _ in range(20):
            # Even if a caller attaches old mouth weights, only eyes are trusted.
            result = self.eye_tick(dict(MouthRight=1.0, MouthLeft=1.0, LipPuckerL=1.0, LipPuckerR=1.0))
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.activation_count, 1)
        self.assertTrue(result.neutral_ready)
        recovered = self.tick("strafe_left", sample_changes={"sequence": 1})
        self.assertTrue(recovered.stop_immediately)
        for _ in range(20):
            held = self.tick("strafe_left")
            self.assertFalse(held.neutral_ready)
            self.assertFalse(any(held.velocity))
        self.neutral()
        for _ in range(5):
            result = self.tick("strafe_left")
        self.assertEqual(result.activated_action, "strafe_left")

    def test_rejected_squint_cannot_start_forward_and_keeps_other_gestures_available(self) -> None:
        # These resting lid readings exceed both old markers throughout the test.
        resting = {"LidTightenerL": 0.11, "LidTightenerR": 0.09}
        for mode in ("hold", "step"):
            for eye_only in (False, True):
                actions = ("turn_left", "turn_right") if eye_only else (
                    "turn_left", "turn_right", "strafe_left", "strafe_right", "back"
                )
                for action in actions:
                    with self.subTest(mode=mode, eye_only=eye_only, action=action):
                        self.use_config(
                            forward_gesture="squint", squint_enabled=False, control_mode=mode,
                            squint_threshold=0.05, squint_release_threshold=0.025,
                        )
                        tick = self.eye_tick if eye_only else self.tick
                        for _ in range(12):
                            result = tick(resting)
                        self.assertTrue(result.neutral_ready)
                        self.assertEqual(self.diagnose(resting)["gesture"], "neutral")
                        for _ in range(15):
                            result = tick(dict(SQUINT, JawDrop=0.99))
                            self.assertEqual(result.activation_count, 0)
                            self.assertFalse(any(result.velocity))
                        for _ in range(6):
                            tick(resting)
                        if action.startswith("strafe"):
                            name = next(iter(EXPRESSIONS[action]))
                            tick({**resting, name: 0.40})  # Rising lip crosses the release band first.
                        for _ in range(5):
                            result = tick({**resting, **EXPRESSIONS[action]})
                        if mode == "step" and action.startswith("turn"):
                            result = tick(resting)
                        self.assertEqual(result.activated_action, action)
                        self.assertTrue(any(result.velocity))

    def test_rejecting_squint_has_no_effect_on_the_separate_jaw_profile(self) -> None:
        self.use_config(forward_gesture="jaw", squint_enabled=False)
        self.assertEqual(self.activate("forward").activated_action, "forward")
        with self.assertRaises(ValueError):
            replace(self.config, squint_enabled=1)

    def test_preview_blinks_and_eye_only_mouth_stay_inactive_with_rejected_squint(self) -> None:
        self.use_config(forward_gesture="squint", squint_enabled=False, preview=True)
        resting = {"LidTightenerL": 0.95, "LidTightenerR": 0.90}
        for expression in (resting, dict(resting, EyesClosedL=0.9, EyesClosedR=0.9), dict(resting, MouthLeft=1.0)):
            for _ in range(15):
                result = self.eye_tick(expression)
                self.assertEqual(result.activation_count, 0)
                self.assertFalse(any(result.velocity))
        for _ in range(6):
            self.eye_tick(resting)
        for _ in range(5):
            result = self.eye_tick(dict(resting, EyesClosedR=0.85))
        self.assertEqual(result.activated_action, "turn_right")
        self.assertEqual(result.state, "preview")
        self.assertFalse(any(result.velocity))

    def test_eye_only_requires_fresh_complete_eyes_and_rejects_blinks(self) -> None:
        self.use_config(forward_gesture="squint")
        for _ in range(6):
            self.eye_tick()
        for _ in range(15):
            self.assertFalse(any(self.eye_tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9}).velocity))
        for options in (
            {"valid": False},
            {"confidence_upper": 0},
            {"confidence_upper": float("nan")},
            {"age_s": 0.50},
            {"weights": {"EyesClosedL": 0.9}},
            {"eye_only": "true"},
        ):
            with self.subTest(options=options):
                result = self.eye_tick(EXPRESSIONS["turn_left"], **options)
                self.assertEqual(result.state, "unavailable")
                self.assertTrue(result.stop_immediately)
        self.use_config(forward_gesture="jaw")
        self.assertEqual(self.eye_tick().state, "unavailable")

    def test_eye_only_confirmation_does_not_use_repeated_sequence_or_cross_regions(self) -> None:
        self.use_config(forward_gesture="squint")
        for _ in range(6):
            self.eye_tick()
        self.eye_tick(EXPRESSIONS["turn_left"])
        sequence = self.sequence
        for _ in range(12):
            self.assertFalse(any(self.eye_tick(EXPRESSIONS["turn_left"], sequence=sequence).velocity))
        # Full tracking returning mid-wink cannot finish the upper-only timer.
        for _ in range(15):
            result = self.tick("turn_left")
            self.assertEqual(result.activation_count, 0)
        self.neutral()
        for _ in range(5):
            result = self.tick("turn_left")
        self.assertEqual(result.activated_action, "turn_left")

    def regional_tick(self, expression=None, *, eye_only, eye_sequence=None, valid=True):
        """Simulate the receiver's independent full-face and shared eye counters."""
        sequence = self.sequence + 1 if eye_sequence is None else eye_sequence
        if eye_only:
            return self.eye_tick(expression, sequence=sequence, eye_sequence=sequence, valid=valid)
        return self.tick(
            expression, sample_changes={"eye_sequence": sequence, "sequence": 4000 + self.sequence}, valid=valid
        )

    def test_mouth_dropouts_preserve_eye_neutral_confirmation_and_active_hold(self) -> None:
        for gesture, expected in ((SQUINT, "forward"), (EXPRESSIONS["turn_right"], "turn_right")):
            with self.subTest(action=expected):
                self.use_config(forward_gesture="squint", right_wink_confirm_s=0.5)
                for i in range(8):
                    cmd = self.regional_tick(eye_only=bool(i % 2))
                self.assertTrue(cmd.neutral_ready)
                for i in range(21):
                    cmd = self.regional_tick(gesture, eye_only=bool(i % 2))
                    self.assertEqual(cmd.activation_count, int(i >= 10))
                    if i >= 10:
                        self.assertTrue(any(cmd.velocity))
                        self.assertEqual(cmd.target, expected)
                cmd = self.regional_tick(eye_only=False)
                self.assertFalse(any(cmd.velocity))

    def test_mouth_tracking_recovery_cannot_start_or_resume_a_held_lip(self) -> None:
        self.use_config(forward_gesture="squint")
        for _ in range(6):
            self.regional_tick(eye_only=False)
        for _ in range(6):
            cmd = self.regional_tick(EXPRESSIONS["strafe_right"], eye_only=False)
        self.assertEqual(cmd.last_action, "strafe_right")
        cmd = self.regional_tick(eye_only=True)
        self.assertTrue(cmd.stop_immediately)
        for _ in range(15):
            cmd = self.regional_tick(EXPRESSIONS["strafe_right"], eye_only=False)
            self.assertFalse(any(cmd.velocity))
        # An isolated neutral frame cannot arm the newly visible mouth.
        self.regional_tick(eye_only=False)
        for _ in range(8):
            cmd = self.regional_tick(EXPRESSIONS["strafe_right"], eye_only=False)
            self.assertFalse(any(cmd.velocity))
        for _ in range(8):
            self.regional_tick(eye_only=False)
        for _ in range(6):
            cmd = self.regional_tick(EXPRESSIONS["strafe_right"], eye_only=False)
        self.assertEqual(cmd.activation_count, 2)
        self.assertTrue(any(cmd.velocity))

    def test_loss_of_mouth_during_full_face_squint_confirmation_or_active_travel(self) -> None:
        for switch_after in (4, 13):
            with self.subTest(frames_before_mouth_loss=switch_after):
                self.use_config(forward_gesture="squint")
                for _ in range(6):
                    self.regional_tick(eye_only=False)
                for i in range(19):
                    cmd = self.regional_tick(SQUINT, eye_only=i >= switch_after)
                    self.assertEqual(cmd.activation_count, int(i >= 10))
                    if i >= 10:
                        self.assertGreater(cmd.velocity[0], 0)
                cmd = self.regional_tick(SQUINT, eye_only=True, eye_sequence=0)
                self.assertTrue(cmd.stop_immediately)
                self.assertFalse(any(cmd.velocity))

    def test_repeated_eye_frame_and_tracking_loss_cannot_confirm_across_mouth_dropout(self) -> None:
        self.use_config(forward_gesture="squint")
        for _ in range(8):
            self.regional_tick(eye_only=False)
        seq = self.sequence + 1
        self.regional_tick(SQUINT, eye_only=False, eye_sequence=seq)
        for i in range(16):
            cmd = self.regional_tick(SQUINT, eye_only=not i % 2, eye_sequence=seq)
            self.assertFalse(any(cmd.velocity))
        cmd = self.regional_tick(SQUINT, eye_only=True, valid=False)
        self.assertTrue(cmd.stop_immediately)
        for i in range(15):
            cmd = self.regional_tick(SQUINT, eye_only=bool(i % 2))
            self.assertFalse(cmd.neutral_ready)
            self.assertFalse(any(cmd.velocity))

    def test_default_is_hold_preview_with_supported_speeds(self) -> None:
        config = FACE.FacialLocomotionConfig()
        self.assertTrue(config.preview)
        self.assertEqual(config.control_mode, "hold")
        self.assertEqual(config.eye_open_threshold, 0.15)
        self.assertEqual(config.post_blink_wink_confirm_s, 0.5)
        self.assertEqual(config.forward_gesture, "jaw")
        self.assertEqual(
            (config.squint_threshold, config.squint_release_threshold, config.squint_confirm_s), (0.55, 0.3, 0.5)
        )
        self.assertEqual((config.distance_m, config.turn_degrees), (0.15, 10))
        self.assertEqual((config.heading_hold, config.heading_gain, config.heading_max_yaw_speed), (True, 3.0, 0.15))
        self.assertEqual(config.heading_filter_s, 0.15)
        self.assertEqual(
            (config.forward_speed, config.backward_speed, config.lateral_speed, config.yaw_speed),
            (0.20, 0.15, 0.15, 0.25),
        )
        self.assertEqual(FACE.FacialLocomotion().command.velocity, (0, 0, 0))

    def test_configuration_rejects_invalid_numbers_modes_and_thresholds(self) -> None:
        limits = {
            "distance_m": (0, 1.01),
            "turn_degrees": (0, 45.01),
            "forward_speed": (0, 0.651),
            "backward_speed": (0, 0.451),
            "lateral_speed": (0, 0.451),
            "yaw_speed": (0, 0.751),
            "heading_gain": (-0.01, 9.01),
            "heading_max_yaw_speed": (-0.01, 0.401),
            "heading_filter_s": (0.019, 1.001),
            "activation_threshold": (0.39, 1.01),
            "release_threshold": (-0.01, 0.51),
            "eye_open_threshold": (-0.01, 0.351),
            "squint_threshold": (0.049, 1.01),
            "squint_release_threshold": (-0.01, 0.51),
            "squint_confirm_s": (0.299, 1.01),
            "squint_max_eye_closure": (0.099, 0.801),
            "squint_max_eye_difference": (-0.01, 0.501),
            "wink_eye_difference": (-0.01, 1.01),
            "confirm_s": (0.079, 1.01),
            "post_blink_wink_confirm_s": (0.079, 5.01),
            "neutral_s": (0.099, 1.01),
            "max_sample_age_s": (0.049, 1.01),
            "max_gesture_s": (0.399, 5.01),
        }
        for name, invalid in limits.items():
            for value in (*invalid, math.nan, math.inf, True, "1", None):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    replace(self.config, **{name: value})
        for value in ("continuous", None, True, 1):
            with self.subTest(mode=value), self.assertRaises(ValueError):
                replace(self.config, control_mode=value)
        for value in ("both", None, True, 1):
            with self.subTest(forward_gesture=value), self.assertRaises(ValueError):
                replace(self.config, forward_gesture=value)
        with self.assertRaises(ValueError):
            replace(self.config, squint_threshold=0.4, squint_release_threshold=0.4)
        with self.assertRaises(ValueError):
            replace(self.config, activation_threshold=0.4, release_threshold=0.4)
        with self.assertRaises(ValueError):
            replace(self.config, confirm_s=0.8, max_gesture_s=0.8)
        with self.assertRaises(ValueError):
            replace(self.config, confirm_s=0.4, post_blink_wink_confirm_s=0.3)
        with self.assertRaises(ValueError):
            replace(self.config, preview=1)
        for value in (None, 0, 1, "false"):
            with self.subTest(heading_hold=value), self.assertRaises(ValueError):
                replace(self.config, heading_hold=value)
        with self.assertRaises(TypeError):
            FACE.FacialLocomotion({})

    def test_startup_requires_fresh_neutral_before_any_gesture(self) -> None:
        for _ in range(20):
            result = self.tick("forward")
            self.assertEqual(result.activation_count, 0)
        self.neutral()
        self.assertEqual(self.tick("forward").state, "confirming")

    def test_experimental_threefold_requests_preserve_direction_preview_and_loss_stop(self) -> None:
        expected = {
            "forward": (0.60, 0, 0),
            "back": (-0.45, 0, 0),
            "strafe_left": (0, 0.45, 0),
            "strafe_right": (0, -0.45, 0),
            "turn_left": (0, 0, 0.75),
            "turn_right": (0, 0, -0.75),
        }
        for preview in (False, True):
            for action, velocity in expected.items():
                with self.subTest(preview=preview, action=action):
                    self.setUp()
                    self.use_config(
                        preview=preview, forward_speed=0.60, backward_speed=0.45, lateral_speed=0.45, yaw_speed=0.75
                    )
                    command = self.activate(action)
                    self.assertEqual(command.velocity, (0, 0, 0) if preview else velocity)
                    command = self.tick(action, valid=False)
                    self.assertEqual(command.velocity, (0, 0, 0))
                    self.assertTrue(command.stop_immediately)

    def test_optional_calibration_defaults_preserve_shared_threshold(self) -> None:
        for name in (
            "wink_threshold",
            "left_wink_release_threshold",
            "jaw_threshold",
            "pucker_threshold",
            "mouth_side_threshold",
            "right_wink_threshold",
            "right_wink_release_threshold",
            "right_wink_confirm_s",
            "left_wink_opposite_threshold",
            "right_wink_opposite_threshold",
            "right_squint_threshold",
            "right_squint_release_threshold",
            "right_mouth_threshold",
        ):
            self.assertIsNone(getattr(self.config, name))
        for action in EXPRESSIONS:
            self.assertEqual(self.controller._threshold_for(action), self.config.activation_threshold)
        self.assertEqual(self.controller._release_for("EyesClosedR"), self.config.release_threshold)
        self.assertEqual(self.controller._confirmation_for("turn_right"), self.config.confirm_s)

    def test_right_calibration_rejects_invalid_values_and_effective_release_overlap(self) -> None:
        ranges = {
            "wink_threshold": (0.049, 1.001),
            "left_wink_release_threshold": (-0.001, 0.501),
            "right_wink_threshold": (0.049, 1.001),
            "right_wink_release_threshold": (-0.001, 0.501),
            "right_wink_confirm_s": (0.079, 1.001),
            "left_wink_opposite_threshold": (-0.001, 0.981),
            "right_wink_opposite_threshold": (-0.001, 0.981),
            "right_squint_threshold": (0.049, 1.001),
            "right_squint_release_threshold": (-0.001, 0.501),
            "right_mouth_threshold": (0.399, 1.001),
        }
        for name, bounds in ranges.items():
            for value in (*bounds, math.nan, math.inf, True, False, "0.3"):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    replace(self.config, **{name: value})
        with self.assertRaises(ValueError):
            replace(self.config, release_threshold=0.35, right_wink_threshold=0.30)
        with self.assertRaises(ValueError):
            replace(self.config, right_wink_threshold=0.30, right_wink_release_threshold=0.30)
        with self.assertRaises(ValueError):
            replace(self.config, release_threshold=0.45, right_mouth_threshold=0.45)
        with self.assertRaises(ValueError):
            replace(self.config, max_gesture_s=0.45, right_wink_confirm_s=0.50)
        config = replace(
            self.config, release_threshold=0.35, right_wink_threshold=0.30, right_wink_release_threshold=0.20
        )
        self.assertEqual(config.right_wink_threshold, 0.30)

    def test_calibrated_right_wink_uses_longer_confirmation_and_its_own_release(self) -> None:
        self.use_config(
            wink_threshold=0.45,
            release_threshold=0.35,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.20,
            right_wink_confirm_s=0.50,
            right_mouth_threshold=0.55,
        )
        self.neutral()
        expression = {"EyesClosedL": 0.14, "EyesClosedR": 0.31, "MouthRight": 1.0}
        for _ in range(10):
            result = self.tick(expression)
            self.assertEqual(result.activation_count, 0)
            self.assertFalse(any(result.velocity))
        result = self.tick(expression)
        self.assertEqual(result.activated_action, "turn_right")
        self.assertEqual(result.velocity, (0, 0, -self.config.yaw_speed))
        result = self.tick({**expression, "EyesClosedR": 0.25})
        self.assertEqual(result.velocity, (0, 0, -self.config.yaw_speed))
        self.assertEqual(result.activation_count, 1)
        result = self.tick({**expression, "EyesClosedR": 0.19})
        self.assertFalse(any(result.velocity))
        for _ in range(12):
            result = self.tick({"MouthRight": 1.0})
            self.assertEqual(result.activation_count, 1)
            self.assertFalse(any(result.velocity))

    def test_right_calibration_keeps_bilateral_blinks_and_short_tails_still(self) -> None:
        self.use_config(
            wink_threshold=0.45,
            release_threshold=0.35,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.20,
            right_wink_confirm_s=0.50,
        )
        self.neutral()
        for _ in range(12):
            result = self.tick({"EyesClosedL": 0.8, "EyesClosedR": 0.31})
            self.assertEqual(result.state, "blink_pause")
            self.assertEqual(result.activation_count, 0)
        for _ in range(6):
            result = self.tick({"EyesClosedR": 0.31})
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.activation_count, 0)
        self.tick()
        self.assertEqual(self.controller.command.activation_count, 0)

    def test_pending_winks_confirm_through_their_hold_band_after_activation_crossing(self) -> None:
        for action, eye, peak, held, ticks in (
            ("turn_left", "EyesClosedL", 0.46, 0.40, 4),
            ("turn_right", "EyesClosedR", 0.31, 0.28, 10),
        ):
            with self.subTest(action=action):
                self.setUp()
                self.use_config(
                    wink_threshold=0.45,
                    release_threshold=0.35,
                    right_wink_threshold=0.30,
                    right_wink_release_threshold=0.20,
                    right_wink_confirm_s=0.50,
                )
                self.neutral()
                result = self.tick({eye: peak, "MouthRight": 1.0})
                self.assertEqual(result.target, action)
                self.assertEqual(result.activation_count, 0)
                for _ in range(ticks - 1):
                    result = self.tick({eye: held, "MouthRight": 1.0})
                    self.assertEqual(result.state, "confirming")
                    self.assertFalse(any(result.velocity))
                result = self.tick({eye: held, "MouthRight": 1.0})
                self.assertEqual(result.activated_action, action)
                self.assertEqual(result.activation_count, 1)
                self.assertEqual(result.velocity[:2], (0, 0))
                self.assertEqual(result.velocity[2], self.config.yaw_speed * (1 if action == "turn_left" else -1))
                for _ in range(20):
                    result = self.tick({eye: held, "MouthRight": 1.0})
                    self.assertEqual(result.activation_count, 1)
                    self.assertIsNone(result.activated_action)

    def test_pending_right_wink_requires_a_fresh_activation_crossing(self) -> None:
        self.use_config(
            wink_threshold=0.45,
            release_threshold=0.35,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.20,
            right_wink_confirm_s=0.50,
        )
        self.neutral()
        for _ in range(20):
            self.assertEqual(self.tick({"EyesClosedR": 0.28, "MouthRight": 1}).activation_count, 0)
        self.tick({"EyesClosedR": 0.31, "MouthRight": 1}, fresh=False)
        for _ in range(20):
            result = self.tick({"EyesClosedR": 0.28, "MouthRight": 1})
            self.assertEqual(result.activation_count, 0)
            self.assertFalse(any(result.velocity))

    def test_pending_right_wink_seed_is_cleared_by_release_conflict_and_tracking_failure(self) -> None:
        interruptions = (
            ({"EyesClosedR": 0.20}, {}),
            ({"EyesClosedR": 0.28, "EyesClosedL": 0.151}, {}),
            ({"EyesClosedR": 0.9, "EyesClosedL": 0.9}, {}),
            ({"EyesClosedR": 0.28}, {"valid": False}),
            ({"EyesClosedR": 0.28}, {"sample_changes": {"age_s": 0.251}}),
            ({"EyesClosedR": 0.28}, {"enabled": False}),
            ({"EyesClosedR": 0.28}, {"ready": False}),
        )
        for expression, arguments in interruptions:
            with self.subTest(expression=expression, arguments=arguments):
                self.setUp()
                self.use_config(
                    wink_threshold=0.45,
                    release_threshold=0.35,
                    right_wink_threshold=0.30,
                    right_wink_release_threshold=0.20,
                    right_wink_confirm_s=0.50,
                )
                self.neutral()
                self.tick({"EyesClosedR": 0.31})
                for _ in range(5):
                    self.tick({"EyesClosedR": 0.28})
                self.assertFalse(any(self.tick(expression, **arguments).velocity))
                for _ in range(20):
                    result = self.tick({"EyesClosedR": 0.28, "MouthRight": 1})
                    self.assertEqual(result.activation_count, 0)
                    self.assertFalse(any(result.velocity))
                self.neutral()
                self.tick({"EyesClosedR": 0.31})
                for _ in range(10):
                    result = self.tick({"EyesClosedR": 0.28})
                self.assertEqual(result.activated_action, "turn_right")

    def test_post_blink_pending_hysteresis_retains_the_longer_confirmation(self) -> None:
        self.use_config(wink_threshold=0.45, release_threshold=0.35)
        self.neutral()
        self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
        self.tick({"EyesClosedL": 0.46})
        for _ in range(9):
            result = self.tick({"EyesClosedL": 0.40})
            self.assertEqual(result.activation_count, 0)
            self.assertFalse(any(result.velocity))
        self.assertEqual(self.tick({"EyesClosedL": 0.40}).activated_action, "turn_left")

    def test_pending_right_wink_in_hold_band_owns_intent_over_active_lips(self) -> None:
        self.use_config(
            wink_threshold=0.45,
            release_threshold=0.35,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.20,
            right_wink_confirm_s=0.50,
        )
        self.activate("strafe_right")
        self.assertFalse(any(self.tick({"EyesClosedR": 0.31, "MouthRight": 1}).velocity))
        for _ in range(9):
            result = self.tick({"EyesClosedR": 0.28, "MouthRight": 1})
            self.assertEqual(result.target, "turn_right")
            self.assertFalse(any(result.velocity))
        result = self.tick({"EyesClosedR": 0.28, "MouthRight": 1})
        self.assertEqual(result.activated_action, "turn_right")
        self.assertEqual(result.velocity, (0, 0, -self.config.yaw_speed))
        for _ in range(15):
            result = self.tick({"MouthRight": 1})
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.activation_count, 2)

    def test_lower_right_activation_requires_clearly_open_left_eye(self) -> None:
        for mode in ("hold", "step"):
            for mouth in (0.0, 1.0):
                with self.subTest(mode=mode, mouth=mouth):
                    self.setUp()
                    self.use_config(
                        control_mode=mode,
                        wink_threshold=0.45,
                        release_threshold=0.35,
                        right_wink_threshold=0.30,
                        right_wink_release_threshold=0.20,
                        right_wink_confirm_s=0.50,
                        right_mouth_threshold=0.55,
                    )
                    self.neutral()
                    for left in (0.16, 0.20, 0.34):
                        for _ in range(20):
                            result = self.tick({"EyesClosedL": left, "EyesClosedR": 0.31, "MouthRight": mouth})
                            self.assertEqual(result.activation_count, 0)
                            self.assertFalse(any(result.velocity))

    def test_calibrated_active_right_wink_tolerates_small_left_noise_but_stops_above_release(self) -> None:
        self.use_config(
            wink_threshold=0.45,
            release_threshold=0.35,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.20,
            right_wink_confirm_s=0.50,
            right_mouth_threshold=0.55,
        )
        self.neutral()
        for _ in range(11):
            result = self.tick({"EyesClosedL": 0.14, "EyesClosedR": 0.31, "MouthRight": 1.0})
        self.assertEqual(result.activated_action, "turn_right")
        for left in (0.155, 0.16, 0.20):
            result = self.tick({"EyesClosedL": left, "EyesClosedR": 0.31, "MouthRight": 1.0})
            self.assertEqual(result.velocity, (0, 0, -self.config.yaw_speed))
            self.assertEqual(result.activation_count, 1)
            self.assertIsNone(result.activated_action)
        result = self.tick({"EyesClosedL": 0.201, "EyesClosedR": 0.31, "MouthRight": 1.0})
        self.assertEqual(result.velocity, (0, 0, 0))
        self.assertTrue(result.stop_immediately)
        for _ in range(12):
            result = self.tick({"EyesClosedL": 0.34, "EyesClosedR": 0.31, "MouthRight": 1.0})
            self.assertEqual(result.activation_count, 1)
            self.assertFalse(any(result.velocity))
        # Returning only to the continuation band cannot restart a stopped wink.
        for _ in range(12):
            result = self.tick({"EyesClosedL": 0.16, "EyesClosedR": 0.31, "MouthRight": 1.0})
            self.assertEqual(result.activation_count, 1)
            self.assertFalse(any(result.velocity))

    def test_calibrated_wink_takes_priority_over_active_sidestep_without_resuming_leftover_lips(self) -> None:
        self.use_config(
            wink_threshold=0.45,
            release_threshold=0.35,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.20,
            right_wink_confirm_s=0.50,
            right_mouth_threshold=0.55,
        )
        self.activate("strafe_right")
        result = self.tick({"MouthRight": 1.0, "EyesClosedL": 0.16, "EyesClosedR": 0.16})
        self.assertEqual(result.velocity, (0, -self.config.lateral_speed, 0))
        wink = {"EyesClosedL": 0.14, "EyesClosedR": 0.31, "MouthRight": 1.0}
        for index in range(10):
            result = self.tick(wink)
            self.assertEqual(result.state, "confirming")
            self.assertEqual(result.target, "turn_right")
            self.assertEqual(result.velocity, (0, 0, 0))
            self.assertEqual(result.activation_count, 1)
            if index == 0:
                self.assertTrue(result.stop_immediately)
        result = self.tick(wink)
        self.assertEqual(result.activated_action, "turn_right")
        self.assertEqual(result.velocity, (0, 0, -self.config.yaw_speed))
        self.assertEqual(result.activation_count, 2)
        for _ in range(12):
            result = self.tick({"MouthRight": 1.0})
            self.assertEqual(result.velocity, (0, 0, 0))
            self.assertEqual(result.activation_count, 2)
            self.assertIsNone(result.activated_action)
        self.tick()
        for _ in range(5):
            result = self.tick("strafe_right")
        self.assertEqual(result.activated_action, "strafe_right")
        self.assertEqual(result.velocity, (0, -self.config.lateral_speed, 0))
        self.assertEqual(result.activation_count, 3)

    def test_post_blink_recovery_never_shortens_calibrated_right_confirmation(self) -> None:
        self.use_config(
            wink_threshold=0.45,
            release_threshold=0.35,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.20,
            right_wink_confirm_s=0.50,
            post_blink_wink_confirm_s=0.30,
        )
        self.neutral()
        self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
        for _ in range(10):
            self.assertEqual(self.tick({"EyesClosedR": 0.31}).activation_count, 0)
        self.assertEqual(self.tick({"EyesClosedR": 0.31}).activated_action, "turn_right")
        self.assertTrue(self.tick({"EyesClosedR": 0.31}, valid=False).stop_immediately)
        for _ in range(12):
            result = self.tick({"EyesClosedR": 0.31})
            self.assertEqual(result.activation_count, 1)
            self.assertFalse(any(result.velocity))

    def test_right_mouth_calibration_is_independent_of_left_mouth_and_wink(self) -> None:
        self.use_config(mouth_side_threshold=0.45, right_mouth_threshold=0.55, release_threshold=0.35)
        self.neutral()
        for _ in range(8):
            self.assertEqual(self.tick({"MouthRight": 0.50}).activation_count, 0)
        for _ in range(5):
            result = self.tick({"MouthRight": 0.56})
        self.assertEqual(result.activated_action, "strafe_right")
        self.assertEqual(result.velocity, (0, -self.config.lateral_speed, 0))
        self.tick()
        for _ in range(5):
            result = self.tick({"MouthLeft": 0.50})
        self.assertEqual(result.activated_action, "strafe_left")

    def test_step_right_calibration_does_not_treat_active_wink_as_neutral(self) -> None:
        self.use_config(
            control_mode="step",
            wink_threshold=0.45,
            release_threshold=0.35,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.20,
            right_wink_confirm_s=0.50,
        )
        self.neutral()
        expression = {"EyesClosedL": 0.14, "EyesClosedR": 0.31}
        for _ in range(10):
            result = self.tick(expression)
            self.assertEqual(result.activation_count, 0)
        result = self.tick(expression)
        self.assertEqual(result.state, "wink_release")
        self.assertIsNone(result.activated_action)
        self.assertEqual(self.tick({"EyesClosedR": 0.24}).activation_count, 0)
        self.assertEqual(self.tick({"EyesClosedR": 0.19}).activated_action, "turn_right")

    def test_optional_thresholds_reject_invalid_values_and_release_overlap(self) -> None:
        for name in ("wink_threshold", "jaw_threshold", "pucker_threshold", "mouth_side_threshold"):
            with self.subTest(name=name):
                self.assertIsNone(getattr(replace(self.config, **{name: None}), name))
            lower_invalid = 0.049 if name == "wink_threshold" else 0.399
            for value in (True, False, "0.5", math.nan, math.inf, lower_invalid, 1.001):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    replace(self.config, **{name: value})
            with self.subTest(name=name), self.assertRaises(ValueError):
                replace(self.config, release_threshold=0.4, **{name: 0.4})

    def test_calibrated_thresholds_activate_each_expression_independently(self) -> None:
        cases = {
            "turn_left": {"EyesClosedL": 0.60, "EyesClosedR": 0.30},
            "turn_right": {"EyesClosedR": 0.60, "EyesClosedL": 0.16},
            "forward": {"JawDrop": 0.50},
            "back": {"LipPuckerL": 0.44, "LipPuckerR": 0.42},
            "strafe_left": {"MouthLeft": 0.70},
            "strafe_right": {"MouthRight": 0.70},
        }
        for action, values in cases.items():
            with self.subTest(action=action):
                self.setUp()
                self.use_config(
                    wink_threshold=0.55,
                    jaw_threshold=0.45,
                    pucker_threshold=0.40,
                    mouth_side_threshold=0.65,
                    release_threshold=0.35,
                )
                self.neutral()
                for _ in range(5):
                    result = self.tick(values)
                self.assertEqual(result.activated_action, action)
                self.assertEqual(result.activation_count, 1)
                self.assertTrue(any(result.velocity))
                self.assertFalse(any(self.tick().velocity))

    def test_lower_jaw_threshold_does_not_lower_eye_or_side_threshold(self) -> None:
        self.use_config(jaw_threshold=0.45)
        for values in ({"EyesClosedL": 0.5}, {"MouthLeft": 0.5}, {"LipPuckerL": 0.5, "LipPuckerR": 0.5}):
            self.neutral()
            for _ in range(8):
                self.assertEqual(self.tick(values).activation_count, 0)
            self.tick()
        self.neutral()
        for _ in range(5):
            result = self.tick({"JawDrop": 0.5})
        self.assertEqual(result.activated_action, "forward")

    def test_calibrated_bilateral_blink_and_cross_expression_still_rejected(self) -> None:
        self.use_config(wink_threshold=0.55, jaw_threshold=0.45, pucker_threshold=0.40, release_threshold=0.35)
        for values in ({"EyesClosedL": 0.60, "EyesClosedR": 0.6}, {"JawDrop": 0.5, "MouthRight": 0.6}):
            self.neutral()
            for _ in range(8):
                self.assertEqual(self.tick(values).activation_count, 0)
            self.tick()

    def test_calibrated_step_wink_still_waits_for_reopening(self) -> None:
        self.use_config(control_mode="step", wink_threshold=0.55, release_threshold=0.35)
        self.neutral()
        for _ in range(5):
            self.assertEqual(self.tick({"EyesClosedL": 0.6, "EyesClosedR": 0.3}).activation_count, 0)
        self.assertEqual(self.controller.command.state, "wink_release")
        self.assertEqual(self.tick().activated_action, "turn_left")

    def test_brief_expression_does_not_activate(self) -> None:
        for action in EXPRESSIONS:
            with self.subTest(action=action):
                self.setUp()
                self.neutral()
                self.tick(action)
                self.tick(action)
                self.assertEqual(self.tick().activation_count, 0)

    def test_six_hold_directions_have_correct_body_frame_sign_and_speed(self) -> None:
        expected = {
            "forward": (0.20, 0, 0),
            "back": (-0.15, 0, 0),
            "strafe_left": (0, 0.15, 0),
            "strafe_right": (0, -0.15, 0),
            "turn_left": (0, 0, 0.25),
            "turn_right": (0, 0, -0.25),
        }
        for action, velocity in expected.items():
            with self.subTest(action=action):
                self.setUp()
                self.assertEqual(self.activate(action).velocity, velocity)
                self.assertEqual(self.controller.command.activation_count, 1)

    def test_hold_continues_and_fires_once_until_relaxation(self) -> None:
        for action in EXPRESSIONS:
            with self.subTest(action=action):
                self.setUp()
                activation = self.activate(action)
                for _ in range(80):
                    result = self.tick(action)
                    self.assertEqual(result.velocity, activation.velocity)
                    self.assertIsNone(result.activated_action)
                    self.assertEqual(result.activation_count, 1)
                result = self.tick()
                self.assertEqual(result.velocity, (0, 0, 0))
                self.assertFalse(result.busy)
                self.assertFalse(result.stop_immediately)

    def test_hysteresis_keeps_expression_above_release_until_relaxed(self) -> None:
        self.activate("forward")
        self.assertGreater(self.tick({"JawDrop": 0.4}).velocity[0], 0)
        self.assertEqual(self.tick({"JawDrop": 0.24}).velocity, (0, 0, 0))

    def test_gradual_onset_crosses_threshold_without_neutral_deadlock(self) -> None:
        for action in EXPRESSIONS:
            with self.subTest(action=action):
                self.setUp()
                self.neutral()
                for weight in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.9, 0.9):
                    result = self.tick({name: weight for name in EXPRESSIONS[action]})
                self.assertEqual(result.activation_count, 1)
                self.assertTrue(any(result.velocity))

    def test_ordinary_bilateral_blinks_never_fire(self) -> None:
        self.neutral()
        for _ in range(12):
            result = self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
            self.assertEqual(result.activation_count, 0)
        self.neutral()
        self.assertEqual(self.controller.command.activation_count, 0)

    def test_staggered_blinks_reject_short_closure_and_reopening_tails(self) -> None:
        for first, second in (("turn_left", "turn_right"), ("turn_right", "turn_left")):
            with self.subTest(first=first):
                self.setUp()
                self.neutral()
                self.tick(first)
                self.tick(first)
                self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
                for _ in range(6):
                    result = self.tick(second)
                    self.assertEqual(result.activation_count, 0)
                self.neutral()
                self.assertEqual(self.activate(first).activation_count, 1)

    def _osc_tick(self, receiver: object, packet: bytes | None = None) -> tuple:
        """Poll the real Steam Link field cache at 20 Hz without binding a socket."""
        now = self.time + 0.05  # Use the same timestamp for receipt, coverage and controller update.
        if packet is not None:  # A poll without a datagram rereads the existing observation.
            self.assertTrue(receiver.ingest_packet(packet, now_s=now))
        sample = receiver.movement_snapshot(receiver.snapshot(now_s=now), now_s=now)  # Include eye-only fallback.
        return sample, self.tick(sample_changes=vars(sample))  # Preserve both independent sample counters.

    def _arm_split_osc(self, *, eyes_only: bool = False) -> tuple:
        """Use the facial launcher's blink and wink settings with six distinct relaxed samples."""
        from test_face_tracking_input_controls import FACE as transport, eye_frame, frame

        self.use_config(
            forward_gesture="squint",  # Enable the receiver's independent upper-face clock.
            wink_threshold=0.45,  # A clear left wink uses the shared 180 ms confirmation.
            right_wink_threshold=0.30,  # The right wink accepts a smaller closure.
            right_wink_confirm_s=0.25,  # Both normal intervals are shorter than the 500 ms blink guard.
            release_threshold=0.35,  # Match the launcher for the opposite eye.
            right_wink_release_threshold=0.20,  # Keep right closure hysteresis below activation.
        )
        receiver = transport.SteamLinkFaceInput(require_squint=True)  # Decode packets entirely in memory.
        neutral = eye_frame() if eyes_only else frame(LidTightenerL=0.0, LidTightenerR=0.0)
        for _ in range(6):  # First to last sample spans exactly the required neutral interval.
            sample, command = self._osc_tick(receiver, neutral)
        self.assertTrue(command.neutral_ready)  # A failure to arm cannot masquerade as blink rejection.
        return receiver, sample  # Let each test check the next packet against the armed counters.

    def test_split_eye_blink_delays_both_turns_even_with_valid_cached_mouth(self) -> None:
        from test_face_tracking_input_controls import eye_frame, frame

        for eyes_only in (False, True):  # Compare the split full-face stream with the established eye-only path.
            for side, action in (("EyesClosedL", "turn_left"), ("EyesClosedR", "turn_right")):
                with self.subTest(eyes_only=eyes_only, action=action):
                    receiver, armed = self._arm_split_osc(eyes_only=eyes_only)
                    blink = eye_frame(EyesClosedL=0.85, EyesClosedR=0.85, LidTightenerL=0.7, LidTightenerR=0.7)
                    sample, _ = self._osc_tick(receiver, blink)  # The mouth need not update on this tick.
                    self.assertEqual(sample.eye_only, eyes_only)  # A cached mouth remains usable for 250 ms.
                    self.assertEqual(sample.eye_sequence, armed.eye_sequence + 1)  # The blink is fully observed.
                    self.assertEqual(sample.sequence, armed.sequence + int(eyes_only))  # Full counter can lag.
                    encode = eye_frame if eyes_only else frame  # Resume the prior coverage after the blink.
                    wink = encode(LidTightenerL=0.1, LidTightenerR=0.1, **{side: 0.7})
                    for _ in range(10):  # An asymmetric blink tail must never turn before 500 ms.
                        _, cmd = self._osc_tick(receiver, wink)
                        self.assertEqual(cmd.activation_count, 0)
                        self.assertFalse(any(cmd.velocity))
                    _, cmd = self._osc_tick(receiver, wink)  # A sustained unilateral gesture still works.
                    self.assertEqual(cmd.activated_action, action)

    def test_mouth_completion_and_duplicate_polls_cannot_clear_blink_on_partial_eyes(self) -> None:
        from test_face_tracking_input_controls import eye_frame, frame

        receiver, _ = self._arm_split_osc()
        closed = dict(EyesClosedL=0.85, EyesClosedR=0.85, LidTightenerL=0.0, LidTightenerR=0.0)
        self._osc_tick(receiver, frame(**closed))  # Establish the blink on a complete face.
        blink, _ = self._osc_tick(receiver, eye_frame(**closed))  # Start a split update with fresh eyes.
        partial = frame(EyesClosedR=0.05)  # The mouth and both closures arrive without the two lid tighteners.
        split, _ = self._osc_tick(receiver, partial)
        self.assertEqual(split.sequence, blink.sequence + 1)  # Completing the mouth advances only the face.
        self.assertEqual(split.eye_sequence, blink.eye_sequence)  # No new pair of lid tighteners arrived.
        self._osc_tick(receiver)  # Re-reading the same open values cannot prove a genuine reopening.
        for _ in range(7):  # Long enough to exceed ordinary confirmation, shorter than post-blink confirmation.
            _, cmd = self._osc_tick(receiver, frame(EyesClosedR=0.42, LidTightenerL=0.1, LidTightenerR=0.1))
            self.assertEqual(cmd.activation_count, 0)

    def test_complete_eye_reopening_restores_ordinary_wink_timing_before_mouth_update(self) -> None:
        from test_face_tracking_input_controls import eye_frame, frame

        receiver, _ = self._arm_split_osc()
        blink = frame(EyesClosedL=0.85, EyesClosedR=0.85, LidTightenerL=0.7, LidTightenerR=0.7)
        self._osc_tick(receiver, blink)  # A complete full-face blink normally lengthens wink confirmation.
        self._osc_tick(receiver, eye_frame())  # A fresh, complete reopening needs no further mouth evidence.
        wink = frame(EyesClosedR=0.42, LidTightenerL=0.1, LidTightenerR=0.1)
        for _ in range(5):  # The next genuine wink still needs its entire normal 250 ms confirmation.
            _, cmd = self._osc_tick(receiver, wink)
            self.assertEqual(cmd.activation_count, 0)
        _, cmd = self._osc_tick(receiver, wink)
        self.assertEqual(cmd.activated_action, "turn_right")  # A new wink does not inherit the 500 ms delay.

    def test_fresh_eyes_cannot_confirm_a_cached_mouth_gesture(self) -> None:
        from test_face_tracking_input_controls import eye_frame, frame

        receiver, _ = self._arm_split_osc()
        mouth = frame(MouthRight=0.9, LidTightenerL=0.0, LidTightenerR=0.0)  # One qualifying mouth sample.
        self._osc_tick(receiver, mouth)
        for _ in range(4):  # Fresh eyes alone span 200 ms, longer than the ordinary 180 ms confirmation.
            _, cmd = self._osc_tick(receiver, eye_frame())
            self.assertEqual(cmd.activation_count, 0)  # Never count an old mouth value as renewed evidence.
        _, cmd = self._osc_tick(receiver, mouth)  # A fresh full-face sample can complete the existing hold.
        self.assertEqual(cmd.activated_action, "strafe_right")

    def test_one_fresh_clear_reopening_after_blink_allows_next_confirmed_wink(self) -> None:
        self.neutral()
        self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
        for _ in range(8):
            self.assertEqual(self.tick("turn_left").activation_count, 0)
        # A brief full reopening separates the new gesture from the blink tail;
        # the new wink still needs its complete confirmation interval.
        self.tick({"EyesClosedL": 0.05, "EyesClosedR": 0.03})
        for _ in range(4):
            self.assertEqual(self.tick("turn_left").activation_count, 0)
        self.assertEqual(self.tick("turn_left").activated_action, "turn_left")

    def test_cached_or_partial_reopening_does_not_rearm_blink_latch(self) -> None:
        self.neutral()
        self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
        self.tick(fresh=False)
        self.tick({"EyesClosedL": 0.2, "EyesClosedR": 0.2})
        for _ in range(8):
            result = self.tick("turn_right")
            self.assertEqual(result.activation_count, 0)
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.state, "confirming")
            self.assertEqual(result.target, "turn_right")
        self.assertIn("longer after the blink", result.detail)

    def test_sustained_post_blink_wink_activates_once_at_longer_confirmation(self) -> None:
        for action in ("turn_left", "turn_right"):
            with self.subTest(action=action):
                self.setUp()
                self.neutral()
                for _ in range(8):
                    result = self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
                    self.assertFalse(any(result.velocity))
                for _ in range(10):
                    result = self.tick(action)
                    self.assertEqual(result.activation_count, 0)
                    self.assertFalse(any(result.velocity))
                result = self.tick(action)
                self.assertEqual(result.activated_action, action)
                self.assertEqual(result.activation_count, 1)
                self.assertTrue(any(result.velocity))
                for _ in range(20):
                    result = self.tick(action)
                    self.assertEqual(result.activation_count, 1)
                    self.assertIsNone(result.activated_action)
                self.assertFalse(any(self.tick().velocity))

    def test_post_blink_wink_confirmation_restarts_on_ambiguity(self) -> None:
        self.neutral()
        self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
        for _ in range(8):
            self.tick("turn_left")
        self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.4})
        for _ in range(10):
            self.assertEqual(self.tick("turn_left").activation_count, 0)
        self.assertEqual(self.tick("turn_left").activated_action, "turn_left")

    def test_post_blink_cached_or_stale_samples_cannot_complete_wink(self) -> None:
        self.neutral()
        self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
        self.tick("turn_right")
        for _ in range(20):
            self.assertEqual(self.tick("turn_right", fresh=False).activation_count, 0)
        self.tick("turn_right", sample_changes={"age_s": 0.3})
        for _ in range(20):
            result = self.tick("turn_right")
            self.assertEqual(result.activation_count, 0)
            self.assertFalse(any(result.velocity))

    def test_bilateral_closure_during_turn_stops_immediately(self) -> None:
        self.activate("turn_left")
        result = self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
        self.assertEqual(result.velocity, (0, 0, 0))
        self.assertTrue(result.stop_immediately)
        for _ in range(10):
            self.assertEqual(self.tick("turn_right").activation_count, 1)

    def test_two_mouth_expressions_are_ignored_without_latching_neutral(self) -> None:
        for expression in ({"JawDrop": 0.9, "MouthRight": 0.9}, {"MouthLeft": 0.9, "MouthRight": 0.9}):
            with self.subTest(expression=expression):
                self.setUp()
                self.neutral()
                for _ in range(10):
                    self.assertEqual(self.tick(expression).activation_count, 0)

    def test_single_sided_pucker_does_not_move_back(self) -> None:
        self.neutral()
        for _ in range(10):
            self.assertEqual(self.tick({"LipPuckerL": 0.9}).activation_count, 0)

    def test_direct_gesture_switch_stops_then_confirms_without_full_neutral(self) -> None:
        self.activate("forward")
        result = self.tick("strafe_left")
        self.assertTrue(result.stop_immediately)
        self.assertEqual(result.velocity, (0, 0, 0))
        for _ in range(3):
            self.assertEqual(self.tick("strafe_left").activation_count, 1)
        result = self.tick("strafe_left")
        self.assertEqual(result.activated_action, "strafe_left")
        self.assertEqual(result.activation_count, 2)
        self.assertGreater(result.velocity[1], 0)
        self.assertEqual(result.velocity[0], 0)

    def test_weak_eye_onset_recovers_without_neutral_deadlock(self) -> None:
        self.use_config(wink_threshold=0.55, release_threshold=0.35)
        self.neutral()
        for _ in range(4):
            result = self.tick({"EyesClosedL": 0.45, "EyesClosedR": 0.40})
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.activation_count, 0)
        for _ in range(5):
            result = self.tick({"EyesClosedL": 0.8})
        self.assertEqual(result.activated_action, "turn_left")

    def test_partial_opposite_eye_interrupts_confirmation_without_disarming(self) -> None:
        self.use_config(wink_threshold=0.55, release_threshold=0.35)
        self.neutral()
        self.tick({"EyesClosedL": 0.8})
        self.tick({"EyesClosedL": 0.8, "EyesClosedR": 0.4})
        for _ in range(4):
            self.assertEqual(self.tick({"EyesClosedL": 0.8}).activation_count, 0)
        self.assertEqual(self.tick({"EyesClosedL": 0.8}).activated_action, "turn_left")

    def test_wink_priority_accepts_lower_face_crosstalk_without_combining_motion(self) -> None:
        self.neutral()
        for _ in range(5):
            result = self.tick({"EyesClosedR": 0.9, "MouthRight": 1.0, "JawDrop": 0.9})
        self.assertEqual(result.activated_action, "turn_right")
        self.assertEqual(result.velocity, (0, 0, -0.25))
        for _ in range(20):
            result = self.tick({"EyesClosedR": 0.9, "MouthRight": 1.0})
            self.assertEqual(result.velocity, (0, 0, -0.25))
            self.assertEqual(result.activation_count, 1)

    def test_wink_crosstalk_cannot_become_sidestepping_when_eye_reopens(self) -> None:
        self.neutral()
        for _ in range(5):
            self.tick({"EyesClosedR": 0.9, "MouthRight": 1.0})
        for _ in range(15):
            result = self.tick({"MouthRight": 1.0})
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.activation_count, 1)
        self.tick()
        for _ in range(5):
            result = self.tick("strafe_right")
        self.assertEqual(result.activated_action, "strafe_right")

    def test_measured_weak_right_wink_cannot_start_or_leave_a_lingering_sidestep(self) -> None:
        self.use_config(wink_threshold=0.45, mouth_side_threshold=0.45, release_threshold=0.35)
        self.neutral()
        # Observed during the prompted right wink: the eyelid signal is below
        # wink activation but its accompanying lip signal is a strong sidestep.
        for left, right, mouth in ((0.110, 0.223, 0.908), (0.056, 0.190, 0.772), (0.134, 0.286, 0.805)):
            for _ in range(8):
                result = self.tick({"EyesClosedL": left, "EyesClosedR": right, "MouthRight": mouth})
                self.assertEqual(result.activation_count, 0)
                self.assertFalse(any(result.velocity))
                self.assertEqual(result.state, "blink_pause")
        for _ in range(8):
            result = self.tick({"MouthRight": 0.9})
            self.assertEqual(result.activation_count, 0)
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.state, "confirming")
        self.tick()
        for _ in range(5):
            result = self.tick({"EyesClosedL": 0.053, "EyesClosedR": 0.019, "MouthRight": 0.9})
        self.assertEqual(result.activated_action, "strafe_right")
        self.assertEqual(result.velocity, (0, -self.config.lateral_speed, 0))

    def test_partial_eye_closure_pauses_existing_mouth_and_reopens_without_new_event(self) -> None:
        self.use_config(release_threshold=0.35, right_wink_release_threshold=0.20)
        self.activate("strafe_right")
        for _ in range(8):
            result = self.tick({"MouthRight": 0.9, "EyesClosedL": 0.110, "EyesClosedR": 0.223})
            self.assertEqual(result.state, "blink_pause")
            self.assertEqual(result.target, "strafe_right")
            self.assertTrue(result.stop_immediately)
            self.assertFalse(any(result.velocity))
        for _ in range(5):
            result = self.tick({"MouthRight": 0.9, "EyesClosedL": 0.053, "EyesClosedR": 0.019})
        self.assertEqual(result.velocity, (0, -self.config.lateral_speed, 0))
        self.assertEqual(result.activation_count, 1)
        self.assertIsNone(result.activated_action)

    def test_active_mouth_tolerates_small_eye_noise_without_reconfirmation(self) -> None:
        for action in ("forward", "back", "strafe_left", "strafe_right"):
            for eye_noise in ({"EyesClosedL": 0.16}, {"EyesClosedR": 0.16}, {"EyesClosedL": 0.20, "EyesClosedR": 0.20}):
                with self.subTest(action=action, eye_noise=eye_noise):
                    self.setUp()
                    self.use_config(right_wink_release_threshold=0.20)
                    active = self.activate(action)
                    for _ in range(20):
                        result = self.tick({**EXPRESSIONS[action], **eye_noise})
                        self.assertEqual(result.state, "active")
                        self.assertEqual(result.velocity, active.velocity)
                        self.assertEqual(result.activation_count, 1)
                        self.assertIsNone(result.activated_action)

    def test_eye_noise_cannot_start_a_new_mouth_command(self) -> None:
        for action in ("forward", "back", "strafe_left", "strafe_right"):
            for eye in ("EyesClosedL", "EyesClosedR"):
                with self.subTest(action=action, eye=eye):
                    self.setUp()
                    self.use_config(right_wink_release_threshold=0.20)
                    self.neutral()
                    for _ in range(20):
                        result = self.tick({**EXPRESSIONS[action], eye: 0.16})
                        self.assertEqual(result.velocity, (0, 0, 0))
                        self.assertEqual(result.activation_count, 0)

    def test_paused_mouth_requires_clear_eyes_again_before_resuming(self) -> None:
        for eye in ("EyesClosedL", "EyesClosedR"):
            with self.subTest(eye=eye):
                self.setUp()
                self.use_config(right_wink_release_threshold=0.20)
                self.activate("forward")
                result = self.tick({"JawDrop": 0.9, eye: 0.21})
                self.assertEqual(result.state, "blink_pause")
                self.assertTrue(result.stop_immediately)
                self.assertEqual(result.velocity, (0, 0, 0))
                for _ in range(10):
                    self.assertEqual(self.tick({"JawDrop": 0.9, eye: 0.16}).velocity, (0, 0, 0))
                for _ in range(4):
                    self.assertEqual(self.tick({"JawDrop": 0.9, eye: 0.15}).velocity, (0, 0, 0))
                result = self.tick({"JawDrop": 0.9, eye: 0.15})
                self.assertGreater(result.velocity[0], 0)
                self.assertEqual(result.activation_count, 1)
                self.assertIsNone(result.activated_action)

    def test_mouth_conflict_or_direction_change_cannot_inherit_active_eye_tolerance(self) -> None:
        for conflict in (True, False):
            with self.subTest(conflict=conflict):
                self.setUp()
                self.use_config(right_wink_release_threshold=0.20)
                self.activate("forward")
                expression = {"MouthRight": 0.9, "EyesClosedL": 0.16}
                if conflict:
                    expression["JawDrop"] = 0.9
                for _ in range(10):
                    result = self.tick(expression)
                    self.assertEqual(result.velocity, (0, 0, 0))
                    self.assertEqual(result.activation_count, 1)
                for _ in range(10):
                    result = self.tick({"JawDrop": 0.9, "EyesClosedL": 0.16})
                    self.assertEqual(result.velocity, (0, 0, 0))
                    self.assertEqual(result.activation_count, 1)

    def test_active_eye_tolerance_never_tightens_configured_start_gate(self) -> None:
        self.use_config(right_wink_release_threshold=0.10, eye_open_threshold=0.15)
        self.neutral()
        expression = {"JawDrop": 0.9, "EyesClosedL": 0.15, "EyesClosedR": 0.10}
        for _ in range(5):
            result = self.tick(expression)
        self.assertEqual(result.activated_action, "forward")
        for _ in range(10):
            self.assertGreater(self.tick(expression).velocity[0], 0)
        self.assertEqual(self.tick({**expression, "EyesClosedR": 0.101}).velocity, (0, 0, 0))

    def test_active_mouth_eye_tolerance_still_stops_on_blink_or_tracking_loss(self) -> None:
        for invalid in (True, False):
            with self.subTest(invalid=invalid):
                self.setUp()
                self.use_config(right_wink_release_threshold=0.20)
                self.activate("forward")
                noise = {"JawDrop": 0.9, "EyesClosedL": 0.16, "EyesClosedR": 0.16}
                self.assertGreater(self.tick(noise).velocity[0], 0)
                result = (
                    self.tick(noise, valid=False)
                    if invalid
                    else self.tick({"JawDrop": 0.9, "EyesClosedL": 0.9, "EyesClosedR": 0.9})
                )
                self.assertEqual(result.velocity, (0, 0, 0))
                self.assertTrue(result.stop_immediately)
                for _ in range(10):
                    self.assertEqual(self.tick(noise).velocity, (0, 0, 0))

    def test_eye_open_gate_is_configurable_and_does_not_change_step_mode(self) -> None:
        expression = {"JawDrop": 0.9, "EyesClosedR": 0.12}
        for mode, eye_limit, expected_count in (("hold", 0.10, 0), ("hold", 0.15, 1), ("step", 0.10, 1)):
            with self.subTest(mode=mode, eye_limit=eye_limit):
                self.setUp()
                self.use_config(control_mode=mode, eye_open_threshold=eye_limit)
                self.neutral()
                for _ in range(8):
                    result = self.tick(expression)
                self.assertEqual(result.activation_count, expected_count)

    def test_active_mouth_blink_pauses_then_resumes_without_new_activation(self) -> None:
        self.activate("forward")
        for _ in range(3):
            result = self.tick({"JawDrop": 0.9, "EyesClosedL": 0.9, "EyesClosedR": 0.9})
            self.assertEqual(result.state, "blink_pause")
            self.assertEqual(result.target, "forward")
            self.assertTrue(result.stop_immediately)
            self.assertFalse(any(result.velocity))
        for _ in range(4):
            result = self.tick("forward")
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.activation_count, 1)
        result = self.tick("forward")
        self.assertGreater(result.velocity[0], 0)
        self.assertEqual(result.activation_count, 1)
        self.assertIsNone(result.activated_action)

    def test_staggered_blink_during_mouth_hold_keeps_paused_mouth_identity(self) -> None:
        self.activate("forward")
        self.tick({"JawDrop": 0.9, "EyesClosedL": 0.9})
        self.tick({"JawDrop": 0.9, "EyesClosedL": 0.9, "EyesClosedR": 0.9})
        for _ in range(6):
            result = self.tick({"JawDrop": 0.9, "EyesClosedR": 0.9})
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.target, "turn_right")
            self.assertEqual(result.activation_count, 1)
        for _ in range(5):
            result = self.tick("forward")
        self.assertGreater(result.velocity[0], 0)
        self.assertEqual(result.activation_count, 1)
        self.assertIsNone(result.activated_action)

    def test_release_or_tracking_loss_during_blink_cannot_resume_old_mouth(self) -> None:
        for tracking_loss in (False, True):
            with self.subTest(tracking_loss=tracking_loss):
                self.setUp()
                self.activate("forward")
                self.tick({"JawDrop": 0.9, "EyesClosedL": 0.9, "EyesClosedR": 0.9})
                if tracking_loss:
                    self.tick("forward", valid=False)
                    for _ in range(10):
                        self.assertFalse(any(self.tick("forward").velocity))
                else:
                    self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9})
                    for _ in range(6):
                        result = self.tick()
                        self.assertFalse(any(result.velocity))
                    for _ in range(5):
                        result = self.tick("forward")
                    self.assertEqual(result.activated_action, "forward")
                    self.assertEqual(result.activation_count, 2)

    def test_ambiguous_mouth_recovers_to_clean_direction_without_neutral(self) -> None:
        self.neutral()
        for _ in range(10):
            result = self.tick({"JawDrop": 0.9, "MouthRight": 0.9})
            self.assertFalse(any(result.velocity))
        for _ in range(5):
            result = self.tick("forward")
        self.assertEqual(result.activated_action, "forward")

    def test_preview_mouth_blink_resume_never_emits_velocity_or_duplicate_event(self) -> None:
        self.use_config(preview=True)
        self.activate("forward")
        self.tick({"JawDrop": 0.9, "EyesClosedL": 0.9, "EyesClosedR": 0.9})
        for _ in range(10):
            result = self.tick("forward")
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.activation_count, 1)
            self.assertIsNone(result.activated_action)
        self.assertEqual(result.state, "preview")

    def test_preview_recognizes_all_holds_and_always_zeroes_velocity(self) -> None:
        self.use_config(preview=True)
        self.pose = None
        for action in EXPRESSIONS:
            result = self.activate(action)
            self.assertEqual(result.state, "preview")
            for _ in range(10):
                result = self.tick(action)
                self.assertEqual(result.velocity, (0, 0, 0))
                self.assertTrue(result.busy)
                self.assertIsNone(result.activated_action)
            self.assertFalse(self.tick().busy)

    def test_repeated_sample_cannot_finish_confirmation_or_neutral(self) -> None:
        self.tick()
        for _ in range(10):
            self.assertFalse(self.tick(fresh=False).neutral_ready)
        self.neutral()
        self.tick("forward")
        for _ in range(10):
            self.assertEqual(self.tick("forward", fresh=False).activation_count, 0)

    def test_invalid_stale_missing_or_nonfinite_sample_stops(self) -> None:
        cases = [
            {"valid": False},
            {"age_s": 0.251},
            {"received_at": -1},
            {"received_at": math.nan},
            {"sequence": -1},
            {"sequence": True},
            {"weights": {}},
            {"weights": dict.fromkeys(FACE.REQUIRED_WEIGHTS, math.nan)},
            {"weights": dict.fromkeys(FACE.REQUIRED_WEIGHTS, True)},
        ]
        for changes in cases:
            with self.subTest(changes=changes):
                self.setUp()
                self.activate("forward")
                result = self.tick("forward", sample_changes=changes)
                self.assertEqual(result.velocity, (0, 0, 0))
                self.assertTrue(result.stop_immediately)
                for _ in range(10):
                    self.assertEqual(self.tick("forward").activation_count, 1)

    def test_recovery_requires_neutral_then_can_move_again(self) -> None:
        self.activate("forward")
        self.tick(valid=False)
        result = self.activate("back")
        self.assertEqual(result.activation_count, 2)

    def test_readiness_and_explicit_enable_cancel_motion(self) -> None:
        for field in ("ready", "enabled"):
            with self.subTest(field=field):
                self.setUp()
                self.activate("forward")
                result = self.tick("forward", **{field: False})
                self.assertTrue(result.stop_immediately)
                self.assertEqual(result.velocity, (0, 0, 0))

    def test_wall_gap_clock_reversal_and_sequence_restart_cancel(self) -> None:
        for arguments in ({"wall_dt": 0.3}, {"wall_dt": -0.01}, {"sample_changes": {"sequence": 0}}):
            with self.subTest(arguments=arguments):
                self.setUp()
                self.activate("forward")
                result = self.tick("forward", **arguments)
                self.assertEqual(result.velocity, (0, 0, 0))
                self.assertTrue(result.stop_immediately)

    def test_reset_cancels_fault_and_requires_neutral(self) -> None:
        self.activate("forward")
        self.assertEqual(self.tick("forward", pose=None).state, "fault")
        self.assertEqual(self.tick("forward").state, "fault")
        self.controller.reset()
        self.assertEqual(self.tick("forward").activation_count, 0)
        self.assertEqual(self.activate("forward").activation_count, 1)

    def test_invalid_pose_before_activation_never_counts_movement(self) -> None:
        self.pose = None
        self.neutral()
        for _ in range(10):
            result = self.tick("forward")
            self.assertEqual(result.activation_count, 0)
            self.assertEqual(result.velocity, (0, 0, 0))

    def test_hold_has_no_distance_or_time_deadline(self) -> None:
        for action in EXPRESSIONS:
            with self.subTest(action=action):
                self.setUp()
                activated = self.activate(action)
                for index in range(300):
                    self.pose = (index * 0.03, 0, 0)
                    result = self.tick(action)
                    self.assertEqual(result.state, "active")
                    self.assertEqual(result.velocity, activated.velocity)
                    self.assertEqual(result.activation_count, 1)
                    self.assertIsNone(result.activated_action)

    def test_all_established_holds_recover_after_ambiguity_inside_release_band(
        self,
    ) -> None:
        for action in EXPRESSIONS:
            with self.subTest(action=action):
                self.setUp()
                activated = self.activate(action)
                held = dict.fromkeys(EXPRESSIONS[action], 0.4)
                if action.startswith("turn"):
                    opposite = "EyesClosedR" if action == "turn_left" else "EyesClosedL"
                    ambiguous = {**held, opposite: 0.3, "MouthRight": 0.9}
                else:
                    other = "MouthRight" if action == "forward" else "JawDrop"
                    ambiguous = {**held, other: 0.26, "EyesClosedR": 0.2}
                for _ in range(6):
                    paused = self.tick(ambiguous)
                    self.assertFalse(any(paused.velocity))
                    self.assertEqual(paused.target, action)
                    self.assertTrue(paused.stop_immediately)
                for _ in range(4):
                    pending = self.tick(held)
                    self.assertFalse(any(pending.velocity))
                    self.assertEqual(pending.activation_count, 1)
                resumed = self.tick(held)
                self.assertEqual(resumed.velocity, activated.velocity)
                self.assertEqual(resumed.activation_count, 1)
                self.assertIsNone(resumed.activated_action)

    def test_calibrated_right_hold_recovers_without_requiring_activation_weight_again(
        self,
    ) -> None:
        self.use_config(
            wink_threshold=0.45,
            release_threshold=0.35,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.20,
            right_wink_confirm_s=0.50,
        )
        self.neutral()
        for _ in range(11):
            result = self.tick({"EyesClosedR": 0.31, "EyesClosedL": 0.14, "MouthRight": 1})
        self.assertEqual(result.activated_action, "turn_right")
        paused = self.tick({"EyesClosedR": 0.26, "EyesClosedL": 0.21, "MouthRight": 1})
        self.assertFalse(any(paused.velocity))
        # Resume must pass the strict opposite-eye start gate, not the active
        # continuation hysteresis; a new .26 closure cannot activate on its own.
        for _ in range(15):
            result = self.tick({"EyesClosedR": 0.26, "EyesClosedL": 0.16, "MouthRight": 1})
            self.assertFalse(any(result.velocity))
        for _ in range(10):
            result = self.tick({"EyesClosedR": 0.26, "EyesClosedL": 0.14, "MouthRight": 1})
            self.assertFalse(any(result.velocity))
        result = self.tick({"EyesClosedR": 0.26, "EyesClosedL": 0.14, "MouthRight": 1})
        self.assertEqual(result.velocity, (0, 0, -self.config.yaw_speed))
        self.assertEqual(result.activation_count, 1)
        self.assertIsNone(result.activated_action)

    def test_pending_recovery_requires_distinct_fresh_samples(self) -> None:
        self.activate("forward")
        self.tick({"JawDrop": 0.9, "MouthRight": 0.3, "EyesClosedR": 0.2})
        for _ in range(20):
            result = self.tick("forward", fresh=False)
            self.assertFalse(any(result.velocity))
        for _ in range(4):
            self.assertFalse(any(self.tick("forward").velocity))
        self.assertGreater(self.tick("forward").velocity[0], 0)

    def test_mouth_conflict_then_blink_preserves_heading_and_resumes_same_hold(
        self,
    ) -> None:
        self.activate("forward")
        conflict = {"JawDrop": 0.9, "MouthRight": 0.3}
        self.assertFalse(any(self.tick(conflict).velocity))
        for _ in range(4):
            result = self.tick({**conflict, "EyesClosedL": 0.9, "EyesClosedR": 0.9})
            self.assertEqual(result.target, "forward")
            self.assertFalse(any(result.velocity))
        self.pose = (0, 0, 0.2)
        for _ in range(5):
            result = self.tick("forward")
        self.assertGreater(result.velocity[0], 0)
        self.assertLess(result.velocity[2], 0)
        self.assertAlmostEqual(self.controller.heading_status["target_yaw_rad"], 0)
        self.assertEqual(result.activation_count, 1)

    def test_real_release_or_invalid_tracking_discards_each_paused_hold(self) -> None:
        for action in EXPRESSIONS:
            for invalid in (False, True):
                with self.subTest(action=action, invalid=invalid):
                    self.setUp()
                    self.activate(action)
                    if action.startswith("turn"):
                        opposite = "EyesClosedR" if action == "turn_left" else "EyesClosedL"
                        conflict = {**EXPRESSIONS[action], opposite: 0.4}
                    else:
                        other = "MouthRight" if action == "forward" else "JawDrop"
                        conflict = {
                            **EXPRESSIONS[action],
                            other: 0.3,
                            "EyesClosedR": 0.2,
                        }
                    self.assertFalse(any(self.tick(conflict).velocity))
                    self.tick(valid=not invalid)
                    weak_hold = dict.fromkeys(EXPRESSIONS[action], 0.4)
                    for _ in range(15):
                        result = self.tick(weak_hold)
                        self.assertFalse(any(result.velocity))
                        self.assertEqual(result.activation_count, 1)
                    self.assertEqual(self.activate(action).activation_count, 2)

    def test_confirmed_wink_replaces_paused_mouth_identity_and_blocks_lip_crosstalk(
        self,
    ) -> None:
        self.activate("strafe_right")
        self.tick({"MouthRight": 0.9, "JawDrop": 0.3, "EyesClosedR": 0.2})
        for _ in range(5):
            result = self.tick({"MouthRight": 0.9, "EyesClosedR": 0.9})
        self.assertEqual(result.activated_action, "turn_right")
        for _ in range(15):
            result = self.tick("strafe_right")
            self.assertFalse(any(result.velocity))
            self.assertEqual(result.activation_count, 2)
        self.assertEqual(self.activate("strafe_right").activation_count, 3)

    def test_heading_correction_uses_current_robot_heading_for_side_step(self) -> None:
        self.activate("strafe_left")
        self.pose = (0, 0.02, -0.1)
        result = self.tick("strafe_left")
        self.assertGreater(result.velocity[2], 0)
        self.assertLessEqual(result.velocity[2], 0.15)
        self.assertEqual(result.velocity[:2], (0, 0.15))

    def test_configured_heading_feedback_preserves_each_translation_axis_and_cap(self) -> None:
        for action in ("forward", "back", "strafe_left", "strafe_right"):
            with self.subTest(action=action):
                self.setUp()
                self.use_config(heading_gain=9.0, heading_max_yaw_speed=0.4)
                activation = self.activate(action)
                self.pose = (0, 0, -0.2)
                for _ in range(20):
                    result = self.tick(action)
                    self.assertLessEqual(result.velocity[2], 0.4)
                    self.assertEqual(result.velocity[:2], activation.velocity[:2])
                self.assertEqual(result.velocity[2], 0.4)
                self.assertTrue(self.controller.heading_status["active"])
                self.assertAlmostEqual(self.controller.heading_status["error_rad"], 0.2)

    def test_face_heading_can_be_disabled_without_affecting_deliberate_turns(self) -> None:
        for settings in ({"heading_hold": False}, {"heading_gain": 0.0}, {"heading_max_yaw_speed": 0.0}):
            with self.subTest(settings=settings):
                self.setUp()
                self.use_config(**settings)
                self.activate("strafe_left")
                self.pose = (0, 0, -0.2)
                for _ in range(10):
                    self.assertEqual(self.tick("strafe_left").velocity, (0, 0.15, 0))
        self.setUp()
        self.use_config(heading_gain=9.0, heading_max_yaw_speed=0.4)
        self.activate("turn_right")
        self.pose = (0, 0, 0.2)
        self.assertEqual(self.tick("turn_right").velocity, (0, 0, -0.25))
        self.assertFalse(self.controller.heading_status["active"])

    def test_face_heading_filter_setting_controls_response(self) -> None:
        corrections = {}
        for seconds in (0.05, 0.15):
            self.setUp()
            self.use_config(heading_filter_s=seconds, heading_max_yaw_speed=0.4)
            self.activate("forward")
            self.pose = (0, 0, -0.1)
            corrections[seconds] = self.tick("forward").velocity[2]
        self.assertGreater(corrections[0.05], corrections[0.15])
        self.assertGreater(corrections[0.15], 0)

    def test_repeated_mouth_blinks_preserve_original_heading_including_wrap_and_strafe_frame(self) -> None:
        for action in ("forward", "back", "strafe_left", "strafe_right"):
            with self.subTest(action=action):
                self.setUp()
                self.use_config(heading_gain=9.0, heading_max_yaw_speed=0.4)
                self.pose = (0, 0, math.radians(179))
                self.activate(action)
                original = self.controller.heading_status["target_yaw_rad"]
                for yaw in (math.radians(-179), math.radians(-176)):
                    self.tick({**EXPRESSIONS[action], "EyesClosedL": 0.9, "EyesClosedR": 0.9})
                    self.pose = (0, 0, yaw)
                    for _ in range(5):
                        result = self.tick(action)
                    restored = self.controller.heading_status["target_yaw_rad"]
                    difference = (restored - original + math.pi) % (2 * math.pi) - math.pi
                    self.assertAlmostEqual(difference, 0.0)
                    self.assertLess(result.velocity[2], 0)
                    self.assertEqual(result.activation_count, 1)
                    self.assertIsNone(result.activated_action)

    def test_paused_heading_is_discarded_by_neutral_direction_change_and_invalid_input(self) -> None:
        for transition in ("neutral", "direction", "invalid"):
            with self.subTest(transition=transition):
                self.setUp()
                self.activate("forward")
                self.tick({"JawDrop": 0.9, "EyesClosedL": 0.9, "EyesClosedR": 0.9})
                self.pose = (0, 0, 0.3)
                if transition == "invalid":
                    self.tick(valid=False)
                    self.neutral()
                elif transition == "neutral":
                    self.tick()
                action = "back" if transition == "direction" else "forward"
                for _ in range(5):
                    result = self.tick(action)
                self.assertEqual(result.activated_action, action)
                self.assertAlmostEqual(self.controller.heading_status["target_yaw_rad"], 0.3)
                self.assertEqual(result.velocity[2], 0)

    def test_step_wink_fires_only_when_reopened(self) -> None:
        self.use_config(control_mode="step")
        self.neutral()
        for _ in range(8):
            result = self.tick("turn_left")
            self.assertEqual(result.activation_count, 0)
        self.assertEqual(result.state, "wink_release")
        self.assertEqual(self.tick().activated_action, "turn_left")

    def test_step_long_wink_expires_without_turn(self) -> None:
        self.use_config(control_mode="step")
        self.neutral()
        for _ in range(45):
            self.assertEqual(self.tick("turn_left").activation_count, 0)
        self.assertEqual(self.tick().activation_count, 0)

    def test_step_relaxation_allows_move_to_finish_and_busy_ignores_new_gestures(self) -> None:
        self.use_config(control_mode="step")
        self.activate("forward")
        self.pose = (0.05, 0, 0)
        self.assertGreater(self.tick().velocity[0], 0)
        for _ in range(8):
            result = self.tick("turn_left")
            self.assertEqual(result.activation_count, 1)
            self.assertGreater(result.velocity[0], 0)
        self.pose = (0.15, 0, 0)
        result = self.tick()
        self.assertEqual(result.state, "stopping")
        self.assertEqual(result.velocity, (0, 0, 0))
        for _ in range(4):
            result = self.tick()
        self.assertFalse(result.busy)
        self.assertEqual(result.state, "awaiting_neutral")

    def test_step_side_distance_is_projected_along_robot_left_axis(self) -> None:
        for action, y in (("strafe_left", 0.15), ("strafe_right", -0.15)):
            with self.subTest(action=action):
                self.setUp()
                self.use_config(control_mode="step")
                self.activate(action)
                self.pose = (0.2, 0, 0)
                self.assertEqual(self.tick().state, "active")
                self.pose = (0.2, y, 0)
                self.assertEqual(self.tick().state, "stopping")

    def test_step_turn_wraps_angle_and_stops_at_ten_degrees(self) -> None:
        self.use_config(control_mode="step")
        self.pose = (0, 0, math.radians(175))
        self.activate("turn_left")
        self.pose = (0, 0, math.radians(-175))
        self.assertEqual(self.tick().state, "stopping")

    def test_gentle_squint_starts_once_holds_lighter_and_rejects_ordinary_blinks(self) -> None:
        self.use_config(
            forward_gesture="squint",
            squint_threshold=0.10,
            squint_release_threshold=0.04,
            right_squint_threshold=0.09,
            right_squint_release_threshold=0.035,
            eye_open_threshold=0.02,
            squint_max_eye_closure=0.46,
            squint_max_eye_difference=0.17,
        )
        self.neutral()
        for _ in range(20):
            command = self.tick({"LidTightenerL": 0.075, "LidTightenerR": 0.07})
            self.assertEqual(command.activation_count, 0)
            self.assertEqual(command.velocity, (0, 0, 0))
        for _ in range(11):
            command = self.tick({"LidTightenerL": 0.105, "LidTightenerR": 0.095})
        self.assertEqual(command.target, "forward")
        self.assertEqual(command.activation_count, 1)
        for _ in range(20):
            command = self.tick({"LidTightenerL": 0.05, "LidTightenerR": 0.05, "MouthRight": 0.9})
            self.assertGreater(command.velocity[0], 0)
            self.assertEqual(command.activation_count, 1)
        command = self.tick({"LidTightenerL": 0.0, "LidTightenerR": 0.05})
        self.assertEqual(command.velocity, (0, 0, 0))
        self.neutral()
        for _ in range(3):
            command = self.tick({"EyesClosedL": 0.9, "EyesClosedR": 0.9, "LidTightenerL": 0.8, "LidTightenerR": 0.8})
            self.assertEqual(command.velocity, (0, 0, 0))
        self.neutral()
        self.assertEqual(self.controller.command.activation_count, 1)

    def test_released_uneven_eyes_allow_gentle_bilateral_tightening_without_wink_crosstalk(self) -> None:
        # A fitted profile can see almost zero closure during the prompted squint,
        # even though both eyes vary well inside their release ranges during use.
        self.use_config(
            forward_gesture="squint",
            wink_threshold=0.44, left_wink_release_threshold=0.18,
            right_wink_threshold=0.31, right_wink_release_threshold=0.13,
            right_wink_opposite_threshold=0.17, wink_eye_difference=0.24,
            eye_open_threshold=0.02, squint_max_eye_closure=0.28,
            squint_max_eye_difference=0.03, squint_threshold=0.20,
            right_squint_threshold=0.21, squint_release_threshold=0.17,
            right_squint_release_threshold=0.18, squint_confirm_s=0.35,
            right_wink_confirm_s=0.25,
        )
        relaxed = {"EyesClosedL": 0.16, "EyesClosedR": 0.01, "LidTightenerL": 0.14, "LidTightenerR": 0.15}
        for _ in range(12):
            self.assertEqual(self.tick(relaxed).activation_count, 0)
        self.assertTrue(self.controller.command.neutral_ready)

        squint = dict(relaxed, LidTightenerL=0.22, LidTightenerR=0.23)
        for _ in range(7):
            self.assertFalse(any(self.tick(squint).velocity))
        self.assertEqual(self.tick(squint).activated_action, "forward")
        self.assertFalse(any(self.tick(relaxed).velocity))

        # Tight lids during a weak, ambiguous wink must never request Forward.
        for _ in range(12):
            self.assertFalse(any(self.tick(dict(squint, EyesClosedL=0.02, EyesClosedR=0.24)).velocity))
        wink = dict(squint, EyesClosedL=0.05, EyesClosedR=0.32)
        for _ in range(5):
            self.assertFalse(any(self.tick(wink).velocity))
        self.assertEqual(self.tick(wink).activated_action, "turn_right")
        self.assertFalse(any(self.tick(relaxed).velocity))

        self.tick(dict(squint, EyesClosedL=0.8, EyesClosedR=0.8))
        for _ in range(10):
            self.assertFalse(any(self.tick(wink).velocity))
        self.assertEqual(self.tick(wink).activated_action, "turn_right")

    def test_rejected_squint_with_resting_eye_offset_can_still_arm_and_turn(self) -> None:
        self.use_config(
            forward_gesture="squint", squint_enabled=False, eye_open_threshold=0.02,
            wink_threshold=0.44, left_wink_release_threshold=0.18,
            right_wink_threshold=0.31, right_wink_release_threshold=0.13,
            right_wink_opposite_threshold=0.17, wink_eye_difference=0.24,
            right_wink_confirm_s=0.25,
        )
        relaxed = {"EyesClosedL": 0.12, "EyesClosedR": 0.01}
        for _ in range(8):
            self.assertFalse(any(self.tick(relaxed).velocity))
        self.assertTrue(self.controller.command.neutral_ready)
        for _ in range(12):
            self.assertFalse(any(self.tick(dict(relaxed, LidTightenerL=0.8, LidTightenerR=0.8)).velocity))
        for _ in range(6):
            command = self.tick({"EyesClosedL": 0.07, "EyesClosedR": 0.34})
        self.assertEqual(command.activated_action, "turn_right")

    def test_right_wink_after_resting_above_the_strict_open_marker(self) -> None:
        rest = {"EyesClosedL": 0.021, "LidTightenerL": 0.104, "LidTightenerR": 0.216}
        wink = dict(rest, EyesClosedL=0.06, EyesClosedR=0.42)
        blink = dict(rest, EyesClosedL=0.97, EyesClosedR=0.94)
        for squint_enabled in (True, False):
            with self.subTest(squint_enabled=squint_enabled):
                self.use_config(
                    forward_gesture="squint", squint_enabled=squint_enabled, eye_open_threshold=0.02,
                    wink_threshold=0.30, left_wink_release_threshold=0.124,
                    right_wink_threshold=0.176, right_wink_release_threshold=0.098,
                    right_wink_opposite_threshold=0.067, wink_eye_difference=0.192,
                    right_wink_confirm_s=0.25, post_blink_wink_confirm_s=0.5,
                    squint_threshold=0.19, squint_release_threshold=0.16,
                    right_squint_threshold=0.27, right_squint_release_threshold=0.25,
                )
                for _ in range(8):
                    self.assertFalse(any(self.tick(rest).velocity))
                self.assertTrue(self.controller.command.neutral_ready)
                self.tick(blink)
                # A brief resting-looking sample on reopening must not shorten
                # the longer post-blink hold for an asymmetric trailing edge.
                self.tick(rest)
                for _ in range(7):
                    self.assertFalse(any(self.tick(wink).velocity))
                for _ in range(8):
                    self.assertFalse(any(self.tick(rest).velocity))
                for _ in range(5):
                    self.assertFalse(any(self.tick(wink).velocity))
                self.assertEqual(self.tick(wink).activated_action, "turn_right")
                self.assertFalse(any(self.tick(rest).velocity))

    def test_squint_requires_confirmation_then_holds_once_and_relaxes_to_stop(self) -> None:
        self.use_config(forward_gesture="squint")
        self.neutral()
        for _ in range(10):
            result = self.tick(SQUINT)
            self.assertEqual(result.velocity, (0, 0, 0))
        result = self.tick(SQUINT)
        self.assertEqual(result.activated_action, "forward")
        for _ in range(120):
            result = self.tick(SQUINT)
            self.assertGreater(result.velocity[0], 0)
            self.assertEqual(result.activation_count, 1)
        self.assertEqual(self.tick().velocity, (0, 0, 0))

    def test_squint_replaces_jaw_and_ignores_unused_jaw_weight(self) -> None:
        self.use_config(forward_gesture="squint")
        for _ in range(20):
            result = self.tick("forward")
            self.assertEqual(result.activation_count, 0)
        self.assertTrue(result.neutral_ready)
        for _ in range(11):
            result = self.tick(dict(SQUINT, JawDrop=0.9))
        self.assertEqual(result.activated_action, "forward")
        # Old callers can still provide only the original seven channels.
        self.setUp()
        self.neutral()
        legacy = dict.fromkeys(FACE.REQUIRED_WEIGHTS, 0.0)
        legacy["JawDrop"] = 0.9
        for _ in range(5):
            result = self.tick(sample_changes={"weights": legacy})
        self.assertEqual(result.activated_action, "forward")

    def test_subthreshold_samples_break_new_squint_confirmation(self) -> None:
        for mode in ("step", "hold"):
            for preview in (False, True):
                with self.subTest(mode=mode, preview=preview):
                    self.use_config(forward_gesture="squint", control_mode=mode, preview=preview)
                    self.neutral()
                    # One eye returns to the release band after an initial bilateral crossing.
                    self.tick(SQUINT)
                    weak = dict(SQUINT, LidTightenerR=0.4)
                    self.assertNotEqual(self.diagnose(weak)["gesture"], "squint")
                    for _ in range(15):
                        command = self.tick(weak)
                        self.assertFalse(any(command.velocity))
                        self.assertEqual(command.activation_count, 0)
                    # A deliberate hold can start immediately from that partial expression.
                    for _ in range(10):
                        self.assertEqual(self.tick(SQUINT).activation_count, 0)
                    self.assertEqual(self.tick(SQUINT).activated_action, "forward")

    def test_squint_rejects_blinks_one_sided_tightening_and_asymmetric_eyes(self) -> None:
        rejected = (
            dict(SQUINT, EyesClosedL=0.9, EyesClosedR=0.9),
            dict(SQUINT, EyesClosedL=0.56, EyesClosedR=0.56),
            dict(SQUINT, EyesClosedL=0.4, EyesClosedR=0.1),
            dict(SQUINT, LidTightenerL=0.0),
            dict(SQUINT, LidTightenerR=0.0),
        )
        for expression in rejected:
            with self.subTest(expression=expression):
                self.setUp()
                self.use_config(forward_gesture="squint")
                self.neutral()
                for _ in range(20):
                    self.assertEqual(self.tick(expression).activation_count, 0)
        self.setUp()
        self.use_config(forward_gesture="squint")
        self.neutral()
        for _ in range(3):
            self.tick(SQUINT)
        for _ in range(20):
            self.assertEqual(self.tick().activation_count, 0)

    def test_squint_blink_pauses_and_reconfirms_original_heading(self) -> None:
        self.activate_squint()
        heading = self.controller.heading_status["target_yaw_rad"]
        result = self.tick(dict(SQUINT, EyesClosedL=0.9, EyesClosedR=0.9))
        self.assertEqual(result.velocity, (0, 0, 0))
        self.assertTrue(result.stop_immediately)
        self.pose = (0, 0, 0.05)
        for _ in range(10):
            self.assertEqual(self.tick(SQUINT).velocity, (0, 0, 0))
        result = self.tick(SQUINT)
        self.assertGreater(result.velocity[0], 0)
        self.assertEqual(result.activation_count, 1)
        self.assertEqual(self.controller.heading_status["target_yaw_rad"], heading)

    def test_squint_wink_priority_requires_lid_release_before_new_forward(self) -> None:
        for action, eye in (("turn_left", "EyesClosedL"), ("turn_right", "EyesClosedR")):
            with self.subTest(action=action):
                self.setUp()
                self.activate_squint()
                wink = {"LidTightenerL": 0.8, "LidTightenerR": 0.8, eye: 0.9}
                self.assertEqual(self.tick(wink).velocity, (0, 0, 0))
                for _ in range(4):
                    result = self.tick(wink)
                self.assertEqual(result.activated_action, action)
                for _ in range(20):
                    result = self.tick(SQUINT)
                    self.assertEqual(result.velocity, (0, 0, 0))
                    self.assertEqual(result.activation_count, 2)
                self.tick()
                for _ in range(11):
                    result = self.tick(SQUINT)
                self.assertEqual(result.activated_action, "forward")

    def test_squint_tracking_loss_requires_relaxed_lids_and_valid_channels(self) -> None:
        cases = [dict.fromkeys(FACE.REQUIRED_WEIGHTS, 0.0)]
        for name in FACE.SQUINT_WEIGHTS:
            for invalid in (math.nan, math.inf, True, -0.1, 1.1):
                values = dict.fromkeys(FACE.REQUIRED_WEIGHTS + FACE.SQUINT_WEIGHTS, 0.0)
                values.update(SQUINT)
                values[name] = invalid
                cases.append(values)
        for values in cases:
            with self.subTest(values=values):
                self.setUp()
                self.activate_squint()
                result = self.tick(sample_changes={"weights": values})
                self.assertEqual(result.velocity, (0, 0, 0))
                self.assertTrue(result.stop_immediately)
                for _ in range(20):
                    result = self.tick(dict(SQUINT, EyesClosedL=0, EyesClosedR=0))
                    self.assertEqual(result.activation_count, 1)
                    self.assertFalse(result.neutral_ready)
                self.neutral()
                for _ in range(11):
                    result = self.tick(SQUINT)
                self.assertEqual(result.activation_count, 2)

    def test_squint_duplicate_frames_cannot_finish_confirmation(self) -> None:
        self.use_config(forward_gesture="squint")
        self.neutral()
        self.tick(SQUINT)
        for _ in range(20):
            self.assertEqual(self.tick(SQUINT, fresh=False).activation_count, 0)

    def test_squint_owns_forward_despite_incidental_mouth_and_other_gestures_still_work(self) -> None:
        self.activate_squint()
        result = self.tick(dict(SQUINT, MouthRight=0.9))
        self.assertGreater(result.velocity[0], 0)
        self.assertEqual(result.velocity[1:], (0, 0))
        for _ in range(20):
            self.assertEqual(self.tick(dict(SQUINT, MouthRight=0.9)).activation_count, 1)
        for action in ("back", "strafe_left", "strafe_right", "turn_left", "turn_right"):
            with self.subTest(action=action):
                self.setUp()
                self.use_config(forward_gesture="squint")
                self.assertEqual(self.activate(action).activated_action, action)

    def test_squint_starts_with_incidental_mouth_in_hold_and_step(self) -> None:
        for mode in ("hold", "step"):
            for mouth in ("MouthLeft", "MouthRight", "LipPuckerL", "LipPuckerR"):
                with self.subTest(mode=mode, mouth=mouth):
                    self.setUp()
                    self.use_config(forward_gesture="squint", control_mode=mode)
                    self.neutral()
                    self.tick(dict(SQUINT, LidTightenerL=0.4, LidTightenerR=0.4, **{mouth: 0.95}))
                    for _ in range(11):
                        result = self.tick(dict(SQUINT, **{mouth: 0.95}))
                    self.assertEqual(result.activated_action, "forward")
                    self.assertGreater(result.velocity[0], 0)
                    self.assertEqual(result.velocity[1:], (0, 0))

    def test_independent_squint_ranges_activate_hold_and_release_each_eye(self) -> None:
        self.use_config(
            forward_gesture="squint",
            squint_threshold=0.15,
            squint_release_threshold=0.08,
            right_squint_threshold=0.4,
            right_squint_release_threshold=0.2,
        )
        self.neutral()
        # A right lid above its release band cannot seed a new command.
        for _ in range(15):
            result = self.tick({"LidTightenerL": 0.18, "LidTightenerR": 0.3})
            self.assertEqual(result.activation_count, 0)
        for _ in range(11):
            result = self.tick({"LidTightenerL": 0.18, "LidTightenerR": 0.45})
        self.assertEqual(result.activated_action, "forward")
        for _ in range(10):
            result = self.tick({"LidTightenerL": 0.10, "LidTightenerR": 0.25})
            self.assertGreater(result.velocity[0], 0)
            self.assertEqual(result.activation_count, 1)
        result = self.tick({"LidTightenerL": 0.10, "LidTightenerR": 0.20})
        self.assertFalse(any(result.velocity))
        self.assertFalse(
            self.controller._expression_still_held({"LidTightenerL": 0.08, "LidTightenerR": 0.25}, "forward")
        )

    def test_calibrated_wink_opposite_limits_and_contrast_preserve_blink_rejection(self) -> None:
        self.use_config(
            forward_gesture="squint",
            wink_threshold=0.45,
            left_wink_release_threshold=0.20,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.15,
            right_wink_confirm_s=0.50,
            left_wink_opposite_threshold=0.20,
            right_wink_opposite_threshold=0.28,
            wink_eye_difference=0.12,
        )
        self.neutral()
        for _ in range(11):
            result = self.tick({"EyesClosedR": 0.5, "EyesClosedL": 0.25})
        self.assertEqual(result.activated_action, "turn_right")
        self.assertAlmostEqual(self.controller._opposite_eye_limit("turn_right", continuing=True), 0.33)
        result = self.tick({"EyesClosedR": 0.5, "EyesClosedL": 0.30})
        self.assertLess(result.velocity[2], 0)
        # Contrast guards a new ambiguous shape even inside the opposite-eye band.
        result = self.tick({"EyesClosedR": 0.4, "EyesClosedL": 0.30})
        self.assertFalse(any(result.velocity))
        result = self.tick({"EyesClosedR": 0.9, "EyesClosedL": 0.9})
        self.assertFalse(any(result.velocity))
        self.assertEqual(result.activation_count, 1)

    def test_calibrated_eye_release_does_not_change_mouth_release_and_rejects_overlap(self) -> None:
        config = replace(
            self.config,
            wink_threshold=0.16,
            left_wink_release_threshold=0.08,
            right_wink_threshold=0.14,
            right_wink_release_threshold=0.07,
            left_wink_opposite_threshold=0.10,
            right_wink_opposite_threshold=0.12,
        )
        controller = FACE.FacialLocomotion(config)
        self.assertEqual(controller._release_for("MouthLeft"), self.config.release_threshold)
        self.assertEqual(controller._release_for("EyesClosedL"), 0.08)
        for overrides in (
            {"left_wink_release_threshold": 0.16},
            {"left_wink_opposite_threshold": 0.13},
            {"right_wink_opposite_threshold": 0.15},
            {"right_squint_threshold": 0.3, "right_squint_release_threshold": 0.3},
        ):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                replace(config, **overrides)

    def test_diagnostics_show_real_blockers_without_advancing_recognition(self) -> None:
        self.use_config(
            forward_gesture="squint",
            wink_threshold=0.45,
            release_threshold=0.35,
            right_wink_threshold=0.30,
            right_wink_release_threshold=0.20,
            right_wink_confirm_s=0.50,
        )
        self.neutral()
        before = dict(vars(self.controller))
        diagnostic = self.diagnose({"EyesClosedR": 0.31, "EyesClosedL": 0.16})
        self.assertEqual(diagnostic["blocker"], "left_eye")
        self.assertEqual(diagnostic["bars"]["EyesClosedL"]["opposite_limit"], 0.15)
        self.assertEqual(diagnostic["bars"]["EyesClosedR"]["activation"], 0.30)
        self.assertEqual(vars(self.controller), before)
        for expression, gesture, blocker in (
            ({"EyesClosedL": 0.9, "EyesClosedR": 0.9}, "blink", "eye_closure"),
            ({"LidTightenerL": 0.4, "LidTightenerR": 0.4}, "partial_squint", "squint_strength"),
            (dict(SQUINT, MouthRight=0.9), "squint", "none"),
        ):
            with self.subTest(gesture=gesture, blocker=blocker):
                diagnostic = self.diagnose(expression)
                self.assertEqual(diagnostic["gesture"], gesture)
                self.assertEqual(diagnostic["blocker"], blocker)
        for options in ({"age_s": 0.3}, {"valid": False}):
            diagnostic = self.diagnose(SQUINT, **options)
            self.assertFalse(diagnostic["valid"])
            self.assertEqual(diagnostic["weights"], {})
            self.assertEqual(diagnostic["blocker"], "tracking")

    def test_diagnostics_track_confirmation_wink_release_and_asymmetric_squint(self) -> None:
        self.use_config(forward_gesture="squint")
        self.neutral()
        self.tick(SQUINT)
        self.assertEqual(self.diagnose(SQUINT)["blocker"], "confirming")
        for _ in range(10):
            self.tick(SQUINT)
        self.assertEqual(self.diagnose(SQUINT)["blocker"], "none")
        wink = dict(SQUINT, EyesClosedL=0.9, EyesClosedR=0.0)
        self.tick(wink)
        diagnostic = self.diagnose(wink)
        self.assertEqual(diagnostic["gesture"], "left_wink")
        self.assertEqual(diagnostic["blocker"], "confirming")
        self.tick(SQUINT)
        self.assertEqual(self.diagnose(SQUINT)["blocker"], "release_lids")
        self.tick()
        self.assertEqual(self.diagnose(dict(SQUINT, EyesClosedL=0.45, EyesClosedR=0.20))["blocker"], "asymmetry")

    def test_gentle_squint_with_unequal_open_eye_readings(self) -> None:
        for mode in ("hold", "step"):
            with self.subTest(mode=mode):
                self.use_config(
                    control_mode=mode,
                    forward_gesture="squint",
                    eye_open_threshold=0.109,
                    squint_max_eye_difference=0.055,
                    squint_threshold=0.107,
                    squint_release_threshold=0.055,
                    right_squint_threshold=0.368,
                    right_squint_release_threshold=0.341,
                )
                self.neutral()
                gentle = dict(EyesClosedL=0.08, EyesClosedR=0.01, LidTightenerL=0.12, LidTightenerR=0.38)
                for lid, weight, blocker in (
                    ("LidTightenerL", 0.10, "left_squint_strength"),
                    ("LidTightenerR", 0.35, "right_squint_strength"),
                ):
                    partial = {**gentle, lid: weight}
                    for _ in range(12):
                        self.assertEqual(self.tick(partial).activation_count, 0)
                    diagnostic = self.diagnose(partial)
                    self.assertEqual(diagnostic["gesture"], "partial_squint")
                    self.assertEqual(diagnostic["blocker"], blocker)
                # The same difference becomes a blocker when one eye leaves its
                # clearly-open band. Confirmation cannot advance in that state.
                uneven = dict(gentle, EyesClosedL=0.12)
                self.assertEqual(self.diagnose(uneven)["blocker"], "asymmetry")
                for _ in range(12):
                    self.assertEqual(self.tick(uneven).activation_count, 0)
                self.neutral()
                for _ in range(10):
                    self.assertEqual(self.tick(gentle).activation_count, 0)
                command = self.tick(gentle)
                self.assertEqual(command.activated_action, "forward")
                self.assertGreater(command.velocity[0], 0.0)

    def test_squint_preview_and_step_use_same_mapping_and_confirmation(self) -> None:
        for preview in (False, True):
            with self.subTest(preview=preview):
                self.setUp()
                self.use_config(forward_gesture="squint", control_mode="step", preview=preview)
                self.neutral()
                for _ in range(10):
                    self.assertEqual(self.tick(SQUINT).activation_count, 0)
                result = self.tick(SQUINT)
                self.assertEqual(result.activated_action, "forward")
                self.assertEqual(result.velocity, (0, 0, 0) if preview else (self.config.forward_speed, 0, 0))
                result = self.tick()
                if not preview:
                    self.assertGreater(result.velocity[0], 0)
                self.assertEqual(result.activation_count, 1)

    def test_step_timeout_and_unsettled_motion_latch_fault(self) -> None:
        self.use_config(control_mode="step")
        self.activate("forward")
        for _ in range(66):
            result = self.tick()
        self.assertEqual(result.state, "stopping")
        for _ in range(85):
            self.pose = (self.pose[0] + 0.02, 0, 0)
            result = self.tick(linear_speed_m_s=0.4)
        self.assertEqual(result.state, "fault")
        self.assertEqual(result.velocity, (0, 0, 0))

    def test_step_tracking_loss_cancels_despite_gaze_engine_step_independence(self) -> None:
        self.use_config(control_mode="step")
        self.activate("forward")
        result = self.tick(valid=False)
        self.assertEqual(result.velocity, (0, 0, 0))
        self.assertTrue(result.stop_immediately)

    def test_opposite_eye_intent_stops_an_active_hold_before_mouth_completion(self) -> None:
        from test_face_tracking_input_controls import eye_frame, frame  # Decode real split OSC bundles in memory.

        lids = dict(LidTightenerL=0.7, LidTightenerR=0.7)  # Supply both channels required by the squint mode.
        right = frame(EyesClosedR=0.75, **lids)  # A new right turn must earn its own 250 ms confirmation.
        for previous, packet in (("forward", frame(**lids)), ("turn_left", frame(EyesClosedL=0.75, **lids))):
            for split in (False, True):  # Compare a full gesture change and eyes arriving ahead of the mouth.
                with self.subTest(previous=previous, split=split):
                    receiver, _ = self._arm_split_osc()  # Begin with a fully tracked, moving configuration.
                    for _ in range(12):  # Exceed both the left wink and squint confirmation times.
                        prior, active = self._osc_tick(receiver, packet)
                    self.assertEqual((active.state, active.target), ("active", previous))  # No preview shortcut.
                    self.assertTrue(any(active.velocity))  # Confirm a real request existed before the switch.
                    change = eye_frame(EyesClosedR=0.75, **lids) if split else right  # Keep the eyes identical.
                    sample, waiting = self._osc_tick(receiver, change)  # Stop at the first conflicting eye pair.
                    self.assertEqual(sample.eye_sequence, prior.eye_sequence + 1)  # The eyes always refresh.
                    self.assertEqual(sample.sequence, prior.sequence + int(not split))  # The mouth may lag.
                    self.assertEqual((waiting.state, waiting.target), ("confirming", "turn_right"))
                    self.assertTrue(waiting.stop_immediately)  # Preserve the motion engine's hard stop.
                    self.assertEqual(waiting.velocity, (0, 0, 0))  # Never overlap the old and new direction.
                    if split:  # Stop immediately, but count only complete observations toward the new turn.
                        _, waiting = self._osc_tick(receiver, right)  # This is the first complete new pose.
                        self.assertEqual(waiting.progress, 0.0)  # The eye-only update gave no head start.
                    for _ in range(4):  # Four intervals of 50 ms remain below the right-eye deadline.
                        _, pending = self._osc_tick(receiver, right)
                        self.assertFalse(any(pending.velocity))  # No early request in either packet order.
                    _, confirmed = self._osc_tick(receiver, right)  # The fifth interval completes the hold.
                    self.assertEqual(confirmed.activated_action, "turn_right")  # Normal confirmation still works.


if __name__ == "__main__":
    unittest.main()
