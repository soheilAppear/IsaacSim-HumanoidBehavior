# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise production facial ownership, gaze coexistence and reset safety."""

from __future__ import annotations

import math
import os
import types
import unittest
from unittest.mock import Mock, patch

import numpy as np
import torch
from humanoid_test_support import FACIAL_INPUT, FACIAL_INTEGRATION, HUMANOID, Array
from pxr import Gf


class TestFacialIntegrationControls(unittest.TestCase):
    def make_example(self, *, preview: bool = False, **overrides):
        """Build the real humanoid with deterministic facial and gaze settings."""
        environment = {
            "G1_LOCOMOTION_INPUT": "gaze",
            "G1_TELEOP_SPEED_SCALE": "1",
            "G1_GESTURE_WALKING": "1",
            "G1_GAZE_PREVIEW": "1" if preview else "0",
            "G1_GAZE_MODE": "hold",
            "G1_GAZE_CONTROLLER_OVERRIDE": "0",
            "G1_GAZE_DWELL_S": "0",
            "G1_GAZE_HEADING_HOLD": "1",
            "G1_GAZE_HEADING_GAIN": "3.0",
            "G1_GAZE_HEADING_MAX_YAW_SPEED": "0.15",
            "G1_FACE_ENABLED": "1",
            "G1_FACE_PREVIEW": "1" if preview else "0",
            "G1_FACE_MODE": "hold",
            "G1_FACE_FORWARD_GESTURE": "jaw",
            "G1_FACE_CONFIRM_S": "0.08",
            "G1_FACE_NEUTRAL_S": "0.10",
            "G1_FACE_FORWARD_SPEED": "0.20",
            "G1_FACE_BACKWARD_SPEED": "0.15",
            "G1_FACE_LATERAL_SPEED": "0.15",
            "G1_FACE_YAW_SPEED": "0.25",
            "G1_FACE_COMMAND_ATTACK_S": "0.30",
            "G1_OPTICAL_HANDS_ONLY": "0",
            "G1_GRASP_MODE": "physical",
            "G1_WEBCAM_ENABLED": "0",
        }
        environment.update(overrides)
        with patch.dict(os.environ, environment):
            return HUMANOID.HumanoidExample()

    def setUp(self) -> None:
        self.ex = self.make_example()
        self.time = 10.0
        self.sequence = 0
        self.weights = {name: 0.0 for name in FACIAL_INPUT.EXPRESSION_NAMES}
        self.valid = True
        self.sample_age = 0.0
        self.ex._physics_ready = True
        self.ex._timeline_stopped = False
        self.ex._base_command = torch.zeros(3)
        self.ex._controller_command = torch.zeros(3)
        self.ex._keyboard_command = torch.zeros(3)
        self.ex._eye_gaze_tracker = types.SimpleNamespace(
            read_control_ray=Mock(return_value=None),
            control_session_ready=Mock(return_value=True),
            control_occlusion_distance=Mock(return_value=None),
            update=Mock(),
        )
        self.ex._gaze_controls = Mock()
        self.ex._gaze_controls.hit_test_face_toggle.return_value = False
        self.ex._navigation_scene = Mock()
        self.ex._get_g1_base_pose_for_arms = Mock(return_value=(Gf.Vec3d(0, 0, 0.8), 0.0))
        robot = Mock()
        robot.is_physics_tensor_entity_valid.return_value = True
        robot.get_velocities.return_value = (Array([[0.0, 0.0, 0.0]]), Array([[0.0, 0.0, 0.0]]))
        self.ex.g1 = types.SimpleNamespace(
            robot=robot,
            forward=Mock(),
            uses_explicit_body_efforts=True,
            apply_body_efforts=Mock(),
            invalidate_physics_state=Mock(),
        )
        self.ex._update_headset_gait_command = Mock(return_value=1.0)
        self.ex._log_physics_step_error = Mock()
        self.ex._pause_faulted_articulation = Mock()
        self.ex._facial_input.receiver = Mock()
        self.ex._facial_input.receiver.poll.side_effect = self.sample
        self.ex._facial_input.receiver.diagnostics.return_value = {"port": 9015, "started": True}
        self.ex._get_xr_input_device = Mock(side_effect=AssertionError("Face control cannot require hand devices"))
        self.ex._read_tracked_controller_stick = Mock(side_effect=AssertionError("Stick override is disabled"))
        self.ex.set_facial_locomotion_enabled(True)

    def sample(self, *, now_s: float):
        """Supply fresh hardware-shaped observations to the production state machine."""
        self.sequence += 1
        return FACIAL_INPUT.FaceTrackingSample(
            weights=dict(self.weights),
            valid=self.valid,
            reason="Fresh test face" if self.valid else "Face tracking is stale",
            received_at=now_s - self.sample_age,
            age_s=self.sample_age,
            confidence_upper=0.9,
            confidence_lower=0.9,
            sequence=self.sequence,
        )

    def tick(self, *, elapsed: float = 0.05, **weights):
        """Run actual humanoid dispatch with an independently controlled receipt clock."""
        self.weights = {name: 0.0 for name in FACIAL_INPUT.EXPRESSION_NAMES}
        self.weights.update(weights)
        if self.ex._facial_input.controller.config.forward_gesture == "squint":
            for name in FACIAL_INPUT.SQUINT_EXPRESSION_NAMES:
                self.weights.setdefault(name, 0.0)
        self.time += elapsed
        with patch.object(FACIAL_INTEGRATION.time, "monotonic", return_value=self.time), patch.object(
            HUMANOID.time, "perf_counter", return_value=self.time
        ):
            self.ex._update_controller_command(0.005)
        return self.ex._facial_input.controller.command

    def activate(self, **weights):
        """Complete neutral and deliberate confirmation with distinct samples."""
        for _ in range(4):
            self.tick()
        for _ in range(3):
            command = self.tick(**weights)
        self.assertEqual(command.activation_count, 1)
        self.assertIsNone(self.ex._articulation_health_fault)
        return command

    def assert_zero_buffers(self) -> None:
        """Check every legacy body-intent buffer is cleared."""
        for value in (self.ex._base_command, self.ex._controller_command, self.ex._keyboard_command):
            np.testing.assert_array_equal(value.numpy(), (0, 0, 0))

    def use_fast_profile(self) -> None:
        """Install constructor-derived faster controllers on the ready input fixture."""
        fast = self.make_example(G1_TELEOP_SPEED_SCALE="3")
        for name in ("_teleop_speed_scale", "_command_attack_time", "_command_release_time", "_gaze_locomotion"):
            setattr(self.ex, name, getattr(fast, name))
        self.ex._facial_input.controller = fast._facial_input.controller

    def test_face_owns_body_while_gaze_buttons_are_bypassed(self) -> None:
        self.ex._update_gaze_locomotion = Mock()
        command = self.activate(JawDrop=0.9)
        self.assertEqual(command.last_action, "forward")
        np.testing.assert_allclose(self.ex._controller_command.numpy(), (0.2, 0, 0))
        self.ex._update_gaze_locomotion.assert_not_called()
        self.ex._get_xr_input_device.assert_not_called()
        self.ex._read_tracked_controller_stick.assert_not_called()
        self.assertTrue(self.ex._hand_tracking_arm_control_enabled)
        self.assertTrue(self.ex._controller_arm_control_enabled)
        self.assertTrue(self.ex._finger_control_enabled)

    def test_squint_profile_wires_transport_status_hud_and_physical_intent(self) -> None:
        squint = self.make_example(G1_FACE_FORWARD_GESTURE="squint")
        self.assertTrue(squint._facial_input.receiver.require_squint)
        self.assertEqual(squint.facial_locomotion_status()["forward_gesture"], "squint")
        self.assertEqual(squint.facial_locomotion_status()["thresholds"]["squint"], 0.55)
        self.ex._facial_input.controller = squint._facial_input.controller
        self.ex._update_gaze_locomotion = Mock()
        for _ in range(4):
            self.tick()
        for _ in range(12):
            command = self.tick(JawDrop=0.9)
        self.assertEqual(command.activation_count, 0)
        self.assert_zero_buffers()
        expression = dict(LidTightenerL=0.8, LidTightenerR=0.8, EyesClosedL=0.25, EyesClosedR=0.25)
        for _ in range(10):
            command = self.tick(**expression)
            self.assertEqual(command.activation_count, 0)
        for _ in range(3):
            command = self.tick(**expression)
        self.assertEqual(command.activation_count, 1)
        self.assertEqual(command.target, "forward")
        np.testing.assert_allclose(self.ex._controller_command.numpy(), (0.2, 0, 0))
        self.ex._update_gaze_locomotion.assert_not_called()
        self.ex._gaze_controls.update_facial.assert_called_with(command, forward_gesture="squint")
        self.assertTrue(self.ex._hand_tracking_arm_control_enabled)
        self.assertTrue(self.ex._finger_control_enabled)
        command = self.tick()
        self.assertFalse(any(command.velocity))
        np.testing.assert_array_equal(self.ex._controller_command.numpy(), (0, 0, 0))

    def test_squint_configuration_and_legacy_receiver_selection(self) -> None:
        self.assertFalse(self.make_example()._facial_input.receiver.require_squint)
        for name, value in (
            ("G1_FACE_FORWARD_GESTURE", "unknown"),
            ("G1_FACE_SQUINT_THRESHOLD", "nan"),
            ("G1_FACE_SQUINT_RELEASE_THRESHOLD", "0.8"),
            ("G1_FACE_SQUINT_CONFIRM_S", "0"),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                self.make_example(**{name: value})

    def test_faster_profile_and_independent_right_calibration_reach_controller(self) -> None:
        calibrated = self.make_example(
            G1_TELEOP_SPEED_SCALE="3",
            G1_FACE_RIGHT_WINK_THRESHOLD="0.30",
            G1_FACE_RIGHT_WINK_RELEASE_THRESHOLD="0.20",
            G1_FACE_RIGHT_WINK_CONFIRM_S="0.50",
            G1_FACE_RIGHT_MOUTH_THRESHOLD="0.55",
        )
        config = calibrated._facial_input.controller.config
        np.testing.assert_allclose(
            (config.forward_speed, config.backward_speed, config.lateral_speed, config.yaw_speed),
            (0.60, 0.45, 0.45, 0.75),
        )
        self.assertEqual(config.right_wink_threshold, 0.30)
        self.assertEqual(config.right_wink_release_threshold, 0.20)
        self.assertEqual(config.right_wink_confirm_s, 0.50)
        self.assertEqual(config.right_mouth_threshold, 0.55)
        self.assertTrue(calibrated._hand_tracking_arm_control_enabled)
        self.assertTrue(calibrated._finger_control_enabled)

    def test_face_inherits_effective_heading_profile_and_disable_setting(self) -> None:
        for overrides, expected in (
            ({}, (True, 3.0, 0.15)),
            ({"G1_TELEOP_SPEED_SCALE": "3"}, (True, 9.0, 0.40)),
            (
                {"G1_TELEOP_SPEED_SCALE": "3", "G1_GAZE_HEADING_GAIN": "1", "G1_GAZE_HEADING_MAX_YAW_SPEED": "0.05"},
                (True, 3.0, 0.15),
            ),
            ({"G1_GAZE_HEADING_HOLD": "0"}, (False, 3.0, 0.15)),
        ):
            with self.subTest(overrides=overrides):
                example = self.make_example(**overrides)
                config = example._facial_input.controller.config
                self.assertEqual(config.heading_hold, expected[0])
                self.assertAlmostEqual(config.heading_gain, expected[1])
                self.assertAlmostEqual(config.heading_max_yaw_speed, expected[2])
                self.assertAlmostEqual(config.heading_filter_s, 0.15 / example._teleop_speed_scale)

    def test_face_command_attack_is_bounded_and_reported(self) -> None:
        for value in ("0.10", "0.30", "0.65", "1.0"):
            with self.subTest(value=value):
                example = self.make_example(G1_FACE_COMMAND_ATTACK_S=value)
                self.assertEqual(example._facial_input.command_attack_s, float(value))
                self.assertEqual(example.facial_locomotion_status()["command_attack_s"], float(value))
        for value in ("bad", "", "nan", "inf", "-inf", "0.09", "1.01"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "G1_FACE_COMMAND_ATTACK_S"):
                    self.make_example(G1_FACE_COMMAND_ATTACK_S=value)

    def test_face_command_attack_defaults_without_a_launcher(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop("G1_FACE_COMMAND_ATTACK_S", None)
            integration = FACIAL_INTEGRATION.FacialLocomotionIntegration(self.ex)
        self.assertEqual(integration.command_attack_s, 0.30)

    def test_face_translations_use_prompt_onset_and_keep_faster_heading_correction(self) -> None:
        for action, weights, translation in (
            ("forward", {"JawDrop": 0.9}, (0.60, 0)),
            ("back", {"LipPuckerL": 0.9, "LipPuckerR": 0.9}, (-0.45, 0)),
            ("strafe_left", {"MouthLeft": 0.9}, (0, 0.45)),
            ("strafe_right", {"MouthRight": 0.9}, (0, -0.45)),
        ):
            with self.subTest(action=action):
                self.setUp()
                self.use_fast_profile()
                self.activate(**weights)
                self.ex._get_g1_base_pose_for_arms.return_value = (Gf.Vec3d(0, 0, 0.8), 0.10)
                for _ in range(120):
                    command = self.tick(**weights)
                self.assertEqual(command.target, action)
                np.testing.assert_allclose(command.velocity, (*translation, -0.40))
                heading = self.ex.facial_locomotion_status()["heading"]
                self.assertTrue(heading["active"])
                self.assertAlmostEqual(heading["error_rad"], -0.10)
                self.assertAlmostEqual(heading["correction_rad_s"], -0.40)
                self.ex._teleop_input_dt = 0.03
                self.ex._smooth_base_command(self.ex._controller_command, 0.005)
                np.testing.assert_allclose(
                    self.ex._base_command.numpy(),
                    (
                        *[value * (1 - math.exp(-0.03 / 0.30)) for value in translation],
                        -0.40 * (1 - math.exp(-0.03 / 0.10)),
                    ),
                    rtol=1e-6,
                )
                before_release = self.ex._base_command.clone()
                self.tick()
                self.ex._smooth_base_command(self.ex._controller_command, 0.005)
                np.testing.assert_allclose(
                    self.ex._base_command.numpy(), before_release.numpy() * math.exp(-0.03 / 0.06), rtol=1e-6
                )
                self.valid = False
                self.tick()
                self.assert_zero_buffers()

    def test_face_explicit_turn_uses_facial_attack_without_heading_ramp(self) -> None:
        self.use_fast_profile()
        self.activate(EyesClosedL=0.9)
        self.assertFalse(self.ex.facial_locomotion_status()["heading"]["active"])
        self.ex._teleop_input_dt = 0.03
        self.ex._smooth_base_command(self.ex._controller_command, 0.005)
        np.testing.assert_allclose(
            self.ex._base_command.numpy(), (0, 0, 0.75 * (1 - math.exp(-0.03 / 0.30))), rtol=1e-6
        )

    def test_custom_face_attack_changes_only_the_active_facial_ramp(self) -> None:
        self.use_fast_profile()
        self.ex._facial_input.command_attack_s = 0.65
        self.activate(EyesClosedL=0.9)
        self.ex._teleop_input_dt = 0.03
        self.ex._smooth_base_command(self.ex._controller_command, 0.005)
        self.assertAlmostEqual(float(self.ex._base_command[2]), 0.75 * (1 - math.exp(-0.03 / 0.65)), places=6)

        # Invalid input removes active ownership; an old facial setting cannot
        # accelerate a later non-facial command through the common filter.
        self.valid = False
        self.tick()
        self.assertNotEqual(self.ex._facial_input.controller.command.state, "active")
        self.ex._smooth_base_command(torch.tensor([0, 0, 1.20]), 0.005)
        self.assertAlmostEqual(float(self.ex._base_command[2]), 1.20 * (1 - math.exp(-0.03 / 0.90)), places=6)

    def test_stale_face_heading_cannot_change_joystick_or_disabled_face_response(self) -> None:
        self.use_fast_profile()
        self.activate(JawDrop=0.9)
        self.assertTrue(self.ex._facial_input.controller.heading_status["active"])
        self.ex._teleop_input_dt = 0.03
        # Keep old active face state but give a tracked stick explicit ownership.
        self.ex._hybrid_locomotion.select(
            controller_present=True, controller_valid=True, controller_state="active", sticks_deflected=True
        )
        self.ex._smooth_base_command(torch.tensor([0.60, 0, 0.40]), 0.005)
        np.testing.assert_allclose(
            self.ex._base_command.numpy(), np.asarray((0.60, 0, 0.40)) * (1 - math.exp(-0.03 / 0.30)), rtol=1e-6
        )
        self.ex._base_command[:] = 0
        self.ex._facial_input.enabled = False
        self.ex._hybrid_locomotion.reset()
        self.ex._smooth_base_command(torch.tensor([0, 0, 1.20]), 0.005)
        np.testing.assert_allclose(
            self.ex._base_command.numpy(), (0, 0, 1.20 * (1 - math.exp(-0.03 / 0.90))), rtol=1e-6
        )

    def test_disabled_face_falls_through_to_existing_gaze_dispatch(self) -> None:
        self.ex.set_facial_locomotion_enabled(False)
        self.ex._update_gaze_locomotion = Mock()
        self.tick(JawDrop=0.9)
        self.ex._update_gaze_locomotion.assert_called_once_with(0.005)
        self.assertFalse(self.ex._facial_input.enabled)

    def test_wink_can_turn_without_a_valid_open_eye_gaze_ray(self) -> None:
        self.ex._eye_gaze_tracker.read_control_ray.return_value = None
        command = self.activate(EyesClosedL=0.9)
        self.assertEqual(command.last_action, "turn_left")
        np.testing.assert_allclose(self.ex._controller_command.numpy(), (0, 0, 0.25))
        self.assertTrue(self.ex._eye_gaze_tracker.control_session_ready.called)

    def test_preview_reports_expression_and_clears_all_motion_intent(self) -> None:
        preview = self.make_example(preview=True)
        self.ex._facial_input.controller = preview._facial_input.controller
        self.ex._base_command[:] = 0.4
        self.ex._controller_command[:] = 0.4
        self.ex._keyboard_command[:] = 0.4
        command = self.activate(MouthRight=0.9)
        self.assertEqual(command.last_action, "strafe_right")
        self.assertEqual(command.velocity, (0, 0, 0))
        self.assert_zero_buffers()
        self.ex.g1.robot.get_velocities.assert_not_called()
        self.assertEqual(preview._g1_locomotion, "stationary")

    def test_relaxation_stops_hold_and_next_gesture_requires_only_confirmation(self) -> None:
        self.activate(JawDrop=0.9)
        self.ex._base_command[:] = self.ex._controller_command
        command = self.tick()
        self.assertEqual(command.velocity, (0, 0, 0))
        np.testing.assert_array_equal(self.ex._controller_command.numpy(), (0, 0, 0))
        # A deliberate release keeps the established fast stopping filter;
        # invalid tracking bypasses it and clears the base immediately.
        self.ex._teleop_input_dt = 0.02
        values = []
        for _ in range(10):
            self.ex._smooth_base_command(self.ex._controller_command, 0.005)
            values.append(float(self.ex._base_command[0]))
        self.assertTrue(all(a > b > 0 for a, b in zip([0.2, *values], values)))
        self.assertLess(values[-1], 0.01)
        # Releasing stops the old command, but must not lock out a new one.
        # The new expression still needs fresh, sustained confirmation.
        command = self.tick(MouthLeft=0.9)
        self.assertEqual(command.state, "confirming")
        self.assertEqual(command.activation_count, 1)
        self.assertEqual(command.velocity, (0, 0, 0))
        for _ in range(2):
            command = self.tick(MouthLeft=0.9)
        self.assertEqual(command.activation_count, 2)
        self.assertEqual(command.last_action, "strafe_left")
        np.testing.assert_allclose(self.ex._controller_command.numpy(), (0, 0.15, 0))
        for _ in range(5):
            command = self.tick(MouthLeft=0.9)
        self.assertEqual(command.activation_count, 2)

    def test_stale_invalid_and_lost_xr_session_cancel_active_face_motion(self) -> None:
        for failure in ("age", "valid", "session", "brake"):
            with self.subTest(failure=failure):
                self.setUp()
                self.activate(JawDrop=0.9)
                self.ex._base_command[:] = self.ex._controller_command
                if failure == "age":
                    self.sample_age = 0.3
                elif failure == "valid":
                    self.valid = False
                elif failure == "session":
                    self.ex._eye_gaze_tracker.control_session_ready.return_value = False
                else:
                    self.ex._keyboard_brake = True
                command = self.tick(JawDrop=0.9)
                self.assertEqual(command.velocity, (0, 0, 0))
                self.assert_zero_buffers()

    def test_mode_handoff_clears_previous_gaze_and_body_intent(self) -> None:
        for enabled in (False, True):
            for value in (self.ex._base_command, self.ex._controller_command, self.ex._keyboard_command):
                value[:] = 0.3
            self.ex.set_facial_locomotion_enabled(enabled)
            self.assert_zero_buffers()
            self.assertEqual(self.ex._gaze_locomotion.command.state, "awaiting_release")
            self.assertEqual(self.ex._facial_input.enabled, enabled)
            self.assertEqual(self.ex._facial_input.controller.command.state, "awaiting_neutral")
            self.ex._gaze_controls.update_face_toggle.assert_called_with(enabled, 0.0)

    def test_stick_override_disarms_face_with_zero_handoff_tick(self) -> None:
        self.activate(JawDrop=0.9)
        self.ex._gaze_controller_override_enabled = True
        self.ex._get_xr_input_device = Mock(side_effect=lambda path: path)
        self.ex._read_tracked_controller_stick = Mock(
            side_effect=lambda device: (True, 0.0, 0.8) if device.endswith("left") else (True, 0.0, 0.0)
        )
        self.ex._update_hybrid_locomotion = Mock()
        self.tick(JawDrop=0.9)
        self.assertFalse(self.ex._facial_input.enabled)
        self.assert_zero_buffers()
        self.ex._update_hybrid_locomotion.assert_not_called()
        self.tick()
        self.ex._update_hybrid_locomotion.assert_called_once()

    def test_gaze_toggle_disarms_once_and_preserves_zero_handoff_tick(self) -> None:
        self.activate(JawDrop=0.9)
        self.ex._eye_gaze_tracker.read_control_ray.return_value = (Gf.Vec3d(0, 0, 1.5), Gf.Vec3d(1, 0, 0))
        self.tick(JawDrop=0.9)
        self.ex._gaze_controls.hit_test_face_toggle.return_value = True
        for _ in range(15):
            self.tick(JawDrop=0.9)
        self.assertFalse(self.ex._facial_input.enabled)
        self.assert_zero_buffers()
        self.ex._update_gaze_locomotion = Mock()
        for _ in range(20):
            self.tick(JawDrop=0.9)
        self.assertFalse(self.ex._facial_input.enabled)

    def test_pause_and_stop_disarm_face_and_clear_intent(self) -> None:
        timeline = types.SimpleNamespace(TimelineEventType=types.SimpleNamespace(PAUSE=2, STOP=1))
        for event_type in (2, 1):
            with self.subTest(event_type=event_type):
                self.setUp()
                self.activate(JawDrop=0.9)
                with patch.object(HUMANOID, "import_module", return_value=timeline):
                    self.ex._on_navigation_timeline_event(types.SimpleNamespace(type=event_type))
                self.assertFalse(self.ex._facial_input.enabled)
                self.assert_zero_buffers()
                self.assertEqual(self.ex._facial_input.controller.command.state, "awaiting_neutral")
                self.ex._gaze_controls.update_face_toggle.assert_called_with(False, 0.0)

    def test_close_releases_receiver_and_forgets_sample(self) -> None:
        self.activate(JawDrop=0.9)
        self.ex._facial_input.close()
        self.ex._facial_input.receiver.close.assert_called_once()
        self.assertFalse(self.ex._facial_input.enabled)
        self.assertIsNone(self.ex._facial_input.sample)
        self.assertEqual(self.ex._facial_input.controller.command.velocity, (0, 0, 0))

    def test_bind_failure_keeps_gaze_available_and_reports_enable_error(self) -> None:
        face = self.ex._facial_input
        face.receiver.start.side_effect = OSError("Port already occupied")
        face.start()
        self.assertFalse(face.enabled)
        self.assertIn("Port already occupied", face.error)
        with self.assertRaises(RuntimeError):
            self.ex.set_facial_locomotion_enabled(True)
        self.ex._update_gaze_locomotion = Mock()
        self.tick()
        self.ex._update_gaze_locomotion.assert_called_once()

    def test_facial_dispatch_exception_zeros_intent_and_pauses_safely(self) -> None:
        self.activate(JawDrop=0.9)
        self.ex._base_command[:] = self.ex._controller_command
        self.ex._facial_input.receiver.poll.side_effect = RuntimeError("Receiver failed")
        self.tick()
        self.assertIn("Receiver failed", self.ex._articulation_health_fault)
        self.assert_zero_buffers()
        self.ex._pause_faulted_articulation.assert_called_once()
        self.assertFalse(self.ex._facial_input.enabled)

    def test_active_face_keeps_arm_finger_and_final_effort_order(self) -> None:
        self.activate(JawDrop=0.9)
        order = []
        self.ex._check_articulation_health = Mock(return_value=True)
        self.ex._check_gesture_balance = Mock(return_value=True)
        self.ex._check_gesture_motion = Mock(return_value=True)
        self.ex._poll_webcam_tracking = Mock()
        self.ex.g1.forward.side_effect = lambda *args, **kwargs: order.append("base")
        self.ex._update_g1_fingers = Mock(side_effect=lambda: order.append("fingers"))
        self.ex._update_g1_arms_from_hand_tracking = Mock(side_effect=lambda: order.append("arms"))
        self.ex.g1.apply_body_efforts.side_effect = lambda: order.append("efforts")
        self.ex._update_head_camera_view = Mock(side_effect=lambda **kwargs: order.append("camera"))
        self.ex._eye_gaze_tracker.update.side_effect = lambda dt: order.append("gaze")
        self.ex._collect_all_behavioral_data = Mock(side_effect=lambda: order.append("recording"))
        self.time += 0.05
        with patch.object(FACIAL_INTEGRATION.time, "monotonic", return_value=self.time), patch.object(
            HUMANOID.time, "perf_counter", return_value=self.time
        ):
            self.ex.on_physics_step(0.005, None)
        self.assertEqual(order, ["base", "fingers", "arms", "efforts", "camera", "gaze", "recording"])
        self.assertTrue(self.ex.g1.forward.call_args.kwargs["defer_body_efforts"])
        self.assertGreater(float(self.ex.g1.forward.call_args.args[1][0]), 0)
        self.assertIsNone(self.ex._articulation_health_fault)


if __name__ == "__main__":
    unittest.main()
