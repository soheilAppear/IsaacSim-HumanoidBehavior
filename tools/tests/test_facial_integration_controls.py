# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise production facial ownership, gaze coexistence and reset safety."""

from __future__ import annotations

import copy
import json
import math
import os
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, call, patch

import numpy as np
import torch
from humanoid_test_support import (
    EYE_CALIBRATION,
    FACIAL_INPUT,
    FACIAL_INTEGRATION,
    HUMANOID,
    Array,
)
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
            "G1_FACE_RETRY_PREVIEW": "0",  # Keep unrelated tests independent of the launcher's opt-in.
            "G1_FACE_STUDY_PREVIEW": "0",  # Isolate the guided check from any inherited launcher setting.
            "G1_FACE_VERIFY_TURNS": "0",  # Use ordinary confirmation except in the explicit comparison.
            "G1_FACE_FOLLOW_UP": "0",  # Isolate tests from a previously requested retest.
            "G1_FACE_MODE": "hold",
            "G1_FACE_FORWARD_GESTURE": "jaw",
            "G1_FACE_CALIBRATION_FILE": "",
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
        self.ex._gaze_controls.hit_test_calibration.return_value = False
        self.ex._navigation_scene = Mock()
        self.ex._get_g1_base_pose_for_arms = Mock(
            return_value=(Gf.Vec3d(0, 0, 0.8), 0.0)
        )
        robot = Mock()
        robot.is_physics_tensor_entity_valid.return_value = True
        robot.get_velocities.return_value = (
            Array([[0.0, 0.0, 0.0]]),
            Array([[0.0, 0.0, 0.0]]),
        )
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
        self.ex._facial_input.receiver.movement_snapshot.side_effect = (
            lambda full_sample, **kwargs: full_sample
        )
        self.ex._facial_input.receiver.eye_snapshot.side_effect = (
            lambda **kwargs: self.ex._facial_input.sample
        )
        self.ex._facial_input.receiver.diagnostics.return_value = {
            "port": 9015,
            "started": True,
        }
        self.ex._get_xr_input_device = Mock(
            side_effect=AssertionError("Face control cannot require hand devices")
        )
        self.ex._read_tracked_controller_stick = Mock(
            side_effect=AssertionError("Stick override is disabled")
        )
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
        with (
            patch.object(FACIAL_INTEGRATION.time, "monotonic", return_value=self.time),
            patch.object(HUMANOID.time, "perf_counter", return_value=self.time),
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
        for value in (
            self.ex._base_command,
            self.ex._controller_command,
            self.ex._keyboard_command,
        ):
            np.testing.assert_array_equal(value.numpy(), (0, 0, 0))

    def use_fast_profile(self) -> None:
        """Install constructor-derived faster controllers on the ready input fixture."""
        fast = self.make_example(G1_TELEOP_SPEED_SCALE="3")
        for name in (
            "_teleop_speed_scale",
            "_command_attack_time",
            "_command_release_time",
            "_gaze_locomotion",
        ):
            setattr(self.ex, name, getattr(fast, name))
        self.ex._facial_input.controller = fast._facial_input.controller

    def start_eye_calibration(self):
        """Start the real guide using a squint profile and the synthetic receipt clock."""
        squint = self.make_example(G1_FACE_FORWARD_GESTURE="squint")
        self.ex._facial_input.controller = squint._facial_input.controller
        with patch.object(FACIAL_INTEGRATION.time, "monotonic", return_value=self.time):
            return self.ex._facial_input.start_calibration()

    def fitted_eye_profile(self, *, squint: tuple[float, ...] = (0.25, 0.22, 0.70, 0.55)) -> dict:
        """Fit the five guided eye gestures with distinct left and right signal ranges."""
        phase_values = {
            "neutral": (0.05, 0.05, 0.05, 0.05),
            "left_wink": (0.75, 0.08, 0.80, 0.30),
            "right_wink": (0.08, 0.50, 0.30, 0.70),
            "squint": squint,
        }
        captures = {
            phase: [dict(zip(EYE_CALIBRATION.EYE_FIELDS, values)) for _ in range(80)]
            for phase, values in phase_values.items()
        }
        captures["blink"] = [
            dict(
                zip(
                    EYE_CALIBRATION.EYE_FIELDS,
                    (0.80, 0.75, 0.80, 0.80) if i % 20 < 4 else (0.05,) * 4,
                )
            )
            for i in range(80)
        ]
        return EYE_CALIBRATION.fit_eye_calibration(captures)

    def older_eye_profile(self):
        """Reconstruct the earlier 60/25-percent squint fit from saved aggregate ranges."""
        profile = {"schema_version": 1, **self.fitted_eye_profile()}
        summary = profile["summary"]
        summary.pop("squint_fit_fractions", None)
        summary.pop("fit_phases", None)
        summary.pop("blink_excluded_counts", None)
        phases = summary["phases"]
        for field, activation, release in (
            ("LidTightenerL", "squint_threshold", "squint_release_threshold"),
            (
                "LidTightenerR",
                "right_squint_threshold",
                "right_squint_release_threshold",
            ),
        ):
            neutral = phases["neutral"]["channels"][field]["p95"]
            intent = phases["squint"]["channels"][field]["p20"]
            profile["overrides"][activation] = neutral + 0.60 * (intent - neutral)
            profile["overrides"][release] = neutral + 0.25 * (intent - neutral)
        return profile

    def use_saved_eye_profile(self, path):
        """Load through the real constructor and attach its controller to the ready fixture."""
        previous = self.ex._facial_input
        loaded = self.make_example(
            G1_FACE_CALIBRATION_FILE=str(path), G1_FACE_FORWARD_GESTURE="squint"
        )._facial_input
        loaded.host = self.ex
        loaded.receiver = previous.receiver
        self.ex._facial_input = loaded
        return loaded

    def complete_eye_calibration(
        self, *, weak_squint: bool = False, right_wink_closure: float = 0.60
    ) -> tuple[dict, set[str]]:
        """Run all five calibration phases with fresh synthetic eye observations."""
        observed = set()
        face = self.ex._facial_input
        for _ in range(1000):
            phase = face.calibration.status()["phase"]
            observed.add(phase)
            self.assertIn(
                phase, {"neutral", "blink", "left_wink", "right_wink", "squint"}
            )
            values = dict.fromkeys(EYE_CALIBRATION.EYE_FIELDS, 0.05)
            values.update(EyesClosedL=0.12, EyesClosedR=0.12)
            if phase == "blink" and self.sequence % 20 < 4:
                values.update(
                    EyesClosedL=0.80,
                    EyesClosedR=0.75,
                    LidTightenerL=0.80,
                    LidTightenerR=0.80,
                )
            elif phase == "left_wink":
                values.update(
                    EyesClosedL=0.80,
                    EyesClosedR=0.12,
                    LidTightenerL=0.50,
                    LidTightenerR=0.20,
                )
            elif phase == "right_wink":
                values.update(
                    EyesClosedL=0.12,
                    EyesClosedR=right_wink_closure,
                    LidTightenerL=0.20,
                    LidTightenerR=0.50,
                )
            elif phase == "squint":
                values.update(
                    EyesClosedL=0.18,
                    EyesClosedR=0.16,
                    LidTightenerL=0.055 if weak_squint else 0.20,
                    LidTightenerR=0.055 if weak_squint else 0.18,
                )
            for buffer in (
                self.ex._base_command,
                self.ex._keyboard_command,
                self.ex._controller_command,
            ):
                buffer[:] = 0.4
            self.tick(**values)
            self.assert_zero_buffers()
            self.assertFalse(face.enabled)
            status = face.calibration.status()
            if status["state"] != "running":
                return status, observed
        self.fail("Full eye calibration did not terminate within its bounded sequence")

    def test_calibration_always_uses_full_sequence_with_or_without_saved_profile(
        self,
    ) -> None:
        for profile_state in ("valid", "missing", "invalid_json", "invalid_thresholds"):
            with (
                self.subTest(profile_state=profile_state),
                tempfile.TemporaryDirectory() as folder,
            ):
                path = Path(folder) / "eyes.json"
                profile = {"schema_version": 1, **self.fitted_eye_profile()}
                if profile_state == "invalid_json":
                    path.write_text("{", encoding="utf-8")
                elif profile_state != "missing":
                    if profile_state == "invalid_thresholds":
                        profile["overrides"]["right_wink_threshold"] = -0.5
                    path.write_text(json.dumps(profile), encoding="utf-8")
                face = self.use_saved_eye_profile(path)
                with (
                    patch.object(
                        face.calibration, "start", wraps=face.calibration.start
                    ) as start,
                    patch.object(
                        FACIAL_INTEGRATION.time, "monotonic", return_value=self.time
                    ),
                ):
                    status = self.ex.start_facial_eye_calibration()
                self.assertEqual(status["mode"], "full")
                self.assertEqual(status["state"], "running")
                retained = profile["overrides"] if profile_state == "valid" else None  # No unusable fallback.
                start.assert_called_once_with(now_s=self.time, fallback_overrides=retained)  # Preserve full mode.
                self.assertFalse(face.enabled)
                self.assert_zero_buffers()
                face.cancel_calibration()

    def test_calibration_button_starts_full_sequence_with_a_saved_profile(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eyes.json"
            path.write_text(
                json.dumps({"schema_version": 1, **self.fitted_eye_profile()}),
                encoding="utf-8",
            )
            face = self.use_saved_eye_profile(path)
            self.ex._update_gaze_locomotion = Mock()
            self.ex._eye_gaze_tracker.read_control_ray.return_value = (
                Gf.Vec3d(0, 0, 1.5),
                Gf.Vec3d(1, 0, 0),
            )
            self.tick()
            self.ex._gaze_controls.hit_test_calibration.return_value = True
            with patch.object(
                face.calibration, "start", wraps=face.calibration.start
            ) as start:
                for _ in range(15):
                    self.tick()
            status = face.calibration.status()
            self.assertEqual(status["mode"], "full")
            self.assertEqual(status["state"], "running")
            start.assert_called_once_with(now_s=self.time, fallback_overrides=face._eye_profile["overrides"])
            self.assertFalse(face.enabled)
            self.assert_zero_buffers()

    def test_rejected_calibration_start_stays_stopped_without_faulting_gaze_dispatch(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eyes.json"
            path.write_text(
                json.dumps({"schema_version": 1, **self.fitted_eye_profile()}),
                encoding="utf-8",
            )
            face = self.use_saved_eye_profile(path)
            self.ex.set_facial_locomotion_enabled(False)
            self.ex._eye_gaze_tracker.read_control_ray.return_value = (
                Gf.Vec3d(0, 0, 1.5),
                Gf.Vec3d(1, 0, 0),
            )
            self.tick()
            self.ex._gaze_controls.hit_test_calibration.return_value = True
            with patch.object(
                face.calibration,
                "start",
                side_effect=ValueError("Calibration start rejected"),
            ) as start:
                for _ in range(14):
                    self.tick()
                for buffer in (
                    self.ex._base_command,
                    self.ex._keyboard_command,
                    self.ex._controller_command,
                ):
                    buffer[:] = 0.4
                self.tick()
            start.assert_called_once()
            self.assertEqual(face.calibration.status()["state"], "idle")
            self.assertEqual(face.calibration_issue, "profile")
            self.assertFalse(face.enabled)
            self.assert_zero_buffers()
            self.assertIsNone(self.ex._articulation_health_fault)
            self.ex._pause_faulted_articulation.assert_not_called()
            displayed = self.ex._gaze_controls.update_eye_diagnostics.call_args.kwargs[
                "calibration"
            ]
            self.assertEqual(displayed["state"], "failed")
            self.assertEqual(displayed["issue"], "profile")
            with patch.object(
                FACIAL_INTEGRATION.time, "monotonic", return_value=self.time
            ):
                recovered = self.ex.start_facial_eye_calibration()
            self.assertEqual(recovered["mode"], "full")
            self.assertEqual(recovered["state"], "running")

    def test_partial_wink_fit_cannot_turn_a_previously_valid_squint(self) -> None:
        """Replay the saved squint after an incompatible or unverifiable wink refit."""
        squint = (0.05, 0.22, 0.70, 0.55)
        for case in ("overlap", "missing_evidence"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                self.setUp()
                path = Path(folder) / "eyes.json"
                profile = {"schema_version": 1, **self.fitted_eye_profile(squint=squint)}
                if case == "missing_evidence":
                    profile.pop("summary")
                original = json.dumps(profile)
                path.write_text(original, encoding="utf-8")
                face = self.use_saved_eye_profile(path)
                previous = face.controller
                with patch.object(FACIAL_INTEGRATION.time, "monotonic", return_value=self.time):
                    self.ex.start_facial_eye_calibration()
                status, _ = self.complete_eye_calibration(
                    weak_squint=True, right_wink_closure=0.30 if case == "overlap" else 0.60
                )
                self.assertEqual(status["failure_phase"], "squint")
                proposed = status["summary"]["validated_wink_overrides"]
                if case == "overlap":
                    self.assertLess(proposed["right_wink_threshold"], squint[1])
                self.assertIs(face.controller, previous)
                self.assertEqual(path.read_text(encoding="utf-8"), original)
                self.assertFalse(face.status()["calibration"]["winks_updated"])
                displayed = self.ex._gaze_controls.update_eye_diagnostics.call_args.kwargs["calibration"]
                self.assertFalse(displayed["winks_updated"])
                self.ex.set_facial_locomotion_enabled(True)
                for _ in range(4):
                    self.tick()
                for _ in range(14):
                    command = self.tick(**dict(zip(EYE_CALIBRATION.EYE_FIELDS, squint)))
                self.assertEqual(command.activation_count, 1)
                self.assertEqual(command.last_action, "forward")
                self.assertGreater(command.velocity[0], 0)
                self.assertEqual(command.velocity[2], 0)

    def test_partial_wink_fit_checks_both_eyes_and_legacy_carrying_ranges(self) -> None:
        """Reject malformed or overlapping evidence from any retained squint capture."""
        profile = self.fitted_eye_profile()
        summary = profile["summary"]
        phases = summary["fit_phases"]
        winks = profile["overrides"]
        check = FACIAL_INTEGRATION.FacialLocomotionIntegration._winks_clear_saved_squint
        self.assertTrue(check(summary, winks))
        for case in ("left", "right", "missing", "insufficient", "invalid", "unordered"):
            with self.subTest(case=case):
                box = phases["squint_box"] = copy.deepcopy(phases["squint"])
                channels = box["channels"]
                if case == "left":
                    channels["EyesClosedL"]["p95"] = winks["wink_threshold"] - 0.01
                elif case == "right":
                    channels["EyesClosedR"]["p95"] = winks["right_wink_threshold"]
                elif case == "missing":
                    channels.pop("EyesClosedL")
                elif case == "insufficient":
                    box["count"] = EYE_CALIBRATION.MIN_SAMPLES - 1
                elif case == "invalid":
                    channels["EyesClosedR"]["p95"] = float("nan")
                else:
                    channels["EyesClosedL"]["p95"] = 0.01
                self.assertFalse(check(summary, winks))
        # Some older profiles recorded the box phase only in the raw summaries.
        summary["phases"]["squint_box"] = phases.pop("squint_box")
        self.assertFalse(check(summary, winks))
        summary["phases"]["squint_box"] = copy.deepcopy(phases["squint"])
        self.assertTrue(check(summary, winks))

    def test_full_calibration_keeps_qualified_winks_if_only_squint_fails(
        self,
    ) -> None:
        for weak_squint in (False, True):
            with (
                self.subTest(weak_squint=weak_squint),
                tempfile.TemporaryDirectory() as folder,
            ):
                self.setUp()
                path = Path(folder) / "eyes.json"
                profile = {"schema_version": 1, **self.fitted_eye_profile()}
                profile["overrides"]["eye_open_threshold"] = 0.02
                original = json.dumps(profile)
                path.write_text(original, encoding="utf-8")
                face = self.use_saved_eye_profile(path)
                previous = face.controller
                with patch.object(
                    FACIAL_INTEGRATION.time, "monotonic", return_value=self.time
                ):
                    self.ex.start_facial_eye_calibration()
                self.ex._update_gaze_locomotion = Mock()
                self.ex._update_hybrid_locomotion = Mock()
                started = self.time
                status, phases = self.complete_eye_calibration(weak_squint=weak_squint)
                self.assertEqual(
                    phases, {"neutral", "blink", "left_wink", "right_wink", "squint"}
                )
                self.assertEqual(status["mode"], "full")
                self.assertAlmostEqual(self.time - started, 47.0, delta=0.3)
                self.assertEqual(
                    status["state"], "failed" if weak_squint else "complete"
                )
                self.ex._update_gaze_locomotion.assert_not_called()
                self.ex._update_hybrid_locomotion.assert_not_called()
                self.assertTrue(self.ex._hand_tracking_arm_control_enabled)
                self.assertTrue(self.ex._finger_control_enabled)
                self.assertEqual(face.status()["calibration"]["winks_updated"], weak_squint)
                displayed = self.ex._gaze_controls.update_eye_diagnostics.call_args.kwargs["calibration"]
                self.assertEqual(displayed["winks_updated"], weak_squint)
                if weak_squint:
                    saved_partial = path.read_text(encoding="utf-8")
                    partial = json.loads(saved_partial)
                    self.assertEqual(partial["wink_fit"]["source"], "labeled_samples")
                    self.assertEqual(partial["wink_fit"]["wink_hold_s"], status["summary"]["wink_hold_s"])
                    for key, value in status["summary"]["validated_wink_overrides"].items():
                        self.assertEqual(getattr(face.controller.config, key), value)
                        self.assertEqual(partial["overrides"][key], value)
                    for key in EYE_CALIBRATION.SQUINT_PROFILE_FIELDS:
                        self.assertEqual(partial["overrides"][key], profile["overrides"][key])
                    self.assertFalse(face.enabled)
                    restored = self.make_example(G1_FACE_CALIBRATION_FILE=str(path))._facial_input
                    self.assertEqual(restored.controller.config.right_wink_opposite_threshold,
                                     face.controller.config.right_wink_opposite_threshold)
                    self.assertIsNone(status["result"])
                    failure = copy.deepcopy(status["last_failure"])
                    self.assertEqual(failure["phase"], "squint")
                    self.assertEqual(set(failure["summary"]["phases"]), phases)
                    self.assertGreater(
                        failure["summary"]["phases"]["squint"]["count"], 24
                    )
                    with patch.object(
                        FACIAL_INTEGRATION.time, "monotonic", return_value=self.time
                    ):
                        restarted = self.ex.start_facial_eye_calibration()
                    self.assertEqual(restarted["state"], "running")
                    self.assertFalse(face.status()["calibration"]["winks_updated"])
                    self.assertEqual(restarted["last_failure"], failure)
                    cancelled = self.ex.cancel_facial_eye_calibration()
                    self.assertEqual(cancelled["state"], "cancelled")
                    self.assertEqual(cancelled["last_failure"], failure)
                    self.assertEqual(
                        self.ex.facial_locomotion_status()["calibration"][
                            "last_failure"
                        ],
                        failure,
                    )
                    self.assertEqual(path.read_text(encoding="utf-8"), saved_partial)
                else:
                    saved = json.loads(path.read_text(encoding="utf-8"))
                    self.assertGreater(
                        face.controller.config.wink_threshold,
                        previous.config.wink_threshold,
                    )
                    self.assertGreater(
                        face.controller.config.right_wink_threshold,
                        previous.config.right_wink_threshold,
                    )
                    self.assertGreaterEqual(
                        face.controller.config.eye_open_threshold, 0.14 - 1e-12
                    )
                    for field, value in saved["overrides"].items():
                        self.assertEqual(getattr(face.controller.config, field), value)
                    self.assertLess(
                        face.controller.config.squint_threshold,
                        previous.config.squint_threshold,
                    )
                    self.assertLess(
                        face.controller.config.right_squint_threshold,
                        previous.config.right_squint_threshold,
                    )
                    self.assertEqual(
                        saved["summary"]["squint_fit_fractions"],
                        {"activation": 0.15, "release": 0.06},
                    )
                    self.assertEqual(list(Path(folder).glob("*.tmp")), [])

    def test_first_partial_fit_restores_turns_without_enabling_unqualified_forward(self) -> None:
        self.start_eye_calibration()
        face = self.ex._facial_input
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "first-eyes.json"
            face.calibration_path = path
            status, _ = self.complete_eye_calibration(weak_squint=True)
            self.assertEqual(status["failure_phase"], "squint")
            self.assertFalse(face.controller.config.squint_enabled)
            self.assertFalse(face.enabled)
            loaded = self.make_example(
                G1_FACE_CALIBRATION_FILE=str(path), G1_FACE_FORWARD_GESTURE="squint"
            )._facial_input
            self.assertFalse(loaded.controller.config.squint_enabled)
            self.assertEqual(loaded.controller.config.right_wink_opposite_threshold,
                             status["summary"]["validated_wink_overrides"]["right_wink_opposite_threshold"])

    def test_calibration_audio_receives_start_capture_and_cancel_states(self) -> None:
        audio = self.ex._facial_input.calibration_audio
        audio.update.assert_not_called()
        status = self.start_eye_calibration()
        audio.reset.assert_called_once()
        audio.update.assert_called_once_with(status)
        self.assertEqual(status["state"], "running")
        self.assertTrue(status["preparing"])
        # Advance the ordinary input loop through preparation without audio or hardware.
        for _ in range(101):
            self.tick()
        active = audio.update.call_args.args[0]
        self.assertEqual(active["phase"], "neutral")
        self.assertFalse(active["preparing"])
        self.assertTrue(active["collecting"])
        audio.update.reset_mock()
        cancelled = self.ex._facial_input.cancel_calibration()
        audio.update.assert_called_once_with(cancelled)
        self.assertEqual(cancelled["state"], "cancelled")
        self.assertFalse(self.ex._facial_input.enabled)
        self.assert_zero_buffers()

    def test_calibration_audio_receives_completion_failure_and_session_loss(
        self,
    ) -> None:
        for ending in ("complete", "failed", "session_lost"):
            with self.subTest(ending=ending):
                self.setUp()
                self.start_eye_calibration()
                face = self.ex._facial_input
                audio = face.calibration_audio
                audio.update.reset_mock()

                def finish(*args, **kwargs):
                    face.calibration.state = ending
                    face.calibration.result = (
                        self.fitted_eye_profile() if ending == "complete" else None
                    )
                    face.calibration.issue = "overlap" if ending == "failed" else ""

                if ending == "session_lost":
                    self.ex._eye_gaze_tracker.control_session_ready.return_value = False
                    self.tick()
                else:
                    with patch.object(face.calibration, "update", side_effect=finish):
                        self.tick()
                audio.update.assert_called_once()
                status = audio.update.call_args.args[0]
                self.assertEqual(
                    status["state"], "cancelled" if ending == "session_lost" else ending
                )
                if ending == "session_lost":
                    self.assertEqual(status["issue"], "session_lost")
                self.assertFalse(face.enabled)
                self.assert_zero_buffers()

    def test_calibration_audio_resets_and_closes_with_host_lifecycle(self) -> None:
        self.start_eye_calibration()
        face = self.ex._facial_input
        audio = face.calibration_audio
        audio.reset.reset_mock()
        face.reset()
        audio.reset.assert_not_called()
        self.assertEqual(audio.update.call_args.args[0]["issue"], "control_reset")
        self.assertEqual(face.calibration.status()["state"], "cancelled")
        audio.reset.reset_mock()
        face.close()
        audio.reset.assert_called_once()
        audio.close.assert_called_once()
        audio.reset.reset_mock()
        face.start()
        self.assertGreaterEqual(audio.reset.call_count, 1)
        self.assertEqual(audio.mock_calls[-1], call.reset())
        face.receiver.start.assert_called_once()
        self.assertFalse(face.enabled)

    def test_calibration_audio_failure_is_visible_and_keeps_body_inhibited(
        self,
    ) -> None:
        self.start_eye_calibration()
        face = self.ex._facial_input
        face.calibration_audio.status.return_value = {
            "enabled": True,
            "error": "Headset audio unavailable",
        }
        self.tick()
        displayed = self.ex._gaze_controls.update_eye_diagnostics.call_args.kwargs[
            "calibration"
        ]
        self.assertEqual(displayed["audio_error"], "Headset audio unavailable")
        self.assertEqual(displayed["state"], "running")
        self.assertEqual(
            face.status()["calibration_audio"]["error"], "Headset audio unavailable"
        )
        self.assertIsNone(self.ex._articulation_health_fault)
        self.assertFalse(face.enabled)
        self.assert_zero_buffers()

    def test_calibration_stops_body_and_keeps_hand_control_available(self) -> None:
        self.activate(JawDrop=0.9)
        for buffer in (
            self.ex._base_command,
            self.ex._keyboard_command,
            self.ex._controller_command,
        ):
            buffer[:] = 0.4
        status = self.start_eye_calibration()
        self.assertEqual(status["state"], "running")
        self.assertFalse(self.ex._facial_input.enabled)
        self.assert_zero_buffers()
        self.ex._update_gaze_locomotion = Mock()
        self.ex._update_hybrid_locomotion = Mock()
        self.ex._gaze_controller_override_enabled = True
        with self.assertRaisesRegex(RuntimeError, "Finish or cancel"):
            self.ex.set_facial_locomotion_enabled(True)
        for _ in range(4):
            for buffer in (
                self.ex._base_command,
                self.ex._keyboard_command,
                self.ex._controller_command,
            ):
                buffer[:] = 0.6
            self.tick(
                LidTightenerL=0.8, LidTightenerR=0.8, EyesClosedL=0.2, EyesClosedR=0.2
            )
            self.assert_zero_buffers()
        self.ex._update_gaze_locomotion.assert_not_called()
        self.ex._update_hybrid_locomotion.assert_not_called()
        self.ex._get_xr_input_device.assert_not_called()
        self.ex._read_tracked_controller_stick.assert_not_called()
        self.assertTrue(self.ex._locomotion_brake)
        self.assertTrue(self.ex._hand_tracking_arm_control_enabled)
        self.assertTrue(self.ex._controller_arm_control_enabled)
        self.assertTrue(self.ex._finger_control_enabled)

    def test_calibration_cancel_reset_and_session_loss_leave_face_off(self) -> None:
        for stop in ("cancel", "reset", "session", "tracking"):
            with self.subTest(stop=stop):
                self.setUp()
                self.start_eye_calibration()
                if stop == "cancel":
                    self.ex._facial_input.cancel_calibration()
                elif stop == "reset":
                    self.ex._facial_input.reset()
                elif stop == "session":
                    self.ex._eye_gaze_tracker.control_session_ready.return_value = False
                    self.tick()
                else:
                    self.valid = False
                    for _ in range(22):
                        self.tick()
                status = self.ex._facial_input.calibration.status()
                self.assertEqual(
                    status["state"], "failed" if stop == "tracking" else "cancelled"
                )
                self.assertEqual(
                    status["issue"],
                    {
                        "tracking": "tracking",
                        "session": "session_lost",
                        "cancel": "operator_cancelled",
                        "reset": "control_reset",
                    }[stop],
                )
                self.assertIsNone(status["result"])
                self.assertFalse(self.ex._facial_input.enabled)
                self.assert_zero_buffers()
                self.ex._gaze_controls.update_face_toggle.assert_called_with(False, 0.0)

    def test_calibration_requires_ready_squint_scene_and_disarms_on_rejection(
        self,
    ) -> None:
        for failure in ("jaw", "session"):
            with self.subTest(failure=failure):
                self.setUp()
                self.activate(JawDrop=0.9)
                self.ex._base_command[:] = self.ex._controller_command
                if failure == "session":
                    self.ex._eye_gaze_tracker.control_session_ready.return_value = False
                with self.assertRaises(RuntimeError):
                    self.ex._facial_input.start_calibration()
                self.assertFalse(self.ex._facial_input.enabled)
                self.assertEqual(
                    self.ex._facial_input.calibration.status()["state"], "idle"
                )
                self.assert_zero_buffers()

    def test_face_off_still_polls_and_reports_validated_eye_diagnostics(self) -> None:
        squint = self.make_example(G1_FACE_FORWARD_GESTURE="squint")
        self.ex._facial_input.controller = squint._facial_input.controller
        self.ex.set_facial_locomotion_enabled(False)
        self.ex._update_gaze_locomotion = Mock()
        self.ex._facial_input.receiver.poll.reset_mock()
        self.tick(EyesClosedR=0.65, LidTightenerR=0.4)
        self.ex._facial_input.receiver.poll.assert_called_once_with(now_s=self.time)
        args = self.ex._gaze_controls.update_eye_diagnostics.call_args
        self.assertTrue(args.args[0]["valid"])
        self.assertEqual(args.args[0]["bars"]["EyesClosedR"]["value"], 0.65)
        self.assertEqual(args.args[0]["bars"]["LidTightenerR"]["value"], 0.4)
        self.assertEqual(args.kwargs["now_s"], self.time)
        self.assertEqual(args.kwargs["calibration"]["state"], "idle")
        self.ex._update_gaze_locomotion.assert_called_once()
        self.sample_age = 0.3
        self.tick(EyesClosedR=0.65)
        diagnostic = self.ex._gaze_controls.update_eye_diagnostics.call_args.args[0]
        self.assertFalse(diagnostic["valid"])
        self.assertEqual(diagnostic["blocker"], "tracking")
        self.assertEqual(diagnostic["bars"]["EyesClosedR"]["value"], 0.0)

    def test_eye_feed_and_confidence_failures_reach_the_headset(self) -> None:
        face = self.ex._facial_input
        self.valid = False
        unavailable = self.sample(now_s=self.time)
        for reason, blocker in (
            ("Eye tracking is stale", "eye_feed"),
            ("Upper-face tracking confidence is low", "eye_confidence"),
            ("Discarding face data after callback interruption", "eye_feed"),
        ):
            with self.subTest(reason=reason):
                face.sample = replace(unavailable, reason=reason)
                face._show_eye_diagnostics(self.time)
                shown = self.ex._gaze_controls.update_eye_diagnostics.call_args.args[0]
                self.assertFalse(shown["valid"])
                self.assertEqual(shown["blocker"], blocker)

    def test_one_lid_above_release_at_rest_does_not_lock_out_turns(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eyes.json"
            profile = {"schema_version": 1, **self.fitted_eye_profile()}
            path.write_text(json.dumps(profile), encoding="utf-8")
            face = self.use_saved_eye_profile(path)
            with patch.object(FACIAL_INTEGRATION.time, "monotonic", return_value=self.time):
                face.start_calibration()
            rest = {"LidTightenerL": 0.0, "LidTightenerR": face.controller.config.right_squint_threshold}
            for _ in range(185):
                self.tick(**rest)
            self.ex.cancel_facial_eye_calibration()
            self.assertTrue(face.calibration_required)
            face.set_enabled(True)
            for _ in range(14):
                self.tick(**rest)
                self.assert_zero_buffers()
            for _ in range(14):
                command = self.tick(**rest, EyesClosedR=0.85)
            self.assertEqual(command.target, "turn_right")
            self.assertLess(self.ex._controller_command[2].item(), 0)

    def test_neutral_that_holds_starter_forward_blocks_until_full_fit(self) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eyes.json"
            face = self.use_saved_eye_profile(path)
            self.assertFalse(face.calibrated)
            self.start_eye_calibration()
            config = face.controller.config
            self.assertIsNone(config.right_squint_threshold)
            self.assertIsNone(config.right_squint_release_threshold)
            relaxed = (config.squint_release_threshold + config.squint_threshold) / 2
            for _ in range(185):
                self.tick(LidTightenerL=relaxed, LidTightenerR=relaxed)
            self.ex.cancel_facial_eye_calibration()
            self.assertFalse(face.enabled)
            self.assertTrue(face.calibration_required)
            face.set_enabled(True)
            self.assertFalse(face.status()["squint_forward_available"])
            self.assertFalse(path.exists())

            self.start_eye_calibration()
            status, _ = self.complete_eye_calibration()
            self.assertEqual(status["state"], "complete")
            self.assertTrue(face.calibrated)
            self.assertFalse(face.calibration_required)
            self.assertTrue(face.status()["squint_forward_available"])
            self.assertNotIn("requires_recalibration", json.loads(path.read_text()))
            face.set_enabled(True)

    def test_saved_neutral_mismatch_is_detected_before_a_new_calibration(self) -> None:
        """Reject a known resting conflict on load even if an older file lacks the invalidation flag."""
        profile = {"schema_version": 1, **self.fitted_eye_profile()}  # Both resting tighteners measure 0.05.
        profile["overrides"].update(
            squint_threshold=0.05, right_squint_threshold=0.05,  # Equality can start Forward.
            squint_release_threshold=0.015, right_squint_release_threshold=0.015,  # Neutral cannot rearm.
        )
        with tempfile.TemporaryDirectory() as root:  # Keep this simulated contradiction local to the fixture.
            file = Path(root) / "unflagged.json"
            previous = json.dumps(profile)  # Absence of a flag must not supersede the recorded evidence.
            file.write_text(previous, encoding="utf-8")  # No new fit or user action has occurred.
            face = self.use_saved_eye_profile(file)  # Run normal startup validation.
            self.assertTrue(face.calibration_required)  # Gate the unreliable Forward channel immediately.
            self.assertFalse(face.controller.config.squint_enabled)  # The operator can still select other gestures.
            self.assertEqual(file.read_text(encoding="utf-8"), previous)  # Preserve the historical measurements.

    def test_completed_neutral_mismatch_disables_only_squint_until_successful_fit(
        self,
    ) -> None:
        profile = {"schema_version": 1, **self.fitted_eye_profile()}
        profile["overrides"].update(
            squint_threshold=0.05,
            right_squint_threshold=0.05,
            squint_release_threshold=0.015,
            right_squint_release_threshold=0.015,
        )
        # Start with a compatible profile, so the later neutral capture independently triggers invalidation.
        for source in ("phases", "fit_phases"):  # Keep the original and fitted baseline consistent.
            for field in ("LidTightenerL", "LidTightenerR"):  # The prior wearer could relax below 0.015.
                channels = profile["summary"][source]["neutral"]["channels"]
                channels[field] = dict.fromkeys(("p05", "p20", "p50", "p95"), 0.01)
        summary = copy.deepcopy(profile["summary"])
        summary["completed_phases"] = ["neutral"]
        for name, value in (("LidTightenerL", 0.1117), ("LidTightenerR", 0.0940)):
            summary["phases"]["neutral"]["channels"][name] = dict.fromkeys(
                ("p05", "p20", "p50", "p95"), value
            )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eyes.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            face = self.use_saved_eye_profile(path)
            self.assertFalse(face.calibration_required)  # The later session is the first sign of a mismatch.
            face.calibration.state = "failed"
            face.calibration.summary = summary
            face._check_calibration_baseline()
            self.assertTrue(face.calibration_required)
            self.assertFalse(face.enabled)
            face.set_enabled(True)
            self.assertFalse(face.status()["squint_forward_available"])
            self.assertTrue(json.loads(path.read_text())["requires_recalibration"])
            face = self.use_saved_eye_profile(path)
            self.assertTrue(face.calibration_required)
            self.assertFalse(face.status()["squint_forward_available"])
            # Use the in-headset FACE toggle after reloading the flagged profile.
            self.ex._eye_gaze_tracker.read_control_ray.return_value = ((0, 0, 0), (0, 0, -1))
            self.tick()
            self.ex._gaze_controls.hit_test_face_toggle.return_value = True
            for _ in range(17):
                self.tick()
            self.assertTrue(face.enabled)
            self.ex._gaze_controls.hit_test_face_toggle.return_value = False
            relaxed_lids = {"LidTightenerL": 0.1117, "LidTightenerR": 0.0940}
            for _ in range(14):
                self.tick(**relaxed_lids)
                self.assert_zero_buffers()
            diagnostic = self.ex._gaze_controls.update_eye_diagnostics.call_args.args[0]
            self.assertEqual(diagnostic["gesture"], "neutral")
            self.assertTrue(diagnostic["calibration_required"])
            for _ in range(14):
                command = self.tick(**relaxed_lids, EyesClosedR=0.85)
            self.assertEqual(command.target, "turn_right")
            self.assertLess(self.ex._controller_command[2].item(), 0)
            jaw = self.make_example(G1_FACE_CALIBRATION_FILE=str(path))._facial_input
            self.assertFalse(jaw.calibration_required)
            self.assertEqual(jaw.controller.config.forward_gesture, "jaw")
            face.calibration.state = "complete"
            face.calibration.result = self.fitted_eye_profile()
            face._apply_calibration_result()
            self.assertFalse(face.calibration_required)
            self.assertTrue(face.status()["squint_forward_available"])
            self.assertFalse(face.enabled)
            self.assertNotIn("requires_recalibration", json.loads(path.read_text()))
            face.set_enabled(True)

    def test_calibration_can_collect_valid_eyes_when_lower_face_is_unavailable(
        self,
    ) -> None:
        self.start_eye_calibration()
        face = self.ex._facial_input
        self.valid = False

        def eyes_only(*, now_s):
            return FACIAL_INPUT.FaceTrackingSample(
                weights=dict.fromkeys(EYE_CALIBRATION.EYE_FIELDS, 0.05),
                valid=True,
                reason="Fresh eye calibration data",
                received_at=now_s,
                age_s=0.0,
                confidence_upper=0.9,
                confidence_lower=0.0,
                sequence=self.sequence,
            )

        face.receiver.eye_snapshot.side_effect = eyes_only
        for _ in range(130):
            self.tick()
            self.assert_zero_buffers()
        self.assertEqual(face.calibration.status()["state"], "running")
        self.assertGreater(len(face.calibration._captures["neutral"]), 0)
        self.assertFalse(face.sample.valid)
        self.assertTrue(face.eye_sample.valid)
        self.assertFalse(face.enabled)
        diagnostic = self.ex._gaze_controls.update_eye_diagnostics.call_args.args[0]
        self.assertTrue(diagnostic["valid"])
        self.assertEqual(diagnostic["gesture"], "calibration")

    def test_lifecycle_reset_retains_specific_calibration_interruption(self) -> None:
        self.start_eye_calibration()
        self.ex._reset_gesture_locomotion(reason="timeline_pause")
        status = self.ex._facial_input.calibration.status()
        self.assertEqual(status["state"], "cancelled")
        self.assertEqual(status["issue"], "timeline_pause")
        self.assertEqual(status["last_cancellation"]["phase"], "neutral")
        self.assertFalse(self.ex._facial_input.enabled)
        self.assert_zero_buffers()

    def test_occluded_calibration_button_does_not_start_collection(self) -> None:
        squint = self.make_example(G1_FACE_FORWARD_GESTURE="squint")
        self.ex._facial_input.controller = squint._facial_input.controller
        self.ex.set_facial_locomotion_enabled(False)
        self.ex._eye_gaze_tracker.read_control_ray.return_value = (
            Gf.Vec3d(0, 0, 1.5),
            Gf.Vec3d(1, 0, 0),
        )
        self.tick()
        self.ex._eye_gaze_tracker.control_occlusion_distance.return_value = 0.2
        self.ex._gaze_controls.hit_test_calibration.side_effect = (
            lambda *args, **kwargs: "max_distance" not in kwargs
        )
        for _ in range(20):
            self.tick()
        self.assertEqual(self.ex._facial_input.calibration.status()["state"], "idle")
        self.assertFalse(self.ex._facial_input.enabled)
        self.ex._gaze_controls.hit_test_calibration.assert_called_with(
            *self.ex._eye_gaze_tracker.read_control_ray.return_value, max_distance=0.2
        )

    def test_face_on_ignores_calibration_area_even_across_xr_or_mode_changes(self) -> None:
        face = self.ex._facial_input
        face.controller = self.make_example(G1_FACE_FORWARD_GESTURE="squint")._facial_input.controller
        tracker = self.ex._eye_gaze_tracker
        tracker.read_control_ray.return_value = ((0, 0, 0), (0, 0, -1))
        target = self.ex._gaze_controls.hit_test_calibration
        face.set_enabled(False)
        self.tick()
        target.return_value = True
        for _ in range(10):
            self.tick()  # Pending calibration dwell before switching to FACE ON.
        face.set_enabled(True)
        target.reset_mock()
        tracker.control_session_ready.return_value = False
        self.tick()
        tracker.control_session_ready.return_value = True
        for _ in range(7):
            self.tick()
        for _ in range(23):
            command = self.tick(EyesClosedL=0.9)
        target.assert_not_called()
        self.assertTrue(face.enabled)
        self.assertEqual(command.target, "turn_left")
        self.assertGreater(command.velocity[2], 0.0)
        self.assertFalse(face.calibration.active)
        face.set_enabled(False)
        for _ in range(23):
            self.tick()
        self.assertFalse(face.calibration.active)
        target.return_value = False
        self.tick()
        target.return_value = True
        for _ in range(17):
            self.tick()
        self.assertTrue(face.calibration.active)

    def test_calibration_button_requires_dwell_and_start_tick_intercepts_gaze(
        self,
    ) -> None:
        squint = self.make_example(G1_FACE_FORWARD_GESTURE="squint")
        self.ex._facial_input.controller = squint._facial_input.controller
        self.ex.set_facial_locomotion_enabled(False)
        self.ex._update_gaze_locomotion = Mock()
        self.ex._eye_gaze_tracker.read_control_ray.return_value = (
            Gf.Vec3d(0, 0, 1.5),
            Gf.Vec3d(1, 0, 0),
        )
        self.tick()
        self.ex._gaze_controls.hit_test_calibration.return_value = True
        for _ in range(8):
            self.tick()
        self.assertEqual(self.ex._facial_input.calibration.status()["state"], "idle")
        self.ex._gaze_controls.hit_test_calibration.return_value = False
        self.tick()
        self.ex._gaze_controls.hit_test_calibration.return_value = True
        for _ in range(14):
            self.tick()
            self.assertEqual(
                self.ex._facial_input.calibration.status()["state"], "idle"
            )
        self.ex._update_gaze_locomotion.reset_mock()
        self.tick()
        self.assertEqual(self.ex._facial_input.calibration.status()["state"], "running")
        self.assertFalse(self.ex._facial_input.enabled)
        self.ex._update_gaze_locomotion.assert_not_called()
        self.assert_zero_buffers()

    def test_gaze_cancellation_requires_sustained_release_and_fresh_unbroken_dwell(
        self,
    ) -> None:
        face = self.ex._facial_input
        face.set_enabled(False)
        target = self.ex._gaze_controls.hit_test_calibration
        ray = (Gf.Vec3d(0, 0, 1.5), Gf.Vec3d(1, 0, 0))
        tracker = self.ex._eye_gaze_tracker.read_control_ray
        tracker.return_value = ray
        self.tick()
        target.return_value = True
        for _ in range(12):
            self.tick()  # A partial start dwell exists when a desktop operator starts.
        self.start_eye_calibration()
        for _ in range(40):
            self.tick()
        self.assertTrue(face.calibration.active)
        target.return_value = False
        self.tick()  # One jitter sample outside cannot arm cancellation.
        target.return_value = True
        for _ in range(40):
            self.tick()
        self.assertTrue(face.calibration.active)
        target.return_value = False
        for _ in range(9):
            self.tick()
        target.return_value = True
        for _ in range(22):
            self.tick()
        tracker.return_value = None  # Blink partway through deliberate cancel.
        self.tick()
        tracker.return_value = ray
        for _ in range(28):
            self.tick()
        self.assertTrue(face.calibration.active)
        for _ in range(5):
            self.tick()
        self.assertEqual(face.calibration.status()["issue"], "gaze_cancelled")
        self.assertFalse(face.enabled)
        for _ in range(40):
            self.tick()  # Continuing to look at CANCEL cannot start a second run.
        self.assertEqual(face.calibration.status()["state"], "cancelled")
        self.assert_zero_buffers()

    def test_terminal_calibration_does_not_convert_pending_cancel_into_start(
        self,
    ) -> None:
        self.start_eye_calibration()
        face = self.ex._facial_input
        self.ex._eye_gaze_tracker.read_control_ray.return_value = (
            Gf.Vec3d(0, 0, 1.5),
            Gf.Vec3d(1, 0, 0),
        )
        for _ in range(9):
            self.tick()
        self.ex._gaze_controls.hit_test_calibration.return_value = True
        for _ in range(8):
            self.tick()
        self.valid = False
        for _ in range(30):
            self.tick()
        self.assertEqual(face.calibration.status()["state"], "failed")
        self.valid = True
        for _ in range(35):
            self.tick()
        self.assertEqual(face.calibration.status()["state"], "failed")

    def test_completed_calibration_atomically_saves_and_restores_only_eye_settings(
        self,
    ) -> None:
        self.start_eye_calibration()
        face = self.ex._facial_input
        previous = face.controller.config
        result = self.fitted_eye_profile()
        with tempfile.TemporaryDirectory() as folder:
            face.calibration_path = Path(folder) / "eyes.json"

            def finish(*args, **kwargs):
                face.calibration.state = "complete"
                face.calibration.result = result

            with (
                patch.object(face.calibration, "update", side_effect=finish),
                patch.object(
                    FACIAL_INTEGRATION.os, "replace", wraps=os.replace
                ) as replace_file,
            ):
                self.tick()
            replace_file.assert_called_once()
            self.assertEqual(Path(replace_file.call_args.args[0]).parent, Path(folder))
            self.assertEqual(
                Path(replace_file.call_args.args[1]), face.calibration_path
            )
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])
            saved = json.loads(face.calibration_path.read_text(encoding="utf-8"))
            self.assertEqual(saved["schema_version"], 1)
            self.assertEqual(set(saved["overrides"]), EYE_CALIBRATION.PROFILE_FIELDS)
            self.assertEqual(saved["overrides"], result["overrides"])
            self.assertNotIn("rows", saved["summary"])
            self.assertTrue(face.calibrated)
            self.assertFalse(face.enabled)
            self.assert_zero_buffers()
            for field, value in result["overrides"].items():
                self.assertEqual(getattr(face.controller.config, field), value)
            for field in (
                "control_mode",
                "preview",
                "forward_speed",
                "backward_speed",
                "lateral_speed",
                "yaw_speed",
                "release_threshold",
            ):
                self.assertEqual(
                    getattr(face.controller.config, field), getattr(previous, field)
                )
            restored = self.make_example(
                preview=True,
                G1_FACE_CALIBRATION_FILE=str(face.calibration_path),
                G1_FACE_FORWARD_GESTURE="squint",
                G1_FACE_MODE="step",
                G1_TELEOP_SPEED_SCALE="3",
            )._facial_input
            self.assertTrue(restored.calibrated)
            self.assertFalse(restored.enabled)
            self.assertEqual(restored.calibration_issue, "")
            self.assertEqual(restored.controller.config.control_mode, "step")
            self.assertTrue(restored.controller.config.preview)
            self.assertAlmostEqual(restored.controller.config.forward_speed, 0.6)
            self.assertAlmostEqual(restored.controller.config.yaw_speed, 0.75)
            for field, value in result["overrides"].items():
                self.assertEqual(getattr(restored.controller.config, field), value)

    def test_saved_profile_with_older_box_phase_summary_still_loads(self) -> None:
        profile = {"schema_version": 1, **self.fitted_eye_profile()}
        phases = profile["summary"]["phases"]
        phases["neutral_box"] = copy.deepcopy(phases["neutral"])
        phases["squint_box"] = copy.deepcopy(phases["squint"])
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "older-eyes.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            restored = self.make_example(
                G1_FACE_CALIBRATION_FILE=str(path), G1_FACE_FORWARD_GESTURE="squint"
            )._facial_input
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), profile)
        self.assertTrue(restored.calibrated)
        self.assertEqual(restored.calibration_issue, "")
        self.assertFalse(restored.enabled)
        self.assertEqual(restored.calibration.status()["state"], "idle")
        for field, value in profile["overrides"].items():
            self.assertEqual(getattr(restored.controller.config, field), value)

    def test_carrying_rest_cannot_start_forward_during_or_after_legacy_migration(self) -> None:
        """Retain box evidence even when a fitted five-prompt summary omitted the carrying block."""
        for old in (True, False):  # Cover both the migration and a previously migrated file.
            with self.subTest(old=old), tempfile.TemporaryDirectory() as root:
                profile = self.older_eye_profile() if old else {"schema_version": 1, **self.fitted_eye_profile()}
                raw = profile["summary"]["phases"]  # Preserve the original observed carrying range.
                profile["summary"]["fit_phases"] = copy.deepcopy(raw)  # Historical fitter retained only five phases.
                raw["neutral_box"] = copy.deepcopy(raw["neutral"])  # The user tenses both lids while carrying.
                raw["squint_box"] = copy.deepcopy(raw["squint"])  # Complete the separate block.
                for field, value in (("LidTightenerL", 0.17), ("LidTightenerR", 0.15)):
                    raw["neutral_box"]["channels"][field] = dict.fromkeys(("p05", "p20", "p50", "p95"), value)
                path = Path(root) / "carry.json"  # Never select the operator's local calibration file.
                saved = json.dumps(profile)  # A previously migrated file needs a warning, not another rewrite.
                path.write_text(saved, encoding="utf-8")  # Load through the actual FACE profile path.
                face = self.use_saved_eye_profile(path)  # Observe actual motion intent through the host fixture.
                if not old:  # The earlier lowered pair is already contradicted by this neutral measurement.
                    self.assertTrue(face.calibration_required)  # Ask for a new full fit to restore Forward.
                    self.assertFalse(face.controller.config.squint_enabled)  # Independent winks remain available.
                    self.assertEqual(path.read_text(encoding="utf-8"), saved)  # Preserve the original file.
                face.set_enabled(True)  # Reproduce an operator arming at rest before picking up a box.
                for _ in range(10):  # First arm from a fully relaxed pose.
                    self.tick()
                for _ in range(20):  # Replay a full second of carrying without an intentional squint.
                    command = self.tick(
                        EyesClosedL=0.05, EyesClosedR=0.05, LidTightenerL=0.17, LidTightenerR=0.15
                    )
                    self.assertNotEqual(command.target, "forward")  # Even a pending Forward would be unsafe.
                    self.assert_zero_buffers()  # No transient request reaches the body.
                for _ in range(10):  # Relax before checking the independent turn.
                    self.tick()
                for _ in range(12):  # A deliberate, strongly asymmetric wink remains usable.
                    command = self.tick(EyesClosedL=0.85, EyesClosedR=0.02)
                self.assertEqual(command.target, "turn_left")  # Blocking Forward should preserve an eligible turn.

    def test_saved_older_squint_fit_loads_gentler_values_and_saves_atomically(
        self,
    ) -> None:
        older = self.older_eye_profile()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "older-eyes.json"
            path.write_text(json.dumps(older), encoding="utf-8")
            with (
                patch.object(
                    FACIAL_INTEGRATION.os, "replace", wraps=os.replace
                ) as replace_file,
                patch.object(EYE_CALIBRATION.EyeCalibration, "start") as start_capture,
                patch.object(FACIAL_INTEGRATION.SteamLinkFaceInput, "poll") as poll,
                patch.object(
                    FACIAL_INTEGRATION.SteamLinkFaceInput, "start"
                ) as start_receiver,
            ):
                restored = self.make_example(
                    G1_FACE_CALIBRATION_FILE=str(path), G1_FACE_FORWARD_GESTURE="squint"
                )._facial_input
                replace_file.assert_called_once()
                self.assertEqual(
                    Path(replace_file.call_args.args[0]).parent, Path(folder)
                )
                self.assertEqual(Path(replace_file.call_args.args[1]), path)
                start_capture.assert_not_called()
                start_receiver.assert_not_called()
                poll.assert_not_called()
                saved = json.loads(path.read_text(encoding="utf-8"))
                self.assertEqual(list(Path(folder).glob("*.tmp")), [])
                self.make_example(
                    G1_FACE_CALIBRATION_FILE=str(path), G1_FACE_FORWARD_GESTURE="squint"
                )
                replace_file.assert_called_once()
        expected = {
            "squint_threshold": 0.1475,
            "squint_release_threshold": 0.089,
            "right_squint_threshold": 0.125,
            "right_squint_release_threshold": 0.08,
        }
        for field, value in expected.items():
            self.assertAlmostEqual(getattr(restored.controller.config, field), value)
            self.assertAlmostEqual(saved["overrides"][field], value)
            self.assertLess(value, older["overrides"][field])
        for field in EYE_CALIBRATION.PROFILE_FIELDS - expected.keys():
            self.assertEqual(saved["overrides"][field], older["overrides"][field])
        self.assertEqual(saved["summary"]["phases"], older["summary"]["phases"])
        self.assertEqual(
            saved["summary"]["squint_fit_fractions"],
            {"activation": 0.15, "release": 0.06},
        )
        self.assertTrue(restored.calibrated)
        self.assertEqual(restored.calibration_issue, "")
        self.assertFalse(restored.enabled)
        self.assertEqual(restored.calibration.status()["state"], "idle")
        restored.calibration_audio.update.assert_not_called()

    def test_older_fit_with_missing_or_bad_aggregates_keeps_existing_thresholds(
        self,
    ) -> None:
        for problem in ("missing", "empty", "missing_phase", "bad_quantile"):
            with self.subTest(problem=problem), tempfile.TemporaryDirectory() as folder:
                older = self.older_eye_profile()
                if problem == "missing":
                    older.pop("summary")
                elif problem == "empty":
                    older["summary"] = {}
                elif problem == "missing_phase":
                    older["summary"]["phases"].pop("neutral")
                else:
                    older["summary"]["phases"]["squint"]["channels"]["LidTightenerR"][
                        "p20"
                    ] = "invalid"
                path = Path(folder) / "older-eyes.json"
                original = json.dumps(older)
                path.write_text(original, encoding="utf-8")
                with patch.object(FACIAL_INTEGRATION.os, "replace") as replace_file:
                    restored = self.make_example(
                        G1_FACE_CALIBRATION_FILE=str(path),
                        G1_FACE_FORWARD_GESTURE="squint",
                    )._facial_input
                replace_file.assert_not_called()
                self.assertEqual(path.read_text(encoding="utf-8"), original)
                self.assertTrue(restored.calibrated)
                self.assertEqual(restored.calibration_issue, "")
                self.assertFalse(restored.enabled)
                for field, value in older["overrides"].items():
                    self.assertEqual(getattr(restored.controller.config, field), value)

    def test_existing_full_fit_allows_gentler_right_turn_without_rewriting_profile(self) -> None:
        profile = {"schema_version": 1, **self.fitted_eye_profile()}
        # This fixture's measured right-eye closure is 0.05 at rest and 0.50
        # during the hold. Recreate the previous 60%-of-gap activation marker.
        legacy = 0.05 + 0.60 * (0.50 - 0.05)
        profile["overrides"]["right_wink_threshold"] = legacy
        original = json.dumps(profile)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eyes.json"
            path.write_text(original, encoding="utf-8")
            face = self.use_saved_eye_profile(path)
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            threshold = face.controller.config.right_wink_threshold
            self.assertLess(threshold, legacy)
            self.assertFalse(face.enabled)
            self.assertEqual(face.calibration.status()["state"], "idle")
            self.ex.set_facial_locomotion_enabled(True)
            for _ in range(8):
                self.tick()
            # The old activation rule rejects this hold. Keep the left eye open
            # and require an actual negative yaw request through body dispatch.
            for _ in range(14):
                command = self.tick(EyesClosedR=(threshold + legacy) / 2, EyesClosedL=0.03)
            self.assertEqual(command.target, "turn_right")
            self.assertLess(float(self.ex._controller_command[2]), 0)
            for _ in range(8):
                self.tick()
            self.assert_zero_buffers()

    def test_legacy_wink_easing_keeps_carrying_squint_forward(self) -> None:
        """An old carrying measurement must still protect against a false right turn on startup."""
        for source in ("phases", "fit_phases", "both", "missing", "invalid"):  # Cover both historical layouts.
            with self.subTest(source=source), tempfile.TemporaryDirectory() as folder:
                profile = {"schema_version": 1, **self.fitted_eye_profile()}  # Recreate the old full fit.
                profile["overrides"].update(right_wink_threshold=0.32, squint_max_eye_difference=0.26)
                raw = profile["summary"]["phases"]  # Older files may keep carrying measurements here only.
                raw["neutral_box"] = copy.deepcopy(raw["neutral"])  # Signal the extra carrying block.
                for key in ("phases", "fit_phases"):  # The more demanding capture must be respected.
                    if key == source or source in ("both", "invalid"):  # Omit evidence in the missing case.
                        phases = profile["summary"][key]  # Raw and fitted summaries stay independent.
                        box = phases["squint_box"] = copy.deepcopy(phases["squint"])  # Historical carrying trial.
                        high = 0.22 if source == "both" and key == "fit_phases" else 0.28  # Raw can be higher.
                        box["channels"]["EyesClosedR"] = dict.fromkeys(("p05", "p20", "p50", "p95"), high)
                        if source == "invalid":  # Insufficient measurements cannot justify a weaker marker.
                            box["count"] = 1  # Preserve the valid original thresholds.
                path = Path(folder) / "eyes.json"  # Never use a real wearer's file.
                original = json.dumps(profile)  # Detect unintended changes on disk.
                path.write_text(original, encoding="utf-8")  # Load through the actual scene constructor.
                face = self.use_saved_eye_profile(path)  # Check the in-memory startup adjustment.
                self.assertEqual(path.read_text(encoding="utf-8"), original)  # Preserve the saved measurements.
                face.set_enabled(True)  # Test the direction the controller would really request.
                for _ in range(8):  # Arm with a relaxed face.
                    self.tick()
                for _ in range(14):  # Outlast both the wink and the squint confirmation periods.
                    command = self.tick(EyesClosedL=0.05, EyesClosedR=0.28, LidTightenerL=0.70, LidTightenerR=0.55)
                    self.assertNotEqual(command.target, "turn_right")  # Even a pending turn would be a regression.
                self.assertEqual(command.target, "forward")  # Retain the original carrying gesture.
                expected = 0.32 if source in ("missing", "invalid") else 0.30  # Apply a two-point clearance.
                self.assertAlmostEqual(face.controller.config.right_wink_threshold, expected)

    def test_carrying_rest_stays_idle_after_legacy_wink_easing(self) -> None:
        """An asymmetric but measured carrying rest must never issue a new turn after launch."""
        for key in ("phases", "fit_phases"):  # Either observation can dominate the other.
            with self.subTest(key=key), tempfile.TemporaryDirectory() as folder:
                profile = {"schema_version": 1, **self.fitted_eye_profile()}  # Use only synthetic measurements.
                profile["overrides"]["right_wink_threshold"] = 0.32  # Recreate the legacy activation.
                summary = profile["summary"]  # Record the two carrying poses in both sources.
                for phases in (summary["phases"], summary["fit_phases"]):
                    phases["squint_box"] = copy.deepcopy(phases["squint"])  # The existing squint is unambiguous.
                    phases["neutral_box"] = copy.deepcopy(phases["neutral"])  # A low value must not mask a high one.
                right = summary[key]["neutral_box"]["channels"]["EyesClosedR"]  # Only one source shows the change.
                right.update(dict.fromkeys(right, 0.28))  # This used to activate the eased 0.2525 marker.
                path = Path(folder) / "eyes.json"  # Never inspect a wearer's saved profile.
                path.write_text(json.dumps(profile), encoding="utf-8")  # Load via normal startup.
                face = self.use_saved_eye_profile(path)  # Exercise actual body dispatch with simulated samples.
                self.assertAlmostEqual(face.controller.config.right_wink_threshold, 0.30)  # Preserve 0.02 clearance.
                face.set_enabled(True)  # Start from a confirmed relaxed baseline.
                for _ in range(8):  # Establish ordinary neutral before picking up the carton.
                    self.tick()
                for _ in range(20):  # Last longer than the right turn confirmation.
                    command = self.tick(EyesClosedL=0.05, EyesClosedR=0.28, LidTightenerL=0.05, LidTightenerR=0.05)
                    self.assertIsNone(command.target)  # A pending turn would already be a false positive.
                    self.assert_zero_buffers()  # No request may reach the simulated body.

    def test_separate_winks_reject_conflicting_or_malformed_carrying_rest(self) -> None:
        """An independently fitted turn must clear carrying rest on each eye."""
        profile = self.fitted_eye_profile()  # Use a validated pair of separate turn thresholds.
        check = FACIAL_INTEGRATION.FacialLocomotionIntegration._winks_clear_saved_squint
        for eye in ("EyesClosedL", "EyesClosedR"):  # Catch left and right closure conflicts independently.
            with self.subTest(eye=eye):
                summary = copy.deepcopy(profile["summary"])  # Separate the two negative examples.
                raw, fitted = summary["phases"], summary["fit_phases"]  # Exercise the split arrangement.
                fitted["squint_box"] = copy.deepcopy(fitted["squint"])  # An ordinary effort qualifies.
                raw["neutral_box"] = copy.deepcopy(raw["neutral"])  # The second summary records carrying rest.
                self.assertTrue(check(summary, profile["overrides"]))  # Keep compatible new turns.
                channel = raw["neutral_box"]["channels"][eye]  # Only the selected closure changes.
                channel["p95"] = 0.60  # This would overlap a new turn during carrying.
                self.assertFalse(check(summary, profile["overrides"]))  # Reject a mixed fit.
                channel["p95"] = 0.01  # A malformed neutral cannot justify a lower turn marker either.
                self.assertFalse(check(summary, profile["overrides"]))  # Retain the original pair.

    def test_previous_35_percent_profile_metadata_is_migrated(self) -> None:
        profile = self.older_eye_profile()
        profile["summary"]["squint_fit_fractions"] = {
            "activation": 0.35,
            "release": 0.15,
        }
        profile["overrides"].update(
            squint_threshold=0.2775,
            squint_release_threshold=0.1475,
            right_squint_threshold=0.225,
            right_squint_release_threshold=0.125,
        )
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "eyes.json"
            path.write_text(json.dumps(profile), encoding="utf-8")
            face = self.use_saved_eye_profile(path)
            saved = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(
            saved["summary"]["squint_fit_fractions"],
            {"activation": 0.15, "release": 0.06},
        )
        self.assertAlmostEqual(face.controller.config.squint_threshold, 0.1475)
        self.assertAlmostEqual(face.controller.config.right_squint_threshold, 0.125)
        self.assertTrue(face.calibrated)
        self.assertFalse(face.enabled)
        self.assertEqual(face.calibration.status()["state"], "idle")
        face.receiver.poll.assert_not_called()
        face.calibration_audio.update.assert_not_called()

    def test_older_squint_fit_save_failure_preserves_disk_and_reports_session_values(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "older-eyes.json"
            original = json.dumps(self.older_eye_profile())
            path.write_text(original, encoding="utf-8")
            with patch.object(
                FACIAL_INTEGRATION.os,
                "replace",
                side_effect=OSError("Read-only destination"),
            ):
                restored = self.make_example(
                    G1_FACE_CALIBRATION_FILE=str(path), G1_FACE_FORWARD_GESTURE="squint"
                )._facial_input
            self.assertEqual(path.read_text(encoding="utf-8"), original)
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])
        self.assertAlmostEqual(restored.controller.config.squint_threshold, 0.1475)
        self.assertAlmostEqual(restored.controller.config.right_squint_threshold, 0.125)
        self.assertTrue(restored.calibrated)
        self.assertEqual(restored.calibration_issue, "save_failed")
        self.assertFalse(restored.enabled)

    def test_invalid_calibration_result_preserves_config_and_saved_profile(
        self,
    ) -> None:
        self.start_eye_calibration()
        face = self.ex._facial_input
        old_controller = face.controller
        valid = self.fitted_eye_profile()
        invalid_results = []
        for field, value in (
            ("right_wink_threshold", math.nan),
            ("right_wink_threshold", True),
            ("right_wink_release_threshold", 0.9),
        ):
            result = copy.deepcopy(valid)
            result["overrides"][field] = value
            invalid_results.append(result)
        incomplete = copy.deepcopy(valid)
        incomplete["overrides"].pop("eye_open_threshold")
        invalid_results.append(incomplete)
        extra = copy.deepcopy(valid)
        extra["overrides"]["forward_speed"] = 100
        invalid_results.append(extra)
        with tempfile.TemporaryDirectory() as folder:
            face.calibration_path = Path(folder) / "eyes.json"
            original = json.dumps({"schema_version": 1, **valid})
            face.calibration_path.write_text(original, encoding="utf-8")
            for result in invalid_results:
                with self.subTest(overrides=result["overrides"]):
                    face.calibration.result = result
                    face._apply_calibration_result()
                    self.assertIs(face.controller, old_controller)
                    self.assertEqual(face.calibration_issue, "invalid_range")
                    self.assertFalse(face.calibrated)
                    self.assertFalse(face.enabled)
                    self.assertEqual(
                        face.calibration_path.read_text(encoding="utf-8"), original
                    )
                    self.assertEqual(list(Path(folder).glob("*.tmp")), [])

    def test_calibration_save_failure_reports_session_only_settings_and_cleans_temp_file(
        self,
    ) -> None:
        self.start_eye_calibration()
        face = self.ex._facial_input
        result = self.fitted_eye_profile()
        face.calibration.result = result
        with tempfile.TemporaryDirectory() as folder:
            face.calibration_path = Path(folder) / "eyes.json"
            face.calibration_path.write_text("existing profile", encoding="utf-8")
            with patch.object(
                FACIAL_INTEGRATION.os,
                "replace",
                side_effect=OSError("Read-only destination"),
            ):
                face._apply_calibration_result()
            self.assertEqual(
                face.calibration_path.read_text(encoding="utf-8"), "existing profile"
            )
            self.assertEqual(list(Path(folder).glob("*.tmp")), [])
        self.assertTrue(face.calibrated)
        self.assertFalse(face.enabled)
        self.assertEqual(face.calibration_issue, "save_failed")
        self.assertEqual(face.status()["calibration_issue"], "save_failed")
        self.assertEqual(
            face.controller.config.right_wink_threshold,
            result["overrides"]["right_wink_threshold"],
        )
        self.assert_zero_buffers()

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

    def test_eye_only_winks_reach_body_and_lips_resume_with_full_tracking(self) -> None:
        from test_face_tracking_input_controls import bundle, frame, message

        face = self.make_example(G1_FACE_FORWARD_GESTURE="squint")._facial_input
        face.host = self.ex
        self.ex._facial_input = face
        face.set_enabled(True)

        def send(lower_confidence, **expression):
            packet = bundle(
                frame(LidTightenerL=0.0, LidTightenerR=0.0, **expression),
                message("/sl/xrfb/facec/LowerFace", lower_confidence),
            )
            face.receiver.ingest_packet(packet, now_s=self.time + 0.05)
            return self.tick()

        for _ in range(5):
            send(0.0)
        for eye, direction in (("EyesClosedL", 1), ("EyesClosedR", -1)):
            for _ in range(15):
                send(0.0, **{eye: 0.9, "MouthRight": 0.9})
            self.assertGreater(direction * self.ex._controller_command[2].item(), 0.0)
            self.assertEqual(self.ex._controller_command[1].item(), 0.0)
            for _ in range(5):
                send(0.0)
        self.assertTrue(face.status()["eye_only"])
        self.assertTrue(self.ex._gaze_controls.update_eye_diagnostics.call_args.args[0]["eye_only"])
        for _ in range(15):
            send(0.0, MouthLeft=0.9)
            self.assert_zero_buffers()
        # A newly trusted mouth must first return to neutral.
        for _ in range(15):
            send(1.0, MouthLeft=0.9)
            self.assert_zero_buffers()
        for lip, direction in (("MouthLeft", 1), ("MouthRight", -1)):
            for _ in range(5):
                send(1.0)
            for _ in range(8):
                send(1.0, **{lip: 0.9})
            self.assertGreater(direction * self.ex._controller_command[1].item(), 0.0)
            self.assertEqual(self.ex._controller_command[2].item(), 0.0)
        self.assertFalse(face.status()["eye_only"])

    def test_squint_profile_wires_transport_status_hud_and_physical_intent(
        self,
    ) -> None:
        squint = self.make_example(G1_FACE_FORWARD_GESTURE="squint")
        self.assertTrue(squint._facial_input.receiver.require_squint)
        self.assertEqual(squint.facial_locomotion_status()["forward_gesture"], "squint")
        self.assertEqual(
            squint.facial_locomotion_status()["thresholds"]["squint"], 0.30
        )
        self.ex._facial_input.controller = squint._facial_input.controller
        self.ex._update_gaze_locomotion = Mock()
        for _ in range(4):
            self.tick()
        for _ in range(12):
            command = self.tick(JawDrop=0.9)
        self.assertEqual(command.activation_count, 0)
        self.assert_zero_buffers()
        expression = dict(
            LidTightenerL=0.8, LidTightenerR=0.8, EyesClosedL=0.25, EyesClosedR=0.25
        )
        for _ in range(10):
            command = self.tick(**expression)
            self.assertEqual(command.activation_count, 0)
        for _ in range(3):
            command = self.tick(**expression)
        self.assertEqual(command.activation_count, 1)
        self.assertEqual(command.target, "forward")
        np.testing.assert_allclose(self.ex._controller_command.numpy(), (0.2, 0, 0))
        self.ex._update_gaze_locomotion.assert_not_called()
        self.ex._gaze_controls.update_facial.assert_called_with(
            command, forward_gesture="squint"
        )
        self.assertTrue(self.ex._hand_tracking_arm_control_enabled)
        self.assertTrue(self.ex._finger_control_enabled)
        command = self.tick()
        self.assertFalse(any(command.velocity))
        np.testing.assert_array_equal(self.ex._controller_command.numpy(), (0, 0, 0))

    def test_fitted_squint_tolerates_small_eye_closure_offsets_without_arming_lip_motion(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "eye_profile.json"
            path.write_text(json.dumps({"schema_version": 1, **self.fitted_eye_profile()}))
            face = self.use_saved_eye_profile(path)
            self.ex.set_facial_locomotion_enabled(True)
            rest = dict(EyesClosedL=0.10, EyesClosedR=0.01, LidTightenerL=0.05, LidTightenerR=0.05)
            for _ in range(8):
                command = self.tick(**rest)
            self.assertTrue(command.neutral_ready)
            self.assertEqual(command.state, "idle")
            for _ in range(14):
                self.assertFalse(any(self.tick(**rest, MouthLeft=0.9).velocity))
            squint = dict(rest, LidTightenerL=0.18, LidTightenerR=0.16)
            # Closures below the individual wink releases can still be uneven
            # enough to look like a beginning wink. Keep that margin blocked.
            for left in (0.19, 0.24):
                for _ in range(14):
                    self.assertFalse(any(self.tick(**dict(squint, EyesClosedL=left)).velocity))
                self.assertEqual(face.controller.command.activation_count, 0)
            for _ in range(10):
                self.assertFalse(any(self.tick(**squint).velocity))
            command = self.tick(**squint)
            self.assertEqual(command.activated_action, "forward")
            self.assertGreater(command.velocity[0], 0.0)
            self.assertFalse(any(self.tick(**rest).velocity))
            self.assertEqual(face.controller.command.activation_count, 1)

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

    def test_faster_profile_and_independent_right_calibration_reach_controller(
        self,
    ) -> None:
        calibrated = self.make_example(
            G1_TELEOP_SPEED_SCALE="3",
            G1_FACE_RIGHT_WINK_THRESHOLD="0.30",
            G1_FACE_RIGHT_WINK_RELEASE_THRESHOLD="0.20",
            G1_FACE_RIGHT_WINK_CONFIRM_S="0.50",
            G1_FACE_RIGHT_MOUTH_THRESHOLD="0.55",
        )
        config = calibrated._facial_input.controller.config
        np.testing.assert_allclose(
            (
                config.forward_speed,
                config.backward_speed,
                config.lateral_speed,
                config.yaw_speed,
            ),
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
                {
                    "G1_TELEOP_SPEED_SCALE": "3",
                    "G1_GAZE_HEADING_GAIN": "1",
                    "G1_GAZE_HEADING_MAX_YAW_SPEED": "0.05",
                },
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
                self.assertAlmostEqual(
                    config.heading_filter_s, 0.15 / example._teleop_speed_scale
                )

    def test_face_command_attack_is_bounded_and_reported(self) -> None:
        for value in ("0.10", "0.30", "0.65", "1.0"):
            with self.subTest(value=value):
                example = self.make_example(G1_FACE_COMMAND_ATTACK_S=value)
                self.assertEqual(example._facial_input.command_attack_s, float(value))
                self.assertEqual(
                    example.facial_locomotion_status()["command_attack_s"], float(value)
                )
        for value in ("bad", "", "nan", "inf", "-inf", "0.09", "1.01"):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "G1_FACE_COMMAND_ATTACK_S"):
                    self.make_example(G1_FACE_COMMAND_ATTACK_S=value)

    def test_face_command_attack_defaults_without_a_launcher(self) -> None:
        with patch.dict(os.environ):
            os.environ.pop("G1_FACE_COMMAND_ATTACK_S", None)
            integration = FACIAL_INTEGRATION.FacialLocomotionIntegration(self.ex)
        self.assertEqual(integration.command_attack_s, 0.30)

    def test_face_translations_use_prompt_onset_and_keep_faster_heading_correction(
        self,
    ) -> None:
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
                self.ex._get_g1_base_pose_for_arms.return_value = (
                    Gf.Vec3d(0, 0, 0.8),
                    0.10,
                )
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
                        *[
                            value * (1 - math.exp(-0.03 / 0.30))
                            for value in translation
                        ],
                        -0.40 * (1 - math.exp(-0.03 / 0.10)),
                    ),
                    rtol=1e-6,
                )
                before_release = self.ex._base_command.clone()
                self.tick()
                self.ex._smooth_base_command(self.ex._controller_command, 0.005)
                np.testing.assert_allclose(
                    self.ex._base_command.numpy(),
                    before_release.numpy() * math.exp(-0.03 / 0.06),
                    rtol=1e-6,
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
            self.ex._base_command.numpy(),
            (0, 0, 0.75 * (1 - math.exp(-0.03 / 0.30))),
            rtol=1e-6,
        )

    def test_custom_face_attack_changes_only_the_active_facial_ramp(self) -> None:
        self.use_fast_profile()
        self.ex._facial_input.command_attack_s = 0.65
        self.activate(EyesClosedL=0.9)
        self.ex._teleop_input_dt = 0.03
        self.ex._smooth_base_command(self.ex._controller_command, 0.005)
        self.assertAlmostEqual(
            float(self.ex._base_command[2]),
            0.75 * (1 - math.exp(-0.03 / 0.65)),
            places=6,
        )

        # Invalid input removes active ownership; an old facial setting cannot
        # accelerate a later non-facial command through the common filter.
        self.valid = False
        self.tick()
        self.assertNotEqual(self.ex._facial_input.controller.command.state, "active")
        self.ex._smooth_base_command(torch.tensor([0, 0, 1.20]), 0.005)
        self.assertAlmostEqual(
            float(self.ex._base_command[2]),
            1.20 * (1 - math.exp(-0.03 / 0.90)),
            places=6,
        )

    def test_stale_face_heading_cannot_change_joystick_or_disabled_face_response(
        self,
    ) -> None:
        self.use_fast_profile()
        self.activate(JawDrop=0.9)
        self.assertTrue(self.ex._facial_input.controller.heading_status["active"])
        self.ex._teleop_input_dt = 0.03
        # Keep old active face state but give a tracked stick explicit ownership.
        self.ex._hybrid_locomotion.select(
            controller_present=True,
            controller_valid=True,
            controller_state="active",
            sticks_deflected=True,
        )
        self.ex._smooth_base_command(torch.tensor([0.60, 0, 0.40]), 0.005)
        np.testing.assert_allclose(
            self.ex._base_command.numpy(),
            np.asarray((0.60, 0, 0.40)) * (1 - math.exp(-0.03 / 0.30)),
            rtol=1e-6,
        )
        self.ex._base_command[:] = 0
        self.ex._facial_input.enabled = False
        self.ex._hybrid_locomotion.reset()
        self.ex._smooth_base_command(torch.tensor([0, 0, 1.20]), 0.005)
        np.testing.assert_allclose(
            self.ex._base_command.numpy(),
            (0, 0, 1.20 * (1 - math.exp(-0.03 / 0.90))),
            rtol=1e-6,
        )

    def test_disabled_face_falls_through_to_existing_gaze_dispatch(self) -> None:
        self.ex.set_facial_locomotion_enabled(False)
        self.ex._get_xr_input_device = Mock(return_value=None)
        self.ex._read_tracked_controller_stick = Mock(return_value=(False, 0.0, 0.0))
        controls = self.ex._gaze_controls
        controls.hit_test.return_value = None
        first_ray = (Gf.Vec3d(0, 0, 1.5), Gf.Vec3d(1, 0, 0))
        next_ray = (first_ray[0], Gf.Vec3d(0, 1, 0))
        read = self.ex._eye_gaze_tracker.read_control_ray
        for hybrid in (False, True):
            with self.subTest(hybrid=hybrid):
                self.ex._gaze_controller_override_enabled = hybrid
                read.reset_mock()
                controls.reset_mock()
                read.side_effect = [first_ray, None, next_ray]
                for valid in (True, False, True):
                    self.tick(JawDrop=0.9)
                    self.assertEqual(self.ex._gaze_eye_valid, valid)
                    self.assertIsNone(self.ex._articulation_health_fault)
                self.assertEqual(read.call_count, 3)
                expected = [call(*first_ray), call(*next_ray)]
                self.assertEqual(controls.hit_test_face_toggle.call_args_list, expected)
                self.assertEqual(controls.hit_test.call_args_list, expected)
                self.assertFalse(self.ex._facial_input.enabled)

    def test_face_status_uses_live_ray_and_the_confirmed_squint_command(self) -> None:
        squint = self.make_example(
            G1_FACE_FORWARD_GESTURE="squint", G1_FACE_SQUINT_CONFIRM_S="0.35"
        )
        face = self.ex._facial_input
        face.controller = squint._facial_input.controller
        self.ex._gaze_controller_override_enabled = True
        self.ex._get_xr_input_device = Mock(return_value=None)
        self.ex._read_tracked_controller_stick = Mock(return_value=(False, 0.0, 0.0))
        read = self.ex._eye_gaze_tracker.read_control_ray
        ray = (Gf.Vec3d(0, 0, 1.5), Gf.Vec3d(1, 0, 0))
        read.return_value = ray
        for _ in range(4):
            self.tick()
        self.assertTrue(self.ex.gaze_locomotion_status()["eye_valid"])
        read.return_value = None
        for _ in range(9):
            command = self.tick(LidTightenerL=0.40, LidTightenerR=0.40)
            status = self.ex.gaze_locomotion_status()
            self.assertFalse(status["eye_valid"])
            self.assertEqual(status["progress"], command.progress)
        self.assertEqual(status["source"], "face")
        self.assertEqual(status["state"], "active")
        self.assertEqual(status["last_action"], "forward")
        self.assertEqual(status["activation_count"], 1)
        self.assertTrue(status["heading"]["active"])
        self.assertEqual(status["forward_speed"], face.controller.config.forward_speed)
        self.assertEqual(status["requested_velocity"], command.velocity)
        self.assertEqual(status["gaze_requested_velocity"], (0, 0, 0))
        self.assertEqual(read.call_count, 13)

    def test_calibration_status_tracks_gaze_changes_without_motion(self) -> None:
        self.start_eye_calibration()
        read = self.ex._eye_gaze_tracker.read_control_ray
        ray = (Gf.Vec3d(0, 0, 1.5), Gf.Vec3d(1, 0, 0))
        read.side_effect = [ray, None, ray]
        for valid in (True, False, True):
            self.tick()
            status = self.ex.gaze_locomotion_status()
            self.assertEqual(status["eye_valid"], valid)
            self.assertEqual(status["requested_velocity"], (0, 0, 0))
            self.assertTrue(self.ex._facial_input.calibration.active)
        self.assertEqual(read.call_count, 3)

    def test_wink_can_turn_without_a_valid_open_eye_gaze_ray(self) -> None:
        self.ex._eye_gaze_tracker.read_control_ray.return_value = None
        command = self.activate(EyesClosedL=0.9)
        self.assertEqual(command.last_action, "turn_left")
        np.testing.assert_allclose(self.ex._controller_command.numpy(), (0, 0, 0.25))
        self.assertTrue(self.ex._eye_gaze_tracker.control_session_ready.called)

    def use_retry_preview(self, **overrides) -> None:
        """Use a real preview configuration with the fixture's existing receiver and tracked session."""
        settings = dict(
            G1_FACE_RETRY_PREVIEW="1",  # Request the optional observer explicitly.
            G1_FACE_FORWARD_GESTURE="squint",  # The test requires both lid channels.
            G1_FACE_WINK_THRESHOLD="0.45",  # Match the starter left activation.
            G1_FACE_RIGHT_WINK_THRESHOLD="0.30",  # A single peak can start a right wink.
            G1_FACE_RIGHT_WINK_RELEASE_THRESHOLD="0.20",  # Weaker readings can then maintain confirmation.
            G1_FACE_RIGHT_WINK_CONFIRM_S="0.25",  # Five 50 ms intervals establish the hold.
            G1_FACE_SQUINT_CONFIRM_S="0.35",  # An independent retry needs a full confirmation.
        )
        settings.update(overrides)  # Exercise each disabling condition separately.
        preview = self.make_example(preview=True, **settings)  # Construct the actual launcher-derived integration.
        face = preview._facial_input  # Preserve the controller and observer constructor settings.
        face.host = self.ex  # Reuse the fixture's active XR session.
        face.receiver = self.ex._facial_input.receiver  # Preserve the counted, synthetic receiver.
        self.ex._gaze_locomotion = preview._gaze_locomotion  # Match the selected gaze mode.
        self.ex._g1_locomotion = preview._g1_locomotion  # Include the actual preview anchor.
        self.ex._facial_input = face  # Send all ticks through normal humanoid dispatch.
        face.set_enabled(True)  # Require new neutral evidence.
        for _ in range(6):  # Supply 250 ms of initial relaxation.
            self.tick()

    def test_verification_is_scoped_to_the_selected_anchored_run(self) -> None:
        """A comparison flag cannot modify regular practice, physical walking or mixed preview."""
        flag = {"G1_FACE_VERIFY_TURNS": "1", "G1_FACE_FORWARD_GESTURE": "squint"}  # Simulate inherited settings.
        for face, gaze, study in (("0", "0", "1"), ("1", "0", "1"), ("1", "1", "0")):  # Exclude each mode.
            example = self.make_example(
                **flag, G1_FACE_PREVIEW=face, G1_GAZE_PREVIEW=gaze, G1_FACE_STUDY_PREVIEW=study
            )
            self.assertFalse(example.facial_locomotion_status()["verify_turns"])  # Ordinary recognition.
        self.use_retry_preview(**flag, G1_FACE_STUDY_PREVIEW="1")  # Eligible anchored exercise.
        status = self.ex.facial_locomotion_status()  # Verify the same source and exported method.
        self.assertTrue(status["verify_turns"])  # Method in effect on the active controller.
        self.assertTrue(status["practice_study"]["verify_turns"])  # Preserve it in the bounded result.
        self.assertIsNone(status["retry_coach"])  # Do not combine optional rules.

    def test_follow_up_only_observes_a_paired_anchored_study(self) -> None:
        """An inherited follow-up flag alone cannot extend the ten-cue protocol."""
        for verify in ("0", "1"):  # Route the same request through both ten-cue variants.
            self.use_retry_preview(
                G1_FACE_STUDY_PREVIEW="1", G1_FACE_VERIFY_TURNS=verify, G1_FACE_FOLLOW_UP="1"
            )  # Enable actual FACE dispatch with the preview's synthetic receiver.
            status = self.ex.facial_locomotion_status()  # Read the first valid neutral observations.
            study = status["practice_study"]  # Only the paired study can add the extra section.
            self.assertEqual("follow_up" in study, verify == "1")  # No ordinary preview regression.
            if verify == "1":
                self.assertEqual(study["follow_up"]["planned"], 0)  # Never schedule from partial evidence.
                self.assertEqual(study["follow_up"]["results"], [])  # New sessions start without old scores.
            self.assertIsNone(status["retry_coach"])  # Never mix advisory hints and graded retests.
            self.assert_zero_buffers()  # No additional velocity channel.

    def test_original_preview_receives_the_same_polls_without_driving_the_panel_or_robot(self) -> None:
        """A disputed closure should cause a turn only in the undisplayed comparison."""
        self.use_retry_preview(G1_FACE_STUDY_PREVIEW="1", G1_FACE_VERIFY_TURNS="1")  # Both anchored controls.
        face = self.ex._facial_input  # Observe production dispatch with its real receiver fixture.
        original = face._study_original  # Inspect whether the separate recognizer stays isolated.
        self.assertEqual(original.config, replace(face.controller.config, verify_turns=False))  # Same profile.
        polls = face.receiver.poll.call_count  # A second poll would change the evidence for the two methods.
        tight = {"LidTightenerL": 0.53, "LidTightenerR": 0.51}  # Both lids exceed the starter activation.
        turns = []  # Observe actual activations, never a pending target.
        with patch.object(original, "update", wraps=original.update) as compare:  # Inspect the shared inputs.
            for tick in range(12):  # Both confirmation deadlines pass within the next 550 ms.
                action = self.tick(EyesClosedR=0.36 if tick < 2 else 0.24, **tight)  # A 100 ms peak.
                self.assertIs(compare.call_args.kwargs["sample"], face.sample)  # Reuse the exact same object.
                self.assertEqual(compare.call_args.kwargs["now_s"], self.time)  # No second wall-clock read.
                self.assertEqual(compare.call_args.kwargs["dt"], 0.005)  # Preserve the actual integration step.
                if original.command.state == "preview":  # The ordinary controller should accept the turn.
                    turns.append(original.command.target)
                self.assertNotEqual(action.state, "preview")  # Only the verified command reaches the panel.
                self.assert_zero_buffers()  # No background state can issue a velocity.
            self.assertEqual(compare.call_count, 12)  # Exactly one independent observation per host tick.
        self.assertEqual(set(turns), {"turn_right"})  # The comparison actually encountered the false turn.
        self.assertEqual(face.receiver.poll.call_count, polls + 12)  # No extra receipt or replay.
        self.assertEqual(face.controller.command.state, "awaiting_neutral")  # Require full recovery.
        face.set_enabled(False)  # Disarm both streams together.
        self.assertIsNone(face._study_original)  # A paused study retains no secondary recognition state.
        face.set_enabled(True)  # A new study must earn fresh neutral evidence.
        self.tick()  # Allocate a new comparison only on a valid FACE tick.
        self.assertIsNot(face._study_original, original)  # Never resume an old turn after rearming.
        self.assertIsNone(face._study_original.command.last_action)  # Old target cannot leak into the new run.
        face.reset()  # Check the independent timeline-reset path too.
        self.assertIsNone(face._study_original)  # Nothing continues processing after the scene stops.

    def test_guided_check_cannot_collect_in_mixed_or_moving_modes(self) -> None:
        """The new observer requires a stationary hold preview with squint available on every tick."""
        for setting in (  # Each disabled condition must suffice on its own.
            {"G1_FACE_PREVIEW": "0", "G1_GAZE_PREVIEW": "0"},  # Gaze preview otherwise pins both to preview.
            {"G1_GAZE_PREVIEW": "0"},  # The gaze side can independently allow motion.
            {"G1_FACE_MODE": "step"},  # A released step would not demonstrate a hold.
            {"G1_GAZE_MODE": "step"},  # Fix the dispatch context for all ten trials.
            {"G1_FACE_FORWARD_GESTURE": "jaw"},  # Squint prompts require both lid channels.
        ):
            with self.subTest(setting=setting):  # Identify which launch condition failed.
                self.use_retry_preview(G1_FACE_STUDY_PREVIEW="1", **setting)  # Force simultaneous opt-ins.
                status = self.ex.facial_locomotion_status()  # Read the production status path.
                self.assertIsNone(status["practice_study"])  # No prompt or score.
                self.assertIsNone(status["retry_coach"])  # Avoid falling back to a different exercise.
                self.assertEqual(status["practice_events"], [])  # No tracking history in these modes.
                self.assertIsNone(self.ex._articulation_health_fault)  # Exercise a working, ineligible controller.
        self.use_retry_preview(G1_FACE_STUDY_PREVIEW="0")  # Continue to support the earlier practice mode.
        self.assertIsNone(self.ex.facial_locomotion_status()["practice_study"])  # No opt-in.

    def test_guided_check_scores_real_dispatch_with_no_gaze_ray(self) -> None:
        """Ten clean trials still work with absent gaze and independently valid facial input."""
        self.use_retry_preview(G1_FACE_STUDY_PREVIEW="1")  # A study wins over simultaneous coaching.
        face = self.ex._facial_input  # Use the real control integration with a counted receiver.
        panel = self.ex._gaze_controls.update_eye_diagnostics  # Inspect what the wearer would see.
        poses = {  # Supply clear synthetic attempts for every instruction.
            "squint": {"LidTightenerL": 0.85, "LidTightenerR": 0.84},  # Both sides exceed the starter gate.
            "wink_left": {"EyesClosedL": 0.85},  # Opposite eye remains open.
            "wink_right": {"EyesClosedR": 0.85},  # Isolate the other turn.
            "blink": {"EyesClosedL": 0.87, "EyesClosedR": 0.85},  # Bilateral closure, then relax.
        }
        polls = face.receiver.poll.call_count  # Reading status must never poll again.
        previous = None  # Time a brief blink from the first appearance of its cue.
        for index in range(1200):  # Bound virtual time to one minute.
            cue = face.status()["practice_study"]["cue"]  # Choose a response outside the controller.
            if cue != previous:  # Each new panel instruction resets the response timer.
                previous, start = cue, index  # Track elapsed frames at 20 Hz.
            weights = poses.get(cue, {}) if cue != "blink" or index - start < 3 else {}  # Reopen after 150 ms.
            command = self.tick(**weights)  # Dispatch through the actual humanoid input path.
            self.assertEqual(command.velocity, (0.0, 0.0, 0.0))  # Never change physical intent during the run.
            self.assert_zero_buffers()  # Check the host's keyboard, controller and base as well.
            state = face.status()["practice_study"]  # Read after publishing the preview.
            self.assertEqual(panel.call_args.args[0]["study_cue"], state["cue"])  # The visible phase agrees.
            if state["phase"] == "complete":  # Stop on the first score label.
                break
        self.assertEqual((state["cue"], state["matched"], state["unexpected"]), ("score_10", 10, 0))
        self.assertEqual(face.receiver.poll.call_count, polls + index + 1)  # One receiver poll per tick.
        self.assertIsNone(face.status()["retry_coach"])  # Advice would change the task.
        self.assertEqual(face.status()["practice_events"], [])  # Study retains only aggregate rows.
        for row in state["results"]:  # Missing rays are not missing eye data.
            self.assertGreater(row["samples"], 0)  # No empty successful windows.
            self.assertEqual(row["samples"], row["ray_missing"])  # No gaze ray during this entire fixture.
            self.assertEqual(row["ray_delta_pp"], 0)  # Baseline was also missing.
        face.set_enabled(False)  # Disarm after the exercise.
        self.assertEqual(face.status()["practice_study"], state)  # Allow inspection after FACE OFF.
        face.reset()  # Reset must release even a completed summary.
        self.assertIsNone(face.status()["practice_study"])  # No carryover into another scene.

    def test_guided_check_priority_restart_and_profile_change(self) -> None:
        """Cover loss of visibility, brake priority, disarming and a new profile during a run."""
        self.use_retry_preview(G1_FACE_STUDY_PREVIEW="1", G1_FACE_RETRY_PREVIEW="0")  # Actual study settings.
        face = self.ex._facial_input  # Access the active controller only.
        panel = self.ex._gaze_controls.update_eye_diagnostics  # Read the scene payload without rendering.
        for cause in ("brake", "session", "tracking", "disarmed", "profile_changed"):  # Stop separately.
            with self.subTest(cause=cause):  # Preserve the exact first interruption.
                face.set_enabled(True)  # Start again intentionally.
                self.tick()  # Initialize a new reference interval.
                self.assertEqual(face.status()["practice_study"]["phase"], "relax")  # No old interruption.
                self.ex._keyboard_brake = cause == "brake"  # A physical brake always has priority.
                self.ex._eye_gaze_tracker.control_session_ready.return_value = cause != "session"  # Distinct from ray.
                self.valid = cause != "tracking"  # Simulate a lost face but a healthy XR session.
                if cause == "disarmed":  # Stop on an explicit handoff.
                    face.set_enabled(False)  # A later tick cannot resume the old exercise.
                if cause == "profile_changed":  # The previous baseline belongs to a different eye fit.
                    face.controller.config = replace(face.controller.config, squint_threshold=0.62)
                self.tick()  # Attempt a second observation under the changed condition.
                state = face.status()["practice_study"]  # Inspect the reason before restoring inputs.
                self.assertEqual((state["phase"], state["reason"]), ("interrupted", cause))
                if cause in ("brake", "session", "tracking"):  # Never cover the real stop or tracking label.
                    self.assertNotIn("study_cue", panel.call_args.args[0])  # Let the primary display explain it.
                self.ex._keyboard_brake = False  # Clear this fault for the next test case.
                self.ex._eye_gaze_tracker.control_session_ready.return_value = True  # Restore the session.
                self.valid = True  # Restore fresh samples.
                self.tick()  # Recovery without an explicit restart must not resume the previous prompt.
                self.assertEqual(face.status()["practice_study"], state)  # Incomplete trials stay unscored.

    def test_retry_preview_detects_conflict_without_changing_commands(self) -> None:
        """A disputed turn is still the real preview command, followed by a separately confirmed retry."""
        self.use_retry_preview()  # Arm with the same neutral packets as the production controller.
        face = self.ex._facial_input  # Read the original status and input poll count.
        panel = self.ex._gaze_controls.update_eye_diagnostics  # Inspect the exact payload sent to the scene.
        effort = dict(LidTightenerL=0.43, LidTightenerR=0.41, EyesClosedL=0.13)  # Tighten both lids.
        self.tick(EyesClosedR=0.31, **effort)  # Cross the right start gate once.
        for _ in range(5):  # The release band sustains normal confirmation.
            turn = self.tick(EyesClosedR=0.24, **effort)
        self.assertEqual(turn.target, "turn_right")  # Advisory suppression never edits the preview.
        self.assertEqual(turn.activation_count, 1)  # Observe exactly one real activation.
        self.assertEqual(panel.call_args.args[0]["blocker"], "retry_relax")  # Ask for neutral first.
        self.assertEqual(face.status()["retry_coach"]["reason"], "wink_conflict")  # Preserve the reason.
        self.assertEqual(face.receiver.poll.call_count, 12)  # Status and the observer cannot repoll.
        self.assert_zero_buffers()  # No activation requests physical movement.
        for _ in range(4):  # The fixture uses a 100 ms neutral threshold.
            self.tick()
        self.assertEqual(panel.call_args.args[0]["blocker"], "retry_now")  # Wait for a second deliberate response.
        for _ in range(8):  # Sustain the independent squint for 350 ms.
            forward = self.tick(EyesClosedR=0.10, **effort)
        self.assertEqual(forward.target, "forward")  # Production confirmation decides the new action.
        self.assertEqual(forward.activation_count, 2)  # No extra command was synthesized.
        self.assertEqual(face.status()["retry_coach"]["action"], "forward")  # Report detection only.
        self.assertEqual(panel.call_args.args[0]["blocker"], "retry_accepted")  # No ground truth is assumed.
        self.assert_zero_buffers()  # A confirmed second attempt is also advisory.

    def test_retry_preview_requires_anchored_squint_opt_in(self) -> None:
        """Disable coaching for normal preview, moving gaze, jaw and step modes."""
        for settings in (
            {"G1_FACE_RETRY_PREVIEW": "0"},  # Ordinary preview.
            {"G1_GAZE_PREVIEW": "0", "G1_FACE_PREVIEW": "0"},  # Physical walking.
            {"G1_GAZE_PREVIEW": "0"},  # A zero-velocity face alone does not imply an anchor.
            {"G1_FACE_FORWARD_GESTURE": "jaw"},  # No bilateral lid input.
            {"G1_FACE_MODE": "step"},  # The observer only understands continuous holds.
        ):
            with self.subTest(settings=settings):
                self.use_retry_preview(**settings)  # Process real neutral updates before inspecting status.
                self.assertIsNone(self.ex._facial_input.status()["retry_coach"])  # No active observer.
                self.assertEqual(self.ex._facial_input.status()["practice_events"], [])  # No diagnostic history.
                self.assertIsNone(self.ex._articulation_health_fault)  # Unsupported modes still operate normally.

    def test_practice_history_separates_missing_ray_from_lost_face_and_session(self) -> None:
        """Preserve visible control changes during a squint without copying any tracking coordinates."""
        self.use_retry_preview()  # Enable only the anchored practice path.
        face = self.ex._facial_input  # Use the production control tick and status getter.
        tracker = self.ex._eye_gaze_tracker  # Simulate gaze availability independently of the eye weights.
        ray = ((0.0, 0.0, 0.0), (0.0, 0.0, -1.0))  # Valid ray missing all buttons.
        tracker.read_control_ray.return_value = ray  # Observe a normal open-eyed prelude.
        self.tick()
        self.assertTrue(face.status()["practice_events"][-1]["ray_present"])  # Use this tick's actual ray.
        tracker.read_control_ray.return_value = None  # A squint can interrupt the gaze ray alone.
        for _ in range(9):
            self.tick(LidTightenerL=0.50, LidTightenerR=0.50)  # Maintain a deliberate squint.
        events = face.status()["practice_events"]  # Read without consuming another sample.
        self.assertEqual(events[0]["elapsed_ms"], 0)  # Relative time starts with the first retained session.
        self.assertEqual((events[-1]["state"], events[-1]["target"]), ("preview", "forward"))  # Still recognized.
        self.assertFalse(events[-1]["ray_present"])  # The gaze ray is unavailable.
        self.assertTrue(events[-1]["sample_valid"] and events[-1]["session_ready"])  # Both other inputs are valid.
        self.assertEqual(tracker.read_control_ray.call_count, face.receiver.poll.call_count)  # No extra XR reads.
        self.valid = False  # Now lose the upper-face data.
        self.tick()
        lost = face.status()["practice_events"][-1]  # The same missing ray persists.
        self.assertEqual((lost["gate"], lost["sample_valid"]), ("tracking", False))  # Identify the new problem.
        self.valid = True  # Restore samples but drop the XR control session.
        tracker.control_session_ready.return_value = False
        self.tick()
        disconnected = face.status()["practice_events"][-1]  # A third distinct failure mode.
        self.assertEqual((disconnected["gate"], disconnected["session_ready"]), ("session", False))
        self.assert_zero_buffers()  # The practice observer has no motion path.

    def test_practice_history_keeps_only_changes_and_clears_on_reset(self) -> None:
        """Long holds and status reads should not displace the transition that explains a missed gesture."""
        self.use_retry_preview()  # Wait until hold status has settled.
        face = self.ex._facial_input  # Read the public dictionary throughout this check.
        first = face.status()["practice_events"]  # Start from stable neutral.
        for _ in range(30):
            self.tick()  # Many identical samples must not consume the history.
        self.assertEqual(face.status()["practice_events"], first)  # Ignore unchanged timestamps.
        for i in range(30):
            self.ex._keyboard_brake = bool(i % 2)  # Force distinct transitions without a gaze or face pose.
            self.tick()
        recent = face.status()["practice_events"]  # Inspect only categorical evidence.
        self.assertEqual(len(recent), 24)  # Bound memory and report size regardless of exercise duration.
        self.assertGreater(recent[0]["elapsed_ms"], 0)  # Oldest events were evicted.
        fields = {"elapsed_ms", "event", "ray_present", "session_ready", "sample_valid", "gesture",
                  "gate", "state", "target", "hint"}  # No vectors, channel values, profile paths or device labels.
        self.assertTrue(all(set(row) == fields for row in recent))  # Explicitly constrain every exposed field.
        recent[-1]["gate"] = "changed"  # A caller may freely edit its own copy.
        self.assertEqual(face.status()["practice_events"][-1]["gate"], "brake")  # Original record is intact.
        face.reset()  # A timeline reset must forget all prior transitions.
        self.assertEqual(face.status()["practice_events"], [])  # Nothing survives to the next exercise.

    def test_retry_preview_retains_conflict_across_split_face_refresh(self) -> None:
        """A late mouth can publish a qualified wink before the next full eye reading."""
        self._retry_split_refresh(eye_delay=0.10, qualified=True)  # Eye pair at the 250 ms deadline.

    def test_retry_preview_does_not_promote_an_early_eye_pair(self) -> None:
        """The mouth at the deadline cannot turn a 200 ms observation into a qualified wink."""
        self._retry_split_refresh(eye_delay=0.05, qualified=False)  # Only the next eye pair can complete it.

    def _retry_split_refresh(self, *, eye_delay: float, qualified: bool) -> None:
        """Check both sides of the eye deadline without changing the controller, coach or input weights."""
        self.use_retry_preview()  # Supply a complete neutral interval before the first gesture.
        face = self.ex._facial_input  # Keep both receiver counters independent on this full-face stream.
        effort = dict(EyesClosedL=0.13, LidTightenerL=0.43, LidTightenerR=0.41)  # A disputed bilateral squeeze.
        self.tick(EyesClosedR=0.31, **effort)  # A single closure peak starts the right candidate.
        for _ in range(3):  # Keep confirming through 150 ms with complete refreshes.
            self.tick(EyesClosedR=0.24, **effort)
        base = self.sequence  # The next two packets complete one face refresh between them.
        counters = iter(((base, base + 1), (base + 1, base + 1), (base + 2, base + 2)))

        def split_poll(*, now_s: float) -> FACIAL_INPUT.FaceTrackingSample:
            """Simulate a pending full-face packet without advancing the complete eye clock twice."""
            full, eyes = next(counters)  # First update the eyes alone, then the mouth, then both regions.
            return replace(self.sample(now_s=now_s), sequence=full, eye_sequence=eyes)  # Preserve all weights.

        face.receiver.poll.side_effect = split_poll  # Keep the actual observer and production command state.
        self.tick(elapsed=eye_delay, EyesClosedR=0.24, **effort)  # Complete eyes at 200 or 250 ms.
        turn = self.tick(EyesClosedR=0.24, **effort)  # Complete the full face 50 ms after that pair.
        self.assertEqual(turn.state, "preview" if qualified else "confirming")  # Check the actual deadline.
        self.assertEqual(turn.activation_count, int(qualified))  # The earlier pair cannot yet publish a turn.
        self.assertEqual(turn.target, "turn_right")  # Advice cannot change the controller direction.
        self.assertEqual(face.status()["retry_coach"]["state"], "idle")  # No hint from mouth-only evidence.
        turn = self.tick(EyesClosedR=0.24, **effort)  # Both regions now supply a fresh, qualifying sample.
        self.assertEqual(turn.activation_count, 1)  # The control still produces exactly one turn in both cases.
        status = face.status()["retry_coach"]  # Retrieve the deferred conflict on the first eligible tick.
        self.assertEqual(status["state"], "relax")  # The one-time veto must survive the split refresh.
        self.assertEqual(status["reason"], "wink_conflict")  # Do not misclassify it as a late turn warning.
        self.assert_zero_buffers()  # Neither sequence clock can produce physical movement in preview.

    def test_retry_preview_tracks_eye_packets_and_profile_changes(self) -> None:
        """A shared eye counter prevents unrelated OSC updates from advancing the coach."""
        self.use_retry_preview()  # Let the controller and observer arm on fresh neutral samples.
        face = self.ex._facial_input  # Exercise the same receiver and controller throughout the test.
        eye_sequence = self.sequence + 1  # Simulate a single complete eye packet.
        face.receiver.poll.side_effect = lambda **kw: replace(self.sample(**kw), eye_sequence=eye_sequence)
        for _ in range(5):  # Full-face updates continue with unchanged eye coverage.
            self.tick(EyesClosedL=0.24, EyesClosedR=0.49)
        self.assertEqual(face.status()["retry_coach"]["state"], "idle")  # No fresh confirmation yet.
        eye_sequence += 1  # Confirm the persistent opposite-eye blocker with a distinct observation.
        self.tick(EyesClosedL=0.24, EyesClosedR=0.49)
        self.assertEqual(face.status()["retry_coach"]["state"], "relax")  # A genuine invitation is now active.
        updated = replace(face.controller.config, squint_threshold=0.42)  # Simulate a replacement eye profile.
        face.controller = FACIAL_INTEGRATION.FacialLocomotion(updated)  # Follow the calibration handoff.
        self.tick()  # Previous evidence cannot cross profiles.
        self.assertEqual(face.status()["retry_coach"]["state"], "idle")  # The new observer needs its own neutral.
        face.start_calibration()  # Starting the guide disarms FACE immediately.
        self.assertIsNone(face.status()["retry_coach"])  # No stale advice during calibration.

    def test_retry_preview_yields_to_interruptions(self) -> None:
        """Stale retry guidance cannot override a session, tracking, brake or mode warning."""
        for blocker in ("session", "tracking", "brake", "disabled", "fault"):
            with self.subTest(blocker=blocker):
                self.setUp()  # Isolate session loss and receiver state.
                self.use_retry_preview()  # Start each attempt in a fresh, armed preview.
                face = self.ex._facial_input
                for _ in range(5):  # Persistently closing the opposite eye prevents the right wink.
                    self.tick(EyesClosedL=0.24, EyesClosedR=0.49)
                self.assertEqual(face.status()["retry_coach"]["state"], "relax")  # Establish a real invitation.
                if blocker == "session":
                    self.ex._eye_gaze_tracker.control_session_ready.return_value = False  # Lose XR.
                elif blocker == "tracking":
                    self.valid = False  # Lose expression coverage.
                elif blocker == "brake":
                    self.ex._keyboard_brake = True  # Interrupt with an explicit stop.
                elif blocker == "fault":
                    self.ex._articulation_health_fault = "test"  # Preserve robot fault priority.
                else:
                    self.ex._gaze_controller_override_enabled = True  # Hand control disarms FACE.
                    self.ex._get_xr_input_device = Mock(return_value="stick")  # Simulate a tracked controller.
                    self.ex._read_tracked_controller_stick = Mock(return_value=(True, 0.8, 0.8))  # Exceed deadzone.
                self.tick()  # Run the actual handoff path.
                self.assertIsNone(face.status()["retry_coach"])  # A new session must rearm from scratch.
                shown = self.ex._gaze_controls.update_eye_diagnostics.call_args.args[0]  # Check the HUD input.
                self.assertEqual(shown["blocker"], blocker)  # Preserve the original warning.
                last = face.status()["practice_events"][-1]  # The previous coaching cue must still be auditable.
                self.assertEqual(last["gate"], blocker)  # Preserve the genuine warning separately from hint text.
                self.assertIsNone(last["hint"])  # A lost stream cannot suggest a fresh gesture.
                if blocker == "disabled":
                    self.assertEqual(last["event"], "stick_override")  # The stick explicitly took ownership.
                self.assert_zero_buffers()  # No coach state can leave a command behind.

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

    def test_relaxation_stops_hold_and_next_gesture_requires_only_confirmation(
        self,
    ) -> None:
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
            for value in (
                self.ex._base_command,
                self.ex._controller_command,
                self.ex._keyboard_command,
            ):
                value[:] = 0.3
            self.ex.set_facial_locomotion_enabled(enabled)
            self.assert_zero_buffers()
            self.assertEqual(self.ex._gaze_locomotion.command.state, "awaiting_release")
            self.assertEqual(self.ex._facial_input.enabled, enabled)
            self.assertEqual(
                self.ex._facial_input.controller.command.state, "awaiting_neutral"
            )
            self.ex._gaze_controls.update_face_toggle.assert_called_with(enabled, 0.0)

    def test_stick_override_disarms_face_with_zero_handoff_tick(self) -> None:
        self.activate(JawDrop=0.9)
        self.ex._gaze_controller_override_enabled = True
        self.ex._get_xr_input_device = Mock(side_effect=lambda path: path)
        self.ex._read_tracked_controller_stick = Mock(
            side_effect=lambda device: (
                (True, 0.0, 0.8) if device.endswith("left") else (True, 0.0, 0.0)
            )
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
        self.ex._eye_gaze_tracker.read_control_ray.return_value = (
            Gf.Vec3d(0, 0, 1.5),
            Gf.Vec3d(1, 0, 0),
        )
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
        timeline = types.SimpleNamespace(
            TimelineEventType=types.SimpleNamespace(PAUSE=2, STOP=1)
        )
        for event_type in (2, 1):
            with self.subTest(event_type=event_type):
                self.setUp()
                self.activate(JawDrop=0.9)
                with patch.object(HUMANOID, "import_module", return_value=timeline):
                    self.ex._on_navigation_timeline_event(
                        types.SimpleNamespace(type=event_type)
                    )
                self.assertFalse(self.ex._facial_input.enabled)
                self.assert_zero_buffers()
                self.assertEqual(
                    self.ex._facial_input.controller.command.state, "awaiting_neutral"
                )
                self.ex._gaze_controls.update_face_toggle.assert_called_with(False, 0.0)

    def test_invalid_face_toggle_cannot_interrupt_timeline_stop(self) -> None:
        """Discard intent before touching the HUD, even when Stop invalidates its USD handles."""
        self.activate(JawDrop=0.9)  # Start with a real, nonzero facial command.
        self.ex._base_command[:] = 0.2  # Populate the filtered command separately.
        self.ex._keyboard_command[:] = 0.1  # Also cover the alternate input buffer.
        at_toggle = []  # Record ordering independently of any later emergency cleanup.
        failure = RuntimeError("Expired USD face toggle")  # Model an invalid handle during scene teardown.

        def broken_toggle(enabled: bool, progress: float) -> None:
            """Capture the actual buffers at the failing display call."""
            buffers = (self.ex._base_command, self.ex._keyboard_command, self.ex._controller_command)
            at_toggle.append(tuple(bool(buffer.any()) for buffer in buffers))  # Snapshot before the exception.
            raise failure  # The remaining timeline cleanup must still run.

        self.ex._gaze_controls.update_face_toggle.side_effect = broken_toggle  # Fail only the reset display.
        timeline = types.SimpleNamespace(TimelineEventType=types.SimpleNamespace(PAUSE=2, STOP=1))
        with patch.object(HUMANOID, "import_module", return_value=timeline):  # Drive the real Stop callback.
            self.ex._on_navigation_timeline_event(types.SimpleNamespace(type=1))
        self.assertEqual(at_toggle, [(False, False, False)])  # No prior velocity reaches the failed HUD update.
        self.assert_zero_buffers()  # Later cleanup must leave all buffers clear.
        self.assertFalse(self.ex._facial_input.enabled)  # Require explicit rearming.
        self.ex.g1.invalidate_physics_state.assert_called_once()  # Stop must still discard the physics views.
        self.ex._log_physics_step_error.assert_any_call("facial reset", failure)  # Retain the specific exception.

    def test_invalid_face_toggle_preserves_walking_fault_and_pause(self) -> None:
        """Both walking guards must pause the timeline despite a secondary HUD failure."""
        for guard, reason in (("balance", "walking balance lost"), ("velocity", "walking did not follow")):
            with self.subTest(guard=guard):
                self.setUp()  # Each fault must latch and disarm an independently running robot.
                self.activate(JawDrop=0.9)  # Exercise the real FACE reset with active input.
                self.ex._base_command[:] = self.ex._controller_command  # Retain filtered intent until reset.
                failure = RuntimeError("Expired USD face toggle")  # Keep this distinct from the guard fault.
                self.ex._gaze_controls.update_face_toggle.side_effect = failure  # Fail only the presentation step.
                self.ex._pause_faulted_articulation = types.MethodType(
                    HUMANOID.HumanoidExample._pause_faulted_articulation, self.ex  # Run the production pause path.
                )
                timeline = Mock()  # Observe the actual pause request at the Kit boundary.
                timeline.is_playing.return_value = True  # A running simulation must be paused.
                module = types.SimpleNamespace(get_timeline_interface=lambda: timeline)
                with patch.object(HUMANOID, "import_module", return_value=module):
                    if guard == "balance":  # Trigger a fall using a low pelvis with an upright orientation.
                        self.ex.g1.robot.get_world_poses.return_value = (Array([[0, 0, 0.3]]), Array([[1, 0, 0, 0]]))
                        healthy = self.ex._check_gesture_balance()
                    else:  # Cross the runaway-speed dwell threshold without requiring a foot reader.
                        self.ex.g1.robot.get_velocities.return_value = (Array([[2, 0, 0]]), Array([[0, 0, 0]]))
                        healthy = self.ex._check_gesture_motion(0.25, self.ex._base_command)
                self.assertFalse(healthy)  # A failed guard must stop the physics callback.
                timeline.pause.assert_called_once()  # The display failure cannot skip the pause.
                self.assertTrue(self.ex._articulation_health_fault.startswith(reason))  # Keep the original fault.
                self.ex._log_physics_step_error.assert_any_call("facial reset", failure)  # Log the secondary failure.
                self.assertFalse(self.ex._facial_input.enabled)  # A new session must rearm FACE.
                self.assert_zero_buffers()  # A paused robot must not retain a pending movement.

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
        self.ex._facial_input.receiver.poll.side_effect = RuntimeError(
            "Receiver failed"
        )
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
        self.ex._update_g1_arms_from_hand_tracking = Mock(
            side_effect=lambda: order.append("arms")
        )
        self.ex.g1.apply_body_efforts.side_effect = lambda: order.append("efforts")
        self.ex._update_head_camera_view = Mock(
            side_effect=lambda **kwargs: order.append("camera")
        )
        self.ex._eye_gaze_tracker.update.side_effect = lambda dt: order.append("gaze")
        self.ex._collect_all_behavioral_data = Mock(
            side_effect=lambda: order.append("recording")
        )
        self.time += 0.05
        with (
            patch.object(FACIAL_INTEGRATION.time, "monotonic", return_value=self.time),
            patch.object(HUMANOID.time, "perf_counter", return_value=self.time),
        ):
            self.ex.on_physics_step(0.005, None)
        self.assertEqual(
            order, ["base", "fingers", "arms", "efforts", "camera", "gaze", "recording"]
        )
        self.assertTrue(self.ex.g1.forward.call_args.kwargs["defer_body_efforts"])
        self.assertGreater(float(self.ex.g1.forward.call_args.args[1][0]), 0)
        self.assertIsNone(self.ex._articulation_health_fault)

    def test_turn_request_clears_filtered_forward_on_the_first_complete_eye_pair(self) -> None:
        """A lagging mouth update must not leave the old walking request in the host filter."""
        from test_face_tracking_input_controls import eye_frame, frame  # Use genuine Steam Link field groups.

        face = self.ex._facial_input  # Retain the real dispatcher, command writer and movement buffers.
        receiver = FACIAL_INPUT.SteamLinkFaceInput(require_squint=True)  # No socket or receiver thread.
        packet = b""  # The synthetic sender chooses a complete packet before each input update.

        def poll(*, now_s: float) -> FACIAL_INPUT.FaceTrackingSample:
            self.assertTrue(receiver.ingest_packet(packet, now_s=now_s))  # Advance only the reported regions.
            return receiver.snapshot(now_s=now_s)  # A recent lower face can remain valid after an eye update.

        face.receiver.poll.side_effect = poll  # Replace transport alone.
        face.controller = self.make_example(G1_FACE_FORWARD_GESTURE="squint")._facial_input.controller
        self.ex._teleop_input_dt = 0.05  # Moving mode uses the input callback period for filtering.
        for split in (False, True):  # Both packet orders should zero the same host buffers in one tick.
            with self.subTest(split=split):
                face.set_enabled(True)  # Discard any pending gestures from the other case.
                packet = frame(LidTightenerL=0.0, LidTightenerR=0.0)  # Open eyes and a fresh quiet mouth.
                for _ in range(4):  # Complete the initial neutral interval.
                    self.tick()
                packet = frame(LidTightenerL=0.8, LidTightenerR=0.8)  # Start a normal bilateral squint.
                for _ in range(14):  # Allow time for recognition and a nonzero filtered command.
                    command = self.tick()
                    self.ex._smooth_base_command(self.ex._controller_command, 0.005)  # Filter actual intent.
                self.assertEqual(command.target, "forward")  # The old gesture must be active.
                self.assertGreater(float(self.ex._base_command[0]), 0.05)  # A stale filtered tail is measurable.
                encode = eye_frame if split else frame  # Vary only the mouth update.
                packet = encode(EyesClosedR=0.85, LidTightenerL=0.8, LidTightenerR=0.8)  # Wink during the squint.
                pending = self.tick()  # Dispatch before the next filtered update.
                self.assertEqual((pending.state, pending.target), ("confirming", "turn_right"))
                self.assert_zero_buffers()  # An ordinary zero request alone would leave the old filter nonzero.
                self.ex._smooth_base_command(self.ex._controller_command, 0.005)  # Match the next physics step.
                self.assert_zero_buffers()  # The new turn has not been confirmed yet.
                self.assertIsNone(self.ex._articulation_health_fault)  # Confirm that this was a normal stop.


    def test_guided_timing_measures_one_real_dispatch_and_resets_with_the_score(self) -> None:
        """Read one observed split from a pair of previews without polling the receiver twice."""
        self.use_retry_preview(G1_FACE_STUDY_PREVIEW="1", G1_FACE_VERIFY_TURNS="1")  # Legacy samples arm both.
        face = self.ex._facial_input  # Use the body dispatch path, including the separate ordinary preview.
        before = face.status()["practice_study"]["packet_timing"]  # No regional counters on legacy frames.
        self.assertEqual(before["full"], before["unknown"])  # No delay can be inferred from one clock.
        base = self.sequence
        counters = iter(((1, 1), (2, 2), (2, 3), (2, 3), (3, 3)))  # New pair, cached read, late mouth.

        def split_poll(*, now_s: float) -> FACIAL_INPUT.FaceTrackingSample:
            full, eye = next(counters)  # An extra read would exhaust this finite input.
            return replace(self.sample(now_s=now_s), sequence=base + full, eye_sequence=base + eye)

        face.receiver.poll.side_effect = split_poll  # Change only the observed regional clocks.
        for _ in range(5):
            self.tick(elapsed=0.01)  # The delayed face arrives 20 ms after its eye pair.
        timing = face.status()["practice_study"]["packet_timing"]
        self.assertEqual((timing["full"] - before["full"], timing["together"], timing["delayed"]), (3, 1, 1))
        self.assertEqual(timing["max_delay_ms"], 20)  # Re-reading the cached packet cannot shorten this value.
        self.assert_zero_buffers()  # The additional metric never influences the controller.
        face.set_enabled(False)  # Freeze the incomplete score for diagnosis.
        self.assertEqual(face.status()["practice_study"]["packet_timing"], timing)
        face.set_enabled(True)  # A new activation must have a fresh study and packet history.
        self.assertIsNone(face.status()["practice_study"])
        self.assertIsNone(face._study_timing)


if __name__ == "__main__":
    unittest.main()
