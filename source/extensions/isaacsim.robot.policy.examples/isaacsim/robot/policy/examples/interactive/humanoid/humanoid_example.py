# SPDX-FileCopyrightText: Copyright (c) 2020-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Coordinate the G1 scene, operator input, robot control, and behavioral recording.

Scene construction authors assets and contact configuration before physics views
exist. The first valid post-physics callback initializes the robot; subsequent
callbacks read operator input, update locomotion, fingers and arms, then record
the completed state. The application-update camera callback also runs while
physics is paused and has its own stage-lifetime guards.

The default scene anchors the pelvis for manipulation. Physical walking is a
separate load-time configuration with pointing, controller, or eye-gaze input. Live arm IK,
contact-based grasping, and optional calibrated webcam fallback are independent
of the selected base input. Legacy avatar controls remain available explicitly.

See ``docs/humanoid-control.md`` and ``HUMANOID_VR_CONTROL.md`` for setup and use.
"""

from __future__ import annotations

import json
import math
import os
import random
import time
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import carb
import isaacsim.core.experimental.utils.stage as stage_utils
import omni
import omni.appwindow
from isaacsim.core.deprecation_manager import import_module
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents
from isaacsim.examples.base.base_sample_experimental import BaseSample
from isaacsim.robot.policy.examples.interactive.humanoid.arm_contact import project_contact_step
from isaacsim.robot.policy.examples.interactive.humanoid.articulation_health import find_articulation_fault
from isaacsim.robot.policy.examples.interactive.humanoid.behavioral_csv_writer import (
    BehavioralCsvWriter,
    CsvBatch,
    CsvWriteResult,
)
from isaacsim.robot.policy.examples.interactive.humanoid.bimanual_grasp import BimanualGraspMonitor
from isaacsim.robot.policy.examples.interactive.humanoid.comfort_camera import ComfortCameraFilter
from isaacsim.robot.policy.examples.interactive.humanoid.controller_locomotion import ControllerLocomotion
from isaacsim.robot.policy.examples.interactive.humanoid.factory_route import FactoryRoutePlanner
from isaacsim.robot.policy.examples.interactive.humanoid.facial_controls_scene import FacialControlsScene
from isaacsim.robot.policy.examples.interactive.humanoid.facial_locomotion_integration import (
    FacialLocomotionIntegration,
)
from isaacsim.robot.policy.examples.interactive.humanoid.gaze_controls_scene import GazeControlsScene
from isaacsim.robot.policy.examples.interactive.humanoid.gaze_locomotion import GazeLocomotion, GazeLocomotionConfig
from isaacsim.robot.policy.examples.interactive.humanoid.grasp_controller import ContactGraspController
from isaacsim.robot.policy.examples.interactive.humanoid.hybrid_locomotion import HybridLocomotion
from isaacsim.robot.policy.examples.interactive.humanoid.material_highlights import MaterialHighlights
from isaacsim.robot.policy.examples.interactive.humanoid.operator_head import (
    RobotHeadVisual,
    compute_level_head_reference,
)
from isaacsim.robot.policy.examples.interactive.humanoid.package_shelves import create_shelf_packages
from isaacsim.robot.policy.examples.interactive.humanoid.point_gaze_navigation import PointNavigation, is_pointing
from isaacsim.robot.policy.examples.interactive.humanoid.point_navigation_scene import PointNavigationScene
from isaacsim.robot.policy.examples.interactive.humanoid.point_ray import PointRayFilter
from isaacsim.robot.policy.examples.interactive.humanoid.tall_packages import create_tall_packages
from isaacsim.robot.policy.examples.interactive.humanoid.walking_stop import WalkingStopRegulator
from isaacsim.robot.policy.examples.interactive.humanoid.webcam_tracking import WebcamCalibration, WebcamReceiver
from isaacsim.robot.policy.examples.interactive.humanoid.xr_pose import read_world_pose, smoothing_alpha
from isaacsim.robot.policy.examples.interactive.utils import (
    restore_physics_simulation_state,
    snapshot_physics_simulation_state,
)
from isaacsim.robot.policy.examples.robots import G1TeleopRobot
from isaacsim.storage.native import get_assets_root_path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux, UsdPhysics, UsdShade

#: Four-joint linear IK fallback, used when live seven-joint IK is disabled or
#: unavailable. The measured right-arm model is local to `ARM_IK_NEUTRAL`:
#: `dq = ARM_IK_PINV @ (target_body - ARM_IK_REFERENCE)`. The left arm mirrors
#: target Y and the shoulder roll/yaw deltas about the sagittal plane.
#: Re-measure the complete Jacobian after asset/pose changes; changing individual
#: coefficients would invalidate the measured mapping.
ARM_IK_JOINT_ORDER = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")
#: Raised-arm reference pose in radians. Centering the local model near the work
#: surfaces avoids spending its limited valid range below the manipulation area.
ARM_IK_NEUTRAL = (-1.20, 0.0, 0.0, 0.60)  # rad, the pose the Jacobian was taken at
ARM_IK_REFERENCE = (0.4121, -0.0890, 0.2832)  # m, right hand vs pelvis at that pose
ARM_IK_PINV = (
    (-4.30655, -1.07936, -2.41711),  # shoulder_pitch
    (-0.89639, +2.09579, -0.38582),  # shoulder_roll
    (-0.77920, +1.23439, -0.23597),  # shoulder_yaw
    (+7.68972, +1.71222, -0.58731),  # elbow
)
#: Maximum fallback position offset in meters. Radial clamping preserves the
#: requested direction while bounding extrapolation from the measured pose.
ARM_IK_MAX_OFFSET = 0.30


class _WebcamHandDevice:
    """Adapt 21 anatomical hand landmarks to the existing optical curl reader.

    MediaPipe has no separate metacarpal-base landmarks for the four fingers;
    a virtual bone in the measured palm plane supplies the MCP flexion reference.
    Using wrist-to-MCP directly would misread the fingers' lateral spread as a
    closed knuckle. PIP/DIP bones and the thumb's real landmarks stay unchanged.
    Only translation-invariant finger angles use this adapter, never room
    position or wrist orientation.

    Args:
        landmarks: Twenty-one XYZ hand landmarks in MediaPipe anatomical order.

    Raises:
        ValueError: If the landmarks do not define a usable palm plane.
    """

    def __init__(self, landmarks):
        points = [Gf.Vec3d(*position) for position in landmarks]
        forward = points[9] - points[0]
        normal = Gf.Cross(forward, points[5] - points[17])
        if forward.GetLength() <= 1e-6 or normal.GetLength() <= 1e-8:
            raise ValueError("Webcam hand landmarks do not define a palm plane")
        forward.Normalize()
        normal.Normalize()
        self.positions = {"wrist": landmarks[0]}
        for offset, role in ((1, "thumb"), (5, "index"), (9, "middle"), (13, "ring"), (17, "little")):
            suffixes = (
                ("metacarpal", "proximal", "distal", "tip")
                if role == "thumb"
                else ("proximal", "intermediate", "distal", "tip")
            )
            self.positions.update(
                {f"{role}_{suffix}": landmarks[offset + index] for index, suffix in enumerate(suffixes)}
            )
            if role != "thumb":
                proximal = points[offset + 1] - points[offset]
                reference = proximal - normal * Gf.Dot(proximal, normal)
                if reference.GetLength() <= 1e-6:
                    # A knuckle bent by 90 degrees has no distal projection.
                    # Its radial palm direction still supplies a stable reference.
                    reference = points[offset] - points[0]
                    reference -= normal * Gf.Dot(reference, normal)
                if reference.GetLength() <= 1e-6 or proximal.GetLength() <= 1e-6:
                    continue
                # Preserve flexion beyond 90 degrees rather than interpreting the
                # backwards projection of a folded knuckle as a new open direction.
                if Gf.Dot(reference, forward) < 0.0:
                    reference = -reference
                reference.Normalize()
                self.positions[f"{role}_metacarpal"] = points[offset] - reference * proximal.GetLength()

    def get_hand_tracking_data_source(self):
        """Identify this landmark adapter as optical input for the curl reader."""
        return "hand"

    def get_pose_names(self):
        """Return the anatomical joint names available to the curl reader."""
        return tuple(self.positions)

    def get_virtual_world_pose_desc(self, name=""):
        """Wrap a landmark as a position-valid descriptor for finger-angle reads.

        The coordinates stay in the sender's landmark frame. This compatibility
        method does not transform them into a calibrated robot or XR world pose.

        Args:
            name: Anatomical joint name returned by ``get_pose_names()``.

        Returns:
            A translation-only pose descriptor with position validity set.

        Raises:
            KeyError: If the requested joint is absent.
        """
        return SimpleNamespace(
            pose_matrix=Gf.Matrix4d().SetTranslate(Gf.Vec3d(*self.positions[name])), validity_flags=2
        )


class HumanoidExample(BaseSample):
    """G1 teleoperation scene with independent base, arm, finger, and camera control.

    The default 100 Hz stationary scene fixes the pelvis to the world and disables
    robot-link gravity; objects remain dynamic. Physical walking instead uses
    200 Hz physics and 50 Hz GR00T actors. Its input profile selects pointing,
    two VR sticks, or eye-gaze buttons before loading; arms and fingers retain
    separate targets. Gaze preview anchors the base and only reports selections.
    These choices affect articulation topology and cannot be swapped during Play.

    Optical hand poses take precedence over controller arm clutches. Optional
    calibrated webcam landmarks can fill an optical-input gap independently per
    arm; a released controller clutch deliberately holds the arm. Finger input
    remains independent of that clutch. Physical grasping uses measured contacts;
    the optional assisted mode creates distance-gated fixed-joint attachments.

    ``setup_scene`` authors the scene, ``setup_post_load`` installs subscriptions
    and starts recording, and the first valid physics callback initializes native
    views. Stop invalidates those views; Pause disarms navigation while retaining
    them. Explicit Reset clears fault state. Clear and teardown detach callbacks,
    close recording, and restore the application settings owned by this example.

    Physics ``dt`` drives simulation clocks and joint-speed bounds. Bounded
    monotonic wall time drives input smoothing and freshness checks. Recording
    uses a shared simulation-step counter, with wall timestamps stored separately.
    Each load creates a session under ``~/BehavioralCollection/raw_sessions/``
    containing metadata, behavioral/hand/gaze/object CSVs, and eye-camera frames.
    CSV batches write on a worker; PNG capture remains in the physics callback.
    Quest eye gaze is optional, with HMD-forward recording as its fallback.
    """

    def __init__(self):
        super().__init__()
        # Scene configuration is resolved before constructing any physics views.
        # CPU physics is the measured single-robot configuration for this scene.
        # Stationary manipulation runs at 100 Hz; physical walking preserves the
        # controller's 200 Hz motor loop and 50 Hz actor schedule. These rates
        # describe simulation time and do not guarantee wall-clock throughput.
        self._world_settings["stage_units_in_meters"] = 1.0
        self._gesture_locomotion_enabled = os.environ.get("G1_GESTURE_WALKING", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        # The historical walking flag selects the physical GR00T scene; input
        # ownership is separate so changing gestures never replaces the gait.
        self._locomotion_input_mode = os.environ.get("G1_LOCOMOTION_INPUT", "pointing").strip().lower()
        if self._locomotion_input_mode not in ("pointing", "controller", "gaze"):
            raise ValueError("G1_LOCOMOTION_INPUT must be pointing, controller, or gaze")
        self._gaze_walking_enabled = self._locomotion_input_mode == "gaze"
        # This opt-in profile scales gaze and facial requests, not physics time,
        # actor outputs or controller sticks. Resolve it before either input
        # integration constructs its bounded movement controller.
        self._teleop_speed_scale = 1.0
        if self._gaze_walking_enabled:
            try:
                self._teleop_speed_scale = float(os.environ.get("G1_TELEOP_SPEED_SCALE", "1"))
            except ValueError as error:
                raise ValueError("G1_TELEOP_SPEED_SCALE must be finite and between 1 and 3") from error
            if not math.isfinite(self._teleop_speed_scale) or not 1.0 <= self._teleop_speed_scale <= 3.0:
                raise ValueError("G1_TELEOP_SPEED_SCALE must be finite and between 1 and 3")
        self._gaze_locomotion = GazeLocomotion(self._read_gaze_locomotion_config())
        face_enabled = os.environ.get("G1_FACE_ENABLED", "0").strip().lower()
        if face_enabled not in ("0", "1", "false", "true", "no", "yes", "off", "on"):
            raise ValueError("G1_FACE_ENABLED must be a boolean")
        self._face_feature_enabled = face_enabled in ("1", "true", "yes", "on")
        if self._face_feature_enabled and not self._gaze_walking_enabled:
            raise ValueError("Facial controls require the gaze profile; use tools/launch_facial_walking.bat")
        controller_override = os.environ.get("G1_GAZE_CONTROLLER_OVERRIDE", "1").strip().lower()
        if controller_override not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
            raise ValueError("G1_GAZE_CONTROLLER_OVERRIDE must be a boolean")
        self._gaze_controller_override_enabled = self._gaze_walking_enabled and controller_override in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._hybrid_locomotion = HybridLocomotion()
        self._hybrid_controller_velocity = (0.0, 0.0, 0.0)
        self._hybrid_display_status = None
        stop_feedback = os.environ.get("G1_GAZE_STOP_FEEDBACK", "1").strip().lower()
        if stop_feedback not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
            raise ValueError("G1_GAZE_STOP_FEEDBACK must be a boolean")
        self._walking_stop_feedback_enabled = (
            self._gaze_walking_enabled
            and not self._gaze_locomotion.config.preview
            and self._gaze_locomotion.config.control_mode == "hold"
            and stop_feedback in ("1", "true", "yes", "on")
        )
        self._walking_stop_regulator = WalkingStopRegulator.from_settings(os.environ)  # Early damping is opt-in.
        # Keep the stereo controls in front of a normally carried box while
        # retaining their angular layout and actual geometry-based hit tests.
        self._gaze_hud_distance_m = float(os.environ.get("G1_GAZE_HUD_DISTANCE_M", "0.45"))
        controls_options = dict(
            backwards_enabled=self._gaze_locomotion.config.backward_speed > 0.0,
            preview=self._gaze_locomotion.config.preview,
            display_distance_m=self._gaze_hud_distance_m,
        )
        if self._face_feature_enabled:
            controls_options["eye_display_distance_m"] = float(os.environ.get("G1_FACE_EYE_HUD_DISTANCE_M", "1.8"))
        self._gaze_controls = (FacialControlsScene if self._face_feature_enabled else GazeControlsScene)(**controls_options)
        self._facial_input = FacialLocomotionIntegration(self) if self._face_feature_enabled else None
        self._gaze_eye_valid = False
        if self._gaze_walking_enabled:
            # Preview fixes the pelvis to the world, so a preview selection
            # cannot move the base even if a learned balance policy drifts.
            # Moving mode must be chosen before LOAD; it changes topology.
            self._gesture_locomotion_enabled = not self._gaze_locomotion.config.preview
        self._controller_walking_enabled = (
            self._gesture_locomotion_enabled and self._locomotion_input_mode == "controller"
        )
        self._direct_walking_enabled = self._controller_walking_enabled or self._gaze_walking_enabled
        # Sticks can walk while grip/trigger control manipulation. Optical input
        # remains preferred; retain an explicit opt-in for optical-only hands.
        self._optical_hands_only = os.environ.get("G1_OPTICAL_HANDS_ONLY", "0").strip().lower() in (
            "1",
            "true",
            "yes",
            "on",
        )
        self._pointing_navigation_enabled = not self._direct_walking_enabled and os.environ.get(
            "G1_POINTING_NAVIGATION", "1"
        ).strip().lower() in ("1", "true", "yes", "on")
        self._controller_locomotion = ControllerLocomotion()
        self._controller_walking_status = self._controller_locomotion.command.detail
        self._world_settings["physics_dt"] = 1.0 / (200.0 if self._gesture_locomotion_enabled else 100.0)
        # Walking keeps the actor at 50 Hz and physics at 200 Hz. A 60 Hz app
        # timestep advances 3–4 fixed physics steps per render instead of 2–3,
        # reducing render overhead per simulated second on this heavy VR scene.
        # Configure this before scene creation; changing it live invalidates views.
        self._world_settings["rendering_dt"] = 1.0 / (60.0 if self._gesture_locomotion_enabled else 90.0)
        self._world_settings["device"] = "cpu"
        self._world_settings["backend"] = "torch"

        self._base_command = None
        self._physics_ready = False
        self._articulation_health_fault = None
        self._articulation_health_limits = None
        self._articulation_health_names = None
        self.g1 = None
        self._physics_callback_id = None
        self._timeline_navigation_sub = None
        self._timeline_stopped = True
        self._event_timer_callback = None
        self._sub_keyboard = None
        self._input = None
        self._keyboard = None
        self._gamepad = None
        self._xr_core = None
        self._controller_xr_tools_setting = None
        self._xr_input_status_logged = False
        self._locomotion_input_logged = False
        self._locomotion_brake = False  # suppress translation while retaining requested yaw
        self._latest_stick_lateral = 0.0
        self._keyboard_brake = False
        self._keyboard_command = None
        self._controller_command = None
        self._controller_deadzone = 0.15
        self._locomotion_trigger_threshold = 0.25
        self._arm_pose_enable_threshold = 0.25
        self._max_forward_speed = 1.0
        #: Legacy/avatar lateral speed cap in m/s. The physical walking profile
        #: replaces these caps below to match its selected input controller.
        self._max_lateral_speed = 0.5
        # Retain the legacy policy's separately tuned reverse cap. Controller
        # walking uses proportional stick input and overrides this value below;
        # trigger input controls fingers rather than locomotion.
        self._max_backward_speed = 0.8  # m/s, before physical-profile overrides
        self._max_yaw_speed = 1.0
        # Command ramping, asymmetric on purpose (see _smooth_base_command). Easing INTO
        # a command stops the gait lurching; easing out of one just makes the robot feel
        # like it will not stop, so the release is nearly immediate.
        # A larger request takes proportionally longer to ramp up, preserving
        # its initial acceleration. Release remains quick at every speed scale.
        self._command_attack_time = 0.30 * self._teleop_speed_scale
        self._command_release_time = 0.06  # s: ramp down — release the stick, it stops
        self._headset_gait_enabled = (
            False  # temporarily disabled: step detection not yet stable; flip to True to restore
        )
        self._headset_gait_forward_intensity = 1.0  # full speed walk per detected step
        self._headset_gait_min_amplitude = 0.012  # lowered: detect smaller head bobs (~1.2 cm)
        self._headset_gait_min_step_interval = 0.18  # allow faster cadence
        self._headset_gait_max_extremum_gap = 0.95
        self._headset_gait_baseline_time = 1.4
        self._headset_gait_filter_time = 0.05  # faster low-pass response
        self._headset_gait_velocity_deadzone = 0.008  # more sensitive direction detection
        self._headset_gait_pulse_duration = 0.50  # longer walk burst so motion is visible
        self._headset_gait_attack_time = 0.040
        self._headset_gait_release_time = 0.28
        self._headset_gait_pose_candidates = ("", "head", "hmd")
        self._headset_gait_status_logged = False
        self._headset_gait_time = 0.0
        self._headset_gait_height_baseline = None
        self._headset_gait_filtered_height = None
        self._headset_gait_velocity_sign = 0
        self._headset_gait_last_peak_height = None
        self._headset_gait_last_peak_time = None
        self._headset_gait_last_trough_height = None
        self._headset_gait_last_trough_time = None
        self._headset_gait_last_extremum_time = -999.0
        self._headset_gait_last_step_time = -999.0
        self._headset_gait_pulse_time_remaining = 0.0
        self._headset_gait_output = 0.0
        self._head_camera_path = "/World/G1_HeadCamera"
        self._head_camera_transform_op = None
        self._head_camera_mount_body_path = None
        self._head_camera_mount_local = None
        self._head_camera_mount_prim = None
        self._operator_head_visual = RobotHeadVisual()
        self._head_camera_comfort_enabled = True
        self._head_camera_comfort_filter = ComfortCameraFilter()
        self._head_camera_comfort_offset = None
        self._head_camera_eye_height_source = "legacy mount"
        self._head_camera_comfort_height_calibrated = False
        self._head_camera_update_sub = None
        self._head_camera_operator_rotation_enabled = True
        self._robot_head_xr_orientation_setting = None
        # Keep the ordinary 5 cm near plane; extend it only when the live head
        # overtakes the stabilized eye. Close geometry shares this clipping.
        self._head_camera_near_clip_m = 0.05
        self._head_camera_active_near_clip_m = self._head_camera_near_clip_m
        self._head_camera_required_near_clip_m = self._head_camera_near_clip_m
        self._head_camera_clearance_exceeded = False
        self._head_camera_operator_neutral_rotation = None
        self._head_camera_operator_delta_rotation = None
        self._physics_step_error_logged = set()  # (subsystem, error) pairs already warned about
        # Optional local inference process. Creating the example never binds a
        # socket or imports MediaPipe/OpenCV into the simulation process.
        self._webcam_enabled = os.environ.get("G1_WEBCAM_ENABLED", "").lower() in ("1", "true", "yes")
        self._webcam_port = 8765
        self._webcam_receiver = None
        self._webcam_receiver_error = None
        self._webcam_frame = None
        self._webcam_calibration = WebcamCalibration()
        self._webcam_calibration_pending = False
        self._webcam_calibration_deadline_ns = None
        self._webcam_calibration_error = None
        self._webcam_sender_session = None
        self._webcam_last_request = 0
        self._webcam_request_counters = {}  # survive reset: a prior C press cannot silently rearm
        self._webcam_arm_targets = {}
        self._webcam_handover_targets = {}
        self._webcam_wrist_hold_rotations = {}
        self._webcam_robot_links = {}
        self._webcam_robot_arm_lengths = {}
        self._webcam_handover_speed = 0.8  # m/s target bound; final joint/contact limits also apply
        self._webcam_elbow_gain = 0.25  # fallback arm guidance, below palm and wrist tasks
        # Camera geometry, re-tuned for the G1: it stands 1.32 m tall against the H1's
        # 1.80 m, so every offset that was measured against the H1 skull had to shrink.
        self._first_person_head_forward_offset = 0.26  # well ahead of the head so the camera never meets
        # the robot mesh and the view stays fully clear
        self._first_person_head_up_offset = 0.0  # extra fine-tune on top of the eye height below
        self._first_person_eye_height_above_base = 0.58  # m above the pelvis/base link: ~5 cm above the top of
        # the G1 head — close to first-person but clear of the
        # head mesh (0.46 = strict eye level inside the head)
        self._head_camera_yaw_sign = 1.0  # flip to -1.0 only if the DESKTOP view turns opposite
        # to the robot; the in-VR reversal was caused by
        # per-step camera forcing, fixed by the XR anchor below
        # The stationary view turns with the HMD at a robot-mounted eye position. The
        # remaining modes are retained for later experiments with a moving robot.
        #   "robot_head"    - robot-mounted position; relative HMD rotation only.
        #   "camera_lock"   - schedule_set_camera(robot head pose) every step. Follows
        #                     the robot but cancels the user's own head rotation.
        #   "custom_anchor" - XR custom-anchor prim. Natural head tracking, but this
        #                     Kit build does not track a MOVING anchor prim, so the
        #                     camera stays behind while the robot walks.
        #   "head_compose"  - schedule_set_camera(physical_head_pose · axis_fix · anchor).
        #                     The runtime internally subtracts the current head pose;
        #                     pre-multiplying it in makes that subtraction cancel
        #                     itself instead of the head motion. Follows the robot AND
        #                     keeps natural head tracking. Absolute, so no drift.
        #   "stage_anchor"  - XRCore.schedule_set_stage_anchor(anchor prim). The runtime
        #                     treats the anchor Xform as the physical space origin, so
        #                     nothing fights its reprojection. Smoothest when the build
        #                     re-reads a moving anchor prim; try it if head_compose
        #                     still feels detached.
        self._xr_camera_mode = "robot_head"
        self._xr_anchor_path = "/World/G1_XRAnchor"
        self._xr_anchor_op = None
        self._xr_anchor_configured = False
        self._xr_camera_states_logged = set()
        self._xr_anchor_forward_offset = 0.18  # m: anchor ahead of the base so the robot's head and
        # shoulders stay out of the user's view
        self._xr_anchor_height_offset = -0.30  # m: shifts the whole VR rig; your real standing eye
        # height adds on top. NEGATIVE for the G1: it is only
        # 1.32 m tall, so the rig must sink below the floor for
        # your eyes to land near the robot's (~1.25 m). Raise
        # towards 0 if you are shorter, lower if you are taller.
        self._xr_anchor_yaw_offset_deg = -90.0  # aligns physical "room forward" with robot +X in
        # head_compose mode. -90 is the exact value for a
        # user facing down physical -Z; auto-calibration
        # below replaces it with the measured one.
        # --- VR rig auto-calibration (the "camera is not on the robot" fix) ---
        # The two rig constants above are only correct for one body height and one
        # standing direction, and getting either wrong looks exactly like a detached
        # camera: you are either sunk into the floor, floating above the robot, or
        # facing 90 degrees off its walking direction. Both are measurable from the
        # headset itself, so they are measured instead of guessed -- once, latched, over
        # the first quarter-second of tracked head poses, and re-run on demand with B.
        self._xr_auto_calibrate = True
        self._xr_yaw_base_offset_deg = -90.0  # exact axis term; the measured user yaw adds to it
        self._xr_calibration_samples = []  # (physical head height, physical head yaw)
        # Latching after a quarter-second was too eager: it fires the moment the head
        # pose first reads, which can be while the headset is still being put on or is
        # resting on a desk. Capturing 1.27 m there and calling it your standing eye
        # height puts the rig 30-40 cm too low, and the robot then appears below you and
        # away -- indistinguishable from a camera that never attached. So: a longer
        # window, and it must be STILL before the value is trusted.
        #: Gf.Vec3d, the operator's calibrated head offset already rotated into the
        #: pre-anchor (Z-up) stage frame. None until the rig has been calibrated.
        #: Subtracting all THREE components is what puts them inside the robot; an
        #: earlier version subtracted only the height and left them standing however
        #: far from the robot they happened to be from their room's origin.
        self._xr_calibration_head_offset = None
        self._xr_calibration_window = 2.0  # s of head pose considered
        self._xr_calibration_max_spread = 0.15  # m: height range allowed within it
        self._xr_calibrated = False
        self._xr_min_head_height = 0.40  # m: below this the pose is not a real standing head
        self._xr_max_head_height = 2.40  # m: above this it is not one either
        self._xr_recenter_button_down = False  # B (right controller) edge detection
        self._xr_mode_button_down = False  # left thumbstick click edge detection
        #: Cycled in-headset by clicking the LEFT thumbstick. Which of these actually
        #: lands the view on the robot depends on how this runtime interprets
        #: schedule_set_camera, which cannot be established from outside a live headset
        #: -- so it is switchable from inside one rather than guessed at.
        self._xr_camera_mode_cycle = ("robot_head", "head_compose", "stage_anchor", "camera_lock")
        # --- automatic convention detection ---
        # schedule_set_camera(M) either makes the rendered VIEW equal M (the runtime
        # subtracting the live head pose internally) or sets the RIG ORIGIN to M and
        # composites the head on top. Which one decides whether the head term must be
        # pre-multiplied in or left out -- and getting it wrong throws the view a whole
        # head-pose away from the robot, which is exactly the 'camera is separate from
        # the robot' symptom. It cannot be settled from outside a live headset, and the
        # 'attached' log line only ever meant the call did not raise. So measure it:
        # try each candidate briefly and keep whichever lands the virtual head closest
        # to the robot's eye.
        self._xr_convention_autodetect = True
        self._xr_convention_candidates = ("compose", "anchor_only")
        self._xr_convention = None  # resolved candidate name
        self._xr_convention_index = 0  # which candidate is being tried
        self._xr_convention_errors = {}  # name -> list of eye-distance samples
        self._xr_convention_frames = 45  # samples per candidate (~0.45 s at 100 Hz)
        self._xr_convention_pending = None  # (name, desired eye position) awaiting readback
        self._xr_diagnostic_countdown = 400  # physics steps before the one-shot state dump
        self._xr_diagnostic_done = False
        self._drop_button_down = False  # Y (left controller) edge detection
        self._xr_head_device_handle = None  # resolved once; may not be /user/head on every runtime
        #: Last usable physical head pose, and how many steps ago it was read. The
        #: runtime hands back an identity pose for the occasional frame, and treating
        #: that as 'no headset' dropped the whole rig to camera-lock for as long as it
        #: lasted -- which is what 'the camera is not always attached' was. Riding out
        #: the gap on the last good pose is correct: the head has not teleported.
        self._xr_last_head_pose = None
        self._xr_head_pose_age = 0
        self._xr_head_pose_max_age = 30  # steps (~0.3 s at 100 Hz) before giving up
        self._head_camera_last_base = None  # stashed by _get_head_camera_pose for the anchor
        self._head_camera_last_yaw = None
        # --- Camera stabilization (the VR wobble fix) ---
        # A walking humanoid's pelvis bobs ~2-3 cm vertically, sways laterally and
        # wobbles in yaw once per step. At the 0.8 s gait period that is ~1.25 Hz, right
        # in the band that causes VR sickness, and the camera rides the pelvis. A real
        # neck does not pass that through: the head stays far steadier than the hips.
        # These first-order low-passes reproduce that. Height gets the strongest
        # filtering (nothing here intentionally changes the robot's height, so lag costs
        # nothing); x/y and yaw are filtered more gently because walking and turning are
        # intentional and should not feel sluggish.
        # Filtering x/y harder than it might seem safe to is fine: a first-order lag on
        # position does not slow the camera down, it just parks it a few centimetres
        # behind the robot at constant speed — a static offset nobody notices, unlike the
        # oscillation it removes. (Measured: travel 3.36 m -> 3.31 m over 6 s.)
        self._camera_stabilization_enabled = True
        self._camera_height_filter_time = 0.35  # s: removes the gait bob
        self._camera_lateral_filter_time = 0.30  # s: removes side-to-side sway
        self._camera_yaw_filter_time = 0.22  # s: removes per-step yaw wobble
        self._camera_filtered_base = None
        self._camera_filtered_yaw = None
        self._first_person_head_target_distance = 1.8
        #: m: how far BELOW the horizon the first-person view aims, at the target
        #: distance above. Rendering the view showed the operator looking at a brick
        #: wall: the camera aimed dead level while the work surface sits 0.5 m ahead
        #: and 0.5 m below, about 45 degrees down and completely out of frame. A
        #: person working at a bench does not stare at the horizon. In VR head
        #: tracking still lets you look anywhere; this only sets where you start.
        self._first_person_head_target_drop = 0.65
        # Headset velocity and horizontal-motion tracking (gait gate)
        self._last_headset_raw_position = None  # Gf.Vec3d: position from pose reader
        self._last_headset_pose_matrix = None  # Gf.Matrix4d: full pose for orientation logging
        self._headset_prev_position = None  # position from previous step for velocity
        self._headset_velocity = Gf.Vec3d(0.0, 0.0, 0.0)
        self._headset_velocity_filter_time = 0.10  # low-pass time constant (s)
        self._headset_horiz_speed = 0.0  # floor-plane speed magnitude (m/s)
        self._headset_gait_min_horiz_speed = 0.025  # m/s threshold: suppress gait below this
        self._headset_gait_horiz_gate = 0.0  # 0-1 multiplier applied to gait output
        self._headset_gait_step_event = False  # True for one sample when step fires
        # Read this before scene load so practice runs can skip the recording
        # camera's render product, PNG encoding and behavioral CSV collection.
        record_behavior = os.environ.get("G1_RECORD_BEHAVIOR", "1").strip().lower()
        if record_behavior not in ("0", "1", "false", "true", "no", "yes", "off", "on"):
            raise ValueError("G1_RECORD_BEHAVIOR must be a boolean")
        self._behavioral_data_enabled = record_behavior in ("1", "true", "yes", "on")
        self._behavioral_data_records = []
        self._behavioral_data_step_counter = 0
        # Logging intervals are derived from the physics rate, not hard-coded, so the
        # dataset keeps its ~100 Hz sampling whatever physics_dt is set to. They used to
        # be literals tuned for 200 Hz; dropping to 100 Hz would have silently halved
        # every rate in the recorded data.
        physics_hz = 1.0 / self._world_settings["physics_dt"]
        self._behavioral_data_log_every_n_steps = max(1, round(physics_hz / 100.0))  # ~100 Hz
        self._behavioral_flush_every_n_steps = max(1, round(physics_hz * 2.5))  # ~2.5 s of data
        self._behavioral_csv_fieldnames = {}  # filename -> header columns, fixed at first flush
        self._behavioral_csv_writer = None
        # Keep failed batches with their original session paths across resets.
        # They are not reported as saved or silently mixed into newer sessions.
        self._behavioral_csv_failed_batches = []
        self._behavioral_csv_failed_paths = set()
        self._behavioral_data_output_dir = Path.home() / "BehavioralCollection"
        self._behavioral_sessions_root = self._behavioral_data_output_dir / "raw_sessions"
        self._behavioral_session_dir = None  # Path to the current session folder
        self._behavioral_session_id = None
        self._behavioral_dof_names = []  # populated on first sample
        # Session-relative logs added alongside behavior.csv
        self._hand_tracking_records = []
        self._gaze_records = []
        self._object_state_records = []
        self._object_state_prev_positions = {}  # object path -> Gf.Vec3d, for finite-diff velocity
        self._object_state_pose_batch = None  # generation-bound native view; observations are never retained
        self._gaze_raycast_max_distance = 20.0  # m: range cap for the HMD-forward gaze raycast
        # Meta Quest Pro eye tracking (optional; gaze.csv falls back to HMD-forward without it)
        self._eye_gaze_enabled = True
        self._eye_gaze_ray_visual_enabled = True  # draw the red gaze ray + hit marker in the scene
        self._eye_gaze_tracker = None  # EyeGazeTracker instance once XR is up
        # Eye-camera frame capture (~10 Hz PNG sequence)
        self._behavioral_frame_records = []
        self._behavioral_frame_dir = None
        self._behavioral_frame_camera = None  # None = not yet tried, False = failed, else Camera
        self._behavioral_frame_log_every_n_steps = max(1, round(physics_hz / 10.0))  # ~10 Hz
        self._behavioral_frame_counter = 0  # persistent PNG index: the records buffer is
        # cleared on every flush, so len() must not name files
        self._head_camera_update_counter = 0
        self._head_camera_update_interval = 1
        self._last_physics_dt = self._world_settings["physics_dt"]  # for subsystems not passed dt
        self._teleop_input_dt = self._last_physics_dt
        self._last_teleop_wall_time = None
        self._hand_tracking_arm_control_enabled = True
        self._controller_arm_control_enabled = not self._optical_hands_only
        self._hand_tracking_status_logged = False
        self._g1_arm_dofs_configured = False
        self._g1_arm_dof_indices_by_side = {}
        self._g1_arm_joint_names_by_side = {}
        self._g1_arm_joint_defaults = {}
        self._g1_arm_joint_limits = {}
        self._hand_pose_candidates = ("palm", "wrist", "grip", "aim", "")
        self._controller_pose_candidates = ("grip", "aim", "")
        # Names runtimes use for the thumbstick; the first that answers wins.
        self._xr_stick_input_candidates = ("thumbstick", "joystick", "trackpad")
        # Live seven-joint IK uses measured articulation poses and the PhysX
        # Jacobian. The four-joint `ARM_IK_*` model is a degraded fallback when
        # this solver is disabled or unavailable, and is local to its reference pose.
        self._arm_ik_use_jacobian = True
        self._arm_ik_damping = 0.08  # damped-least-squares lambda; higher = smoother, slower
        self._arm_ik_gain = 0.55  # fraction of the solved step taken per control tick
        self._arm_ik_max_step = 0.25  # rad: cap per joint per tick, so it never snaps
        self._arm_ik_max_error = 0.30  # m: cap the position error supplied to each solve
        # Walking advances physics at 200 Hz. Refresh raw IK goals at least every
        # 10 ms, reusing at most one intervening step when the input barely moved.
        # Measured-pose, speed, contact, and motor feedback still run every step.
        self._arm_ik_refresh_interval_s = 0.010
        self._arm_ik_reuse_position_m = 0.02
        self._arm_ik_reuse_angle_rad = math.radians(5.0)
        self._arm_ik_target_cache = {}
        self._arm_max_joint_speed = 2.5  # rad/s: applies to IK, fallback, and reacquisition
        self._arm_max_tracking_error = 0.15  # rad: bounded drive error even if an arm is blocked
        self._arm_track_orientation = True
        self._arm_orientation_weight = 0.2  # metres per radian in the weighted IK residual
        self._arm_posture_gain = 0.1  # resolve redundant motion toward the comfortable starting posture
        self._arm_orientation_anchors = {}
        self._robot_palm_local_frames = {}
        self._robot_palm_local_centers = {}
        self._arm_input_sources = {}
        self._inactive_arm_hold_targets = {}
        self._arm_ik_link_index = {}  # side -> articulation link index of the hand
        self._arm_ik_logged = False
        self._arm_smoothing = 0.34
        self._smoothed_arm_targets = {}
        self._arm_rig_smoothing = 0.38
        self._smoothed_arm_rig_targets = {}
        self._controller_arm_neutral_positions = {}
        self._controller_arm_neutral_targets = {}
        # All distances use live rigid-body positions, not desired XR targets.
        self._grab_radius = 0.18  # m: object-centre search around the measured palm/fingers
        # This centre-distance gate is assistance, not a collision/contact test.
        self._grasp_contact_distance = 0.09  # m: nearest palm/finger link centre to object centre
        # Physical mode never attaches an object. Select assisted explicitly before
        # loading to reproduce the previous distance-gated fixed-joint experiment.
        self._grasp_mode = "physical"
        self._contact_reader = None
        self._contact_health = "not_prepared"
        self._physical_grasp_controllers = {side: ContactGraspController() for side in ("left", "right")}
        self._physical_grasp_results = {}
        self._bimanual_grasp_monitor = BimanualGraspMonitor()
        self._bimanual_grasp_result = self._bimanual_grasp_monitor.result
        self._physical_object_masses = {}
        self._latest_hand_contacts = {"left": [], "right": []}
        self._arm_contact_limited = {}
        self._physical_hand_mimic_joint_paths = []
        self._physical_hand_armature_joint_values = {}
        self._applied_finger_curls = {}
        self._finger_contact_lead_rad = 0.18  # bounded preload for compliant fingers; not operator pressure
        # Finite, critically damped coupling yields to hard table contact. Rigid
        # mimics passed simple pickups but caused whole-articulation divergence.
        self._finger_mimic_natural_frequency = 500.0  # rad/s; simulation tuning, not measured motor data
        self._finger_mimic_damping_ratio = 1.0
        # Artificial joint-space inertia stabilizes driven and passive knuckles.
        # This is numerical stabilization, not a calibrated motor/rotor inertia.
        self._finger_joint_armature = 1e-4  # kg m^2 minimum, applied before Play
        self._grasp_link_prims = {}  # side -> [RigidPrim] palm and finger links
        self._grasp_joint_root = "/World/G1_GraspJoints"
        self._grasp_joints_by_side = {}  # side -> fixed joint holding an object
        self._grab_assist_radius = 0.30  # m: candidate highlight only; never pulls an object
        self._material_highlights = MaterialHighlights()
        self._grab_candidate_highlight = True  # tint the package the trigger would take
        self._grab_candidate_color = Gf.Vec3f(0.15, 1.0, 0.3)  # green = squeeze to take this
        self._grab_candidate_material_path = "/World/G1_GrabCandidateMaterial"
        self._grab_candidate_by_side = {}  # side -> currently tinted package path
        self._grab_miss_report_time = {}  # side -> sim time of the last 'nothing in range'
        self._grab_miss_report_interval = 2.0  # s between repeats of that message
        self._grab_time = 0.0  # accumulated physics time, for the above
        self._grabbed_objects_by_side = {}
        self._hand_link_prims = {}  # side -> RigidPrim on the real hand link
        self._object_rigid_prims = {}  # package path -> live physics pose reader
        self._grab_requires_release = {}  # inhibit re-grasp after drop or tracking loss
        self._hand_closed_by_side = {}
        self._arm_rig_root_path = "/World/G1_ArmControlRig"
        # Debug targets can obscure the fingers during pickup. Keep tracking the
        # target transforms, but render their spheres only when explicitly enabled.
        self._arm_rig_markers_enabled = False
        self._arm_rig_target_paths = {
            "left": f"{self._arm_rig_root_path}/LeftHandTarget",
            "right": f"{self._arm_rig_root_path}/RightHandTarget",
        }
        self._arm_rig_target_ops = {}
        self._sample_box_root_path = "/World/G1_SampleBoxes"
        self._delivery_challenge = None
        self._delivery_eye_check = os.environ.get("G1_DELIVERY_EYE_CHECK", "").strip() == "1"  # Explicit opt-in.
        self._sample_box_count = 10  # configured historical assisted-scene count
        self._spawned_sample_box_paths = []  # actual roots in the current fixture
        self._sample_box_seed = 12
        self._sample_box_density = 5.0
        self._sample_box_min_mass = 0.45
        self._sample_box_max_mass = 4.5
        # --- Warehouse environment ---
        # Isaac ships no "factory" environment (Props/Factory is bolts and nuts for the
        # assembly tasks); the warehouses are its industrial scenes. full_warehouse comes
        # already dressed with racking, pallets, stacked boxes and forklifts.
        self._environment_usd_path = "/Isaac/Environments/Simple_Warehouse/full_warehouse.usd"
        self._environment_prim_path = "/World/ground"
        self._environment_is_warehouse = True
        self._robot_spawn_xy = (0.0, 0.0)  # clear floor in full_warehouse's central aisle
        # --- Pickable packages ---
        # Real warehouse crates rather than procedural cubes. Sized for a facility, not for
        # a G1 hand, which is why the grab system (close hand near it -> attaches) carries
        # the interaction rather than real finger friction.
        # The YCB set, which is the standard benchmark for grasping, and the only thing
        # here a G1 hand can physically close on. Measured widths against a ~0.12 m hand:
        # the warehouse crates that used to be here are 0.60 x 0.40 m and the small KLT
        # bin is 0.20 x 0.30 m -- all far too big, which is why the grab had to be a
        # magnet and why no amount of teleop tuning made picking feel real.
        self._package_usd_paths = (
            "/Isaac/Props/YCB/Axis_Aligned/005_tomato_soup_can.usd",  # 0.068 x 0.102
            "/Isaac/Props/YCB/Axis_Aligned/010_potted_meat_can.usd",  # 0.102 x 0.084
            "/Isaac/Props/YCB/Axis_Aligned/061_foam_brick.usd",  # 0.078 x 0.051
            "/Isaac/Props/YCB/Axis_Aligned/004_sugar_box.usd",  # 0.093 x 0.176
            "/Isaac/Props/YCB/Axis_Aligned/006_mustard_bottle.usd",  # 0.096 x 0.191
        )
        self._package_spawn_radius = (1.2, 3.0)  # m from the robot: within a short walk
        self._package_use_props = True  # False falls back to procedural cubes
        # Stationary practice surface: put object centres near the standing G1's
        # comfortable arm workspace instead of its lowest reachable hand height.
        self._work_surface_root_path = "/World/G1_WorkSurfaces"
        self._front_work_surface_height = 0.92  # metres above the floor; resizes visual and collision geometry
        self._work_surface_usd_paths = (
            "/Isaac/Environments/Hospital/Props/SM_SideTable_02a.usd",  # fitted to the requested height
            "/Isaac/Props/PackingTable/props/SM_HeavyDutyPackingTable_C02_01/"
            "SM_HeavyDutyPackingTable_C02_01_physics.usd",  # top 0.994 m
            "/Isaac/Props/PackingTable/props/SM_HeavyDutyPackingTable_C02_01/"
            "SM_HeavyDutyPackingTable_C02_01_physics.usd",
        )
        # (x, y, yaw_deg). Centre the small table between both hands. Its long
        # axis runs across the view; the near edge is approximately X=0.249 m.
        # Distant side benches remain available for optional locomotion modes.
        self._work_surface_placements = (
            (0.46, 0.0, 90.0),
            (0.0, 2.0, 0.0),
            (0.0, -2.0, 0.0),
        )
        self._package_floor_count = 2  # left on the floor on purpose: unreachable
        # attempts are real signal for intent models
        #: m: clearance between a package's measured BASE and the surface it rests on.
        #: This used to be 0.12 applied to the package ORIGIN, which is not its base --
        #: these crate assets carry their origin near the centre, so a 0.5 m crate was
        #: spawned a quarter of a metre INSIDE the table and PhysX fired it across the
        #: room on the first step. Every package then ended up on the floor metres away,
        #: which is what 'nothing within reach' really was. The base is now measured.
        self._package_drop_height = 0.01
        #: m: how far IN from the near lip a package sits. A fixed inset, not a fraction
        #: of the depth -- 0.42 of a 0.42 m deep side table leaves 3 cm of lip and the
        #: objects simply fell off, while the same fraction on a 0.76 m bench is fine.
        #: A margin works for any surface depth.
        self._package_edge_margin = 0.12
        #: m: spacing between packages along a bench. Random placement put three of them
        #: within 0.26 m of each other while they were 0.4-0.6 m wide, so they spawned
        #: interpenetrating and PhysX fired them across the room -- which read as
        #: 'the packages are never where the robot can reach'. Deterministic now.
        self._package_spacing = 0.16
        self._active_g1_hand_target_matrices = {}
        self._preserve_existing_rig_calibration = True
        self._manual_arm_rig_target_world_positions = {}
        self._arm_rig_world_offsets = {}
        # G1 robot configuration. Unlike the H1 this asset carries real articulated hands,
        # so the fake box-hand attachments the H1 needed are gone entirely.
        self._g1_prim_path = "/World/G1"
        self._g1_hand_variant = "Inspire"  # "Inspire" (5 fingers) or "ThreeFinger" (Dex3)
        self._g1_spawn_position = [0.0, 0.0, 0.80]  # pelvis height of the standing posture:
        # the lowest spawn whose feet rest on the
        # ground instead of penetrating it
        # Locomotion mode:
        #   "stationary" - fixed world anchor, no walking/turning; arms and hands stay active.
        #   "policy"    - physical walking selects the GR00T balance/walk pair below;
        #                 without that profile, use the legacy 12-leg-joint actor.
        #   "kinematic" - no policy: the posture is held and the base glides on command.
        # Choose a mode before loading the scene; the fixed anchor changes its topology.
        self._g1_locomotion = "stationary"
        # Walking is a separate scene configuration: an anchored articulation
        # cannot become a freely balanced robot through a runtime input toggle.
        self._locomotion_gesture = PointNavigation(
            allow_routing=True, allow_turn_in_place=True, max_target_distance_m=50.0
        )
        self._gesture_command = self._locomotion_gesture.reset()
        self._gesture_input_status = self._gesture_command.detail
        self._navigation_scene = PointNavigationScene(self._g1_prim_path)
        self._navigation_draw_time = 0.0
        self._navigation_ray = None
        self._navigation_ray_filter = PointRayFilter()
        self._navigation_query_status = {}
        self._navigation_log_time = 0.0
        self._navigation_object_approach_cache = None
        self._navigation_destination_kind = None
        self._navigation_source_object_root = None
        self._navigation_route_planner = None
        self._navigation_plan_time = 0.0
        self._walking_stop_elapsed = 0.0
        self._walking_residual_motion_time = 0.0
        self._walking_residual_window_time = 0.0
        self._walking_residual_motion_samples = None
        self._walking_support_pose_batch = None
        self._walking_support_samples = None
        self._walking_support_anchor = None
        self._walking_runaway_time = 0.0
        # Retain the last guard failure through Pause/Reset for later inspection.
        self._last_walking_fault_snapshot = None
        if self._gesture_locomotion_enabled:
            self._g1_locomotion = "policy"
            # The final physics clamp must match the selected input profile.
            # Point navigation only walks forward; sticks also need reverse and
            # sidesteps. Sharing its zero caps silently discarded those inputs.
            if self._direct_walking_enabled:
                self._max_forward_speed = 0.65 * self._teleop_speed_scale
                self._max_backward_speed = 0.35 * self._teleop_speed_scale
                self._max_lateral_speed = max(0.30, 0.15 * self._teleop_speed_scale)
                self._max_yaw_speed = 0.40 * self._teleop_speed_scale
            else:
                self._max_forward_speed = self._locomotion_gesture.max_forward_speed
                self._max_yaw_speed = self._locomotion_gesture.max_requested_yaw_speed
                self._max_backward_speed = 0.0
                self._max_lateral_speed = 0.0
            # Leave the spawn aisle clear while retaining the practice table.
            self._work_surface_placements = ((2.0, -2.0, 90.0), *self._work_surface_placements[1:])
        if self._gaze_walking_enabled:
            # Preview and movement show the same shelf layout. Only the robot's
            # fixed-base/physical-controller configuration differs.
            self._work_surface_placements = ((2.0, -2.0, 90.0), *self._work_surface_placements[1:])
        # Finger teleoperation
        self._finger_control_enabled = True
        self._finger_smoothing = 0.35  # curl smoothing rescaled by the bounded input clock
        self._finger_curl_deadzone = 0.04  # ignore controller/tracking noise near open
        self._smoothed_finger_curls = {}  # side -> {finger role: curl}
        self._latest_finger_curls = {}  # side -> {finger role: curl}, for hand_tracking.csv
        self._finger_curl_source = {}  # side -> hand tracking, controller, webcam hand, or none
        self._finger_grab_threshold = 0.55  # mean curl used by assisted grasp hysteresis
        self._finger_release_threshold = 0.35  # assisted release threshold; physical contact has separate guards
        self._grab_trigger_release_threshold = 0.35
        self._grab_trigger_threshold = 0.6  # trigger pull that counts as 'take this'.
        # Deliberately high: a light touch curls the
        # index finger without grabbing anything.
        self._finger_roles = ("thumb", "index", "middle", "ring", "little")
        # Sum adjacent bone bends, including the knuckle, instead of comparing only
        # the first and last bone. A tightly folded finger can turn past 180 degrees;
        # the endpoint angle would decrease again and incorrectly reopen the robot.
        self._finger_curl_joint_chains = {
            "thumb": ("thumb_metacarpal", "thumb_proximal", "thumb_distal", "thumb_tip"),
            "index": ("index_metacarpal", "index_proximal", "index_intermediate", "index_distal", "index_tip"),
            "middle": ("middle_metacarpal", "middle_proximal", "middle_intermediate", "middle_distal", "middle_tip"),
            "ring": ("ring_metacarpal", "ring_proximal", "ring_intermediate", "ring_distal", "ring_tip"),
            "little": ("little_metacarpal", "little_proximal", "little_intermediate", "little_distal", "little_tip"),
        }
        # Bone angle counted as a fully closed finger. The thumb only folds about halfway
        # as far as the fingers do, so sharing one threshold would leave it half open in
        # a fist. Each value is the sum of bends from the metacarpal to the fingertip.
        self._finger_curl_full_flexion_rad = {
            "thumb": math.radians(95.0),
            "index": math.radians(150.0),
            "middle": math.radians(150.0),
            "ring": math.radians(150.0),
            "little": math.radians(150.0),
        }
        #: Thumb metacarpal angle in the palm plane, from the thumb-side direction.
        #: Opposing the thumb across the palm is separate from bending its two joints.
        self._thumb_opposition_open_angle = math.radians(45.0)
        self._thumb_opposition_closed_angle = math.radians(135.0)
        self._finger_tracking_status_logged = False
        self._prev_physics_sim_device: str | None = None
        self._prev_fabric_enabled: bool | None = None
        self._prev_physics_usd_settings: dict[str, bool | None] | None = None
        self._pressed_keys = set()

        # Bindings for keyboard to command
        self._input_keyboard_mapping = {
            # forward command
            "NUMPAD_8": [self._max_forward_speed, 0.0, 0.0],
            "UP": [self._max_forward_speed, 0.0, 0.0],
            # yaw command (positive)
            "NUMPAD_4": [0.0, 0.0, self._max_yaw_speed],
            "LEFT": [0.0, 0.0, self._max_yaw_speed],
            # yaw command (negative)
            "NUMPAD_6": [0.0, 0.0, -self._max_yaw_speed],
            "RIGHT": [0.0, 0.0, -self._max_yaw_speed],
        }

    def _apply_ground_material(self, static_friction: float, dynamic_friction: float, restitution: float) -> None:
        """Bind a physics material to whatever the robot walks on.

        The grid environment exposes a single ``GroundPlane/CollisionPlane``; the
        warehouse has no such prim, so the material is bound to the environment root
        instead and inherits down to the floor meshes. Friction matters more here than it
        did with the kinematic base: the walking policy pushes against the floor, and on
        a slippery one the gait skates and falls.

        Args:
            static_friction: Static friction coefficient.
            dynamic_friction: Dynamic friction coefficient.
            restitution: Restitution coefficient.
        """
        stage = omni.usd.get_context().get_stage()
        material_path = f"{self._environment_prim_path}/Looks/PhysicsMaterial"

        material = UsdShade.Material.Define(stage, material_path)
        physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr().Set(static_friction)
        physics_material.CreateDynamicFrictionAttr().Set(dynamic_friction)
        physics_material.CreateRestitutionAttr().Set(restitution)

        targets = [f"{self._environment_prim_path}/GroundPlane/CollisionPlane", self._environment_prim_path]
        for path in targets:
            prim = stage.GetPrimAtPath(path)
            if not prim.IsValid():
                continue
            try:
                UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                    material, bindingStrength=UsdShade.Tokens.weakerThanDescendants, materialPurpose="physics"
                )
                carb.log_info(f"HumanoidExample: bound physics material to {path}")
                return
            except Exception as e:
                carb.log_warn(f"HumanoidExample: could not bind physics material to {path}: {e}")

    def _create_environment(self) -> None:
        """Reference the environment the robot works in, and make sure it has a floor.

        The warehouse asset carries its own collision geometry. A ground plane is added
        underneath regardless as a safety net: without a collider anywhere, a
        physics-walking robot falls out of the world on the first step.
        """
        assets_root_path = get_assets_root_path()
        if assets_root_path is None:
            carb.log_error("Could not find Isaac Sim assets folder")
            return

        stage_utils.add_reference_to_stage(
            usd_path=assets_root_path + self._environment_usd_path,
            path=self._environment_prim_path,
        )
        carb.log_info(f"HumanoidExample: loaded environment {self._environment_usd_path}")

        if self._environment_is_warehouse:
            stage = omni.usd.get_context().get_stage()
            backstop_path = f"{self._environment_prim_path}/G1_FloorBackstop"
            if not stage.GetPrimAtPath(backstop_path).IsValid():
                plane = UsdGeom.Plane.Define(stage, backstop_path)
                plane.CreateAxisAttr().Set("Z")
                plane.CreateWidthAttr(200.0)
                plane.CreateLengthAttr(200.0)
                UsdGeom.Imageable(plane.GetPrim()).MakeInvisible()
                UsdPhysics.CollisionAPI.Apply(plane.GetPrim())

    def _create_sample_boxes(self) -> None:
        """Scatter pickable packages around the robot for VR grasping.

        Packages keep the ``Box_<nn>`` naming and the ``/G1_SampleBoxes`` root whatever
        their geometry, because three other systems key off them: the grab search, the
        ``object_states.csv`` logger, and the eye tracker's highlight filter.
        """
        self._spawned_sample_box_paths = []
        stage = omni.usd.get_context().get_stage()
        if self._grasp_mode == "physical":
            self._create_contact_grasp_objects()
            if self._gesture_locomotion_enabled or self._gaze_walking_enabled:
                self._create_floor_cartons()
                create_packages = create_shelf_packages if self._direct_walking_enabled else create_tall_packages
                self._spawned_sample_box_paths.extend(
                    create_packages(stage, self._sample_box_root_path, first_index=len(self._spawned_sample_box_paths))
                )
            return
        UsdGeom.Xform.Define(stage, self._sample_box_root_path)
        rng = random.Random(self._sample_box_seed)
        assets_root_path = get_assets_root_path()
        use_props = self._package_use_props and assets_root_path is not None

        slots = self._build_package_slots(rng)
        for index in range(self._sample_box_count):
            box_path = f"{self._sample_box_root_path}/Box_{index:02d}"
            x, y, z, on_surface = slots[index]

            if use_props:
                size = self._create_package_from_prop(box_path, rng, x, y, z)
            else:
                size = self._create_package_cube(box_path, rng, x, y, z)

            prim = stage.GetPrimAtPath(box_path)
            if not prim.IsValid():
                continue
            package_mass = self._clamp_value(
                self._sample_box_density * size * size * size,
                self._sample_box_min_mass,
                self._sample_box_max_mass,
            )
            mass_api = UsdPhysics.MassAPI.Apply(prim)
            mass_api.CreateMassAttr().Set(package_mass)
            prim.CreateAttribute("g1:packageSize", Sdf.ValueTypeNames.Float).Set(size)
            prim.CreateAttribute("g1:packageMass", Sdf.ValueTypeNames.Float).Set(package_mass)
            # Logged so the dataset distinguishes a package the robot could actually
            # reach from one deliberately left out of reach on the floor.
            prim.CreateAttribute("g1:packageOnSurface", Sdf.ValueTypeNames.Bool).Set(bool(on_surface))
            self._spawned_sample_box_paths.append(box_path)

        on_surface_count = sum(1 for slot in slots if slot[3])
        carb.log_info(
            f"HumanoidExample: created {self._sample_box_count} packages under {self._sample_box_root_path} "
            f"({'warehouse props' if use_props else 'procedural cubes'}); "
            f"{on_surface_count} within reach on work surfaces, "
            f"{self._sample_box_count - on_surface_count} on the floor (unreachable by design)"
        )

    def _create_contact_grasp_objects(self) -> None:
        """Place six light practice shapes on the nearest work surface.

        Keep the existing object roots so gaze selection and recordings see the
        same object namespace. Two rows offer round, tapered, tall, and
        flat objects within the stationary robot's measured forward reach.
        Low masses let the operator practice without a stronger grip drive.
        Dimensions and masses are not calibrated models of real grip capacity.
        """
        from pxr import PhysxSchema

        stage = omni.usd.get_context().get_stage()
        surfaces = self._get_work_surface_tops()
        if not surfaces:
            raise RuntimeError("Physical grasp objects require the front work table")
        center_x, center_y, _, top_z, _, _ = surfaces[0]
        UsdGeom.Xform.Define(stage, self._sample_box_root_path)
        # Shape, XYZ dimensions (m), mass (kg), color, and XY offset from the
        # table center. Centres at X=0.32/0.44 and Y=-0.16/0/0.16 keep both rows
        # inside the standing arm workspace. At least 4.5 cm separates object
        # surfaces; dimensions, masses, and physical grasp settings stay unchanged.
        objects = (
            ("cube", (0.06, 0.06, 0.06), 0.06, (0.15, 0.55, 0.9), (-0.14, -0.16)),
            ("cylinder", (0.06, 0.06, 0.10), 0.08, (0.95, 0.55, 0.1), (-0.14, 0.0)),
            ("sphere", (0.07, 0.07, 0.07), 0.05, (0.2, 0.75, 0.35), (-0.14, 0.16)),
            ("cylinder", (0.04, 0.04, 0.14), 0.06, (0.65, 0.3, 0.85), (-0.02, 0.16)),
            ("cube", (0.09, 0.06, 0.03), 0.07, (0.95, 0.8, 0.15), (-0.02, 0.0)),
            ("cone", (0.07, 0.07, 0.10), 0.05, (0.9, 0.25, 0.2), (-0.02, -0.16)),
        )
        for index, (kind, dimensions, mass, color, offset) in enumerate(objects):
            width, depth, height = dimensions
            path = f"{self._sample_box_root_path}/Box_{index:02d}"
            if kind == "cube":
                shape = UsdGeom.Cube.Define(stage, path)
                shape.CreateSizeAttr(width)
                # Cube extents stay in local coordinates; a nonuniform scale
                # gives the flat block matching visual and collision dimensions.
                half_extent = Gf.Vec3f(width / 2)
            elif kind == "sphere":
                shape = UsdGeom.Sphere.Define(stage, path)
                shape.CreateRadiusAttr(width / 2)
                half_extent = Gf.Vec3f(width / 2)
            else:
                schema = UsdGeom.Cone if kind == "cone" else UsdGeom.Cylinder
                shape = schema.Define(stage, path)
                shape.CreateRadiusAttr(width / 2)
                shape.CreateHeightAttr(height)
                shape.CreateAxisAttr("Z")
                half_extent = Gf.Vec3f(width / 2, depth / 2, height / 2)
            # Author matching bounds for USD consumers that use the extent
            # attribute directly instead of recomputing it from analytic size.
            shape.CreateExtentAttr([-half_extent, half_extent])
            shape.AddTranslateOp().Set(Gf.Vec3d(center_x + offset[0], center_y + offset[1], top_z + height / 2 + 0.003))
            if kind == "cube" and (depth != width or height != width):
                shape.AddScaleOp().Set(Gf.Vec3f(1.0, depth / width, height / width))
            shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
            prim = shape.GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim)
            UsdPhysics.RigidBodyAPI.Apply(prim)
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
            collision = PhysxSchema.PhysxCollisionAPI.Apply(prim)
            collision.CreateContactOffsetAttr(0.002)
            collision.CreateRestOffsetAttr(0.0)
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body.CreateSolverPositionIterationCountAttr(16)
            body.CreateSolverVelocityIterationCountAttr(4)
            # Sleeping bodies stop reporting forces even when supported. Keep
            # these instrumented props awake so static holds remain observable.
            body.CreateSleepThresholdAttr(0.0)
            prim.CreateAttribute("g1:packageSize", Sdf.ValueTypeNames.Float).Set(max(dimensions))
            prim.CreateAttribute("g1:packageDimensions", Sdf.ValueTypeNames.Float3).Set(Gf.Vec3f(*dimensions))
            prim.CreateAttribute("g1:packageMass", Sdf.ValueTypeNames.Float).Set(mass)
            prim.CreateAttribute("g1:packageOnSurface", Sdf.ValueTypeNames.Bool).Set(True)
            self._spawned_sample_box_paths.append(path)

    def _create_floor_cartons(self) -> None:
        """Add four dynamic shipping cartons beside the clear walking aisle.

        Keep the sample object namespace for existing gaze, contact, and recording
        consumers. These boxes are physical obstacles; standing arm control does
        not provide a crouching or two-handed floor-pickup controller.
        """
        from pxr import PhysxSchema

        stage = omni.usd.get_context().get_stage()
        assets_root = get_assets_root_path()
        if assets_root is None:
            raise RuntimeError("Walking scene requires the warehouse carton assets")
        specs = (
            ("A_01", 1.5, 1.0, 0.22, 0.25),
            ("B_01", 1.5, -1.0, 0.28, 0.35),
            ("C_01", 2.6, 1.15, 0.34, 0.50),
            ("D_04", 2.6, -1.15, 0.40, 0.70),
        )
        rng = random.Random(self._sample_box_seed)
        first_index = len(self._spawned_sample_box_paths)
        for index, (asset, x, y, size, mass) in enumerate(specs, first_index):
            path = f"{self._sample_box_root_path}/Box_{index:02d}"
            self._create_package_from_prop(
                path,
                rng,
                x,
                y,
                0.005,
                usd_path=assets_root + f"/Isaac/Environments/Simple_Warehouse/Props/SM_CardBox{asset}.usd",
            )
            prim = stage.GetPrimAtPath(path)
            wrapper = UsdGeom.Xformable(prim)
            measured_size = self._measure_prim_size(prim)
            wrapper.AddScaleOp().Set(Gf.Vec3f(size / measured_size))
            bounds = (
                UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
                .ComputeWorldBound(prim)
                .ComputeAlignedRange()
            )
            if bounds.IsEmpty():
                raise RuntimeError(f"Cannot measure carton geometry: {path}")
            translate = next(
                op for op in wrapper.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate
            )
            position = translate.Get()
            center = bounds.GetMidpoint()
            translate.Set(position + Gf.Vec3d(x - center[0], y - center[1], 0.005 - bounds.GetMin()[2]))
            UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
            body = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
            body.CreateSolverPositionIterationCountAttr(16)
            body.CreateSolverVelocityIterationCountAttr(4)
            body.CreateEnableCCDAttr(True)
            prim.CreateAttribute("g1:packageSize", Sdf.ValueTypeNames.Float).Set(size)
            prim.CreateAttribute("g1:packageMass", Sdf.ValueTypeNames.Float).Set(mass)
            prim.CreateAttribute("g1:packageOnSurface", Sdf.ValueTypeNames.Bool).Set(False)
            self._spawned_sample_box_paths.append(path)

    def _prepare_physical_grasping(self) -> None:
        """Author hand contact reports and physics materials before Play."""
        if self._grasp_mode != "physical":
            return
        if self._g1_hand_variant.lower() != "inspire":
            raise ValueError("Physical grasping currently requires Inspire hands; use assisted mode for ThreeFinger")
        from isaacsim.robot.policy.examples.interactive.humanoid.grasp_contacts import ContactReader

        stage = omni.usd.get_context().get_stage()
        roots = self._spawned_sample_box_paths
        self._contact_reader = ContactReader()
        self._contact_reader.prepare(stage, self._g1_prim_path, roots)
        self._physical_object_masses = {}
        for path in roots:
            prim = stage.GetPrimAtPath(path)
            if prim.HasAPI(UsdPhysics.MassAPI):
                mass = UsdPhysics.MassAPI(prim).GetMassAttr().Get()
                if mass is not None and math.isfinite(float(mass)) and float(mass) > 0:
                    self._physical_object_masses[path] = float(mass)
        self._prepare_physical_hand_couplings(stage)
        material = UsdShade.Material.Define(stage, "/World/G1_ContactMaterial")
        physics_material = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        physics_material.CreateStaticFrictionAttr(0.8)
        physics_material.CreateDynamicFrictionAttr(0.6)
        physics_material.CreateRestitutionAttr(0.0)
        # Bind only the physics purpose. The eye tracker's visual bindings retain
        # their own material and precedence.
        for path in (*self._contact_reader.sensor_paths, *roots):
            prim = stage.GetPrimAtPath(path)
            UsdShade.MaterialBindingAPI.Apply(prim).Bind(
                material, bindingStrength=UsdShade.Tokens.strongerThanDescendants, materialPurpose="physics"
            )
        self._contact_health = "physics_not_ready"

    def _prepare_physical_hand_couplings(self, stage) -> None:
        """Keep Inspire's passive knuckles coupled under load, before Play.

        The asset's compliant mimic springs can bend backward while the driven
        proximal joint closes, losing the grasp despite a valid motor target.
        Finite, critically damped coupling retains the existing relationship while
        allowing yield against a hard collider. Zero-frequency rigid coupling
        caused runaway finger velocities on table contact. No drive is added to
        a passive joint and no object is attached. Gearing, reference joints,
        limits, and existing drives stay authored. An artificial armature floor
        also reduces abrupt acceleration of very light driven and passive finger links;
        it is numerical stabilization, not a calibrated motor inertia. Existing
        larger armatures are preserved and passive joints receive no velocity cap.
        """
        self._physical_hand_mimic_joint_paths = []
        self._physical_hand_armature_joint_values = {}
        if self._grasp_mode != "physical" or self._g1_hand_variant.lower() != "inspire":
            return
        from pxr import PhysxSchema

        armature_floor = float(self._finger_joint_armature)
        if not math.isfinite(armature_floor) or armature_floor < 0.0:
            raise ValueError("Finger joint armature must be a finite, nonnegative inertia in kg m^2")
        for side in ("left", "right"):
            hand = stage.GetPrimAtPath(f"{self._g1_prim_path}/{side}_hand")
            if not hand.IsValid():
                raise ValueError(f"Missing {side} Inspire hand for physical mimic preparation")
            for prim in Usd.PrimRange(hand):
                if not prim.IsA(UsdPhysics.Joint):
                    continue
                couplings = PhysxSchema.PhysxMimicJointAPI.GetAll(prim)
                for coupling in couplings:
                    coupling.CreateNaturalFrequencyAttr(self._finger_mimic_natural_frequency)
                    coupling.CreateDampingRatioAttr(self._finger_mimic_damping_ratio)
                if couplings:
                    self._physical_hand_mimic_joint_paths.append(str(prim.GetPath()))
                if not prim.IsA(UsdPhysics.RevoluteJoint):
                    continue
                joint_api = PhysxSchema.PhysxJointAPI.Apply(prim)
                armature = max(armature_floor, float(joint_api.GetArmatureAttr().Get()))
                joint_api.CreateArmatureAttr(armature)
                armature = float(joint_api.GetArmatureAttr().Get())
                # Isaac 6.1's codeless per-axis schema takes precedence over the
                # legacy joint schema. Honor it when present, without adding an
                # axis API whose other defaults could alter authored velocity caps.
                axis = "rot" + str(UsdPhysics.RevoluteJoint(prim).GetAxisAttr().Get())
                if f"PhysxJointAxisAPI:{axis}" in prim.GetAppliedSchemas():
                    axis_armature = prim.GetAttribute(f"physxJointAxis:{axis}:armature")
                    armature = max(armature_floor, float(axis_armature.Get()))
                    axis_armature.Set(armature)
                    armature = float(axis_armature.Get())
                self._physical_hand_armature_joint_values[str(prim.GetPath())] = armature

    def _build_package_slots(self, rng: random.Random) -> list[tuple[float, float, float, bool]]:
        """Decide where every package spawns: ``(x, y, z, on_surface)`` per package.

        Most go on the work surfaces, inside the hand's measured 0.78-1.33 m band. A
        couple are left on the floor on purpose — the robot cannot reach those, and
        recording the operator trying anyway is useful supervision rather than a bug.
        """
        surfaces = self._get_work_surface_tops()
        floor_count = self._package_floor_count if surfaces else self._sample_box_count
        floor_count = min(floor_count, self._sample_box_count)

        slots: list[tuple[float, float, float, bool]] = []
        # How many packages each surface will hold, so each row can be centred.
        surface_total = self._sample_box_count - floor_count
        per_surface: dict[int, int] = {}
        if surfaces:
            for index in range(surface_total):
                key = index % len(surfaces)
                per_surface[key] = per_surface.get(key, 0) + 1
        surface_counts: dict[int, int] = {}
        for index in range(self._sample_box_count):
            if index >= self._sample_box_count - floor_count or not surfaces:
                # Floor package: ring placement around the robot.
                angle = rng.uniform(-math.pi, math.pi)
                distance = rng.uniform(*self._package_spawn_radius)
                slots.append(
                    (
                        self._robot_spawn_xy[0] + math.cos(angle) * distance,
                        self._robot_spawn_xy[1] + math.sin(angle) * distance,
                        0.06,
                        False,
                    )
                )
                continue

            surface_index = index % len(surfaces)
            centre_x, centre_y, yaw_deg, top_z, length, width = surfaces[surface_index]
            yaw = math.radians(yaw_deg)
            # Put packages on the edge of the surface FACING THE ROBOT, lined up with
            # where it stands -- not scattered over the middle. Mid-surface placement is
            # what made every package unreachable: the hand only reaches 0.44 m forward,
            # and half a table is deeper than that.
            along_axis = (math.cos(yaw), math.sin(yaw))
            across_axis = (-math.sin(yaw), math.cos(yaw))
            to_robot = (
                self._robot_spawn_xy[0] - centre_x,
                self._robot_spawn_xy[1] - centre_y,
            )
            side = to_robot[0] * across_axis[0] + to_robot[1] * across_axis[1]
            side = 1.0 if side >= 0.0 else -1.0
            across = side * max(0.0, width * 0.5 - self._package_edge_margin)
            # Lay them out in a row along the bench, centred on the robot's own line and
            # spaced so they cannot overlap. Random placement collided them together.
            robot_along = to_robot[0] * along_axis[0] + to_robot[1] * along_axis[1]
            seat = surface_counts.get(surface_index, 0)
            surface_counts[surface_index] = seat + 1
            offset = (seat - (per_surface.get(surface_index, 1) - 1) * 0.5) * self._package_spacing
            along = self._clamp_value(robot_along + offset, -0.42 * length, 0.42 * length)
            slots.append(
                (
                    centre_x + math.cos(yaw) * along - math.sin(yaw) * across,
                    centre_y + math.sin(yaw) * along + math.cos(yaw) * across,
                    top_z + self._package_drop_height,
                    True,
                )
            )
        return slots

    def _create_work_surfaces(self) -> None:
        """Place the packing tables the packages sit on."""
        assets_root_path = get_assets_root_path()
        if assets_root_path is None or not self._work_surface_placements:
            return
        stage = omni.usd.get_context().get_stage()
        UsdGeom.Xform.Define(stage, self._work_surface_root_path)

        for index, (x, y, yaw_deg) in enumerate(self._work_surface_placements):
            surface_path = f"{self._work_surface_root_path}/Surface_{index:02d}"
            wrapper = UsdGeom.Xform.Define(stage, surface_path)
            wrapper.ClearXformOpOrder()
            wrapper.AddTranslateOp().Set(Gf.Vec3d(x, y, 0.0))
            wrapper.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, yaw_deg))
            usd_path = assets_root_path + self._work_surface_usd_paths[index % len(self._work_surface_usd_paths)]
            stage_utils.add_reference_to_stage(usd_path=usd_path, path=f"{surface_path}/Asset")
            if index == 0:
                self._fit_work_surface_height(wrapper, self._front_work_surface_height)

            # Static scenery: collision so packages rest on it and the robot cannot walk
            # through it, but no rigid body, so it never gets shoved around.
            asset_prim = stage.GetPrimAtPath(f"{surface_path}/Asset")
            if asset_prim.IsValid() and not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(asset_prim)):
                UsdPhysics.CollisionAPI.Apply(asset_prim)

        carb.log_info(
            f"HumanoidExample: created {len(self._work_surface_placements)} work surfaces "
            f"under {self._work_surface_root_path}"
        )

    def _fit_work_surface_height(self, wrapper: UsdGeom.Xform, height: float) -> None:
        """Resize a referenced static table vertically, keeping its feet on the floor.

        Measure authored geometry before scaling so asset units and origin offsets
        do not produce a floating table. The wrapper transforms visual meshes and
        colliders together; package placement then measures the resulting tabletop.
        """
        if not math.isfinite(height) or height <= 0.0:
            raise ValueError("Work surface height must be finite and positive")
        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        bounds = cache.ComputeWorldBound(wrapper.GetPrim()).ComputeAlignedRange()
        if bounds.IsEmpty() or bounds.GetSize()[2] <= 1e-6:
            raise RuntimeError("Cannot measure the front table height")
        scale_z = height / float(bounds.GetSize()[2])
        translate = next(op for op in wrapper.GetOrderedXformOps() if op.GetOpType() == UsdGeom.XformOp.TypeTranslate)
        position = translate.Get()
        translate.Set(Gf.Vec3d(position[0], position[1], -float(bounds.GetMin()[2]) * scale_z))
        wrapper.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, scale_z))

    def _get_work_surface_tops(self) -> list[tuple[float, float, float, float, float, float]]:
        """Measure each work surface: ``(x, y, yaw_deg, top_z, length, width)``.

        The top height is measured rather than assumed — the two table assets differ by
        9 cm, and a pallet (0.14 m) would have put every package back out of reach.
        """
        stage = omni.usd.get_context().get_stage()
        root = stage.GetPrimAtPath(self._work_surface_root_path)
        if not root.IsValid():
            return []

        cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
        surfaces = []
        for index, (x, y, yaw_deg) in enumerate(self._work_surface_placements):
            prim = stage.GetPrimAtPath(f"{self._work_surface_root_path}/Surface_{index:02d}")
            if not prim.IsValid():
                continue
            try:
                box_range = cache.ComputeWorldBound(prim).ComputeAlignedRange()
                if box_range.IsEmpty():
                    continue
                extent = box_range.GetSize()
                top_z = float(box_range.GetMax()[2])
            except Exception:
                continue
            # After a 90 degree yaw the asset's long axis lies along world Y, so take the
            # larger horizontal extent as the length whichever way it was placed.
            length, width = (max(extent[0], extent[1]), min(extent[0], extent[1]))
            surfaces.append((x, y, yaw_deg, top_z, float(length), float(width)))
        return surfaces

    def _create_package_from_prop(
        self, box_path: str, rng: random.Random, x: float, y: float, z: float, *, usd_path: str | None = None
    ) -> float:
        """Reference a warehouse crate/bin asset as one pickable package.

        The asset is referenced onto a *child* prim and the package's own pose is authored
        on the wrapper. Setting the pose directly on the reference would mean clearing its
        xform op order, and these crates carry a centimetre-to-metre scale op there: drop
        it and a 0.7 m crate renders 100x too big, which is exactly what happened the
        first time (70 m crates, and a grab radius to match).

        Returns:
            The package's largest horizontal extent in metres, used for grab radius and mass.
        """
        stage = omni.usd.get_context().get_stage()
        assets_root_path = get_assets_root_path()
        usd_path = usd_path or assets_root_path + rng.choice(self._package_usd_paths)

        wrapper = UsdGeom.Xform.Define(stage, box_path)
        wrapper.ClearXformOpOrder()  # safe: this prim is ours, it has no asset ops
        translate_op = wrapper.AddTranslateOp()
        translate_op.Set(Gf.Vec3d(x, y, z))
        wrapper.AddRotateXYZOp().Set(Gf.Vec3f(0.0, 0.0, rng.uniform(-180.0, 180.0)))

        stage_utils.add_reference_to_stage(usd_path=usd_path, path=f"{box_path}/Asset")
        prim = wrapper.GetPrim()

        # Drop it so its measured BASE rests on the surface. `z` is where the base should
        # be; the asset's origin is somewhere else entirely, and assuming otherwise spawns
        # the crate inside the table.
        self._rest_package_base_at(prim, translate_op, x, y, z)

        # Exactly one rigid body per package, and it has to be the wrapper: that is the
        # prim the grab system moves and object_states.csv records. Some of these assets
        # ship their own rigid body further down, and nesting them is invalid in PhysX.
        asset_prim = stage.GetPrimAtPath(f"{box_path}/Asset")
        if asset_prim.IsValid():
            for descendant in Usd.PrimRange(asset_prim):
                if descendant.HasAPI(UsdPhysics.RigidBodyAPI):
                    descendant.RemoveAPI(UsdPhysics.RigidBodyAPI)
                if descendant.IsA(UsdGeom.Mesh):
                    # Pickable objects are dynamic; triangle-mesh collision is not
                    # supported for them. Author the approximation before play so
                    # PhysX does not replace collision shapes during initialization.
                    UsdPhysics.MeshCollisionAPI.Apply(descendant).CreateApproximationAttr().Set("convexHull")
            if not any(p.HasAPI(UsdPhysics.CollisionAPI) for p in Usd.PrimRange(asset_prim)):
                # Put fallback colliders on geometry, alongside the mesh approximation
                # above. A collider on the Asset Xform instead cooks an aggregate
                # triangle mesh and ignores its children's convexHull settings.
                for descendant in Usd.PrimRange(asset_prim):
                    if descendant.IsA(UsdGeom.Gprim):
                        UsdPhysics.CollisionAPI.Apply(descendant)
        UsdPhysics.RigidBodyAPI.Apply(prim)

        return self._measure_prim_size(prim)

    def _rest_package_base_at(self, prim, translate_op, x: float, y: float, base_z: float) -> None:
        """Shift a referenced package so the bottom of its bounding box sits at ``base_z``.

        Args:
            prim: The package wrapper prim.
            translate_op: Its translate op, already set to ``(x, y, base_z)``.
            x, y: Horizontal position, unchanged.
            base_z: World height the package's underside should rest at.
        """
        try:
            bounds = (
                UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render])
                .ComputeWorldBound(prim)
                .ComputeAlignedRange()
            )
            if bounds.IsEmpty():
                return
            measured_base = float(bounds.GetMin()[2])
            translate_op.Set(Gf.Vec3d(x, y, base_z + (base_z - measured_base)))
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not rest {prim.GetPath()} on its surface: {e}")

    def _create_package_cube(self, box_path: str, rng: random.Random, x: float, y: float, z: float) -> float:
        """Create one procedural package cube (the fallback when props are unavailable)."""
        stage = omni.usd.get_context().get_stage()
        size = rng.uniform(0.30, 0.55)
        cube = UsdGeom.Cube.Define(stage, box_path)
        cube.CreateSizeAttr(size)
        cube.CreateDisplayColorAttr().Set(
            [Gf.Vec3f(rng.uniform(0.35, 0.75), rng.uniform(0.25, 0.55), rng.uniform(0.15, 0.35))]
        )
        cube.ClearXformOpOrder()
        cube.AddTranslateOp().Set(Gf.Vec3d(x, y, z + size * 0.5))
        UsdPhysics.CollisionAPI.Apply(cube.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(cube.GetPrim())
        return size

    def _measure_prim_size(self, prim) -> float:
        """Return the largest horizontal extent of a prim's bounding box, in metres."""
        try:
            bounds = UsdGeom.BBoxCache(
                Usd.TimeCode.Default(), [UsdGeom.Tokens.default_, UsdGeom.Tokens.render]
            ).ComputeWorldBound(prim)
            box_range = bounds.ComputeAlignedRange()
            if box_range.IsEmpty():
                return 0.4
            extent = box_range.GetSize()
            return float(max(extent[0], extent[1]))
        except Exception:
            return 0.4

    def _create_arm_control_rig(self) -> None:
        """Create arm target transforms with optional, hidden-by-default debug spheres."""
        stage = omni.usd.get_context().get_stage()
        UsdGeom.Xform.Define(stage, self._arm_rig_root_path)
        colors = {"left": Gf.Vec3f(0.1, 0.55, 1.0), "right": Gf.Vec3f(1.0, 0.25, 0.15)}

        self._arm_rig_target_ops = {}
        for side, path in self._arm_rig_target_paths.items():
            target_exists = stage.GetPrimAtPath(path).IsValid()
            if self._preserve_existing_rig_calibration and target_exists:
                try:
                    existing_matrix = UsdGeom.XformCache().GetLocalToWorldTransform(stage.GetPrimAtPath(path))
                    self._manual_arm_rig_target_world_positions[side] = existing_matrix.ExtractTranslation()
                    carb.log_info(
                        f"HumanoidExample: captured existing {side} hand rig calibration at "
                        f"{self._manual_arm_rig_target_world_positions[side]}"
                    )
                except Exception:
                    pass

            target = UsdGeom.Xform.Define(stage, path)
            target.ClearXformOpOrder()
            self._arm_rig_target_ops[side] = target.AddTransformOp()

            marker = UsdGeom.Sphere.Define(stage, f"{path}/TargetMarker")
            marker.CreateRadiusAttr(0.01)  # 1 cm radius when debug markers are enabled
            marker.CreateDisplayColorAttr().Set([colors[side]])
            UsdGeom.Imageable(marker.GetPrim()).MakeInvisible()

        carb.log_info(f"HumanoidExample: created G1 arm-control rig under {self._arm_rig_root_path}")

    def _ensure_scene_lighting(self) -> None:
        """Add fill lighting, scaled to how much the environment already provides.

        The grid is an empty stage that needs everything. The warehouse ships its own
        interior lighting, so the same values would blow the exposure out; it gets a
        gentle fill only, enough to keep the robot and packages readable.
        """
        stage = omni.usd.get_context().get_stage()
        dome_intensity = 200.0 if self._environment_is_warehouse else 1200.0
        distant_intensity = 400.0 if self._environment_is_warehouse else 2500.0

        dome_path = "/World/G1_VR_DomeLight"
        if not stage.GetPrimAtPath(dome_path).IsValid():
            dome = UsdLux.DomeLight.Define(stage, dome_path)
            dome.CreateIntensityAttr().Set(dome_intensity)
            dome.CreateExposureAttr().Set(0.0)

        distant_path = "/World/G1_VR_DistantLight"
        if not stage.GetPrimAtPath(distant_path).IsValid():
            distant = UsdLux.DistantLight.Define(stage, distant_path)
            distant.CreateIntensityAttr().Set(distant_intensity)
            distant.CreateAngleAttr().Set(0.5)
            distant_xform = UsdGeom.Xformable(distant.GetPrim())
            distant_xform.ClearXformOpOrder()
            distant_xform.AddRotateXYZOp().Set(Gf.Vec3f(-45.0, 0.0, 35.0))

    async def load_world_async(self) -> None:
        """Release camera stage handles before the base class replaces the stage."""
        if self._facial_input is not None:
            self._facial_input.close()
        self._timeline_stopped = True
        self._timeline_navigation_sub = None
        self._navigation_scene.cleanup()
        self._gaze_controls.cleanup()
        self._reset_webcam_tracking(close_receiver=True)
        # BaseSample creates the new stage before invoking scene cleanup. Detach
        # first so application frames during that await cannot use the old stage.
        self._head_camera_update_sub = None
        self._head_camera_transform_op = None
        self._head_camera_mount_prim = None
        self._reset_operator_head_rotation()
        self._operator_head_visual.clear()
        await super().load_world_async()

    async def clear_async(self) -> None:
        """Detach the frame callback before asynchronous stage destruction starts."""
        if self._facial_input is not None:
            self._facial_input.close()
        self._timeline_stopped = True
        self._timeline_navigation_sub = None
        self._navigation_scene.cleanup()
        self._gaze_controls.cleanup()
        self._reset_webcam_tracking(close_receiver=True)
        self._head_camera_update_sub = None
        # Also make an already queued frame callback return before using USD or
        # physics handles. Normal loading recreates these before subscribing again.
        self._head_camera_transform_op = None
        self._head_camera_mount_prim = None
        self._reset_operator_head_rotation()
        self._operator_head_visual.clear()
        await super().clear_async()

    def setup_scene(self):
        """Set up the scene with robot and environment."""
        import carb.settings

        # A failed asset load may be retried before cleanup. Keep the original
        # app state while this example owns it, rather than capturing our own
        # Fabric-enabled state as the next restore target.
        if self._prev_physics_usd_settings is None:
            settings = carb.settings.get_settings()
            # `enable_fabric` overwrites these independently configurable outputs.
            # Read all values before publishing the snapshot or changing state.
            previous_outputs = {
                path: settings.get(path)
                for path in (
                    "/physics/updateToUsd",
                    "/physics/updateParticlesToUsd",
                    "/physics/updateVelocitiesToUsd",
                    "/physics/updateForceSensorsToUsd",
                )
            }
            self._prev_physics_sim_device, self._prev_fabric_enabled = snapshot_physics_simulation_state()
            self._prev_physics_usd_settings = previous_outputs

        # Select the configured backend/device before creating robot tensor views.
        # Both stationary and walking modes retain CPU physics. Fabric publishes
        # simulated poses directly to rendering without rewriting USD each step;
        # controllers, contacts, and the mounted camera read live physics tensors.
        # Enable it before loading simulation assets, as required by the SDK.
        SimulationManager.set_backend(self._world_settings["backend"])
        SimulationManager.set_physics_sim_device(self._world_settings["device"])
        SimulationManager.enable_fabric(True)
        SimulationManager.get_available_physics_engines(verbose=True)

        self._create_environment()
        self._ensure_scene_lighting()

        # Friction the walking policy can push against.
        self._apply_ground_material(static_friction=1.0, dynamic_friction=1.0, restitution=0.0)
        self._create_work_surfaces()  # before the packages: they measure its top height
        self._create_sample_boxes()
        # Nonphysical highlight shells and permanent bindings must exist before
        # physics builds tensor views. Runtime highlighting changes only shader
        # inputs outside rigid-body subtrees; binding edits can reset live props.
        self._material_highlights.prepare(
            omni.usd.get_context().get_stage(),
            self._spawned_sample_box_paths,
        )

        # Physical walking uses the packaged GR00T balance/walk actors for legs
        # and waist. The teleoperator independently owns the dexterous arms and
        # hands; this profile also compensates their measured model gravity.
        spawn_position = [self._robot_spawn_xy[0], self._robot_spawn_xy[1], self._g1_spawn_position[2]]
        self.g1 = G1TeleopRobot(
            prim_path=self._g1_prim_path,
            position=spawn_position,
            hand_variant=self._g1_hand_variant,
            locomotion=self._g1_locomotion,
            physical_locomotion=self._gesture_locomotion_enabled,
            arm_gravity_compensation=self._direct_walking_enabled and self._gesture_locomotion_enabled,
        )
        self._prepare_physical_grasping()
        self._create_arm_control_rig()
        self._create_head_camera()
        self._create_xr_anchor()
        if self._gaze_walking_enabled:
            self._gaze_controls.create(omni.usd.get_context().get_stage())
        if self._gesture_locomotion_enabled and self._pointing_navigation_enabled:
            self._navigation_scene.create(omni.usd.get_context().get_stage())

    async def setup_post_load(self):
        """Start a session and subscribe input, timeline, camera, and physics callbacks.

        Physics initialization is deferred until a callback sees valid tensor
        views. Flush any preceding session before replacing its recording buffers.
        """
        self._unsubscribe_keyboard()
        self._reset_teleoperation_state()
        self._appwindow = omni.appwindow.get_default_app_window()
        self._input = carb.input.acquire_input_interface()
        self._keyboard = self._appwindow.get_keyboard()
        self._gamepad = self._appwindow.get_gamepad(0)
        self._sub_keyboard = self._input.subscribe_to_keyboard_events(self._keyboard, self._sub_keyboard_event)
        try:
            from omni.kit.xr.core import XRCore

            self._xr_core = XRCore.get_singleton()
        except Exception as e:
            self._xr_core = None
            carb.log_warn(f"HumanoidExample: XRCore unavailable for VR controller input: {e}")
        self._sync_controller_xr_tools()
        if self._facial_input is not None:
            self._facial_input.start()
        # Quest Pro eye-gaze tracker (optional). Imported lazily so a failure here can
        # never break example registration; gaze.csv falls back to HMD-forward gaze.
        self._eye_gaze_tracker = None
        if self._eye_gaze_enabled and self._xr_core is not None:
            try:
                from .eye_gaze_tracker import EyeGazeTracker

                self._eye_gaze_tracker = EyeGazeTracker(
                    self._xr_core, draw_ray=self._eye_gaze_ray_visual_enabled, highlights=self._material_highlights
                )
            except Exception as e:
                carb.log_warn(f"HumanoidExample: Quest Pro eye-gaze tracker unavailable: {e}")
        self._xr_input_status_logged = False
        self._locomotion_input_logged = False
        self._locomotion_brake = False
        self._keyboard_brake = False
        self._xr_calibration_samples = []
        self._xr_calibrated = False
        self._xr_calibration_head_offset = None
        self._xr_head_device_handle = None
        self._xr_last_head_pose = None
        self._xr_head_pose_age = 0
        self._reset_operator_head_rotation()
        self._xr_convention = None
        self._xr_convention_index = 0
        self._xr_convention_errors = {}
        self._xr_convention_pending = None
        self._xr_diagnostic_countdown = 400
        self._xr_diagnostic_done = False
        self._xr_recenter_button_down = False
        self._drop_button_down = False
        self._grab_time = 0.0
        self._grab_miss_report_time = {}
        self._hand_tracking_status_logged = False
        self._g1_arm_dofs_configured = False
        self._grabbed_objects_by_side = {}
        self._controller_arm_neutral_positions = {}
        self._smoothed_arm_rig_targets = {}
        self._active_g1_hand_target_matrices = {}
        self._hand_link_prims = {}
        self._smoothed_finger_curls = {}
        self._latest_finger_curls = {}
        self._finger_curl_source = {}
        self._finger_tracking_status_logged = False
        self._reset_headset_gait_state()
        # Flush any session left open by an unclean teardown (e.g. a reload that
        # skipped the scene clear) so its buffered rows are saved, not discarded.
        self._save_behavioral_data()
        self._behavioral_data_records = []
        self._behavioral_data_step_counter = 0
        self._behavioral_dof_names = []
        self._last_headset_raw_position = None
        self._last_headset_pose_matrix = None
        self._hand_tracking_records = []
        self._gaze_records = []
        self._object_state_records = []
        self._object_state_prev_positions = {}
        self._behavioral_frame_records = []
        self._behavioral_frame_camera = None
        self._physics_step_error_logged = set()
        self._xr_anchor_configured = False  # re-apply anchor settings on every load
        self._xr_camera_states_logged = set()  # re-report camera state each load
        self._head_camera_last_base = None
        self._head_camera_last_yaw = None
        self._camera_filtered_base = None
        self._camera_filtered_yaw = None
        self._start_behavioral_session()

        torch = import_module("torch")
        device = self._world_settings["device"]
        self._base_command = torch.zeros(3, device=device)
        self._keyboard_command = torch.zeros(3, device=device)
        self._controller_command = torch.zeros(3, device=device)
        self._physics_ready = False
        self._timeline_stopped = True
        self._set_active_head_camera()
        self._timeline_navigation_sub = (
            import_module("omni.timeline")
            .get_timeline_interface()
            .get_timeline_event_stream()
            .create_subscription_to_pop(self._on_navigation_timeline_event, name="G1 navigation lifecycle")
        )
        # Keep the XR view attached between physics steps and while paused. The
        # camera callback does not read or modify eye-gaze devices or their settings.
        self._head_camera_update_sub = (
            omni.kit.app.get_app()
            .get_update_event_stream()
            .create_subscription_to_pop(self._on_robot_camera_update, name="G1 robot-mounted camera")
        )

        # Register physics callback using SimulationManager
        if self._physics_callback_id is None:
            self._physics_callback_id = SimulationManager.register_callback(
                self.on_physics_step, IsaacEvents.POST_PHYSICS_STEP
            )
        if os.environ.get("G1_DELIVERY_CHALLENGE") == "1":
            try:
                from .warehouse_delivery import enable_delivery

                enable_delivery(self)
            except Exception as error:
                carb.log_warn(f"Warehouse delivery could not start: {error}")

    def delivery_challenge_status(self) -> dict:
        """Return the optional delivery round without polling new sensor data."""
        delivery = getattr(self, "_delivery_challenge", None)
        return delivery.status() if delivery is not None else {"enabled": False, "available": False, "phase": "off"}

    async def setup_pre_reset(self):
        """Release constraints and clear episode faults before physics is rebuilt."""
        self._timeline_stopped = True
        if getattr(self, "_delivery_challenge", None) is not None:
            self._delivery_challenge.reset()
        # Remove live constraints before physics destroys their body handles.
        self._reset_teleoperation_state()
        # Explicit Reset starts a new attempt. A repeated failure must be logged
        # again rather than hidden by the previous episode's warning deduplication.
        self._physics_step_error_logged.clear()
        if self._eye_gaze_tracker is not None:
            self._eye_gaze_tracker.cleanup()
        self._physics_ready = False

    async def setup_post_reset(self):
        """Keep the initialization performed during the base reset's first Play.

        ``BaseSample.reset_async`` already awaits an application update after
        Play. Our physics callback can initialize the new episode during that
        update. Invalidating it here would reset joints, arm targets and tracking
        a second time on the following tick. ``setup_pre_reset`` and the Stop
        event invalidate the old episode before Play; leave their state intact
        if the first physics callback has not arrived yet.
        """

    async def setup_post_clear(self):
        """Detach callbacks, finalize recording, and restore owned application settings.

        This also runs after stage replacement, so cleanup helpers must tolerate
        invalid native handles and an already closed recording session.
        """
        if getattr(self, "_delivery_challenge", None) is not None:
            self._delivery_challenge.close()
        if self._facial_input is not None:
            self._facial_input.close()
        self._restore_controller_xr_tools()
        self._restore_robot_head_xr_orientation()
        self._timeline_navigation_sub = None
        self._timeline_stopped = True
        self._navigation_scene.cleanup()
        self._gaze_controls.cleanup()
        self._head_camera_update_sub = None
        self._reset_teleoperation_state()
        self._operator_head_visual.clear()
        # Deregister physics callback
        if self._physics_callback_id is not None:
            try:
                SimulationManager.deregister_callback(self._physics_callback_id)
            except Exception as e:
                carb.log_warn(f"Could not deregister callback {self._physics_callback_id}: {e}")
            self._physics_callback_id = None

        self._event_timer_callback = None
        self._unsubscribe_keyboard()
        self._save_behavioral_data()
        if self._eye_gaze_tracker is not None:
            self._eye_gaze_tracker.cleanup()
            self._eye_gaze_tracker = None
        self.g1 = None
        self._physics_ready = False
        self._head_camera_transform_op = None  # handles die with the stage; never reuse them
        self._head_camera_mount_body_path = None
        self._head_camera_mount_local = None
        self._xr_anchor_op = None
        self._restore_physics_simulation_state()

    def enable_webcam_tracking(self, port: int = 8765) -> dict:
        """Enable optional loopback landmarks; binding waits for the next physics tick.

        Retained for future fallback experiments. The standard webcam launcher
        is display-only and sends no landmarks. A deliberately started sender
        and paired Quest/webcam calibration are also required for robot input.

        Args:
            port: Local UDP port for the explicitly enabled landmark receiver.

        Returns:
            Current receiver and calibration status; enabling alone is not calibration.

        Raises:
            ValueError: If the port is not an integer in the supported UDP range.
        """
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Webcam port must be an integer from 1 to 65535")
        self._reset_webcam_tracking(close_receiver=True)
        self._webcam_port = port
        self._webcam_enabled = True
        return self.webcam_tracking_status()

    def disable_webcam_tracking(self) -> dict:
        """Close the local receiver and discard its calibration and cached targets.

        Returns:
            Current status after webcam fallback has been disabled.
        """
        self._webcam_enabled = False
        self._reset_webcam_tracking(close_receiver=True)
        return self.webcam_tracking_status()

    def request_webcam_calibration(self) -> None:
        """Request calibration from a fresh webcam frame and both valid Quest palms.

        The request is asynchronous: the physics callback performs the pairing
        before its wall-clock deadline. Disabled webcam input ignores the request.
        """
        if self._webcam_enabled:
            self._invalidate_webcam_calibration("Waiting for both optical Quest hands and a fresh webcam pose")
            self._webcam_calibration_pending = True
            self._webcam_calibration_deadline_ns = time.perf_counter_ns() + 10_000_000_000

    def _invalidate_webcam_calibration(self, reason: str | None = None) -> None:
        """Remove webcam authority without changing head, gaze, or Quest mapping."""
        self._webcam_calibration.clear()
        self._webcam_calibration_pending = False
        self._webcam_calibration_deadline_ns = None
        self._webcam_calibration_error = reason
        self._webcam_arm_targets.clear()
        self._webcam_wrist_hold_rotations.clear()

    def _reset_webcam_tracking(self, *, close_receiver: bool = False) -> None:
        """Discard alignment and stage-bound link handles across reload/reset."""
        self._invalidate_webcam_calibration()
        self._webcam_frame = None
        self._webcam_sender_session = None
        self._webcam_last_request = 0
        self._webcam_handover_targets.clear()
        self._webcam_robot_links.clear()
        self._webcam_robot_arm_lengths.clear()
        if close_receiver and self._webcam_receiver is not None:
            self._webcam_receiver.close()
            self._webcam_receiver = None
        self._webcam_receiver_error = None

    def webcam_tracking_status(self) -> dict:
        """Describe reception, calibration, confidence, and selected input sources.

        Returns:
            A status snapshot containing capture age in seconds, calibration
            state, source labels, and measured robot arm lengths in metres.
        """
        frame = self._webcam_frame
        age = frame.age_s() if frame is not None else None
        receiver = self._webcam_receiver
        return {
            "enabled": self._webcam_enabled,
            "port": self._webcam_port,
            "listening": receiver is not None and receiver.is_open and self._webcam_receiver_error is None,
            "frame_age_s": age,
            "fresh": age is not None and 0.0 <= age <= 0.25,
            "sender_session": self._webcam_sender_session,
            "calibrated": self._webcam_calibration.is_calibrated,
            "calibration_pending": self._webcam_calibration_pending,
            "calibration_error": self._webcam_calibration_error,
            "receiver_error": self._webcam_receiver_error or (receiver.last_error if receiver is not None else None),
            "arm_confidence": {side: target.confidence for side, target in self._webcam_arm_targets.items()},
            "hand_confidence": dict(frame.hand_confidence) if frame is not None else {},
            "arm_sources": dict(self._arm_input_sources),
            "finger_sources": dict(self._finger_curl_source),
            "robot_arm_lengths_m": dict(self._webcam_robot_arm_lengths),
        }

    def _poll_webcam_tracking(self) -> None:
        """Bounded, nonblocking receive once per control tick; inference is external."""
        self._webcam_arm_targets.clear()
        if not self._webcam_enabled or self._webcam_receiver_error is not None:
            self._webcam_frame = None
            return
        try:
            now = time.perf_counter_ns()
            if self._webcam_calibration_pending and now > self._webcam_calibration_deadline_ns:
                self._invalidate_webcam_calibration("Calibration request expired after 10 seconds; press C again")
            if self._webcam_receiver is None:
                self._webcam_receiver = WebcamReceiver(port=self._webcam_port)
            frame = self._webcam_receiver.poll(now_ns=now)
            self._webcam_frame = frame
            if frame is None:
                return
            if frame.sender_session != self._webcam_sender_session:
                restarted = self._webcam_sender_session is not None
                pending = self._webcam_calibration_pending and not restarted
                deadline = self._webcam_calibration_deadline_ns if pending else None
                self._invalidate_webcam_calibration("Press C to align the webcam with both optical Quest hands")
                self._webcam_calibration_pending = pending
                self._webcam_calibration_deadline_ns = deadline
                self._webcam_sender_session = frame.sender_session
                self._webcam_last_request = self._webcam_request_counters.get(frame.sender_session, 0)
            if frame.calibration_request > self._webcam_last_request:
                self.request_webcam_calibration()
                self._webcam_last_request = frame.calibration_request
                self._webcam_request_counters[frame.sender_session] = frame.calibration_request
                if len(self._webcam_request_counters) > 32:
                    self._webcam_request_counters.pop(next(iter(self._webcam_request_counters)))
            if self._webcam_calibration_pending and 0.0 <= frame.age_s(now) <= 0.1:
                base = self._get_g1_base_pose_for_arms()
                if base is not None:
                    base_position, yaw = base
                    paired = {}
                    for side in ("left", "right"):
                        device = self._get_xr_input_device(f"/user/hand/{side}")
                        optical = self._get_optical_arm_pose(side, device)
                        if optical is not None:
                            target = self._compute_arm_target_body_position(side, optical, base_position, yaw)
                            paired[side] = tuple(float(value) for value in target)
                    try:
                        self._webcam_calibration.calibrate(
                            frame, paired, robot_arm_lengths=self._get_webcam_robot_arm_lengths(), now_ns=now
                        )
                    except ValueError as error:
                        self._webcam_calibration_error = str(error)
                    else:
                        self._webcam_calibration_pending = False
                        self._webcam_calibration_deadline_ns = None
                        self._webcam_calibration_error = None
                        carb.log_info("HumanoidExample: webcam alignment ready; Quest remains the primary hand source")
            self._webcam_arm_targets = self._webcam_calibration.map(frame, now_ns=now)
        except (AttributeError, IndexError, OSError, RuntimeError, TypeError, ValueError) as error:
            # Camera/bind failure must not interrupt the existing teleoperation.
            self._webcam_receiver_error = str(error)
            self._webcam_frame = None
            self._invalidate_webcam_calibration(str(error))
            if self._webcam_receiver is not None:
                self._webcam_receiver.close()
                self._webcam_receiver = None
            carb.log_warn(f"HumanoidExample: webcam input unavailable; Quest input retained: {error}")

    def _get_webcam_robot_link(self, side: str, role: str):
        """Return a cached (articulation link index, live rigid prim) pair."""
        key = (side, role)
        if key not in self._webcam_robot_links:
            result = None
            try:
                from isaacsim.core.experimental.prims import RigidPrim

                names = [str(name) for name in self.g1.robot.link_names]
                candidates = {
                    "shoulder": (
                        f"{side}_shoulder_roll_link",
                        f"{side}_shoulder_pitch_link",
                        f"{side}_shoulder_yaw_link",
                    ),
                    "elbow": (f"{side}_elbow_link",),
                    "wrist": (f"{side}_wrist_yaw_link",),
                }[role]
                for name in candidates:
                    if name in names:
                        index = names.index(name)
                        prim = RigidPrim(paths=str(self.g1.robot.link_paths[0][index]))
                        prim.get_world_poses()
                        result = (index, prim)
                        break
            except (AttributeError, ImportError, IndexError, RuntimeError, TypeError):
                pass
            self._webcam_robot_links[key] = result
        return self._webcam_robot_links[key]

    def _get_webcam_robot_arm_lengths(self) -> dict[str, float]:
        """Measure link-to-link arm span; use 0.37 m when unavailable, never pelvis reach."""
        if not self._webcam_robot_arm_lengths:
            for side in ("left", "right"):
                span = 0.37  # approximate G1 shoulder-to-wrist chain, not human room scale
                try:
                    points = []
                    for role in ("shoulder", "elbow", "wrist"):
                        entry = self._get_webcam_robot_link(side, role)
                        if entry is None:
                            break
                        value = self._first_pose_value(entry[1].get_world_poses()[0])
                        points.append(Gf.Vec3d(*[float(axis) for axis in value[:3]]))
                    if len(points) == 3:
                        measured = (points[1] - points[0]).GetLength() + (points[2] - points[1]).GetLength()
                        if math.isfinite(measured) and 0.2 <= measured <= 0.7:
                            span = measured
                except (AttributeError, IndexError, RuntimeError, TypeError, ValueError):
                    pass
                self._webcam_robot_arm_lengths[side] = span
        return dict(self._webcam_robot_arm_lengths)

    def _webcam_input_is_fresh(self) -> bool:
        """Require current calibration and capture age, even between explicit polls."""
        frame = self._webcam_frame
        return bool(
            self._webcam_enabled
            and frame is not None
            and self._webcam_calibration.is_calibrated
            and frame.sender_session == self._webcam_calibration.sender_session
            and 0.0 <= frame.age_s() <= 0.25
        )

    def _get_webcam_arm_target(self, side: str):
        """Return the side's calibrated target only while its sender remains fresh.

        Args:
            side: ``"left"`` or ``"right"``.

        Returns:
            The cached body-frame arm target, or None when missing, stale, or uncalibrated.
        """
        return self._webcam_arm_targets.get(side) if self._webcam_input_is_fresh() else None

    def _get_webcam_finger_curls(self, side: str) -> dict[str, float] | None:
        """Use optional detailed hand landmarks; body wrists cannot estimate fingers."""
        if not self._webcam_input_is_fresh():
            return None
        frame = self._webcam_frame
        landmarks = frame.hand_world.get(side)
        if landmarks is None or frame.hand_confidence.get(side, 0.0) < 0.8:
            return None
        try:
            device = _WebcamHandDevice(landmarks)
        except ValueError:
            return None
        return self._get_hand_tracking_finger_curls(device)

    def _limit_webcam_handover_target(self, side: str, target: Gf.Vec3d, source: str, previous_source: str | None):
        """Slew webcam motion and the return to Quest from the last commanded palm."""
        if source != "webcam_body" and previous_source != "webcam_body" and side not in self._webcam_handover_targets:
            return target
        previous = self._webcam_handover_targets.get(side, self._smoothed_arm_rig_targets.get(side))
        if previous is None:
            base = self._get_g1_base_pose_for_arms()
            prim = self._get_hand_link_prim(side)
            if base is None or prim is None:
                return None
            value = self._first_pose_value(prim.get_world_poses()[0])
            world = Gf.Vec3d(*[float(axis) for axis in value[:3]])
            world += self._palm_offset_world(side, world)
            previous = self._stage_vector_to_g1_body(world - base[0], base[1])
        delta = target - previous
        distance = delta.GetLength()
        limit = self._webcam_handover_speed * min(max(self._teleop_input_dt, 0.0), 0.05)
        result = previous + delta * (min(1.0, limit / distance) if distance > 1e-9 else 0.0)
        self._webcam_handover_targets[side] = Gf.Vec3d(result)
        if source != "webcam_body" and distance <= limit:
            self._webcam_handover_targets.pop(side, None)
        return result

    def _get_webcam_wrist_hold_rotation(self, side: str):
        """Hold measured wrist orientation when body-only tracking supplies position."""
        if side not in self._webcam_wrist_hold_rotations:
            prim = self._get_hand_link_prim(side)
            if prim is not None:
                value = self._first_pose_value(prim.get_world_poses()[1])
                self._webcam_wrist_hold_rotations[side] = Gf.Matrix4d().SetRotate(
                    Gf.Quatd(float(value[0]), Gf.Vec3d(*[float(axis) for axis in value[1:4]]))
                )
        return self._webcam_wrist_hold_rotations.get(side)

    def on_physics_step(self, dt: float, context: object) -> None:
        """Process completed physics state and prepare targets for the next solve.

        Hand input is shared only within this callback and discarded even when
        initialization, validation, or a subsystem raises or returns early.

        Args:
            dt: Simulation timestep in seconds, independent of render/wall time.
            context: Context supplied by the post-physics event dispatcher.
        """
        # XR input is published once per application update. Navigation, fingers,
        # and both arm tasks can share it during this synchronous callback, but
        # must never reuse its validity flags or landmarks on a later callback.
        self._teleop_step_hand_samples = {"devices": {}, "samples": {}}
        try:
            self._advance_physics_step(dt, context)
        finally:
            self._teleop_step_hand_samples = None

    def _advance_physics_step(self, dt: float, context: object) -> None:
        """Initialize a valid episode or update control and recording in dependency order.

        Health guards precede commands. Locomotion writes body targets, fingers
        supply this step's grasp evidence, and arms replace their owned targets.
        Physical walking then writes explicit body efforts once using those
        final targets. Camera, gaze, and recording consume the completed state.
        Locomotion/motor faults latch and pause; optional subsystem errors are
        contained so other updates can continue.

        Args:
            dt: Delta time for the physics step.
            context: Physics step context.
        """
        if not self.g1:
            return
        if not math.isfinite(dt) or dt <= 0.0:
            return
        if self._articulation_health_fault is not None:
            self._pause_faulted_articulation()
            return

        # Invalidate without reading dead tensors. Initialization waits for a
        # later callback with valid views; Stop/Play can recreate them asynchronously.
        if not self.g1.robot.is_physics_tensor_entity_valid():
            self._physics_ready = False
            self._timeline_stopped = True
            self.g1.invalidate_physics_state()
            return

        if self._physics_ready:
            # A finite but exploded articulation can otherwise keep producing IK,
            # camera, and recording updates without throwing a Python exception.
            if not self._check_articulation_health():
                return
            if not self._check_gesture_balance():
                return
            # Robot is initialized: advance the base and hold the posture, then let the
            # teleoperation layer below override the arm and finger DOFs it owns.
            self._last_physics_dt = float(dt)
            self._update_teleop_input_clock(float(dt))
            self._poll_webcam_tracking()
            self._grab_time += float(dt)
            self._update_controller_command(dt)
            if self._articulation_health_fault is not None:
                return
            target_command = self._keyboard_command + self._controller_command
            if self._locomotion_brake:
                # Translation only; the yaw the operator asked for survives so they can
                # still turn on the spot while braked.
                target_command[0] = target_command[0] * 0.0
                target_command[1] = target_command[1] * 0.0
            # Asymmetric on purpose: reverse is capped lower than forward.
            target_command[0] = target_command[0].clamp(-self._max_backward_speed, self._max_forward_speed)
            target_command[1] = target_command[1].clamp(-self._max_lateral_speed, self._max_lateral_speed)
            target_command[2] = target_command[2].clamp(-self._max_yaw_speed, self._max_yaw_speed)
            if not self._check_gesture_motion(dt, target_command):
                return
            self._smooth_base_command(target_command, dt)
            try:
                # Supervise the operator's request above, never the braking
                # correction. Otherwise correction would reset the zero-intent
                # drift timer and conceal a controller that still cannot stop.
                actor_command = self._walking_stop_command(dt, target_command)
                if getattr(self.g1, "uses_explicit_body_efforts", False):
                    # Arm IK below replaces these targets before simulation. Write
                    # the complete body torque buffer once, after the arm update.
                    self.g1.forward(dt, actor_command, defer_body_efforts=True)
                else:
                    self.g1.forward(dt, actor_command)
            except Exception as error:
                self._articulation_health_fault = f"locomotion controller failed: {error}"
                self._log_physics_step_error("locomotion controller", error)
                self._pause_faulted_articulation()
                return
            # Stage edits (undo, prim deletion, clears) can invalidate prims any of
            # these subsystems hold handles to; isolate each one so a single failure
            # cannot abort the step and silently stop behavioral data collection.
            # Grab decisions consume this tick's finger sample, never the previous one.
            try:
                self._update_g1_fingers()
            except Exception as e:
                if self._grasp_mode == "physical" and self._contact_health == "ok":  # A read alone is insufficient.
                    self._contact_health = "finger_update_error"  # Discard stale support from a failed hand update.
                self._log_physics_step_error("finger teleoperation", e)
            try:
                self._update_g1_arms_from_hand_tracking()
            except Exception as e:
                self._log_physics_step_error("arm teleoperation", e)
                for side in ("left", "right"):
                    self._deactivate_hand(side)
            if getattr(self.g1, "uses_explicit_body_efforts", False):
                try:
                    # IK has now written this tick's arm targets. Replace the body
                    # torque buffer so the policy and tracked arms share one PD step.
                    self.g1.apply_body_efforts()
                except Exception as error:
                    self._articulation_health_fault = f"body motor controller failed: {error}"
                    self._log_physics_step_error("body motor controller", error)
                    self._pause_faulted_articulation()
                    return
            try:
                self._update_head_camera_view(dt=dt)
            except Exception as e:
                self._log_physics_step_error("head camera update", e)
            if self._eye_gaze_tracker is not None:
                try:
                    self._eye_gaze_tracker.update(dt)
                except Exception as e:
                    self._log_physics_step_error("eye gaze update", e)
            try:
                self._collect_all_behavioral_data()
            except Exception as e:
                self._log_physics_step_error("behavioral data collection", e)
        else:
            # First physics step after play - initialize the robot
            self._reset_teleoperation_state()
            try:
                self.g1.initialize()  # This already sets default state internally
                if not self.g1._initialized:
                    return
                self.g1.post_reset()
                self._update_recorded_locomotion_mode()
                self._configure_g1_arm_dofs()
                self._physics_ready = True
                self._timeline_stopped = False
                self._update_head_camera_view(force=True, dt=dt)
            except Exception as error:
                self._physics_ready = False
                self._articulation_health_fault = f"robot initialization failed: {error}"
                self._log_physics_step_error("robot initialization", error)
                self._pause_faulted_articulation()
                return

    def _on_navigation_timeline_event(self, event: object) -> None:
        """Disarm on Pause/Stop and discard native handles before the next Play.

        Stop destroys physics views, whereas Pause keeps them. A held pointing
        gesture never survives either transition. Existing health faults remain
        latched until the example is explicitly reset or reloaded.
        """
        events = import_module("omni.timeline").TimelineEventType
        if event.type not in (int(events.STOP), int(events.PAUSE)):
            return
        self._reset_gesture_locomotion(
            reason="timeline_pause" if event.type == int(events.PAUSE) else "timeline_stop"
        )
        if event.type == int(events.PAUSE):
            return
        self._timeline_stopped = True
        self._physics_ready = False
        self._head_camera_mount_prim = None
        self._xr_last_head_pose = None
        self._xr_head_pose_age = 0
        if self.g1 is not None:
            self.g1.invalidate_physics_state()
        if self._contact_reader is not None:
            self._contact_reader.invalidate()
        for mapping in (self._hand_link_prims, self._grasp_link_prims, self._object_rigid_prims):
            mapping.clear()
        self._object_state_pose_batch = None

    def _pause_faulted_articulation(self) -> None:
        """Pause invalid physics; pressing Play alone must not bypass the latch."""
        if self._gaze_walking_enabled:
            for command in (self._base_command, self._controller_command, self._keyboard_command):
                if command is not None:
                    command[:] = 0.0
            try:
                self._gaze_controls.update({"state": "fault"}, eye_valid=False)
            except Exception as error:
                self._log_physics_step_error("gaze fault display", error)
        try:
            timeline = import_module("omni.timeline").get_timeline_interface()
            if timeline.is_playing():
                timeline.pause()
        except Exception as error:
            self._log_physics_step_error("articulation fault pause", error)

    def _check_articulation_health(self) -> bool:
        """Latch a solver-state failure before using the completed physics step."""
        try:
            if self._articulation_health_limits is None:
                lower, upper = self.g1.robot.get_dof_limits()
                lower = self._first_pose_value(lower)
                upper = self._first_pose_value(upper)
                self._articulation_health_limits = list(zip(lower, upper))
                self._articulation_health_names = [str(name) for name in self.g1.robot.dof_names]
            reason = find_articulation_fault(
                self._articulation_health_names,
                self._first_pose_value(self.g1.robot.get_dof_positions()),
                self._first_pose_value(self.g1.robot.get_dof_velocities()),
                self._articulation_health_limits,
            )
        except Exception as error:
            reason = f"could not read articulation state: {type(error).__name__}: {error}"
        if reason is None:
            return True
        self._articulation_health_fault = reason
        self._log_physics_step_error(
            "articulation state",
            RuntimeError(
                f"{reason}. Simulation paused. Use this example's Reset or Load to rebuild the scene before continuing. "
                "Timeline Stop/Play does not clear this fault."
            ),
        )
        self._pause_faulted_articulation()
        return False

    def _check_gesture_balance(self) -> bool:
        """Pause a fallen walking robot before issuing further actuator targets.

        These conservative bounds apply to this flat-floor scene, not a general
        terrain controller. Joint-limit checks alone cannot detect an intact
        articulation falling over. Reset deliberately requires the scene reset;
        this guard never moves the pelvis or pretends to recover balance.
        """
        if not self._gesture_locomotion_enabled:
            return True
        try:
            import numpy as np

            positions, orientations = self.g1.robot.get_world_poses()
            position = np.asarray(self._first_pose_value(positions), dtype=float)
            quaternion = np.asarray(self._first_pose_value(orientations), dtype=float)
            if position.shape != (3,) or quaternion.shape != (4,):
                raise ValueError("unexpected root pose dimensions")
            if not np.all(np.isfinite(position)) or not np.all(np.isfinite(quaternion)):
                raise ValueError("nonfinite root pose")
            norm = float(np.linalg.norm(quaternion))
            if norm < 1e-6:
                raise ValueError("zero root quaternion")
            _, qx, qy, _ = quaternion / norm  # PhysX quaternions are w,x,y,z.
            up_dot = 1.0 - 2.0 * (qx * qx + qy * qy)
            if position[2] >= 0.45 and up_dot >= math.cos(math.radians(45.0)):
                return True
            reason = f"walking balance lost (pelvis height {position[2]:.3f} m, upright dot {up_dot:.3f})"
        except Exception as error:
            reason = f"could not validate walking balance: {type(error).__name__}: {error}"
        self._articulation_health_fault = reason
        self._reset_gesture_locomotion(reason="articulation_fault")
        self._log_physics_step_error("walking balance", RuntimeError(reason + ". Use Reset to rebuild the scene."))
        self._pause_faulted_articulation()
        return False

    def _read_walking_support_pose(self) -> tuple[float, float, float]:
        """Read the world foot centroid and mean sole heading without USD edits.

        The native read-only view wraps existing ankle bodies. Unlike creating a
        high-level rigid wrapper during playback, it cannot author rigid-body or
        transform state. Cache only the view, never its measured pose. Its native
        simulation identity and Pause/Stop/Reset invalidation bind it to an episode.
        """
        try:
            simulation = SimulationManager.get_physics_simulation_view()
            if simulation is None or not simulation.is_valid:
                raise RuntimeError("Walking foot support requires a valid physics simulation view")
            paths = tuple(f"{self._g1_prim_path}/{side}_ankle_roll_link" for side in ("left", "right"))
            batch = self._walking_support_pose_batch
            if batch is None or batch["simulation"] is not simulation or batch["paths"] != paths:
                self._walking_support_samples = None
                if batch is not None:
                    self._walking_support_anchor = None  # Different physics generation or robot.
                view = simulation.create_rigid_body_view(list(paths))
                order = tuple(str(path) for path in view.prim_paths)
                if len(order) != 2 or set(order) != set(paths):
                    raise RuntimeError("Walking foot view does not contain the two existing ankle bodies")
                batch = {"simulation": simulation, "paths": paths, "view": view, "order": order}
                self._walking_support_pose_batch = batch
            rows = batch["view"].get_transforms().numpy()
            if rows.shape != (2, 7):
                raise RuntimeError("Invalid walking foot pose dimensions")
            positions = {}
            directions = []
            for path, row in zip(batch["order"], rows):
                values = tuple(float(value) for value in row)
                norm_squared = sum(v * v for v in values[3:])
                if (
                    not all(math.isfinite(value) for value in values)
                    or not math.isfinite(norm_squared)
                    or norm_squared < 1e-12
                ):
                    raise RuntimeError("Invalid walking foot pose values")
                positions[path] = values[:3]
                norm = math.sqrt(norm_squared)
                qx, qy, qz, qw = (v / norm for v in values[3:])  # Native transforms use XYZW.
                fx, fy = 1.0 - 2.0 * (qy * qy + qz * qz), 2.0 * (qx * qy + qw * qz)
                length = math.hypot(fx, fy)
                if length < 1e-6:
                    raise RuntimeError("Walking sole has no horizontal forward direction")
                directions.append((fx / length, fy / length))
            left, right = (positions[path] for path in paths)
            fx, fy = (sum(direction[axis] for direction in directions) for axis in (0, 1))
            if math.hypot(fx, fy) < 1e-6:
                raise RuntimeError("Walking sole headings oppose each other")
            # A staggered stance changes the ankle-to-ankle line, not sole yaw.
            return (left[0] + right[0]) * 0.5, (left[1] + right[1]) * 0.5, math.atan2(fy, fx)
        except Exception:
            self._walking_support_pose_batch = None
            self._walking_support_samples = None
            raise

    def _update_walking_support_motion(self, elapsed: float) -> tuple[float, float, float, float] | None:
        """Measure support travel over exactly the latest 0.4 s of zero command.

        Store world positions and unwrapped mean sole heading, interpolating the
        oldest endpoint for variable physics timesteps. A single advancing foot
        contributes half its travel to the centroid, without inventing a turn.
        Preserve the end-of-braking anchor through settling and hand-input changes.
        Excursions add evidence to speed-based residual-motion classification;
        they are not hard displacement bounds for slow or intermittent movement.
        """
        from collections import deque

        pose = self._read_walking_support_pose()
        samples = self._walking_support_samples
        if samples is None or (samples and elapsed <= samples[-1][0]):
            if samples:
                self._walking_support_anchor = None
            samples = self._walking_support_samples = deque()
        heading = pose[2]
        if samples:
            previous = samples[-1][3]
            heading = previous + math.atan2(math.sin(heading - previous), math.cos(heading - previous))
        elif self._walking_support_anchor is not None:
            previous = self._walking_support_anchor[2]
            heading = previous + math.atan2(math.sin(heading - previous), math.cos(heading - previous))
        samples.append((elapsed, pose[0], pose[1], heading))
        if self._walking_support_anchor is None and elapsed >= 1.5 - 1e-9:
            self._walking_support_anchor = (pose[0], pose[1], heading)
        cutoff = elapsed - 0.4
        while len(samples) > 1 and samples[1][0] <= cutoff:
            samples.popleft()
        if len(samples) < 2 or samples[0][0] > cutoff + 1e-9:
            return None
        first, second = samples[0], samples[1]
        fraction = max(0.0, (cutoff - first[0]) / (second[0] - first[0]))
        boundary = (cutoff, *(first[i] + fraction * (second[i] - first[i]) for i in (1, 2, 3)))
        samples[0] = boundary
        current = samples[-1]
        anchor = self._walking_support_anchor
        return (
            math.hypot(current[1] - boundary[1], current[2] - boundary[2]) / 0.4,
            abs(current[3] - boundary[3]) / 0.4,
            math.hypot(current[1] - anchor[0], current[2] - anchor[1]) if anchor is not None else 0.0,
            abs(current[3] - anchor[2]) if anchor is not None else 0.0,
        )

    def _check_gesture_motion(self, dt: float, command) -> bool:
        """Pause sustained unintended walking, even when the robot stays upright.

        Zeroing a learned controller's input does not guarantee that it stops.
        After 1.5 s of braking, require both continuous excessive speed for
        0.4 s and net travel above the same limits over that window.
        Time-weighted XY vectors and signed yaw distinguish persistent drift
        from reversing sway. Residual walking also requires measured foot-support
        travel: a pelvis can shift while both feet remain planted during reaching.
        Corrective stance steps are permitted before support excursions exceed
        0.15 m or 0.35 rad. These minimum excursions are not hard travel bounds:
        slow/intermittent drift can remain below the speed/dwell prerequisites.
        No grasp/input-source state disables this check. The
        separate fast-runaway guard still observes instantaneous magnitudes.
        Bounds follow the selected flat-floor profile and do not move the root.
        """
        if not self._gesture_locomotion_enabled:
            return True
        if not math.isfinite(dt) or dt <= 0.0:
            # An interrupted/invalid timebase is not evidence of continuous
            # movement. The normal physics entry point also rejects these ticks.
            self._walking_stop_elapsed = 0.0
            self._walking_residual_motion_time = 0.0
            self._walking_residual_window_time = 0.0
            self._walking_residual_motion_samples = None
            self._walking_support_pose_batch = None
            self._walking_support_samples = None
            self._walking_support_anchor = None
            self._walking_runaway_time = 0.0
            return True
        linear = angular = values = mean = support_motion = None
        speed = yaw_speed = net_speed = net_yaw_speed = None
        try:
            linear, angular = self.g1.robot.get_velocities()
            linear = [float(v) for v in self._first_pose_value(linear)]
            angular = [float(v) for v in self._first_pose_value(angular)]
            values = [float(v) for v in command]
            if len(linear) != 3 or len(angular) != 3 or len(values) != 3:
                raise ValueError("unexpected velocity dimensions")
            if not all(math.isfinite(v) for v in (*linear, *angular, *values)):
                raise ValueError("nonfinite velocity or command")
            speed = math.hypot(linear[0], linear[1])
            yaw_speed = abs(angular[2])
            # The experimental faster gaze/facial profile must not label its
            # intended speed as runaway. Keep a bounded margin above that
            # profile's caps; all original profiles retain the original limits.
            # This does not relax the separate zero-intent support/drift checks.
            runaway_linear, runaway_yaw = 0.8, 1.2
            if self._gaze_walking_enabled and self._teleop_speed_scale > 1.0:
                runaway_linear = max(runaway_linear, 1.2 * self._max_forward_speed)
                runaway_yaw = max(runaway_yaw, 1.25 * self._max_yaw_speed + 0.1)
            self._walking_runaway_time = (
                self._walking_runaway_time + dt if speed > runaway_linear or yaw_speed > runaway_yaw else 0.0
            )
            residual = False
            net_speed = net_yaw_speed = 0.0
            support_motion = None
            if self._walking_runaway_time >= 0.25:
                pass  # Root runaway is unconditional, even if a foot reader fails.
            elif any(abs(v) > 1e-6 for v in values):
                self._walking_stop_elapsed = 0.0
                self._walking_residual_motion_time = 0.0
                self._walking_residual_window_time = 0.0
                self._walking_residual_motion_samples = None
                self._walking_support_samples = None
                self._walking_support_anchor = None
            else:
                self._walking_stop_elapsed += dt
                support_motion = self._update_walking_support_motion(self._walking_stop_elapsed)
                window_s = 0.4
                sample_dt = min(dt, window_s, max(0.0, self._walking_stop_elapsed - 1.5))
                self._walking_residual_motion_time = (
                    self._walking_residual_motion_time + sample_dt
                    if sample_dt > 1e-12 and (speed > 0.10 or yaw_speed > 0.25)
                    else 0.0
                )
                if sample_dt > 1e-12:
                    if self._walking_residual_motion_samples is None:
                        from collections import deque

                        self._walking_residual_motion_samples = deque()
                    samples = self._walking_residual_motion_samples
                    samples.append((sample_dt, linear[0], linear[1], angular[2]))
                    self._walking_residual_window_time += sample_dt
                    excess = max(0.0, self._walking_residual_window_time - window_s)
                    while excess > 1e-12:
                        oldest = samples[0]
                        removed = min(excess, oldest[0])
                        if oldest[0] <= removed + 1e-12:
                            samples.popleft()
                        else:
                            # Retain the exact partial interval at the window edge.
                            samples[0] = (oldest[0] - removed, *oldest[1:])
                        self._walking_residual_window_time -= removed
                        excess -= removed
                    if self._walking_residual_window_time >= window_s - 1e-9:
                        mean = [
                            sum(sample[0] * sample[axis] for sample in samples) / self._walking_residual_window_time
                            for axis in (1, 2, 3)
                        ]
                        net_speed = math.hypot(mean[0], mean[1])
                        net_yaw_speed = abs(mean[2])
                        if self._walking_residual_motion_time >= window_s - 1e-9 and support_motion is not None:
                            # Match translation with translation and turning with
                            # turning; an unrelated channel cannot supply evidence.
                            linear_drift = net_speed > 0.10 and support_motion[0] > 0.10 and support_motion[2] > 0.15
                            yaw_drift = net_yaw_speed > 0.25 and support_motion[1] > 0.25 and support_motion[3] > 0.35
                            residual = linear_drift or yaw_drift
            if self._walking_runaway_time < 0.25 and not residual:
                return True
            reason = f"walking did not follow its motion request (speed {speed:.3f} m/s, yaw {yaw_speed:.3f} rad/s)"
            if residual:
                reason += f"; 0.4 s net speed {net_speed:.3f} m/s, net yaw {net_yaw_speed:.3f} rad/s"
                reason += f"; foot support speed {support_motion[0]:.3f} m/s, yaw {support_motion[1]:.3f} rad/s"
                reason += f"; stance excursion {support_motion[2]:.3f} m, {support_motion[3]:.3f} rad"
        except Exception as error:
            reason = f"could not validate walking velocity: {type(error).__name__}: {error}"
        # Capture before resetting commands, support windows and the stop regulator.
        # Root/support measurements describe the failing tick. Cached actor,
        # arm and contact fields precede this tick's updates. Diagnostics never
        # alter guards or reread physics/contact state.
        from copy import deepcopy
        from itertools import islice

        def finite_number(value):
            """Represent missing or invalid diagnostic numbers as JSON null."""
            try:
                number = float(value)
                return number if math.isfinite(number) else None
            except Exception:
                return None

        def finite_vector(value, limit):
            """Copy at most the expected number of vector components."""
            try:
                return [finite_number(component) for component in islice(value, limit)]
            except Exception:
                return None

        snapshot = {
            "reason": reason,
            "stop_elapsed_s": finite_number(self._walking_stop_elapsed),
            "raw_command": finite_vector(command, 3),
            "linear_velocity_world_m_s": finite_vector(linear, 3),
            "angular_velocity_world_rad_s": finite_vector(angular, 3),
            "root_speed_m_s": finite_number(speed),
            "root_yaw_speed_rad_s": finite_number(yaw_speed),
            "net_velocity_world_xy_yaw": finite_vector(mean, 3),
            "net_speed_m_s": finite_number(net_speed) if mean is not None else None,
            "net_yaw_speed_rad_s": finite_number(net_yaw_speed) if mean is not None else None,
            "support_motion": finite_vector(support_motion, 4),
            "support_anchor_world_xy_yaw": finite_vector(self._walking_support_anchor, 3),
            "runaway_time_s": finite_number(self._walking_runaway_time),
            "residual_motion_time_s": finite_number(self._walking_residual_motion_time),
            "residual_window_s": finite_number(self._walking_residual_window_time),
            "arm_sources": {},
            "contact_health": str(getattr(self, "_contact_health", "unknown")),
            "cached_teleop_state_phase": "previous_callback",
            "contact_summary": {},
            "previous_actor_status": None,
        }
        self._last_walking_fault_snapshot = snapshot
        try:
            snapshot["arm_sources"] = {
                side: str(source)[:64]
                for side in ("left", "right")
                if (source := self._arm_input_sources.get(side)) is not None
            }
            regulator = getattr(self, "_walking_stop_regulator", None)
            if regulator is not None:
                snapshot["previous_actor_status"] = deepcopy(regulator.status)
            for side in ("left", "right"):
                contacts = self._latest_hand_contacts.get(side, ())
                sampled = list(islice(contacts, 64))
                forces = [finite_number(getattr(contact, "normal_force_n", None)) for contact in sampled]
                finite_forces = [force for force in forces if force is not None]
                snapshot["contact_summary"][side] = {
                    "count": len(contacts),
                    "sampled_count": len(sampled),
                    "sampled_normal_force_sum_n": finite_number(sum(finite_forces)),
                    "sampled_normal_force_max_n": max(finite_forces, default=None),
                    "arm_contact_limited": bool(self._arm_contact_limited.get(side, False)),
                    "examples": [
                        {
                            "object_path": str(getattr(contact, "object_path", ""))[:512],
                            "normal_force_n": force,
                            "normal_world": finite_vector(getattr(contact, "normal_world", None), 3),
                            "eligible_for_grasp": bool(getattr(contact, "eligible_for_grasp", False)),
                        }
                        for contact, force in zip(sampled[:8], forces[:8])
                    ],
                }
        except Exception as error:
            # Optional diagnostic fields cannot prevent command reset and pause.
            snapshot["diagnostic_error"] = f"{type(error).__name__}: {error}"
        self._articulation_health_fault = reason
        self._reset_gesture_locomotion(reason="articulation_fault")
        self._log_physics_step_error("walking velocity", RuntimeError(reason + ". Use Reset before continuing."))
        self._pause_faulted_articulation()
        return False

    def _reset_teleoperation_state(self) -> None:
        """Release constraints and discard input, calibration, and cached physics handles."""
        self._teleop_step_hand_samples = None
        self._reset_webcam_tracking(close_receiver=True)
        self._reset_gesture_locomotion(reason="scene_reset")
        self._articulation_health_fault = None
        self._articulation_health_limits = None
        self._articulation_health_names = None
        if self._contact_reader is not None:
            self._contact_reader.invalidate()
        self._physical_grasp_results.clear()
        self._bimanual_grasp_monitor.reset()
        self._bimanual_grasp_result = self._bimanual_grasp_monitor.result
        self._latest_hand_contacts = {"left": [], "right": []}
        self._arm_contact_limited.clear()
        self._applied_finger_curls.clear()
        for controller in self._physical_grasp_controllers.values():
            controller.reset()
        for side in ("left", "right"):
            self._release_grabbed_object(side)
            self._set_grab_candidate(side, None)
        for command in (self._base_command, self._keyboard_command, self._controller_command):
            if command is not None:
                command[:] = 0.0
        self._pressed_keys.clear()
        self._keyboard_brake = False
        self._locomotion_brake = False
        self._latest_stick_lateral = 0.0
        for mapping in (
            self._hand_link_prims,
            self._grasp_link_prims,
            self._object_rigid_prims,
            self._arm_ik_link_index,
            self._arm_ik_target_cache,
            self._controller_arm_neutral_positions,
            self._controller_arm_neutral_targets,
            self._arm_orientation_anchors,
            self._robot_palm_local_frames,
            self._robot_palm_local_centers,
            self._arm_input_sources,
            self._inactive_arm_hold_targets,
            self._smoothed_arm_targets,
            self._smoothed_arm_rig_targets,
            self._active_g1_hand_target_matrices,
            self._smoothed_finger_curls,
            self._latest_finger_curls,
            self._finger_curl_source,
            self._hand_closed_by_side,
            self._grab_requires_release,
        ):
            mapping.clear()
        self._g1_arm_dofs_configured = False
        self._last_teleop_wall_time = None
        self._teleop_input_dt = self._last_physics_dt
        self._g1_arm_dof_indices_by_side.clear()
        self._g1_arm_joint_names_by_side.clear()
        self._g1_arm_joint_limits.clear()
        self._object_state_prev_positions.clear()
        self._object_state_pose_batch = None
        self._camera_filtered_base = None
        self._camera_filtered_yaw = None
        self._head_camera_mount_prim = None
        self._head_camera_comfort_filter.reset()
        self._head_camera_comfort_height_calibrated = False
        self._reset_operator_head_rotation()
        self._xr_recenter_button_down = False
        self._xr_mode_button_down = False
        self._drop_button_down = False
        self._last_headset_raw_position = None
        self._last_headset_pose_matrix = None
        self._xr_last_head_pose = None
        self._xr_head_pose_age = 0
        self._reset_headset_gait_state(reset_clock=False)

    def _log_physics_step_error(self, subsystem: str, error: Exception) -> None:
        """Warn once per distinct physics-step subsystem failure instead of spamming at 200 Hz."""
        key = (subsystem, type(error).__name__, str(error))
        if key in self._physics_step_error_logged:
            return
        self._physics_step_error_logged.add(key)
        outcome = (
            "simulation paused; use the example's Reset to continue"
            if getattr(self, "_articulation_health_fault", None) is not None
            else "physics step continues"
        )
        carb.log_warn(
            f"HumanoidExample: {subsystem} failed with {type(error).__name__}: {error} "
            f"(suppressing repeats; {outcome})"
        )

    def _create_head_camera(self) -> None:
        """Create a USD camera used for robot-head first-person viewing."""
        stage = omni.usd.get_context().get_stage()
        camera = UsdGeom.Camera.Define(stage, self._head_camera_path)
        self._head_camera_active_near_clip_m = self._head_camera_near_clip_m
        # Gaze panels need about 90 degrees of horizontal desktop coverage.
        # Native XR retains the headset's own projection; only this USD camera
        # and its recorded images use the wider lens in the gaze profile.
        camera.CreateFocalLengthAttr().Set(10.5 if self._gaze_walking_enabled else 16.0)
        camera.CreateClippingRangeAttr().Set(Gf.Vec2f(self._head_camera_near_clip_m, 1000.0))

        xformable = UsdGeom.Xformable(camera.GetPrim())
        xformable.ClearXformOpOrder()
        self._head_camera_transform_op = xformable.AddTransformOp()
        self._prepare_robot_head_camera_mount(stage)
        carb.log_info(f"HumanoidExample: created G1 head camera at {self._head_camera_path}")

    def _prepare_robot_head_camera_mount(self, stage: Usd.Stage) -> None:
        """Attach the neutral camera to the measured render head when available.

        G1's visual head is a fixed child of the torso, not a separate articulation
        link in the Inspire asset. Find its rigid ancestor and follow that body's
        live physics pose. A verified render-only head can turn with the operator;
        its measured eye and neck anchors keep the view attached to that visual.
        Assets without that separate render subtree retain the existing rigid mount.
        The camera path stays stable for recording, and no physical neck is added.
        """
        self._head_camera_mount_prim = None
        self._head_camera_mount_local = None
        self._head_camera_mount_body_path = None
        self._head_camera_comfort_offset = None
        self._head_camera_eye_height_source = "legacy mount"
        self._head_camera_comfort_filter.reset()
        self._head_camera_comfort_height_calibrated = False
        for path in (
            f"{self._g1_prim_path}/torso_link/visuals/head_link",
            f"{self._g1_prim_path}/torso_link/head_link",
            f"{self._g1_prim_path}/head_link",
            f"{self._g1_prim_path}/torso_link",
        ):
            body = stage.GetPrimAtPath(path)
            while body.IsValid() and str(body.GetPath()).startswith(self._g1_prim_path + "/"):
                if body.HasAPI(UsdPhysics.RigidBodyAPI):
                    break
                body = body.GetParent()
            if body.IsValid() and body.HasAPI(UsdPhysics.RigidBodyAPI):
                self._head_camera_mount_body_path = str(body.GetPath())
                break
        if self._head_camera_mount_body_path is None:
            self._operator_head_visual.clear()
            carb.log_warn("HumanoidExample: no rigid head/torso body for the robot camera")
            return
        if (
            self._head_camera_mount_body_path == f"{self._g1_prim_path}/torso_link"
            and self._operator_head_visual.prepare(stage, self._g1_prim_path)
        ):
            # The old root-based offset sat above and well in front of the head.
            # Use its actual front face with 1.5 cm forward eye clearance.
            # Neutral gaze is level along robot +X, with +Z up.
            eye = self._operator_head_visual.eye_mount_in_torso + Gf.Vec3d(0.015, 0.0, 0.0)
            # The render bounding-box midpoint is below the G1's actual optical
            # sensor. Use the authored sensor origin's height, never its downward
            # pitch, for a centered, level first-person view.
            cache = UsdGeom.XformCache()
            torso_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(self._head_camera_mount_body_path))
            sensor = stage.GetPrimAtPath(f"{self._g1_prim_path}/torso_link/d435_link")
            if sensor.IsValid():
                optical = (cache.GetLocalToWorldTransform(sensor) * torso_world.GetInverse()).ExtractTranslation()
                if all(math.isfinite(float(axis)) for axis in optical):
                    eye = Gf.Vec3d(eye[0], 0.0, optical[2])
                    self._head_camera_eye_height_source = str(sensor.GetPath())
            else:
                self._head_camera_eye_height_source = "render head bounds (no optical sensor marker)"
            self._head_camera_mount_local = (
                Gf.Matrix4d().SetLookAt(eye, eye + Gf.Vec3d(1.0, 0.0, 0.0), Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()
            )
            root_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(self._g1_prim_path))
            self._head_camera_comfort_offset = (
                self._head_camera_mount_local * torso_world * root_world.GetInverse()
            ).ExtractTranslation()
            return
        self._operator_head_visual.clear()
        cache = UsdGeom.XformCache()
        root_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(self._g1_prim_path))
        # Preserve the established eye position and viewing direction at spawn, then
        # keep this mount rigid through all six axes of the robot body's motion.
        eye = root_world.Transform(
            Gf.Vec3d(
                self._first_person_head_forward_offset,
                0.0,
                self._first_person_eye_height_above_base + self._first_person_head_up_offset,
            )
        )
        direction = root_world.TransformDir(
            Gf.Vec3d(self._first_person_head_target_distance, 0.0, -self._first_person_head_target_drop)
        )
        up = root_world.TransformDir(Gf.Vec3d(0.0, 0.0, 1.0))
        camera_world = Gf.Matrix4d().SetLookAt(eye, eye + direction, up).GetInverse()
        body_world = cache.GetLocalToWorldTransform(stage.GetPrimAtPath(self._head_camera_mount_body_path))
        self._head_camera_mount_local = camera_world * body_world.GetInverse()
        self._head_camera_comfort_offset = (camera_world * root_world.GetInverse()).ExtractTranslation()

    def _read_camera_mount_body_pose(self) -> Gf.Matrix4d | None:
        """Read the real head/torso body, including when Fabric leaves USD stale."""
        if self._head_camera_mount_body_path is None:
            return None
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return None
        body = stage.GetPrimAtPath(self._head_camera_mount_body_path)
        if not body.IsValid():
            return None
        if not self.g1 or not self.g1.robot.is_physics_tensor_entity_valid():
            # Before Play/after Stop there is no live tensor pose; use the authored
            # mount. Never substitute authored transforms for a running rigid body.
            return UsdGeom.XformCache().GetLocalToWorldTransform(body)
        try:
            if (
                self._head_camera_mount_prim is None
                or not self._head_camera_mount_prim.is_physics_tensor_entity_valid()
            ):
                from isaacsim.core.experimental.prims import RigidPrim

                self._head_camera_mount_prim = RigidPrim(paths=self._head_camera_mount_body_path)
            positions, orientations = self._head_camera_mount_prim.get_world_poses()
            position = self._first_pose_value(positions)
            quaternion = self._first_pose_value(orientations)
            if position is None or quaternion is None:
                return None
            values = [float(v) for v in position[:3]] + [float(v) for v in quaternion[:4]]
            if len(values) != 7 or not all(math.isfinite(v) for v in values):
                return None
            rotation = Gf.Quatd(values[3], Gf.Vec3d(*values[4:]))
            if rotation.GetLength() < 1e-8:
                return None
            matrix = Gf.Matrix4d().SetRotate(rotation.GetNormalized())
            matrix.SetTranslateOnly(Gf.Vec3d(*values[:3]))
            return matrix
        except Exception as error:
            self._head_camera_mount_prim = None
            self._log_physics_step_error("robot camera mount", error)
            return None

    def _get_robot_head_camera_pose(self) -> Gf.Matrix4d | None:
        """Return the rigid robot-mounted view without consuming a headset pose."""
        if self._head_camera_mount_local is None:
            return None
        body_world = self._read_camera_mount_body_pose()
        return self._head_camera_mount_local * body_world if body_world is not None else None

    def _reset_operator_head_rotation(self) -> None:
        """Recenter headset heading while preserving gravity and eye-gaze calibration."""
        self._head_camera_operator_neutral_rotation = None
        self._head_camera_operator_delta_rotation = None
        self._operator_head_visual.reset()

    def _apply_operator_head_rotation(self, mounted_pose: Gf.Matrix4d) -> Gf.Matrix4d:
        """Turn the render head and its camera using only headset orientation.

        OpenXR and USD cameras both look down local -Z with local +Y up. In Gf's
        row-vector convention, ``head * heading^-1`` removes only the operator's
        initial compass heading. The reference must stay level with physical +Y:
        subtracting startup pitch/roll tilts the world after a headset is put on
        and couples subsequent left/right turns into pitch and roll. Applying the
        delta before the mount already converts camera axes into the robot frame.
        Recenter changes heading only; physical pitch and roll remain absolute.

        Physical translation never moves the camera. The eye follows the verified
        render head's neck arc using orientation alone. The comfort caller maps
        this relative arc into its stabilized frame, discarding body bob and tilt.
        Legacy assets without a verified render head also keep a fixed eye.
        Tracking loss holds the last relative orientation while the torso keeps
        following live physics. The physical G1 head and eye-gaze logic are unchanged.
        """
        if not self._head_camera_operator_rotation_enabled:
            self._operator_head_visual.reset()
            return mounted_pose
        head_pose = self._read_physical_head_pose()
        if head_pose is not None:
            rotation = head_pose.ExtractRotationMatrix()
            if (
                all(math.isfinite(rotation[row][column]) for row in range(3) for column in range(3))
                and rotation.GetDeterminant() > 1e-6
            ):
                head_rotation = Gf.Matrix4d().SetRotate(head_pose.ExtractRotationQuat().GetNormalized())
                if self._head_camera_operator_neutral_rotation is None:
                    self._head_camera_operator_neutral_rotation = compute_level_head_reference(head_rotation)
                if self._head_camera_operator_neutral_rotation is not None:
                    self._head_camera_operator_delta_rotation = (
                        head_rotation * self._head_camera_operator_neutral_rotation.GetInverse()
                    )
        if self._head_camera_operator_delta_rotation is None:
            return mounted_pose
        camera_pose = self._head_camera_operator_delta_rotation * mounted_pose
        visual = self._operator_head_visual
        # The visible head always belongs to the physical torso: rotate about
        # its neck, never translate it to follow the separately stabilized eye.
        # Camera comfort changes only the view; it must not detach the geometry.
        head_applied = visual.ready and visual.apply(
            self._head_camera_operator_delta_rotation, self._head_camera_mount_local
        )
        if head_applied:
            # Use the same camera-to-torso change of basis as the render head.
            # The torso pose is recovered from the already-read mount to avoid
            # a second physics read or any dependency on stale USD body poses.
            mount_rotation = Gf.Matrix4d().SetRotate(self._head_camera_mount_local.ExtractRotationQuat())
            torso_delta = mount_rotation.GetInverse() * self._head_camera_operator_delta_rotation * mount_rotation
            pivot = visual.neck_pivot_in_torso
            eye = self._head_camera_mount_local.ExtractTranslation()
            turned_eye = pivot + torso_delta.TransformDir(eye - pivot)
            torso_pose = self._head_camera_mount_local.GetInverse() * mounted_pose
            camera_pose.SetTranslateOnly(torso_pose.Transform(turned_eye))
            return camera_pose
        # Keep legacy assets fixed to their original rigid eye position.
        camera_pose.SetTranslateOnly(mounted_pose.ExtractTranslation())
        return camera_pose

    def _on_robot_camera_update(self, event: object) -> None:
        """Reassert the mounted XR view every application frame, including Pause."""
        if omni.usd.get_context().get_stage() is None:
            self._restore_controller_xr_tools()
            return  # A stage close can precede the example's cleanup callback.
        try:
            self._sync_controller_xr_tools()
        except Exception as error:
            self._log_physics_step_error("controller XR tool ownership", error)
        if self._g1_locomotion != "stationary" and self._xr_camera_mode != "robot_head":
            return
        try:
            self._update_head_camera_view(force=True, dt=0.0)
        except Exception as error:
            self._log_physics_step_error("robot camera frame update", error)

    def _create_xr_anchor(self) -> None:
        """Create the Xform prim the VR rig anchors to (XR custom-anchor mode).

        The rig origin corresponds to the physical floor of the playspace, so the
        anchor sits at ground level under the robot; the user's real standing
        height then puts their eyes near the robot's eye level, with full natural
        head tracking on top.
        """
        stage = omni.usd.get_context().get_stage()
        anchor = UsdGeom.Xform.Define(stage, self._xr_anchor_path)
        anchor.ClearXformOpOrder()
        self._xr_anchor_op = anchor.AddTransformOp()
        carb.log_info(f"HumanoidExample: created XR rig anchor at {self._xr_anchor_path}")

    def _configure_xr_custom_anchor(self) -> None:
        """Switch the VR profile to custom-anchor mode, pointed at the G1 anchor prim.

        Both the live and the persistent settings variants are written so the
        viewport XR controller picks the change up regardless of which one it
        watches in this Kit version.
        """
        if self._xr_anchor_configured:
            return
        self._xr_anchor_configured = True
        try:
            import carb.settings

            profile = "vr"
            try:
                name = str(self._xr_core.get_current_profile().get_name())
                if name:
                    profile = name
            except Exception:
                pass

            settings = carb.settings.get_settings()
            # The XR settings wrapper resolves "profile/persistent/anchorMode" to
            # "/xr/profile/<name>/persistent/anchorMode" — note the "persistent/"
            # SEGMENT inside the path (it is part of the setting name, not just a
            # settings hive). Every plausible variant is written; extras are inert.
            anchor_mode_paths = (
                f"/xr/profile/{profile}/persistent/anchorMode",
                f"/persistent/xr/profile/{profile}/persistent/anchorMode",
                f"/xr/profile/{profile}/anchorMode",
                f"/persistent/xr/profile/{profile}/anchorMode",
            )
            custom_anchor_paths = (
                f"/xr/profile/{profile}/stage/customAnchor",
                f"/persistent/xr/profile/{profile}/stage/customAnchor",
            )
            for path in anchor_mode_paths:
                settings.set(path, "custom anchor")
            for path in custom_anchor_paths:
                settings.set(path, self._xr_anchor_path)
            carb.log_info(
                f"HumanoidExample: XR profile '{profile}' anchor mode set to 'custom anchor' "
                f"-> {self._xr_anchor_path}"
            )
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not configure XR custom anchor: {e}")

    def _update_xr_anchor(self, base: Gf.Vec3d, yaw: float) -> None:
        """Move the XR anchor with the robot: ground position under the base + robot yaw.

        Assumes flat ground at z=0 (this scene). The user rides the anchor like a
        platform: walking/turning the robot carries them, while their own head
        motion stays fully tracked by the runtime.
        """
        if self._xr_anchor_op is None or not self._xr_anchor_op.GetAttr().IsValid():
            self._xr_anchor_op = None
            self._create_xr_anchor()
            if self._xr_anchor_op is None:
                return
        yaw_deg = math.degrees(yaw) + self._xr_anchor_yaw_offset_deg
        forward = Gf.Vec3d(math.cos(yaw), math.sin(yaw), 0.0)
        position = (
            Gf.Vec3d(float(base[0]), float(base[1]), self._xr_anchor_height_offset)
            + forward * self._xr_anchor_forward_offset
        )
        rot_m = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), yaw_deg))
        trans_m = Gf.Matrix4d(1.0).SetTranslate(position)
        try:
            self._xr_anchor_op.Set(rot_m * trans_m)
        except Exception:
            self._xr_anchor_op = None  # stage changed under us; recreate next update

    def _schedule_composed_xr_camera(self) -> None:
        """Follow the robot AND keep natural head tracking with one schedule_set_camera call.

        schedule_set_camera(M) makes the final rendered view equal M by internally
        subtracting the user's current physical head pose. Passing

            M = physical_head_pose · (Y-up→Z-up axis fix) · robot_anchor

        means that internal subtraction cancels the head term we injected — the
        effective rig origin becomes the robot anchor, and the runtime keeps
        compositing the LIVE head pose on top. The user rides the robot with full
        natural head tracking. The math is absolute (recomputed from the current
        poses every step, never integrated), so timing mismatches between our
        read and the runtime's latch produce at most a transient, never drift.
        """
        if self._head_camera_last_base is None or self._head_camera_last_yaw is None:
            self._log_xr_camera_state("no robot base pose yet (physics not running?)")
            return
        head_pose = self._read_physical_head_pose()
        if head_pose is None:
            # Without the headset pose the compose trick cannot work, but the view can
            # still be locked to the robot -- worse (your head rotation stops working)
            # yet far better than a camera left at the world origin.
            self._log_xr_camera_state(
                "no readable head pose (tried "
                f"{self._xr_head_device_handle or '/user/head'} + a scan of every XR device); "
                "falling back to camera-lock so the view at least rides the robot. "
                "Is the VR session actually started?"
            )
            self._schedule_locked_xr_camera()
            return

        base = self._head_camera_last_base
        yaw = self._head_camera_last_yaw
        self._update_xr_calibration(head_pose, base)
        yaw_deg = math.degrees(yaw) + self._xr_anchor_yaw_offset_deg
        forward = Gf.Vec3d(math.cos(yaw), math.sin(yaw), 0.0)
        rotation = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d(0.0, 0.0, 1.0), yaw_deg))

        robot_eye_z = float(base[2]) + self._first_person_eye_height_above_base + self._first_person_head_up_offset
        if self._xr_calibration_head_offset is not None:
            # Place the anchor so the operator's CALIBRATED head pose maps exactly onto
            # the robot's eye. The offset is rotated by the robot's live yaw, so they stay
            # locked inside it as it turns, and any movement away from the calibrated spot
            # still moves them relative to the robot -- room-scale is preserved, only the
            # constant displacement is removed.
            calibrated = rotation.TransformDir(self._xr_calibration_head_offset)
            position = (
                Gf.Vec3d(float(base[0]), float(base[1]), robot_eye_z)
                + forward * self._xr_anchor_forward_offset
                - Gf.Vec3d(calibrated[0], calibrated[1], calibrated[2])
            )
        else:
            # Not calibrated yet (first couple of seconds): height only, as before.
            position = (
                Gf.Vec3d(float(base[0]), float(base[1]), self._xr_anchor_height_offset)
                + forward * self._xr_anchor_forward_offset
            )

        anchor_m = rotation * Gf.Matrix4d(1.0).SetTranslate(position)
        # Physical (OpenXR) space is Y-up; the stage is Z-up. Rotate +90 deg about X so the
        # head pose composes correctly under the Z-up anchor.
        yup_to_zup = Gf.Matrix4d(1.0).SetRotate(Gf.Rotation(Gf.Vec3d(1.0, 0.0, 0.0), 90.0))
        rig = yup_to_zup * anchor_m  # the rig origin this frame, in stage space

        # Where the operator's eye SHOULD end up: the robot's eye.
        desired_eye = Gf.Vec3d(float(base[0]), float(base[1]), robot_eye_z)
        self._score_xr_convention(desired_eye)

        candidate = self._current_xr_convention()
        matrix = (head_pose * rig) if candidate == "compose" else rig
        try:
            self._xr_core.schedule_set_camera(matrix)
        except Exception as e:
            self._log_xr_camera_state(f"schedule_set_camera failed: {e}; using camera-lock")
            self._schedule_locked_xr_camera()
            return
        self._xr_convention_pending = (candidate, desired_eye)
        self._dump_xr_diagnostics_once(head_pose, rig, matrix, desired_eye, candidate)
        if self._xr_convention is not None:
            self._log_xr_camera_state(
                f"attached (head_compose/{self._xr_convention}: rides the robot, head tracking live)"
            )

    def _dump_xr_diagnostics_once(self, head_pose, rig_matrix, scheduled, desired_eye, candidate) -> None:
        """Print the complete XR rig state once, a few seconds in.

        Everything needed to derive the correct camera formula from data: the physical head
        pose, the rig transform the runtime actually applied, where that puts the head, what
        we scheduled, and where the robot's eye is. One run of this settles what three
        rounds of reasoning about `schedule_set_camera` could not.
        """
        if self._xr_diagnostic_done:
            return
        self._xr_diagnostic_countdown -= 1
        if self._xr_diagnostic_countdown > 0:
            return
        self._xr_diagnostic_done = True

        def describe(label, matrix):
            """Print one diagnostic transform's translation and local forward axis."""
            if matrix is None:
                print(f"[G1-XR]   {label:22s} None", flush=True)
                return
            t = matrix.ExtractTranslation()
            f = matrix.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))
            print(
                f"[G1-XR]   {label:22s} pos=({t[0]:+.3f}, {t[1]:+.3f}, {t[2]:+.3f})  "
                f"fwd=({f[0]:+.2f}, {f[1]:+.2f}, {f[2]:+.2f})",
                flush=True,
            )

        print("[G1-XR] ---- one-shot XR rig state ----", flush=True)
        print(f"[G1-XR]   candidate in use: {candidate}", flush=True)
        describe("physical head", head_pose)
        describe("rig (phys->stage)", self._read_rig_transform())
        describe("scheduled matrix", scheduled)
        if head_pose is not None:
            live_rig = self._read_rig_transform()
            if live_rig is not None:
                describe("head * rig", head_pose * live_rig)
        print(
            f"[G1-XR]   robot eye should be: ({desired_eye[0]:+.3f}, {desired_eye[1]:+.3f}, " f"{desired_eye[2]:+.3f})",
            flush=True,
        )
        virtual = self._read_virtual_head_position()
        if virtual is not None:
            error = float((virtual - desired_eye).GetLength())
            print(
                f"[G1-XR]   head actually at:    ({virtual[0]:+.3f}, {virtual[1]:+.3f}, "
                f"{virtual[2]:+.3f})  -> {error:.3f} m from the robot's eye",
                flush=True,
            )
        print(
            f"[G1-XR]   anchor yaw offset {self._xr_anchor_yaw_offset_deg:+.1f} deg, "
            f"calibrated={self._xr_calibrated}",
            flush=True,
        )
        print("[G1-XR] ---- end ----", flush=True)

    def _current_xr_convention(self) -> str:
        """The convention in use, or the one currently being trialled."""
        if self._xr_convention is not None:
            return self._xr_convention
        if not self._xr_convention_autodetect:
            return "compose"
        candidates = self._xr_convention_candidates
        return candidates[min(self._xr_convention_index, len(candidates) - 1)]

    def _read_rig_transform(self):
        """The runtime's own physical-to-stage rig transform, or None."""
        try:
            return Gf.Matrix4d(self._xr_core.get_physical_to_virtual_world_transform())
        except Exception:
            return None

    def _read_virtual_head_position(self):
        """Where the operator's head actually lands in the stage.

        Derived from the rig transform rather than read from the head device's
        virtual-world pose: that pose demonstrably does not track what we schedule (see
        the module notes), so scoring against it was measuring nothing.
        """
        rig = self._read_rig_transform()
        head_pose = self._read_physical_head_pose()
        if rig is not None and head_pose is not None:
            return Gf.Vec3d((head_pose * rig).ExtractTranslation())

        headset = self._find_xr_head_device()
        reader = getattr(headset, "get_virtual_world_pose", None) if headset else None
        if reader is None:
            return None
        for pose_name in ("", "head"):
            try:
                pose = Gf.Matrix4d(reader(pose_name) if pose_name else reader())
            except Exception:
                continue
            if pose == Gf.Matrix4d(1.0):
                continue
            return Gf.Vec3d(pose.ExtractTranslation())
        return None

    def _score_xr_convention(self, desired_eye: Gf.Vec3d) -> None:
        """Grade the candidate scheduled last frame by how close it put the head to the robot.

        The metric is the operator's complaint, stated numerically: distance from where the
        runtime thinks their head is to where the robot's eye is. A correct convention keeps
        that within head-movement range; a wrong one leaves it a whole head-pose away.
        """
        if self._xr_convention is not None or not self._xr_convention_autodetect:
            return
        pending = self._xr_convention_pending
        self._xr_convention_pending = None
        if pending is None:
            return
        name, expected_eye = pending
        actual = self._read_virtual_head_position()
        if actual is None:
            # No readback on this runtime: nothing can be measured, so keep the
            # theoretically-derived candidate rather than guessing from noise.
            self._xr_convention = self._xr_convention_candidates[0]
            self._log_xr_camera_state(
                "no virtual-world head pose to measure against; keeping the " f"{self._xr_convention} convention"
            )
            return

        error = float((actual - expected_eye).GetLength())
        samples = self._xr_convention_errors.setdefault(name, [])
        samples.append(error)
        if len(samples) < self._xr_convention_frames:
            return

        self._xr_convention_index += 1
        if self._xr_convention_index < len(self._xr_convention_candidates):
            return  # try the next candidate

        medians = {
            key: sorted(values)[len(values) // 2] for key, values in self._xr_convention_errors.items() if values
        }
        if not medians:
            self._xr_convention = self._xr_convention_candidates[0]
            return
        self._xr_convention = min(medians, key=medians.get)
        detail = ", ".join(f"{key} {value:.2f} m" for key, value in sorted(medians.items()))
        print(
            f"[G1] VR camera convention measured: using '{self._xr_convention}' "
            f"(head-to-robot-eye distance -- {detail})",
            flush=True,
        )
        if medians[self._xr_convention] > 1.0:
            print(
                "[G1] WARNING: even the best option leaves you "
                f"{medians[self._xr_convention]:.1f} m from the robot's head. Click the LEFT "
                "thumbstick to try the other camera modes.",
                flush=True,
            )

    # ------------------------------------------------------------ XR head pose

    def _find_xr_head_device(self):
        """Resolve the headset input device, remembering which handle answered.

        ``/user/head`` is the handle this Kit build hardcodes, but a single failed lookup
        used to disable the whole first-person rig with no way to tell whether the handle
        was wrong or the VR session simply was not running. Falling back to a scan of the
        live device list distinguishes the two and survives a runtime that names the
        headset something else.
        """
        if self._xr_core is None:
            return None
        if self._xr_head_device_handle is not None:
            device = self._get_xr_input_device(self._xr_head_device_handle)
            if device is not None:
                return device
            self._xr_head_device_handle = None  # went away; re-resolve below

        device = self._get_xr_input_device("/user/head")
        if device is not None:
            self._xr_head_device_handle = "/user/head"
            return device

        try:
            devices = self._xr_core.get_all_input_devices()
        except Exception:
            return None
        for candidate in devices or ():
            try:
                name = str(candidate.get_name())
            except Exception:
                continue
            if "head" in name.lower() or "hmd" in name.lower():
                self._xr_head_device_handle = name
                self._log_xr_camera_state(f"headset resolved by device scan as {name}")
                return candidate
        return None

    def _read_physical_head_pose(self):
        """Read valid physical HMD input, preferring the runtime's raw descriptor.

        Raw descriptors, when implemented by the runtime, avoid Kit input
        smoothing and carry OpenXR orientation/position VALID bits. This Kit's
        wrapper can expose a raw method missing from its native implementation;
        only that specific absence permits the validated processed descriptor.
        Invalid data never falls back to a matrix or another pose source.
        Matrix-only adapters retain their legacy nonidentity sentinel only when
        no descriptor API is exposed.
        Never read virtual-world input here: it already contains the camera rig.
        """
        headset = self._find_xr_head_device()
        pose = None
        if headset is not None:
            try:
                raw_reader = getattr(headset, "get_raw_pose_desc", None)
                descriptor_reader = raw_reader if callable(raw_reader) else getattr(headset, "get_pose_desc", None)
                if not callable(descriptor_reader):
                    descriptor_reader = None
                if descriptor_reader is not None:
                    try:
                        descriptor = descriptor_reader("")
                    except AttributeError as error:
                        # Isaac 6.1's Python wrapper exposes get_raw_pose_desc,
                        # but its XRInputDevice_Internal may omit that method.
                        # Missing matrix fields or other runtime failures are
                        # invalid samples, never evidence of an absent API.
                        fallback = getattr(headset, "get_pose_desc", None)
                        if (
                            descriptor_reader is not raw_reader
                            or error.name != "get_raw_pose_desc"
                            or not callable(fallback)
                        ):
                            raise
                        descriptor = fallback("")
                    if int(descriptor.validity_flags) & 0x3 == 0x3:
                        value = descriptor.pose_matrix
                        if value is not None and len(value) == 4 and all(len(row) == 4 for row in value):
                            candidate = Gf.Matrix4d(value)
                            if self._is_valid_rigid_pose(candidate):
                                pose = candidate
                else:
                    for reader_name in ("get_pose", "get_raw_pose"):
                        reader = getattr(headset, reader_name, None)
                        if not callable(reader):
                            continue
                        try:
                            value = reader()
                            if value is None or len(value) != 4 or any(len(row) != 4 for row in value):
                                continue
                            candidate = Gf.Matrix4d(value)
                            if candidate != Gf.Matrix4d(1.0) and self._is_valid_rigid_pose(candidate):
                                pose = candidate
                                break
                        except (AttributeError, IndexError, TypeError, ValueError, RuntimeError, OverflowError):
                            continue
            except (AttributeError, IndexError, TypeError, ValueError, RuntimeError, OverflowError):
                pass

        if pose is not None:
            self._xr_last_head_pose = pose
            self._xr_head_pose_age = 0
            return pose

        # Ride out a short dropout on the last good pose rather than detaching the rig.
        if self._xr_last_head_pose is not None:
            self._xr_head_pose_age += 1
            if self._xr_head_pose_age <= self._xr_head_pose_max_age:
                return self._xr_last_head_pose
            self._xr_last_head_pose = None
        return None

    @staticmethod
    def _physical_head_frame(head_pose: Gf.Matrix4d) -> tuple[Gf.Vec3d, float, float]:
        """Split a Y-up OpenXR head pose into (offset in the Z-up stage frame, height, yaw).

        The offset is the head's full playspace translation mapped through the same
        Y-up -> Z-up rotation the rig uses, so it can be subtracted from the anchor
        directly. All three components matter: the height decides whether the operator
        floats above or sinks below the robot, and the two horizontal components decide
        whether they stand INSIDE it or several metres to one side.

        The yaw is measured so a user facing physical -Z (the OpenXR "forward" a playspace
        is set up around) reads 0. It is the term that has to come back out of the anchor
        rotation for "straight ahead in the headset" to mean "the way the robot walks",
        whichever way the user happens to be standing when the session starts.
        """
        translation = head_pose.ExtractTranslation()
        height = float(translation[1])  # Y is up in OpenXR physical space
        # RotX(+90) in Gf's row-vector convention maps (x, y, z) -> (x, -z, y).
        offset = Gf.Vec3d(float(translation[0]), -float(translation[2]), height)
        forward = head_pose.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))  # OpenXR looks down -Z
        # After the Y-up -> Z-up fix, (fx, fz) maps to the stage-plane direction (fx, -fz);
        # expressed as a rotation off stage +Y that is atan2(-fx, -fz).
        yaw = math.atan2(-float(forward[0]), -float(forward[2]))
        return offset, height, yaw

    def _update_xr_calibration(self, head_pose: Gf.Matrix4d, robot_base: Gf.Vec3d) -> None:
        """Measure the rig height and yaw offsets from the headset, once, then latch them.

        Both offsets used to be hand-tuned constants, and both are wrong for anyone whose
        height or starting orientation differs from whoever tuned them -- which presents as
        the camera being "not attached": eyes sunk into the floor or floating above the
        robot, facing away from the direction it walks.

        The height term is exact: the rig origin is the playspace floor, the user's eyes sit
        ``head height`` above it, so putting their eyes at the robot's eye level means
        ``anchor_z = robot_eye_z - head_height``. The yaw term is the axis constant minus
        however far the user happens to be turned right now.
        """
        if not self._xr_auto_calibrate or self._xr_calibrated:
            return
        offset, height, user_yaw = self._physical_head_frame(head_pose)
        if not (self._xr_min_head_height <= height <= self._xr_max_head_height):
            return  # not a plausible standing/seated head pose; wait for a real one

        window = max(10, int(self._xr_calibration_window / max(self._last_physics_dt, 1e-3)))
        self._xr_calibration_samples.append((height, user_yaw, offset))
        if len(self._xr_calibration_samples) > window:
            self._xr_calibration_samples.pop(0)
        if len(self._xr_calibration_samples) < window:
            return

        heights = [sample[0] for sample in self._xr_calibration_samples]
        spread = max(heights) - min(heights)
        if spread > self._xr_calibration_max_spread:
            # Still moving -- putting the headset on, standing up, walking to the desk.
            # Keep sliding the window rather than freezing a value from mid-motion.
            return

        # Median, not mean: one bad frame cannot drag it.
        mean_height = sorted(heights)[len(heights) // 2]
        count = len(self._xr_calibration_samples)
        mean_x = sum(math.cos(sample[1]) for sample in self._xr_calibration_samples) / count
        mean_y = sum(math.sin(sample[1]) for sample in self._xr_calibration_samples) / count
        mean_yaw = math.atan2(mean_y, mean_x)

        robot_eye_z = (
            float(robot_base[2]) + self._first_person_eye_height_above_base + self._first_person_head_up_offset
        )
        count_half = len(self._xr_calibration_samples) // 2
        self._xr_calibration_head_offset = Gf.Vec3d(
            sorted(float(sample[2][0]) for sample in self._xr_calibration_samples)[count_half],
            sorted(float(sample[2][1]) for sample in self._xr_calibration_samples)[count_half],
            mean_height,
        )
        self._xr_anchor_height_offset = robot_eye_z - mean_height
        self._xr_anchor_yaw_offset_deg = self._xr_yaw_base_offset_deg - math.degrees(mean_yaw)
        self._xr_calibrated = True
        self._xr_calibration_samples = []
        print(
            f"[G1] VR rig calibrated: your eyes are {mean_height:.2f} m above your floor "
            f"(steady to {spread * 100:.0f} cm over {self._xr_calibration_window:.0f} s), "
            f"the robot's are at {robot_eye_z:.2f} m -> rig floor "
            f"{self._xr_anchor_height_offset:+.2f} m, yaw offset "
            f"{self._xr_anchor_yaw_offset_deg:+.1f} deg, standing "
            f"{math.hypot(self._xr_calibration_head_offset[0], self._xr_calibration_head_offset[1]):.2f} m "
            "from your room origin (that offset is now removed).",
            flush=True,
        )
        if mean_height < 1.35:
            print(
                f"[G1] NOTE: {mean_height:.2f} m is low for a standing adult. If you were "
                "seated or still putting the headset on, stand up facing the way you want "
                "to walk and press B to redo this.",
                flush=True,
            )
        else:
            print("[G1] Face the way you want to walk and press B to redo this.", flush=True)

    def _request_xr_recenter(self) -> None:
        """Recenter heading without baking in head tilt, or recalibrate legacy modes, on B."""
        self._reset_gesture_locomotion(reason="recentered")
        self._invalidate_webcam_calibration("Headset recentered; press C to align the webcam again")
        if self._g1_locomotion == "stationary" or self._xr_camera_mode == "robot_head":
            reference = compute_level_head_reference(self._read_physical_head_pose())
            if reference is None:
                # Looking almost straight up/down has no reliable floor heading.
                # Keep the existing view instead of snapping it level while the
                # user is tilted. Scene resets still clear calibration normally.
                self._log_xr_camera_state("recenter needs valid horizontal heading; look ahead and press B again")
                return
            self._reset_operator_head_rotation()
            self._head_camera_operator_neutral_rotation = reference
            self._update_head_camera_view(force=True, dt=0.0)
            self._log_xr_camera_state("head heading recentered; gravity and robot eye position are preserved")
            return
        self._xr_calibrated = False
        self._xr_calibration_samples = []
        print("[G1] recentering the VR view on your current head pose and facing...", flush=True)

    def describe_xr(self) -> str:
        """One-line XR status for the live Kit console. See tools/kit_exec.py."""
        head_pose = self._read_physical_head_pose()
        if head_pose is None:
            head = "none"
        else:
            offset, height, user_yaw = self._physical_head_frame(head_pose)
            head = (
                f"height={height:.2f}m yaw={math.degrees(user_yaw):+.1f}deg "
                f"horiz={math.hypot(offset[0], offset[1]):.2f}m"
            )
        try:
            devices = ", ".join(str(d.get_name()) for d in self._xr_core.get_all_input_devices())
        except Exception as e:
            devices = f"<unavailable: {e}>"
        return (
            f"mode={self._xr_camera_mode} convention={self._xr_convention} "
            f"handle={self._xr_head_device_handle} head={head} "
            f"calibrated={self._xr_calibrated} anchor_z={self._xr_anchor_height_offset:+.3f} "
            f"yaw_off={self._xr_anchor_yaw_offset_deg:+.1f} "
            f"base={self._head_camera_last_base} devices=[{devices}]"
        )

    def _schedule_stage_anchor_xr_camera(self) -> None:
        """Attach the VR rig to the anchor prim through XRCore's own anchoring API.

        An alternative to head_compose that asks the runtime to treat the anchor Xform as
        the physical space origin, rather than re-deriving the view matrix ourselves every
        frame. Smoother when it works -- nothing fights the runtime's reprojection -- but it
        depends on the build re-reading a MOVING anchor prim, which an earlier Kit did not.
        """
        if self._head_camera_last_base is None or self._head_camera_last_yaw is None:
            self._log_xr_camera_state("no robot base pose yet (physics not running?)")
            return
        self._update_xr_anchor(self._head_camera_last_base, self._head_camera_last_yaw)
        try:
            current = str(self._xr_core.get_stage_anchor_prim_path())
        except Exception:
            current = None
        if current != self._xr_anchor_path:
            try:
                self._xr_core.schedule_set_stage_anchor(self._xr_anchor_path)
                self._log_xr_camera_state(f"attached (stage_anchor: rig anchored to {self._xr_anchor_path})")
            except Exception as e:
                self._log_xr_camera_state(f"schedule_set_stage_anchor failed: {e}; using camera-lock")
                self._schedule_locked_xr_camera()

    def _schedule_locked_xr_camera(self) -> None:
        """Put the VR view on the robot's eye pose directly.

        The blunt fallback: it follows the robot but cancels your own head rotation,
        because the runtime subtracts the live head pose from whatever is scheduled.
        Uncomfortable to wear for long, but it proves the rig is attached and is far
        better than a view stranded at the world origin.
        """
        try:
            pose = self._get_head_camera_pose()
            if pose is not None:
                self._xr_core.schedule_set_camera(pose)
        except Exception as e:
            self._log_xr_camera_state(f"camera-lock fallback also failed: {e}")

    def _log_xr_camera_state(self, message: str) -> None:
        """Report the XR camera state once per distinct message.

        This path used to fail at four different points with a bare ``return``, so a
        detached VR view looked identical to a working one that simply had not moved.
        """
        if message in self._xr_camera_states_logged:
            return
        self._xr_camera_states_logged.add(message)
        print(f"[G1] XR camera: {message}", flush=True)
        carb.log_info(f"HumanoidExample XR camera: {message}")

    def _set_active_head_camera(self) -> None:
        """Switch the active viewport to the G1 head camera when the viewport API is present."""
        try:
            from omni.kit.viewport.utility import get_active_viewport

            viewport = get_active_viewport()
            if viewport is not None:
                viewport.camera_path = Sdf.Path(self._head_camera_path)
                carb.log_info(f"HumanoidExample: active viewport camera set to {self._head_camera_path}")
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not set active viewport camera: {e}")

    def _first_pose_value(self, values):
        """Convert a Warp/Torch pose array to the first [x, y, z] or [w, x, y, z] row."""
        try:
            return values.numpy()[0]
        except Exception:
            pass
        try:
            warp = import_module("warp")

            return warp.to_torch(values).detach().cpu().numpy()[0]
        except Exception:
            pass
        try:
            return values.detach().cpu().numpy()[0]
        except Exception:
            return None

    def _get_head_camera_pose(self, dt: float | None = None):
        """Compute a first-person camera pose from the G1 head/eye position."""
        if not self._head_camera_comfort_enabled:
            self._head_camera_active_near_clip_m = self._head_camera_near_clip_m
        if self._g1_locomotion == "stationary" or self._xr_camera_mode == "robot_head":
            mounted_pose = self._get_robot_head_camera_pose()
            if mounted_pose is None:
                return None
            articulated_view = self._apply_operator_head_rotation(mounted_pose)
            if not self._head_camera_comfort_enabled:
                return articulated_view
            # Keep the HMD-driven eye arc, but express it in the stabilized robot
            # frame. Removing the live mount cancels torso bob/pitch/roll before
            # applying the existing comfort filter. Holding the eye fixed while
            # turning a neck-anchored head puts its mesh through the view when
            # looking down. Room-scale HMD translation is still ignored.
            comfort_mount = self._get_comfort_camera_mount(mounted_pose)
            if comfort_mount is None:
                return None
            camera_pose = articulated_view * mounted_pose.GetInverse() * comfort_mount
            self._update_robot_head_clearance(camera_pose, mounted_pose)
            return camera_pose
        self._head_camera_active_near_clip_m = self._head_camera_near_clip_m
        if not self.g1 or not self.g1.robot.is_physics_tensor_entity_valid():
            return None

        positions, orientations = self.g1.robot.get_world_poses()
        position = self._first_pose_value(positions)
        orientation = self._first_pose_value(orientations)
        if position is None or orientation is None or len(position) < 3 or len(orientation) < 4:
            return None

        qw, qx, qy, qz = (float(orientation[0]), float(orientation[1]), float(orientation[2]), float(orientation[3]))
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        yaw *= self._head_camera_yaw_sign
        base = Gf.Vec3d(float(position[0]), float(position[1]), float(position[2]))

        # Damp the gait oscillation out before anything downstream sees it.
        if dt is None:
            dt = float(self._world_settings.get("physics_dt", 1.0 / 200.0))
        base, yaw = self._stabilize_camera_pose(base, yaw, dt)

        forward = Gf.Vec3d(math.cos(yaw), math.sin(yaw), 0.0)
        # Stash for the XR anchor update, which needs the raw base/yaw rather
        # than the finished camera matrix. These are the *stabilized* values, so the VR
        # rig rides the same steady frame the desktop camera does.
        self._head_camera_last_base = base
        self._head_camera_last_yaw = yaw

        # The whole pose is derived from the articulation root read through the physics
        # tensor API. The G1 does expose a head_link, but reading its transform through
        # UsdGeom.XformCache would return the authored pose, not the simulated one: this
        # example runs on the GPU pipeline with fabric enabled, which keeps live
        # transforms out of USD. The base is exact and the posture is held, so
        # base + eye offset is both correct and cheaper.
        eye = Gf.Vec3d(
            float(base[0]),
            float(base[1]),
            base[2] + self._first_person_eye_height_above_base + self._first_person_head_up_offset,
        )
        eye += forward * self._first_person_head_forward_offset
        target = (
            eye
            + forward * self._first_person_head_target_distance
            - Gf.Vec3d(0.0, 0.0, self._first_person_head_target_drop)
        )
        return Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()

    def _update_robot_head_clearance(self, camera_pose: Gf.Matrix4d, mounted_pose: Gf.Matrix4d) -> None:
        """Clip head intrusion without feeding torso sway back into the view.

        Stabilization intentionally lags physical travel and rejects torso tilt.
        The neck-attached head can therefore pass the steady eye even though its
        HMD rotation is correct. Use its measured bounds to extend only this
        view's near plane, leaving matrices, observer views and physics alone.
        This also clips other geometry equally close to the eye. A 30 cm limit
        prevents a bad pose from erasing the scene; exceeding it is reported
        explicitly and is not considered a successful clearance correction.
        """
        baseline = self._head_camera_near_clip_m
        self._head_camera_required_near_clip_m = baseline
        if self._head_camera_mount_local is None:
            self._head_camera_active_near_clip_m = baseline
            return
        torso_pose = self._head_camera_mount_local.GetInverse() * mounted_pose
        extent = self._operator_head_visual.compute_camera_forward_extent(camera_pose, torso_pose)
        if extent is None:
            self._head_camera_active_near_clip_m = baseline
            return
        # 15 mm allows small pose/latch differences; it is not a guarantee for
        # arbitrary render stalls or an unbounded physical body excursion.
        required = max(baseline, extent + 0.015)
        self._head_camera_required_near_clip_m = required
        exceeded = required > max(baseline, 0.30)
        if exceeded and not self._head_camera_clearance_exceeded:
            carb.log_warn(
                "HumanoidExample: head/camera separation exceeds the 30 cm clipping envelope; "
                "self-occlusion may remain. Camera stabilization and physical geometry are unchanged."
            )
        self._head_camera_clearance_exceeded = exceeded
        if exceeded:
            self._head_camera_active_near_clip_m = max(baseline, 0.30)
            return
        # Increase immediately, rounded upward to 5 mm. A 10 mm release band
        # avoids repeatedly reauthoring native XR settings for tiny balance sway.
        desired = max(baseline, math.ceil((required - 1e-10) / 0.005) * 0.005)
        active = self._head_camera_active_near_clip_m
        if desired > active or desired < active - 0.01 or extent + 0.015 < baseline - 0.01:
            self._head_camera_active_near_clip_m = desired

    def _get_comfort_camera_mount(self, mounted_pose: Gf.Matrix4d) -> Gf.Matrix4d | None:
        """Follow a level robot frame at a fixed optical height on this flat floor.

        The D435 marker supplies eye height. Once the walking actor settles, one
        measured height calibration accounts for its standing pelvis height; we
        then discard gait bob instead of continuously chasing the torso's Z.
        This mode is for this level factory, not ramps or stair climbing.
        """
        base = self._get_g1_base_pose_for_arms()
        if base is None and (not self._physics_ready or self._timeline_stopped):
            # Like the rigid mount reader, use authored transforms before Play
            # or after Stop. Never substitute these for unavailable live physics.
            stage = omni.usd.get_context().get_stage()
            root = stage.GetPrimAtPath(self._g1_prim_path) if stage is not None else None
            if root and root.IsValid():
                root_pose = UsdGeom.XformCache().GetLocalToWorldTransform(root)
                if self._is_valid_rigid_pose(root_pose):
                    forward = root_pose.TransformDir(Gf.Vec3d(1.0, 0.0, 0.0))
                    base = root_pose.ExtractTranslation(), math.atan2(forward[1], forward[0])
        if base is None or self._head_camera_comfort_offset is None:
            return None
        position, yaw = base
        moving = self._base_command is not None and any(abs(float(axis)) > 0.02 for axis in self._base_command)
        eye_height = float(mounted_pose.ExtractTranslation()[2])
        if (
            not self._head_camera_comfort_height_calibrated
            and self._physics_ready
            and (self._g1_locomotion == "stationary" or getattr(self.g1, "_walk_time", 0.0) >= 0.5)
        ):
            self._head_camera_comfort_height_calibrated = self._head_camera_comfort_filter.set_eye_height(eye_height)
        filtered = self._head_camera_comfort_filter.update(
            position=position, yaw=yaw, eye_height=eye_height, now_s=time.perf_counter(), moving=bool(moving)
        )
        if filtered is None:
            return None
        center, heading = filtered
        forward = Gf.Vec3d(math.cos(heading), math.sin(heading), 0.0)
        left = Gf.Vec3d(-math.sin(heading), math.cos(heading), 0.0)
        offset = self._head_camera_comfort_offset
        eye = center + forward * offset[0] + left * offset[1]
        return Gf.Matrix4d().SetLookAt(eye, eye + forward, Gf.Vec3d(0.0, 0.0, 1.0)).GetInverse()

    def _stabilize_camera_pose(self, base: Gf.Vec3d, yaw: float, dt: float) -> tuple[Gf.Vec3d, float]:
        """Low-pass the robot's base pose so the gait does not shake the camera.

        Three separate time constants because the three axes have different needs:
        height only ever oscillates (never intentionally changes here) so it is filtered
        hard; x/y and yaw carry the operator's intent and are filtered just enough to
        remove the per-step wobble without feeling laggy.

        Args:
            base: Raw base position from the articulation root.
            yaw: Raw base yaw in radians.
            dt: Physics timestep in seconds.

        Returns:
            The smoothed ``(base, yaw)`` to build the camera from.
        """
        if not self._camera_stabilization_enabled or dt <= 0.0:
            return base, yaw

        if self._camera_filtered_base is None or self._camera_filtered_yaw is None:
            self._camera_filtered_base = Gf.Vec3d(base)
            self._camera_filtered_yaw = yaw
            return base, yaw

        previous = self._camera_filtered_base
        lateral_alpha = self._clamp_value(dt / self._camera_lateral_filter_time, 0.0, 1.0)
        height_alpha = self._clamp_value(dt / self._camera_height_filter_time, 0.0, 1.0)
        self._camera_filtered_base = Gf.Vec3d(
            previous[0] + (base[0] - previous[0]) * lateral_alpha,
            previous[1] + (base[1] - previous[1]) * lateral_alpha,
            previous[2] + (base[2] - previous[2]) * height_alpha,
        )

        # Yaw is filtered through the shortest angular difference, so crossing +/-pi
        # does not spin the view the long way round.
        yaw_alpha = self._clamp_value(dt / self._camera_yaw_filter_time, 0.0, 1.0)
        delta = self._wrap_angle(yaw - self._camera_filtered_yaw)
        self._camera_filtered_yaw = self._wrap_angle(self._camera_filtered_yaw + delta * yaw_alpha)

        return self._camera_filtered_base, self._camera_filtered_yaw

    @staticmethod
    def _wrap_angle(angle: float) -> float:
        """Wrap an angle into [-pi, pi]."""
        return (angle + math.pi) % (2.0 * math.pi) - math.pi

    @staticmethod
    def _is_valid_rigid_pose(matrix) -> bool:
        """Reject invalid transforms before native XR anchor inversion can see them."""
        try:
            if matrix is None or len(matrix) != 4 or any(len(row) != 4 for row in matrix):
                return False
            if not all(math.isfinite(float(matrix[r][c])) for r in range(4) for c in range(4)):
                return False
            if any(abs(float(matrix[r][3])) > 1e-5 for r in range(3)) or abs(float(matrix[3][3]) - 1.0) > 1e-5:
                return False
            rotation = Gf.Matrix4d(matrix).ExtractRotationMatrix()
            if abs(rotation.GetDeterminant() - 1.0) > 0.01:
                return False
            return all(
                abs(sum(float(rotation[r][k]) * float(rotation[c][k]) for k in range(3)) - float(r == c)) < 0.01
                for r in range(3)
                for c in range(3)
            )
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return False

    def _xr_camera_can_schedule(self) -> bool:
        """Require live physics and ready XR display/viewport resources for an anchor.

        Stop/Play rebuilds physics views, and XR session transitions can remove
        viewport resources independently of the display flag. Keep the desktop
        camera usable, but never substitute a cached head for readiness.
        This blocks new requests during transitions; it cannot repair native
        OpenXR session re-entry or cancel a teleport already queued by Kit.
        """
        if self._timeline_stopped or not self._physics_ready or self.g1 is None or self._xr_core is None:
            return False
        try:
            if not self.g1.robot.is_physics_tensor_entity_valid():
                return False
            # A profile-disable request changes the active profile before the
            # native XR/display flags finish teardown. Do not enqueue another
            # camera teleport in that interval. XRProfile.is_enabled() and
            # get_name() are public SDK state queries, not lifecycle commands.
            profile = self._xr_core.get_current_profile()
            if profile is None or not profile.get_name() or not profile.is_enabled():
                return False
            if (
                not self._xr_core.is_xr_enabled()
                or not self._xr_core.is_xr_display_enabled()
                or not self._xr_core.is_xr_viewport_enabled()
            ):
                return False
            head = self._read_gesture_physical_pose(self._find_xr_head_device(), "", 3)
            return self._is_valid_rigid_pose(head)
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return False

    def _configure_robot_head_xr_orientation(self) -> None:
        """Match the robot camera's orientation and near plane in native XR.

        Kit otherwise levels the physical tracking world, silently dropping part
        of the requested camera pitch/roll. Use the active profile's persistent
        path, not a guessed global alias. Restore our exact prior opinion when
        leaving this camera mode or unloading the example. XR does not copy the
        USD camera's clipping range, so set its separate near plane explicitly.
        """
        profile = self._xr_core.get_current_profile()
        if profile is None:
            return
        prefix = profile.get_persistent_path()
        if not isinstance(prefix, str) or not prefix.startswith("/"):
            return
        key = prefix.rstrip("/") + "/overrideFloorAlignedAnchor"
        saved = self._robot_head_xr_orientation_setting
        if saved is not None and saved[1] == key:
            if saved[0].get(saved[3]) != self._head_camera_active_near_clip_m:
                saved[0].set(saved[3], self._head_camera_active_near_clip_m)
            return
        self._restore_robot_head_xr_orientation()
        import carb.settings

        settings = carb.settings.get_settings()
        near_key = prefix.rstrip("/") + "/render/nearPlane"
        self._robot_head_xr_orientation_setting = (settings, key, settings.get(key), near_key, settings.get(near_key))
        settings.set_bool(key, True)
        settings.set(near_key, self._head_camera_active_near_clip_m)

    def _sync_controller_xr_tools(self) -> None:
        """Reserve controller actions without disabling any raw XR input source.

        Kit's default VR action map independently binds sticks to native fly/
        teleport and grips/triggers to USD manipulation. Scheduling our camera
        does not disable those tools. The installed XR core documents selecting
        a custom tools layout to leave them unbound. Scope that override to this
        controller example and the currently enabled profile, including Pause.
        Profile exit, XR exit and example cleanup restore the prior preference.
        The private layout name carries the original string/absence so a later
        launch, including stationary mode, can recover after a process crash.

        Head, optical hands, eye input, GUI layers and OpenXR action components
        remain enabled. Our direct stick reader does not use this tool action map.
        """
        if self._xr_core is None:
            self._restore_controller_xr_tools()
            return
        if not self._xr_core.is_xr_enabled():
            self._restore_controller_xr_tools()
            return
        profile = self._xr_core.get_current_profile()
        # The SDK can return an empty-name profile while native XR teardown is
        # still pending. Never acquire a layout at its parent profile namespace.
        if profile is None or not profile.get_name() or not profile.is_enabled():
            self._restore_controller_xr_tools()
            return
        prefix = profile.get_persistent_path()
        if not isinstance(prefix, str) or not prefix.startswith("/"):
            self._restore_controller_xr_tools()
            raise RuntimeError("Cannot resolve the active XR profile's tools-layout setting")
        key = prefix.rstrip("/") + "/tools/layout"
        owns_tools = self._controller_walking_enabled or self._gaze_walking_enabled
        saved = self._controller_xr_tools_setting
        if saved is not None and saved[1] == key and saved[0].get(key) == saved[3]:
            if owns_tools and self.g1 is not None:
                return
            self._restore_controller_xr_tools()
            return
        self._restore_controller_xr_tools()
        import carb.settings

        settings = carb.settings.get_settings()
        previous = settings.get(key)
        recognized, recovered = self._decode_controller_xr_tools_layout(previous)
        if recognized:
            # Recovery is part of every example mode, not only acquisition. A
            # stale persistent override must not disable stationary VR tools.
            if recovered is None:
                settings.destroy_item(key)
            else:
                settings.set(key, recovered)
            previous = recovered
        if not owns_tools or self.g1 is None:
            return
        layout = self._encode_controller_xr_tools_layout(previous)
        self._controller_xr_tools_setting = (settings, key, previous, layout)
        settings.set(key, layout)

    @staticmethod
    def _encode_controller_xr_tools_layout(previous: str | None) -> str:
        """One atomic setting stores ownership and the exact prior opinion.

        XR core treats an unregistered layout name as a custom tool layout. Hex
        keeps the embedded JSON token-safe without adding a recovery file or a
        second persistent setting that could disagree after an interrupted write.
        """
        if previous is not None and not isinstance(previous, str):
            raise ValueError("XR tools layout must be a string or an absent opinion")
        return "g1_controller_teleop__v1__" + json.dumps(previous, ensure_ascii=True).encode("utf-8").hex()

    @staticmethod
    def _decode_controller_xr_tools_layout(layout) -> tuple[bool, str | None]:
        """Recognize only this example's canonical private recovery marker."""
        # The previous implementation used this exact private token while this
        # project owned the default 'vr' layout. Preserve that upgrade path.
        if layout == "g1_controller_teleop":
            return True, "vr"
        prefix = "g1_controller_teleop__v1__"
        if not isinstance(layout, str) or not layout.startswith(prefix):
            return False, None
        try:
            previous = json.loads(bytes.fromhex(layout[len(prefix) :]).decode("utf-8"))
        except (ValueError, UnicodeError):
            return False, None
        if previous is not None and not isinstance(previous, str):
            return False, None
        if HumanoidExample._encode_controller_xr_tools_layout(previous) != layout:
            return False, None
        return True, previous

    def _restore_controller_xr_tools(self) -> None:
        """Restore the exact owned layout opinion without erasing a later edit."""
        saved = self._controller_xr_tools_setting
        if saved is None:
            return
        settings, key, previous, owned = saved
        # A different value belongs to a later user/tool edit. Preserve it; the
        # next sync can capture it as the preference to restore on profile exit.
        if settings.get(key) == owned:
            if previous is None:
                settings.destroy_item(key)
            else:
                settings.set(key, previous)
        self._controller_xr_tools_setting = None

    def _restore_robot_head_xr_orientation(self) -> None:
        """Restore the exact XR orientation and clipping opinions owned by this view."""
        saved = self._robot_head_xr_orientation_setting
        if saved is None:
            return
        settings, key, previous, near_key, previous_near = saved
        for setting_key, value in ((key, previous), (near_key, previous_near)):
            if value is None:
                settings.destroy_item(setting_key)
            else:
                settings.set(setting_key, value)
        self._robot_head_xr_orientation_setting = None

    def _update_head_camera_view(self, force: bool = False, dt: float | None = None) -> None:
        """Move the viewport/XR camera to the G1 head pose."""
        if self._head_camera_transform_op is None:
            return
        if not force and self._head_camera_comfort_enabled and self._head_camera_update_sub is not None:
            # The application-frame subscription owns the comfort view during
            # Play and Pause. Do not interleave additional physics-frame writes.
            return
        self._head_camera_update_counter += 1
        if not force and self._head_camera_update_counter % self._head_camera_update_interval != 0:
            return

        # Undo or a stage clear can delete the camera prim while physics keeps
        # stepping; Set() on the stale handle then raises "Accessed schema on
        # invalid prim" at 200 Hz. GetAttr().IsValid() also catches the
        # delete-then-recreate case, where a prim exists at the path again but
        # the cached handle is still dead — so rebuild the camera either way.
        if not self._head_camera_transform_op.GetAttr().IsValid():
            carb.log_warn(f"HumanoidExample: head camera prim {self._head_camera_path} vanished; recreating it")
            self._head_camera_transform_op = None
            self._create_head_camera()
            if self._head_camera_transform_op is None:
                return

        camera_pose = self._get_head_camera_pose(dt)
        if not self._is_valid_rigid_pose(camera_pose):
            return
        # The head rotates at the neck and the eye follows its turn. Restore
        # visibility owned by an older live session so observer cameras and
        # shadows retain the complete robot.
        self._operator_head_visual.set_first_person_hidden(False)
        self._head_camera_transform_op.Set(camera_pose)
        if self._gaze_walking_enabled:
            self._gaze_controls.set_camera_pose(camera_pose)
        camera = UsdGeom.Camera(self._head_camera_transform_op.GetAttr().GetPrim())
        clipping = camera.GetClippingRangeAttr().Get()
        if abs(float(clipping[0]) - self._head_camera_active_near_clip_m) > 1e-7:
            camera.GetClippingRangeAttr().Set(Gf.Vec2f(self._head_camera_active_near_clip_m, clipping[1]))
        if self._g1_locomotion != "stationary" and self._xr_camera_mode != "robot_head":
            self._restore_robot_head_xr_orientation()
        if self._xr_camera_can_schedule():
            if self._g1_locomotion == "stationary" or self._xr_camera_mode == "robot_head":
                try:
                    self._configure_robot_head_xr_orientation()
                    self._xr_core.schedule_set_camera(camera_pose)
                except Exception as error:
                    self._log_physics_step_error("robot-mounted XR camera", error)
            elif self._xr_camera_mode == "head_compose":
                self._schedule_composed_xr_camera()
            elif self._xr_camera_mode == "stage_anchor":
                self._schedule_stage_anchor_xr_camera()
            elif self._xr_camera_mode == "custom_anchor":
                self._configure_xr_custom_anchor()
                if self._head_camera_last_base is not None and self._head_camera_last_yaw is not None:
                    self._update_xr_anchor(self._head_camera_last_base, self._head_camera_last_yaw)
            else:  # "camera_lock" — follows the robot but cancels user head rotation
                try:
                    self._xr_core.schedule_set_camera(camera_pose)
                except Exception:
                    pass

    def _get_gamepad_value(self, gamepad_input: carb.input.GamepadInput) -> float:
        """Return a gamepad/VR-controller input value if a controller is available."""
        if self._input is None or self._gamepad is None:
            return 0.0
        try:
            return float(self._input.get_gamepad_value(self._gamepad, gamepad_input))
        except Exception:
            return 0.0

    def _apply_deadzone(self, value: float) -> float:
        """Suppress small analog stick or trigger noise."""
        return value if abs(value) >= self._controller_deadzone else 0.0

    def _clamp_value(self, value: float, lower: float, upper: float) -> float:
        """Clamp a scalar value."""
        return max(lower, min(upper, value))

    def _smooth_base_command(self, target_command, dt: float) -> None:
        """Ramp locomotion commands, asymmetrically: ease in, stop hard.

        A single time constant for both directions was a mistake. Smoothing the *start*
        of a command is what stops the gait lurching, but applying the same lag to the
        *end* means releasing the stick leaves the robot walking for about a second —
        "it never stops", plus mushy turns. Speeding up and slowing down are simply not
        the same problem: only one of them needs protecting.

        So accelerating uses the slow attack, and anything that reduces the command —
        releasing, reversing a turn, braking — uses a much faster release. The brake
        bypasses this entirely (see ``_locomotion_brake``) and zeroes the command outright.
        Gaze and FACE reversals brake until the command reaches zero, then accelerate
        in the new direction for the remaining fraction of the same input interval.
        """
        if self._base_command is None:
            return
        if self._g1_locomotion == "stationary":
            # Clear even an old/stale command immediately; no ramp-down movement.
            self._base_command[:] = 0.0
            return
        attack = max(self._command_attack_time, 1e-6)
        release = max(self._command_release_time, 1e-6)
        if self._gaze_walking_enabled and self._hybrid_locomotion.selection.source == "controller":
            # Stick peaks remain unscaled, so their established acceleration
            # should remain unchanged too. Facial arming resets hybrid ownership.
            attack /= self._teleop_speed_scale
        face = self._facial_input
        facial_command_active = (
            self._gaze_walking_enabled
            and face is not None
            and face.enabled
            and self._hybrid_locomotion.selection.source != "controller"
            and face.controller.command.state == "active"
        )
        if facial_command_active:
            # Facial holds need a prompt onset after recognition. This setting
            # belongs to the active facial owner, leaving gaze and sticks alone.
            attack = face.command_attack_s
        gaze_heading_correction = (
            self._gaze_walking_enabled
            and (self._facial_input is None or not self._facial_input.enabled)
            and self._hybrid_locomotion.selection.source == "gaze"
            and self._gaze_locomotion.command.state == "active"
            and self._gaze_locomotion.command.target in ("forward", "back")
            and self._gaze_locomotion.config.heading_hold
        )
        facial_heading_correction = (
            facial_command_active
            and face.controller.command.target in ("forward", "back", "strafe_left", "strafe_right")
            and face.controller.heading_status["active"]
        )
        if self._gesture_locomotion_enabled:
            # The wrist joystick arrives in wall time, just like arm input. Using
            # simulation time here multiplied its delay in a slow VR session.
            # Motor dynamics and joint-speed limits still use physics time.
            dt = self._teleop_input_dt
        elapsed = max(float(dt), 0.0)  # Use the same nonnegative input interval on every axis.
        # Enabling FACE resets the hybrid selector to gaze. A stick takeover has its own independent response.
        gaze_or_face = self._gaze_walking_enabled and self._hybrid_locomotion.selection.source == "gaze"
        current = self._base_command
        for axis in range(3):
            if self._locomotion_brake and axis < 2:
                current[axis] = 0.0
                continue
            target_axis = target_command[axis]
            requested, previous = float(target_axis), float(current[axis])  # Read each tensor scalar only once.
            reversing = requested * previous < 0.0  # Both values must be nonzero and have opposite signs.
            decelerating = abs(requested) < abs(previous) or reversing  # Preserve the fast approach to zero.
            # Heading feedback corrects an observed error, so its yaw component
            # responds faster as translation requests increase. Translation and
            # deliberate turns keep their owner's attack setting; stale gaze/face
            # state cannot affect a different owner.
            heading_correction = gaze_heading_correction or facial_heading_correction
            axis_attack = 0.30 / self._teleop_speed_scale if axis == 2 and heading_correction else attack
            if reversing and gaze_or_face:  # Keep the existing stick, keyboard and gesture response.
                # Solve the release exponential for the exact zero crossing, even for tiny signed residuals.
                crossing = release * math.log1p(abs(previous / requested))  # Time spent braking under this request.
                remaining = elapsed - crossing  # Negative means the old direction is still slowing down.
                ramp = release if remaining < 0.0 else axis_attack  # Accelerate only after crossing zero.
                current[axis] = -requested * math.expm1(-remaining / ramp)  # Avoid cancellation near zero.
                continue  # The whole interval has been applied, including any post-crossing fraction.
            alpha = 1.0 - math.exp(-elapsed / (release if decelerating else axis_attack))  # Single segment.
            current[axis] = current[axis] + (target_axis - current[axis]) * alpha

    def _walking_stop_command(self, dt: float, operator_command):
        """Correct sustained foot drift through actor inputs, without moving the root.

        Preserve both operator buffers, the independent motion watchdog and the
        arms update order. Preview and step mode bypass this support feedback.
        """
        if not self._walking_stop_feedback_enabled:
            self._walking_stop_regulator.reset()
            return self._base_command
        requested = tuple(float(value) for value in operator_command)
        filtered = tuple(float(value) for value in self._base_command)
        support_pose, yaw = (0.0, 0.0, 0.0), 0.0
        if not any(abs(value) > 1e-6 for value in requested):
            base = self._get_g1_base_pose_for_arms()
            if base is None:
                raise RuntimeError("Cannot validate walking stop feedback without a measured base pose")
            support_pose, yaw = self._read_walking_support_pose(), float(base[1])
        return self._walking_stop_regulator.update(
            dt=dt,
            operator_command=requested,
            filtered_command=filtered,
            support_pose=support_pose,
            yaw=yaw,
            ready=self._physics_ready and self._articulation_health_fault is None,
            guard_anchor=self._walking_support_anchor,
            # The hybrid selector reports gaze during FACE use. Exclude both gesture and stick owners.
            gaze_owner=self._hybrid_locomotion.selection.source == "gaze"
            and (self._facial_input is None or not self._facial_input.enabled),
        )

    def _get_xr_input_device(self, handle: str):
        """Return an OpenXR input device such as /user/hand/left, if XR is active."""
        if self._xr_core is None:
            return None
        snapshot = getattr(self, "_teleop_step_hand_samples", None)
        devices = (
            snapshot["devices"] if snapshot is not None and handle in ("/user/hand/left", "/user/hand/right") else None
        )
        if devices is not None and handle in devices:
            return devices[handle]
        try:
            device = self._xr_core.get_input_device(handle)
        except Exception:
            device = None
        if devices is not None:
            devices[handle] = device
        return device

    def _get_teleop_hand_snapshot(self, input_device: object) -> dict | None:
        """Return a hand's shared sample only during the current physics callback."""
        snapshot = getattr(self, "_teleop_step_hand_samples", None)
        if snapshot is None or input_device is None:
            return None
        # Keep a reference with the identity key: short-lived webcam adapters
        # must not collide if Python reuses an object ID during this callback.
        samples = snapshot["samples"]
        key = id(input_device)
        if key not in samples or samples[key]["device"] is not input_device:
            samples[key] = {"device": input_device}
        return samples[key]

    @staticmethod
    def _copy_hand_world_pose_sample(descriptor: object) -> tuple[int, tuple[float, float, float]] | None:
        """Copy position evidence and all validity bits without requiring orientation."""
        try:
            flags = int(descriptor.validity_flags)
            matrix = descriptor.pose_matrix
            if matrix is None or len(matrix) != 4 or any(len(row) != 4 for row in matrix):
                return None
            coordinates = tuple(float(matrix[3][axis]) for axis in range(3))
            if not all(math.isfinite(value) for value in coordinates):
                return None
            return flags, coordinates
        except (AttributeError, IndexError, TypeError, ValueError, RuntimeError, OverflowError):
            return None

    def _get_hand_world_pose_sample(self, input_device: object, pose_name: str):
        """Read one landmark from a fresh, callback-local bulk skeleton snapshot.

        Isaac's public XR API returns every virtual-world pose in one native
        call. Navigation and finger control share its copied positions and flags
        during this synchronous callback; no sample survives the next callback.
        Older adapters without that API use individual descriptor reads. A bulk
        read that exists but fails never falls back to possibly stale poses.
        """
        if input_device is None:
            return None
        snapshot = self._get_teleop_hand_snapshot(input_device)
        try:
            bulk_reader = getattr(input_device, "get_all_virtual_world_poses", None)
            if callable(bulk_reader):
                if snapshot is not None and "world_pose_samples" in snapshot:
                    return snapshot["world_pose_samples"].get(pose_name)
                # Publish an empty result before reading, so a failed native
                # call also stays unavailable for the rest of this callback.
                if snapshot is not None:
                    snapshot["world_pose_samples"] = {}
                descriptors = bulk_reader()
                if not isinstance(descriptors, dict):
                    return None
                samples = {
                    str(name): self._copy_hand_world_pose_sample(descriptor) for name, descriptor in descriptors.items()
                }
                if snapshot is not None:
                    snapshot["world_pose_samples"] = samples
                return samples.get(pose_name)
            samples = snapshot.setdefault("world_pose_samples", {}) if snapshot is not None else {}
            if pose_name not in samples:
                samples[pose_name] = None
                samples[pose_name] = self._copy_hand_world_pose_sample(
                    input_device.get_virtual_world_pose_desc(pose_name)
                )
            return samples[pose_name]
        except (AttributeError, KeyError, TypeError, ValueError, RuntimeError, OverflowError):
            return None

    def _get_xr_gesture_value(self, input_device, input_name: str, gesture_name: str) -> float:
        """Share an action sample within this callback, including unavailable actions."""
        snapshot = self._get_teleop_hand_snapshot(input_device)
        if snapshot is None:
            return self._read_xr_gesture_value(input_device, input_name, gesture_name)
        values = snapshot.setdefault("gesture_values", {})
        key = (input_name, gesture_name)
        if key not in values:
            values[key] = self._read_xr_gesture_value(input_device, input_name, gesture_name)
        return values[key]

    def _read_xr_gesture_value(self, input_device, input_name: str, gesture_name: str) -> float:
        """Read one current XR action, returning zero for unsupported/invalid input."""
        if input_device is None:
            return 0.0
        try:
            if not input_device.has_input(input_name):
                return 0.0
            if not input_device.has_input_gesture(input_name, gesture_name):
                return 0.0
            value = float(input_device.get_input_gesture_value(input_name, gesture_name))
            return self._clamp_value(value, -1.0, 1.0) if math.isfinite(value) else 0.0
        except Exception:
            return 0.0

    def _reset_headset_gait_state(self, reset_clock: bool = True) -> None:
        """Reset gait filters; preserve recording time across a world reset."""
        self._headset_gait_status_logged = False
        if reset_clock:
            self._headset_gait_time = 0.0
        self._headset_gait_height_baseline = None
        self._headset_gait_filtered_height = None
        self._headset_gait_velocity_sign = 0
        self._headset_gait_last_peak_height = None
        self._headset_gait_last_peak_time = None
        self._headset_gait_last_trough_height = None
        self._headset_gait_last_trough_time = None
        self._headset_gait_last_extremum_time = -999.0
        self._headset_gait_last_step_time = -999.0
        self._headset_gait_pulse_time_remaining = 0.0
        self._headset_gait_output = 0.0
        self._headset_prev_position = None
        self._headset_velocity = Gf.Vec3d(0.0, 0.0, 0.0)
        self._headset_horiz_speed = 0.0
        self._headset_gait_horiz_gate = 0.0
        self._headset_gait_step_event = False

    def _get_xr_up_vector(self) -> Gf.Vec3d:
        """Return the XR coordinate system up vector, falling back to the USD Z axis."""
        if self._xr_core is not None:
            try:
                up_vector = Gf.Vec3d(self._xr_core.get_coordinate_system().get_up_vector())
                length = up_vector.GetLength()
                if length > 0.0:
                    return up_vector / length
            except Exception:
                pass
        return Gf.Vec3d(0.0, 0.0, 1.0)

    def _get_robot_head_world_height(self, up_vector: Gf.Vec3d) -> float | None:
        """Return G1 head position projected onto up_vector for virtual-world-pose gait correction."""
        if not self.g1 or not self.g1.robot.is_physics_tensor_entity_valid():
            return None
        positions, _ = self.g1.robot.get_world_poses()
        position = self._first_pose_value(positions)
        if position is None or len(position) < 3:
            return None
        head_pos = Gf.Vec3d(float(position[0]), float(position[1]), float(position[2]))
        head_pos += Gf.Vec3d(0.0, 0.0, self._first_person_eye_height_above_base)
        return float(Gf.Dot(head_pos, up_vector))

    def _get_headset_tracking_height(self) -> float | None:
        """Return the physical HMD height used for step-in-place gait detection."""
        headset = self._get_xr_input_device("/user/head")
        if headset is None:
            return None

        up_vector = self._get_xr_up_vector()
        try:
            pose_names = {str(name) for name in headset.get_pose_names()}
        except Exception:
            pose_names = set()

        # Prefer physical poses so robot head camera motion is not fed back into the gait detector.
        for pose_reader_name in ("get_pose", "get_raw_pose"):
            pose_reader = getattr(headset, pose_reader_name, None)
            if pose_reader is None:
                continue
            for pose_name in self._headset_gait_pose_candidates:
                if pose_name and pose_names and pose_name not in pose_names:
                    continue
                try:
                    pose = pose_reader(pose_name) if pose_name else pose_reader()
                    position = pose.ExtractTranslation()
                    self._last_headset_raw_position = Gf.Vec3d(position)
                    self._last_headset_pose_matrix = Gf.Matrix4d(pose)
                    if not self._headset_gait_status_logged:
                        self._headset_gait_status_logged = True
                        carb.log_info(f"HumanoidExample: headset gait using /user/head {pose_reader_name} pose")
                    return float(Gf.Dot(Gf.Vec3d(position), up_vector))
                except Exception:
                    continue

        # Fallback: virtual-world pose with robot-head height subtracted to break the feedback loop.
        # schedule_set_camera shifts the VR origin to the robot head each frame, so the virtual-world
        # reading contains the robot's own head bob unless we correct for it here.
        pose_reader = getattr(headset, "get_virtual_world_pose", None)
        if pose_reader is not None:
            for pose_name in self._headset_gait_pose_candidates:
                if pose_name and pose_names and pose_name not in pose_names:
                    continue
                try:
                    pose = pose_reader(pose_name) if pose_name else pose_reader()
                    position = pose.ExtractTranslation()
                    self._last_headset_raw_position = Gf.Vec3d(position)
                    self._last_headset_pose_matrix = Gf.Matrix4d(pose)
                    raw_height = float(Gf.Dot(Gf.Vec3d(position), up_vector))
                    robot_head_height = self._get_robot_head_world_height(up_vector)
                    corrected_height = raw_height - robot_head_height if robot_head_height is not None else raw_height
                    if not self._headset_gait_status_logged:
                        self._headset_gait_status_logged = True
                        carb.log_info(
                            "HumanoidExample: headset gait using /user/head get_virtual_world_pose "
                            "(robot-head correction applied)"
                        )
                    return corrected_height
                except Exception:
                    continue

        if not self._headset_gait_status_logged:
            self._headset_gait_status_logged = True
            carb.log_warn(
                "HumanoidExample: headset gait could not read /user/head pose "
                "(tried get_pose, get_raw_pose, get_virtual_world_pose) – gait detection disabled. "
                "Check that XRCore is initialised and the headset is tracked."
            )
        return None

    def _update_headset_velocity(self, dt: float) -> None:
        """Compute filtered headset 3-D velocity and horizontal speed from consecutive positions."""
        pos = self._last_headset_raw_position
        if pos is None or dt <= 0.0:
            return
        if self._headset_prev_position is None:
            self._headset_prev_position = Gf.Vec3d(pos)
            return
        raw_vel = (pos - self._headset_prev_position) * (1.0 / dt)
        self._headset_prev_position = Gf.Vec3d(pos)
        alpha = self._clamp_value(dt / self._headset_velocity_filter_time, 0.0, 1.0)
        self._headset_velocity += (raw_vel - self._headset_velocity) * alpha
        # Horizontal speed = velocity minus the up-axis component
        up = self._get_xr_up_vector()
        vel_up_component = Gf.Dot(self._headset_velocity, up)
        vel_horiz = self._headset_velocity - up * vel_up_component
        self._headset_horiz_speed = math.sqrt(vel_horiz[0] ** 2 + vel_horiz[1] ** 2 + vel_horiz[2] ** 2)
        # Gate: 0 when stationary, reaches 1 at 2× the minimum-speed threshold
        gate_denom = self._headset_gait_min_horiz_speed * 2.0
        self._headset_gait_horiz_gate = self._clamp_value(
            self._headset_horiz_speed / gate_denom if gate_denom > 0.0 else 1.0,
            0.0,
            1.0,
        )

    def _start_behavioral_session(self) -> None:
        """Create a unique recording directory and write its initial metadata.

        Layout produced under ~/BehavioralCollection/raw_sessions/:

            session_YYYY-MM-DD_HH-MM-SS/
            ├── metadata.json
            ├── frames/eye_camera/
            ├── behavior.csv
            ├── frame_timestamps.csv
            ├── hand_tracking.csv
            ├── gaze.csv
            └── object_states.csv

        CSV files are created lazily by periodic worker submissions; closing
        drains accepted work and retains unsaved rows for inspection. PNG files
        are written during capture. Metadata records requested settings here;
        resolved locomotion is updated after robot initialization. A folder or
        metadata file alone does not establish that samples were recorded.
        """
        if not self._behavioral_data_enabled:
            return
        if self._behavioral_session_dir is not None:
            self._save_behavioral_data()

        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        session_id = f"session_{timestamp}"
        session_dir = self._behavioral_sessions_root / session_id
        # Uniquify so two loads within the same second never merge into one folder.
        suffix = 2
        while session_dir.exists():
            session_id = f"session_{timestamp}_{suffix}"
            session_dir = self._behavioral_sessions_root / session_id
            suffix += 1
        frame_dir = session_dir / "frames" / "eye_camera"
        try:
            frame_dir.mkdir(parents=True, exist_ok=True)
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not create behavioral session folder: {e}")
            self._behavioral_session_dir = None
            self._behavioral_frame_dir = None
            return

        self._behavioral_session_dir = session_dir
        self._behavioral_frame_dir = frame_dir
        self._behavioral_session_id = session_id
        self._behavioral_csv_fieldnames = {}
        self._behavioral_frame_counter = 0

        physics_dt = self._world_settings.get("physics_dt", 1.0 / 200.0)
        try:
            from isaacsim.core.version import get_version

            isaac_sim_version = get_version()[0] or None
        except Exception:
            isaac_sim_version = None

        metadata = {
            "session_id": session_id,
            "start_unix_time": time.time(),
            "isaac_sim_version": isaac_sim_version,
            "physics_dt": physics_dt,
            "rendering_dt": self._world_settings.get("rendering_dt"),
            "robot_name": "G1",
            "robot_hand_variant": self._g1_hand_variant,
            "robot_locomotion_requested": self._g1_locomotion,
            "robot_locomotion": getattr(self.g1, "_locomotion", self._g1_locomotion),
            "gesture_walking_enabled": self._gesture_locomotion_enabled,
            "locomotion_input": self._locomotion_input_mode,
            "gaze_locomotion": self.gaze_locomotion_status() if self._gaze_walking_enabled else None,
            "facial_locomotion": self.facial_locomotion_status(),
            "optical_hands_only": self._optical_hands_only,
            "pointing_navigation_enabled": self._pointing_navigation_enabled,
            "walking_policy": getattr(self.g1, "walking_policy_name", None),
            "arm_gravity_compensation": getattr(self.g1, "arm_gravity_compensation_enabled", False),
            "grasp_mode": self._grasp_mode,
            "grasp_contact_lead_rad": self._finger_contact_lead_rad,
            "hand_mimic_coupling": "compliant" if self._grasp_mode == "physical" else "asset_authored",
            "hand_mimic_natural_frequency_rad_s": (
                self._finger_mimic_natural_frequency if self._grasp_mode == "physical" else None
            ),
            "hand_mimic_damping_ratio": self._finger_mimic_damping_ratio if self._grasp_mode == "physical" else None,
            "hand_mimic_joint_paths": (
                list(self._physical_hand_mimic_joint_paths) if self._grasp_mode == "physical" else []
            ),
            "hand_joint_armature_floor_kg_m2": (
                self._finger_joint_armature if self._grasp_mode == "physical" else None
            ),
            "hand_joint_armature_kg_m2_by_path": (
                dict(self._physical_hand_armature_joint_values) if self._grasp_mode == "physical" else {}
            ),
            "hand_joint_armature_meaning": (
                "Artificial joint-space inertia for numerical stabilization; not calibrated motor/rotor inertia"
                if self._grasp_mode == "physical"
                else "asset_authored"
            ),
            "grasp_status_meaning": (
                "contact_supported means sustained opposing contacts from either one hand or both hands, not guaranteed hold; "
                "per-hand contact fields retain single-hand classification, bimanual fields describe cross-hand evidence; "
                "capacity is an upper estimate, not measured friction or lift; is_grabbed is false"
                if self._grasp_mode == "physical"
                else "is_grabbed means distance-gated fixed-joint attachment"
            ),
            "base_fixed_to_world": self._g1_locomotion == "stationary",
            "station_hold_enabled": bool(
                not self._gesture_locomotion_enabled
                and self._g1_locomotion == "policy"
                and self.g1
                and self.g1.STATION_HOLD_ENABLED
            ),
            "turn_hold_enabled": bool(
                not self._gesture_locomotion_enabled
                and self._g1_locomotion == "policy"
                and self.g1
                and self.g1.TURN_HOLD_ENABLED
            ),
            "arm_orientation_tracking": self._arm_track_orientation,
            "finger_control_enabled": self._finger_control_enabled,
            "finger_roles": list(self._finger_roles),
            "finger_actuator_roles": [*self._finger_roles, "thumb_yaw"],
            "headset_gait_enabled": self._headset_gait_enabled,
            "eye_gaze_enabled": self._eye_gaze_enabled,
            "behavioral_data_log_rate_hz": (1.0 / physics_dt) / self._behavioral_data_log_every_n_steps,
            "frame_log_rate_hz": (1.0 / physics_dt) / self._behavioral_frame_log_every_n_steps,
            "camera_names": ["eye_camera"],
            "notes": "",
        }
        try:
            with open(session_dir / "metadata.json", "w") as f:
                json.dump(metadata, f, indent=2)
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not write session metadata.json: {e}")

        carb.log_info(f"HumanoidExample: started behavioral session {session_id} at {session_dir}")

    def _update_recorded_locomotion_mode(self) -> None:
        """Record the resolved mode after checkpoint loading may have selected fallback."""
        if self._behavioral_session_dir is None:
            return
        path = self._behavioral_session_dir / "metadata.json"
        try:
            metadata = json.loads(path.read_text(encoding="utf-8"))
            metadata["robot_locomotion"] = self.g1._locomotion
            path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        except (OSError, ValueError) as error:
            carb.log_warn(f"HumanoidExample: could not update locomotion metadata: {error}")

    def _collect_behavioral_sample(self) -> None:
        """Record one rich behavior.csv row (HMD pose/velocity, gait state, robot pose,
        commands, and every joint's position/velocity), ~100 Hz.

        Rate gating and dispatch happen in _collect_all_behavioral_data().
        """
        unix_now = time.time()
        record = {
            "unix_time": round(unix_now, 6),
            "sim_time": round(self._headset_gait_time, 6),
            "step_index": self._behavioral_data_step_counter,
            # --- headset position ---
            "hmd_pos_x": None,
            "hmd_pos_y": None,
            "hmd_pos_z": None,
            # --- headset orientation (quaternion from pose matrix) ---
            "hmd_qw": None,
            "hmd_qi": None,
            "hmd_qj": None,
            "hmd_qk": None,
            "hmd_yaw": None,
            # --- headset velocity ---
            "hmd_vel_x": round(float(self._headset_velocity[0]), 6),
            "hmd_vel_y": round(float(self._headset_velocity[1]), 6),
            "hmd_vel_z": round(float(self._headset_velocity[2]), 6),
            "hmd_horiz_speed": round(self._headset_horiz_speed, 6),
            # --- gait signal state ---
            "gait_filtered_h": round(self._headset_gait_filtered_height or 0.0, 6),
            "gait_vel_sign": int(self._headset_gait_velocity_sign),
            "gait_horiz_gate": round(self._headset_gait_horiz_gate, 6),
            "gait_output": round(self._headset_gait_output, 6),
            "gait_pulse_rem": round(self._headset_gait_pulse_time_remaining, 6),
            "step_event": int(self._headset_gait_step_event),
            # --- robot base pose ---
            "robot_pos_x": None,
            "robot_pos_y": None,
            "robot_pos_z": None,
            "robot_qw": None,
            "robot_qi": None,
            "robot_qj": None,
            "robot_qk": None,
            "robot_yaw": None,
            # --- locomotion commands ---
            "cmd_forward": round(float(self._base_command[0]), 6) if self._base_command is not None else 0.0,
            "cmd_lateral": round(float(self._base_command[1]), 6) if self._base_command is not None else 0.0,
            "cmd_yaw": round(float(self._base_command[2]), 6) if self._base_command is not None else 0.0,
        }

        # Headset full pose
        pos = self._last_headset_raw_position
        if pos is not None:
            record["hmd_pos_x"] = round(float(pos[0]), 6)
            record["hmd_pos_y"] = round(float(pos[1]), 6)
            record["hmd_pos_z"] = round(float(pos[2]), 6)
        mat = self._last_headset_pose_matrix
        if mat is not None:
            try:
                q = mat.ExtractRotationQuat()
                imag = q.GetImaginary()
                record["hmd_qw"] = round(float(q.GetReal()), 6)
                record["hmd_qi"] = round(float(imag[0]), 6)
                record["hmd_qj"] = round(float(imag[1]), 6)
                record["hmd_qk"] = round(float(imag[2]), 6)
                qw, qi, qj, qk = float(q.GetReal()), float(imag[0]), float(imag[1]), float(imag[2])
                record["hmd_yaw"] = round(math.atan2(2.0 * (qw * qk + qi * qj), 1.0 - 2.0 * (qj * qj + qk * qk)), 6)
            except Exception:
                pass

        # Robot base pose + joints
        if self.g1 and self.g1.robot.is_physics_tensor_entity_valid():
            positions, orientations = self.g1.robot.get_world_poses()
            rp = self._first_pose_value(positions)
            ro = self._first_pose_value(orientations)
            if rp is not None and len(rp) >= 3:
                record["robot_pos_x"] = round(float(rp[0]), 6)
                record["robot_pos_y"] = round(float(rp[1]), 6)
                record["robot_pos_z"] = round(float(rp[2]), 6)
            if ro is not None and len(ro) >= 4:
                qw, qi, qj, qk = float(ro[0]), float(ro[1]), float(ro[2]), float(ro[3])
                record["robot_qw"] = round(qw, 6)
                record["robot_qi"] = round(qi, 6)
                record["robot_qj"] = round(qj, 6)
                record["robot_qk"] = round(qk, 6)
                record["robot_yaw"] = round(math.atan2(2.0 * (qw * qk + qi * qj), 1.0 - 2.0 * (qj * qj + qk * qk)), 6)

            # Joint positions and velocities
            try:
                dof_names = list(getattr(self.g1.robot, "dof_names", []))
                if dof_names and not self._behavioral_dof_names:
                    self._behavioral_dof_names = dof_names
                joint_pos_raw = self.g1.robot.get_dof_positions()
                joint_vel_raw = self.g1.robot.get_dof_velocities()
                joint_pos = self._first_pose_value(joint_pos_raw)
                joint_vel = self._first_pose_value(joint_vel_raw)
                for i, name in enumerate(self._behavioral_dof_names):
                    safe = name.replace(" ", "_")
                    record[f"j_{safe}_pos"] = (
                        round(float(joint_pos[i]), 6) if joint_pos is not None and i < len(joint_pos) else None
                    )
                    record[f"j_{safe}_vel"] = (
                        round(float(joint_vel[i]), 6) if joint_vel is not None and i < len(joint_vel) else None
                    )
            except Exception:
                pass

        self._headset_gait_step_event = False  # consume the flag
        self._behavioral_data_records.append(record)

    def _append_csv(self, path: Path, records: list) -> bool:
        """Queue detached rows for ordered disk append without blocking physics.

        The header is fixed at the first append (union of the buffered rows' keys in
        first-seen order) and reused for the rest of the session. This matters for
        behavior.csv: the j_* joint columns only appear on rows logged while the
        robot's physics tensors were valid. Rows missing a column write an empty
        cell (restval), and unexpected late-appearing keys are dropped rather than
        raising (extrasaction) — losing one exotic column beats losing the file.
        """
        if not records:
            return True
        if path in self._behavioral_csv_failed_paths:
            return False
        fieldnames = self._behavioral_csv_fieldnames.get(path.name)
        if fieldnames is None:
            seen: dict[str, None] = {}
            for record in records:
                for key in record:
                    seen.setdefault(key)
            fieldnames = list(seen)
            self._behavioral_csv_fieldnames[path.name] = fieldnames
        if self._behavioral_csv_writer is None:
            self._behavioral_csv_writer = BehavioralCsvWriter(max_pending=8)
        # These five collectors already create native immutable scalar cells;
        # copy their dictionaries without per-cell validation in the callback.
        return self._behavioral_csv_writer.enqueue_scalar_records(path, records, fieldnames)

    def _collect_behavioral_csv_results(self, *, close: bool = False) -> None:
        """Report errors on the main thread and retain their complete original rows."""
        writer = self._behavioral_csv_writer
        if writer is None:
            return
        results = writer.close() if close else writer.collect_completed()
        if close:
            self._behavioral_csv_writer = None
        for result in results:
            if result.error is not None:
                self._behavioral_csv_failed_batches.append(result)
                self._behavioral_csv_failed_paths.add(result.batch.path)
                carb.log_warn(
                    f"HumanoidExample: CSV write failed for {result.batch.path}: {result.error}; "
                    f"retained {len(result.batch.rows)} rows in _behavioral_csv_failed_batches"
                )

    def _behavioral_csv_streams(self) -> tuple:
        """Return current-session buffers in the established output order."""
        return (
            ("behavior.csv", self._behavioral_data_records),
            ("frame_timestamps.csv", self._behavioral_frame_records),
            ("hand_tracking.csv", self._hand_tracking_records),
            ("gaze.csv", self._gaze_records),
            ("object_states.csv", self._object_state_records),
        )

    def _flush_behavioral_csvs(self) -> None:
        """Queue buffered rows; leave unaccepted batches in place for the next flush.

        Called every ~2.5 s during play and once at session close. Incremental
        appends reduce buffered data; a force-quit can lose queued/unsaved rows,
        and a stalled disk can retain more than one interval in memory.
        Queue acceptance transfers ownership of copied rows to the worker;
        buffers remain intact when a submission is rejected. Disk failures are
        reported later through ``_collect_behavioral_csv_results``.
        """
        if self._behavioral_session_dir is None:
            return
        self._collect_behavioral_csv_results()
        streams = self._behavioral_csv_streams()
        if not any(records for _, records in streams):
            return
        if self._behavioral_csv_writer is None:
            self._behavioral_csv_writer = BehavioralCsvWriter(max_pending=8)
        # Let all five streams detach before this batch's CSV formatting starts;
        # otherwise the worker can contend for Python's GIL during later copies.
        with self._behavioral_csv_writer.submission_group():
            for filename, records in streams:
                if not records:
                    continue
                try:
                    accepted = self._append_csv(self._behavioral_session_dir / filename, records)
                except Exception as e:
                    carb.log_warn(f"HumanoidExample: failed to flush {filename}: {e}")
                    continue
                if accepted:
                    # A full queue keeps this exact buffer for a later flush.
                    records.clear()

    def _save_behavioral_data(self) -> None:
        """Flush any remaining rows and close the current recording session.

        Runs when the scene is cleared or the example is torn down. Idempotent: the
        buffers and the session handle are reset afterwards, so a second call is a no-op.
        """
        if self._behavioral_session_dir is None:
            return

        session_dir = self._behavioral_session_dir
        self._flush_behavioral_csvs()
        self._collect_behavioral_csv_results(close=True)
        # If the queue was full, its drain frees space for at most five remaining
        # streams. Session teardown is allowed to wait; physics never waits here.
        self._flush_behavioral_csvs()
        self._collect_behavioral_csv_results(close=True)
        for filename, records in self._behavioral_csv_streams():
            if records:
                path = session_dir / filename
                fields = self._behavioral_csv_fieldnames.get(filename)
                if fields is None:
                    fields = list(dict.fromkeys(key for record in records for key in record))
                failure = CsvWriteResult(
                    CsvBatch.snapshot(path, records, fields), "Rows could not be queued before session close"
                )
                self._behavioral_csv_failed_batches.append(failure)
                self._behavioral_csv_failed_paths.add(path)
                carb.log_warn(f"HumanoidExample: retained {len(records)} unsaved rows for {path}")
        carb.log_info(f"HumanoidExample: closed behavioral session {self._behavioral_session_id} at {session_dir}")

        # Reset buffers and close the session.
        self._behavioral_data_records = []
        self._behavioral_frame_records = []
        self._hand_tracking_records = []
        self._gaze_records = []
        self._object_state_records = []
        self._object_state_prev_positions = {}
        self._behavioral_csv_fieldnames = {}
        self._object_state_pose_batch = None
        self._behavioral_data_step_counter = 0
        self._behavioral_frame_counter = 0
        self._behavioral_session_dir = None
        self._behavioral_frame_dir = None
        self._behavioral_frame_camera = None

    def _parse_sample_box_index(self, prim_path) -> int | None:
        """Extract the numeric index from a sample-box prim path like '.../Box_07', else None."""
        if not prim_path:
            return None
        name = str(prim_path).rsplit("/", 1)[-1]
        if name.startswith("Box_"):
            try:
                return int(name.split("_")[-1])
            except ValueError:
                return None
        return None

    def _ensure_eye_camera_capture_initialized(self) -> None:
        """Lazily wrap the existing /World/G1_HeadCamera prim in a Camera sensor.

        Camera.initialize() attaches a render product + RGB annotator to the prim.
        Frame data refreshes at the app render rate (60 Hz configured for walking,
        90 Hz for stationary mode; actual throughput may be lower), not physics
        rate, so later get_rgba() calls are cheap: they return the most recently
        rendered frame, or None until the first frame is available. Initialization is
        deferred to the first capture attempt because the render pipeline is not ready
        during scene setup.
        """
        if self._behavioral_frame_camera is not None:
            return  # already initialized (Camera instance) or permanently failed (False)
        try:
            from isaacsim.sensors.camera import Camera

            camera = Camera(prim_path=self._head_camera_path, resolution=(256, 256))
            camera.initialize()
            self._behavioral_frame_camera = camera
            carb.log_info("HumanoidExample: initialized eye-camera frame capture")
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not initialize eye-camera capture, frames disabled: {e}")
            self._behavioral_frame_camera = False  # sentinel: tried once, don't retry every step

    def _capture_eye_camera_frame(self) -> None:
        """Save one PNG frame from the G1 eye camera (~10 Hz) and log it for frame_timestamps.csv.

        Capture is decimated relative to the 100 Hz scalar logs because PNG
        encoding runs synchronously here. The timestamp identifies the sampling
        callback, not a hardware exposure time; the camera may supply its latest
        rendered image. Downstream alignment uses the nearest behavioral simulation time.
        """
        if self._behavioral_session_dir is None or self._behavioral_frame_dir is None:
            return
        if self._behavioral_data_step_counter % self._behavioral_frame_log_every_n_steps != 0:
            return

        self._ensure_eye_camera_capture_initialized()
        if not self._behavioral_frame_camera:
            return

        try:
            rgba = self._behavioral_frame_camera.get_rgba()
        except Exception:
            rgba = None
        if rgba is None:
            # No rendered frame yet (rendering runs slower than physics); skip quietly.
            return

        frame_id = self._behavioral_frame_counter
        image_name = f"frame_{frame_id:06d}.png"
        try:
            from PIL import Image

            # Level 1 preserves every pixel while reducing time spent encoding
            # inside the physics callback; the tradeoff is larger PNG files.
            Image.fromarray(rgba[:, :, :3]).save(self._behavioral_frame_dir / image_name, compress_level=1)
        except Exception as e:
            carb.log_warn(f"HumanoidExample: failed to save eye-camera frame: {e}")
            return

        self._behavioral_frame_records.append(
            {
                "frame_id": frame_id,
                "unix_time": round(time.time(), 6),
                "sim_time": round(self._headset_gait_time, 6),
                "camera_name": "eye_camera",
                "image_path": f"frames/eye_camera/{image_name}",
            }
        )
        self._behavioral_frame_counter += 1

    def _get_raw_hand_or_controller_pose(self, input_device):
        """Return an absolute hand-tracking or controller pose for logging (ignores grip gating)."""
        if input_device is None:
            return None
        hand_pose = self._get_hand_tracking_pose(input_device)
        if hand_pose is not None:
            return hand_pose
        try:
            pose_names = {str(name) for name in input_device.get_pose_names()}
        except Exception:
            pose_names = set()
        for pose_name in self._controller_pose_candidates:
            if pose_name and pose_names and pose_name not in pose_names:
                continue
            pose = read_world_pose(input_device, pose_name)
            if pose is not None:
                return pose
        return None

    def _collect_hand_tracking_sample(self) -> None:
        """Record left/right hand (or controller) pose plus grip/trigger/button values, ~100 Hz.

        Unlike the arm-teleop path, poses here are logged unconditionally — not gated on
        grip being held — so the dataset always contains raw hand motion whenever
        tracking is available. ``valid=0`` means no usable pose was available,
        including an absent device or a present device with invalid tracking.
        """
        left_xr = self._get_xr_input_device("/user/hand/left")
        right_xr = self._get_xr_input_device("/user/hand/right")

        def _pose_fields(device):
            """Serialize a valid world pose as XYZ/WXYZ, or explicit missing fields."""
            pose = self._get_raw_hand_or_controller_pose(device)
            if pose is None:
                return {
                    "valid": 0,
                    "pos_x": None,
                    "pos_y": None,
                    "pos_z": None,
                    "qw": None,
                    "qx": None,
                    "qy": None,
                    "qz": None,
                }
            position = pose.ExtractTranslation()
            quat = pose.ExtractRotationQuat()
            imag = quat.GetImaginary()
            return {
                "valid": 1,
                "pos_x": round(float(position[0]), 6),
                "pos_y": round(float(position[1]), 6),
                "pos_z": round(float(position[2]), 6),
                "qw": round(float(quat.GetReal()), 6),
                "qx": round(float(imag[0]), 6),
                "qy": round(float(imag[1]), 6),
                "qz": round(float(imag[2]), 6),
            }

        left_fields = _pose_fields(left_xr)
        right_fields = _pose_fields(right_xr)

        left_grip = max(
            self._get_xr_gesture_value(left_xr, "squeeze", "value"),
            self._get_xr_gesture_value(left_xr, "squeeze", "click"),
            self._get_xr_gesture_value(left_xr, "grip", "value"),
        )
        right_grip = max(
            self._get_xr_gesture_value(right_xr, "squeeze", "value"),
            self._get_xr_gesture_value(right_xr, "squeeze", "click"),
            self._get_xr_gesture_value(right_xr, "grip", "value"),
        )
        left_trigger = max(
            self._get_xr_gesture_value(left_xr, "trigger", "value"),
            self._get_xr_gesture_value(left_xr, "trigger", "click"),
        )
        right_trigger = max(
            self._get_xr_gesture_value(right_xr, "trigger", "value"),
            self._get_xr_gesture_value(right_xr, "trigger", "click"),
        )
        left_button_x = max(
            self._get_xr_gesture_value(left_xr, "x", "value"),
            self._get_xr_gesture_value(left_xr, "x", "click"),
        )
        right_button_a = max(
            self._get_xr_gesture_value(right_xr, "a", "value"),
            self._get_xr_gesture_value(right_xr, "a", "click"),
        )

        record = {
            "unix_time": round(time.time(), 6),
            "sim_time": round(self._headset_gait_time, 6),
            "step_index": self._behavioral_data_step_counter,
            "left_hand_valid": left_fields["valid"],
            "left_hand_pos_x": left_fields["pos_x"],
            "left_hand_pos_y": left_fields["pos_y"],
            "left_hand_pos_z": left_fields["pos_z"],
            "left_hand_qw": left_fields["qw"],
            "left_hand_qx": left_fields["qx"],
            "left_hand_qy": left_fields["qy"],
            "left_hand_qz": left_fields["qz"],
            "right_hand_valid": right_fields["valid"],
            "right_hand_pos_x": right_fields["pos_x"],
            "right_hand_pos_y": right_fields["pos_y"],
            "right_hand_pos_z": right_fields["pos_z"],
            "right_hand_qw": right_fields["qw"],
            "right_hand_qx": right_fields["qx"],
            "right_hand_qy": right_fields["qy"],
            "right_hand_qz": right_fields["qz"],
            "left_grip": round(left_grip, 6),
            "right_grip": round(right_grip, 6),
            "left_trigger": round(left_trigger, 6),
            "right_trigger": round(right_trigger, 6),
            "left_button_x": round(left_button_x, 6),
            "right_button_a": round(right_button_a, 6),
        }

        # Preserve the operator's smoothed request separately from the target
        # limited by physical contact. Actual joint positions remain in behavior.csv.
        for side in ("left", "right"):
            curls = self._latest_finger_curls.get(side, {})
            applied = self._applied_finger_curls.get(side, {})
            record[f"{side}_finger_source"] = self._finger_curl_source.get(side, "none")
            for role in (*self._finger_roles, "thumb_yaw"):
                value = curls.get(role)
                record[f"{side}_finger_{role}"] = round(float(value), 6) if value is not None else None
                target = applied.get(role)
                record[f"{side}_finger_target_{role}"] = round(float(target), 6) if target is not None else None
            record[f"{side}_hand_closure"] = round(self._get_hand_closure(side), 6)
            result = self._physical_grasp_results.get(side)
            record[f"{side}_contact_supported"] = int(bool(result and result.contact_supported))
            record[f"{side}_contact_object"] = result.object_path if result else None
            record[f"{side}_contact_mode"] = result.mode if result else None

        # Keep each hand's pinch/wrap classification separate. Two palms may
        # support a carton together while neither hand encloses it individually.
        bimanual = self._bimanual_grasp_result
        record.update(
            bimanual_state=bimanual.state,
            bimanual_object_path=bimanual.object_path,
            bimanual_contact_supported=int(bimanual.contact_supported),
            bimanual_opposing_contacts=int(bimanual.opposing_contacts),
            bimanual_left_normal_force_n=bimanual.normal_force_n_by_side["left"],
            bimanual_right_normal_force_n=bimanual.normal_force_n_by_side["right"],
            bimanual_estimated_vertical_capacity_n=bimanual.estimated_total_vertical_capacity_n,
            bimanual_required_vertical_support_n=bimanual.required_vertical_support_n,
            bimanual_capacity_exceeds_weight=(
                int(bimanual.capacity_exceeds_weight) if bimanual.capacity_exceeds_weight is not None else None
            ),
        )
        self._hand_tracking_records.append(record)

    def _collect_gaze_sample(self) -> None:
        """Record one gaze ray row (~100 Hz), preferring real eye tracking when present.

        Two sources, distinguished by the gaze_source column:
        - "eye_tracker": Quest Pro OpenXR eye gaze via EyeGazeTracker, including its
          raycast hit (already robot-body filtered).
        - "hmd_forward": fallback — HMD position + facing (-Z) direction as a weak
          intent proxy, with a local PhysX raycast capped at _gaze_raycast_max_distance.
        Sample-box hits also get their numeric object_id in both cases.
        """
        record = {
            "unix_time": round(time.time(), 6),
            "sim_time": round(self._headset_gait_time, 6),
            "step_index": self._behavioral_data_step_counter,
            "gaze_source": None,
            "gaze_valid": 0,
            "gaze_origin_x": None,
            "gaze_origin_y": None,
            "gaze_origin_z": None,
            "gaze_dir_x": None,
            "gaze_dir_y": None,
            "gaze_dir_z": None,
            "gaze_hit_valid": 0,
            "gaze_hit_x": None,
            "gaze_hit_y": None,
            "gaze_hit_z": None,
            "gaze_hit_distance": None,
            "gaze_hit_object_path": None,
            "gaze_hit_object_id": None,
        }

        # Preferred source: real Quest Pro eye tracking (raycast already done there).
        gaze = self._eye_gaze_tracker.latest if self._eye_gaze_tracker is not None else None
        if gaze is not None and gaze.valid and gaze.origin is not None and gaze.direction is not None:
            record["gaze_source"] = gaze.source
            record["gaze_valid"] = 1
            record["gaze_origin_x"] = round(float(gaze.origin[0]), 6)
            record["gaze_origin_y"] = round(float(gaze.origin[1]), 6)
            record["gaze_origin_z"] = round(float(gaze.origin[2]), 6)
            record["gaze_dir_x"] = round(float(gaze.direction[0]), 6)
            record["gaze_dir_y"] = round(float(gaze.direction[1]), 6)
            record["gaze_dir_z"] = round(float(gaze.direction[2]), 6)
            if gaze.hit_valid and gaze.hit_position is not None:
                record["gaze_hit_valid"] = 1
                record["gaze_hit_x"] = round(float(gaze.hit_position[0]), 6)
                record["gaze_hit_y"] = round(float(gaze.hit_position[1]), 6)
                record["gaze_hit_z"] = round(float(gaze.hit_position[2]), 6)
                if gaze.hit_distance is not None:
                    record["gaze_hit_distance"] = round(float(gaze.hit_distance), 6)
                record["gaze_hit_object_path"] = gaze.hit_object_path
                record["gaze_hit_object_id"] = self._parse_sample_box_index(gaze.hit_object_path)
            self._gaze_records.append(record)
            return

        # A tracker that reports loss must stay invalid; do not resurrect its last
        # headset pose from the gait logger. If the optional tracker could not load,
        # record a fresh validated world-space head direction without claiming an eye hit.
        if self._eye_gaze_tracker is None:
            pose = read_world_pose(self._get_xr_input_device("/user/head"))
            if pose is not None:
                origin = pose.ExtractTranslation()
                forward = pose.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0)).GetNormalized()
                record["gaze_source"] = "hmd_forward"
                record["gaze_valid"] = 1
                for axis, value in zip("xyz", origin):
                    record[f"gaze_origin_{axis}"] = round(float(value), 6)
                for axis, value in zip("xyz", forward):
                    record[f"gaze_dir_{axis}"] = round(float(value), 6)

        self._gaze_records.append(record)

    def _get_object_state_pose_batch(self, stage, paths: tuple[str, ...]) -> dict | None:
        """Read existing package bodies once, with no schema edits or physics flush.

        The native tensor view supplies XYZ + XYZW rows in its own documented
        prim order. Retain only that view, never pose data, and rebuild it after
        a stage/physics generation or package-membership change. Any failed
        batch leaves the existing per-object reader available for this sample.
        """
        if not paths:
            self._object_state_pose_batch = None
            return {}
        try:
            simulation = SimulationManager.get_physics_simulation_view()
            if simulation is None or not simulation.is_valid:
                self._object_state_pose_batch = None
                return None
            batch = self._object_state_pose_batch
            if (
                batch is None
                or batch["stage"] != stage
                or batch["simulation"] is not simulation
                or batch["paths"] != paths
            ):
                # These exact paths were checked for RigidBodyAPI by the
                # collector. A native read-only view cannot create new bodies,
                # unlike constructing a high-level RigidPrim during playback.
                view = simulation.create_rigid_body_view(list(paths))
                view_paths = tuple(str(path) for path in view.prim_paths)
                if len(view_paths) != len(paths) or set(view_paths) != set(paths):
                    raise RuntimeError("Package pose batch does not match existing rigid roots")
                batch = {"stage": stage, "simulation": simulation, "paths": paths, "view": view, "order": view_paths}
                self._object_state_pose_batch = batch
            rows = batch["view"].get_transforms().numpy()
            if rows.shape != (len(paths), 7):
                raise RuntimeError("Invalid package pose batch dimensions")
            poses = {}
            for path, row in zip(batch["order"], rows):
                values = tuple(float(value) for value in row)
                # A bad body does not erase valid neighboring rows. The caller
                # retries only the missing body through its existing reader.
                if not all(math.isfinite(value) for value in values):
                    continue
                if sum(value * value for value in values[3:]) <= 1e-16:
                    continue
                poses[path] = (
                    Gf.Vec3d(*values[:3]),
                    Gf.Quatd(values[6], Gf.Vec3d(*values[3:6])).GetNormalized(),
                )
            return poses
        except Exception:
            self._object_state_pose_batch = None
            return None

    def _collect_object_state_sample(self) -> None:
        """Record one row per sample box: world pose, velocity, and grab state, ~100 Hz.

        Preserve the dataset's existing velocity convention: finite differences
        between consecutive logged positions, with zero velocity in the first row.
        Batched native pose reads do not change that convention.
        """
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            self._object_state_pose_batch = None
            return
        root = stage.GetPrimAtPath(self._sample_box_root_path)
        if not root.IsValid():
            self._object_state_pose_batch = None
            return

        # Sample roots already carry the rigid-body API; ignore decorative
        # children rather than accidentally promoting them to physical objects.
        paths = tuple(str(prim.GetPath()) for prim in root.GetChildren() if prim.HasAPI(UsdPhysics.RigidBodyAPI))
        poses = self._get_object_state_pose_batch(stage, paths)

        unix_now = round(time.time(), 6)
        sim_now = round(self._headset_gait_time, 6)
        dt = self._world_settings.get("physics_dt", 1.0 / 200.0) * self._behavioral_data_log_every_n_steps

        grabbed_by_path = {path: side for side, path in self._grabbed_objects_by_side.items()}
        for path in paths:
            pose = poses.get(path) if poses is not None else None
            if pose is None:
                pose = self._get_object_world_pose(path)
            if pose is None:
                continue
            position, quat = pose
            imag = quat.GetImaginary()

            prev_position = self._object_state_prev_positions.get(path)
            if prev_position is not None and dt > 0.0:
                velocity = (position - prev_position) * (1.0 / dt)
            else:
                velocity = Gf.Vec3d(0.0, 0.0, 0.0)
            self._object_state_prev_positions[path] = Gf.Vec3d(position)

            bimanual = self._bimanual_grasp_result
            bimanual_supported = bimanual.contact_supported and bimanual.object_path == path
            supported_sides = (
                ["left", "right"]
                if bimanual_supported
                else [
                    side
                    for side, result in self._physical_grasp_results.items()
                    if result.contact_supported and result.object_path == path
                ]
            )

            self._object_state_records.append(
                {
                    "unix_time": unix_now,
                    "sim_time": sim_now,
                    "step_index": self._behavioral_data_step_counter,
                    "object_id": self._parse_sample_box_index(path),
                    "object_path": path,
                    "pos_x": round(float(position[0]), 6),
                    "pos_y": round(float(position[1]), 6),
                    "pos_z": round(float(position[2]), 6),
                    "qw": round(float(quat.GetReal()), 6),
                    "qx": round(float(imag[0]), 6),
                    "qy": round(float(imag[1]), 6),
                    "qz": round(float(imag[2]), 6),
                    "vel_x": round(float(velocity[0]), 6),
                    "vel_y": round(float(velocity[1]), 6),
                    "vel_z": round(float(velocity[2]), 6),
                    "is_grabbed": int(path in grabbed_by_path),
                    "grabbed_by": grabbed_by_path.get(path),
                    "grasp_mode": self._grasp_mode,
                    "contact_supported": int(bool(supported_sides)),
                    "contact_hand": "|".join(supported_sides),
                    "bimanual_contact_supported": int(bimanual_supported),
                    "bimanual_opposing_contacts": int(bimanual.opposing_contacts and bimanual.object_path == path),
                    "contact_health": self._contact_health if self._grasp_mode == "physical" else "not_used",
                }
            )

    def _collect_all_behavioral_data(self) -> None:
        """Advance the shared logging counter and dispatch every per-modality collector.

        Called once per physics step. One counter drives all modalities so
        their rows stay aligned by step_index:
        - eye-camera frames: nominally 10 Hz — PNG encoding remains synchronous
        - behavior / hand / gaze / object rows: nominally 100 Hz
        - CSV batch submission: every 2.5 simulation seconds, with disk writes on
          the worker. A force-quit can still lose pending or buffered rows.
        """
        if not self._behavioral_data_enabled:
            return
        self._behavioral_data_step_counter += 1
        self._capture_eye_camera_frame()
        if self._behavioral_data_step_counter % self._behavioral_flush_every_n_steps == 0:
            self._flush_behavioral_csvs()
        if self._behavioral_data_step_counter % self._behavioral_data_log_every_n_steps != 0:
            return
        self._collect_behavioral_sample()
        self._collect_hand_tracking_sample()
        self._collect_gaze_sample()
        self._collect_object_state_sample()

    def _smooth_headset_gait_output(self, target: float, dt: float) -> float:
        """Smooth the normalized headset-gait forward command."""
        target = self._clamp_value(target, 0.0, 1.0)
        if dt <= 0.0:
            self._headset_gait_output = target
            return self._headset_gait_output
        smoothing_time = (
            self._headset_gait_attack_time if target > self._headset_gait_output else self._headset_gait_release_time
        )
        alpha = 1.0 if smoothing_time <= 0.0 else self._clamp_value(dt / smoothing_time, 0.0, 1.0)
        self._headset_gait_output += (target - self._headset_gait_output) * alpha
        self._headset_gait_output = self._clamp_value(self._headset_gait_output, 0.0, 1.0)
        return self._headset_gait_output

    def _register_headset_gait_extremum(self, extremum_type: str, height: float, time_now: float) -> None:
        """Accept a local peak/trough and trigger one constant step pulse when it looks human-paced."""
        if time_now - self._headset_gait_last_extremum_time < 0.10:
            return
        self._headset_gait_last_extremum_time = time_now

        amplitude = 0.0
        opposite_gap = None
        if extremum_type == "peak":
            if self._headset_gait_last_trough_height is not None and self._headset_gait_last_trough_time is not None:
                amplitude = height - self._headset_gait_last_trough_height
                opposite_gap = time_now - self._headset_gait_last_trough_time
            self._headset_gait_last_peak_height = height
            self._headset_gait_last_peak_time = time_now
        else:
            if self._headset_gait_last_peak_height is not None and self._headset_gait_last_peak_time is not None:
                amplitude = self._headset_gait_last_peak_height - height
                opposite_gap = time_now - self._headset_gait_last_peak_time
            self._headset_gait_last_trough_height = height
            self._headset_gait_last_trough_time = time_now

        if amplitude < self._headset_gait_min_amplitude:
            return
        if opposite_gap is None or opposite_gap > self._headset_gait_max_extremum_gap:
            return
        if time_now - self._headset_gait_last_step_time < self._headset_gait_min_step_interval:
            return

        self._headset_gait_last_step_time = time_now
        self._headset_gait_step_event = True
        self._headset_gait_pulse_time_remaining = max(
            self._headset_gait_pulse_time_remaining,
            self._headset_gait_pulse_duration,
        )

    def _update_headset_gait_command(self, dt: float) -> float:
        """Convert headset vertical peaks/troughs into a normalized forward walking command."""
        self._headset_gait_time += max(float(dt), 0.0)
        self._headset_gait_pulse_time_remaining = max(0.0, self._headset_gait_pulse_time_remaining - max(dt, 0.0))

        # Read the HMD pose and velocity even when gait walking is disabled:
        # sim_time and the hmd_* columns in behavior.csv, plus the HMD-forward
        # fallback in gaze.csv, come from these reads — not from the detector.
        height = self._get_headset_tracking_height()
        self._update_headset_velocity(dt)
        if not self._headset_gait_enabled or height is None:
            return self._smooth_headset_gait_output(0.0, dt)

        if self._headset_gait_height_baseline is None:
            self._headset_gait_height_baseline = height
            self._headset_gait_filtered_height = 0.0
            return self._smooth_headset_gait_output(0.0, dt)

        baseline_alpha = self._clamp_value(dt / self._headset_gait_baseline_time, 0.0, 1.0)
        self._headset_gait_height_baseline += (height - self._headset_gait_height_baseline) * baseline_alpha
        centered_height = height - self._headset_gait_height_baseline

        previous_filtered = self._headset_gait_filtered_height
        filter_alpha = self._clamp_value(dt / self._headset_gait_filter_time, 0.0, 1.0)
        filtered_height = previous_filtered + (centered_height - previous_filtered) * filter_alpha
        self._headset_gait_filtered_height = filtered_height

        velocity = 0.0 if dt <= 0.0 else (filtered_height - previous_filtered) / dt
        if velocity > self._headset_gait_velocity_deadzone:
            velocity_sign = 1
        elif velocity < -self._headset_gait_velocity_deadzone:
            velocity_sign = -1
        else:
            velocity_sign = self._headset_gait_velocity_sign

        if self._headset_gait_velocity_sign > 0 and velocity_sign < 0:
            self._register_headset_gait_extremum("peak", previous_filtered, self._headset_gait_time)
        elif self._headset_gait_velocity_sign < 0 and velocity_sign > 0:
            self._register_headset_gait_extremum("trough", previous_filtered, self._headset_gait_time)

        if velocity_sign != 0:
            self._headset_gait_velocity_sign = velocity_sign

        target = self._headset_gait_forward_intensity if self._headset_gait_pulse_time_remaining > 0.0 else 0.0
        # Gate: suppress gait when headset is stationary (nodding in place) vs. actually moving
        target *= self._headset_gait_horiz_gate
        return self._smooth_headset_gait_output(target, dt)

    def _log_xr_input_status_once(self, left_xr, right_xr) -> None:
        """Log whether XR controllers are visible to the example."""
        if self._xr_input_status_logged:
            return
        self._xr_input_status_logged = True
        carb.log_info(f"HumanoidExample XR input devices: left={left_xr is not None}, right={right_xr is not None}")
        for label, device in (("left", left_xr), ("right", right_xr)):
            if device is None:
                continue
            try:
                input_names = [str(name) for name in device.get_input_names()]
                carb.log_info(f"HumanoidExample XR {label} controller inputs: {input_names}")
            except Exception:
                pass

    def _log_hand_tracking_status_once(self, left_xr, right_xr) -> None:
        """Log available XR hand-tracking data once for tuning/debugging."""
        if self._hand_tracking_status_logged:
            return
        self._hand_tracking_status_logged = True
        for label, device in (("left", left_xr), ("right", right_xr)):
            if device is None:
                carb.log_info(f"HumanoidExample XR {label} hand tracking: no device")
                continue
            try:
                source = str(device.get_hand_tracking_data_source())
            except Exception:
                source = ""
            try:
                pose_names = [str(name) for name in device.get_pose_names()]
            except Exception:
                pose_names = []
            carb.log_info(f"HumanoidExample XR {label} hand tracking source='{source}', pose_names={pose_names}")

    def _configure_g1_arm_dofs(self) -> None:
        """Find G1 arm DOFs so hand tracking can override only the arms."""
        if self._g1_arm_dofs_configured or not self.g1:
            return

        dof_names = list(getattr(self.g1.robot, "dof_names", []))
        if not dof_names:
            return

        arm_name_map = {
            "left": {
                "shoulder_pitch": ("left_shoulder_pitch_joint", "left_shoulder_pitch"),
                "shoulder_roll": ("left_shoulder_roll_joint", "left_shoulder_roll"),
                "shoulder_yaw": ("left_shoulder_yaw_joint", "left_shoulder_yaw"),
                "elbow": ("left_elbow_joint", "left_elbow"),
                "wrist_roll": ("left_wrist_roll_joint",),
                "wrist_pitch": ("left_wrist_pitch_joint",),
                "wrist_yaw": ("left_wrist_yaw_joint",),
            },
            "right": {
                "shoulder_pitch": ("right_shoulder_pitch_joint", "right_shoulder_pitch"),
                "shoulder_roll": ("right_shoulder_roll_joint", "right_shoulder_roll"),
                "shoulder_yaw": ("right_shoulder_yaw_joint", "right_shoulder_yaw"),
                "elbow": ("right_elbow_joint", "right_elbow"),
                "wrist_roll": ("right_wrist_roll_joint",),
                "wrist_pitch": ("right_wrist_pitch_joint",),
                "wrist_yaw": ("right_wrist_yaw_joint",),
            },
        }

        for side, joints in arm_name_map.items():
            self._g1_arm_dof_indices_by_side[side] = {}
            self._g1_arm_joint_names_by_side[side] = {}
            for joint_key, candidates in joints.items():
                match = next((name for name in candidates if name in dof_names), None)
                if match is None:
                    match = next(
                        (name for name in dof_names if any(candidate in name for candidate in candidates)), None
                    )
                if match is None:
                    continue
                self._g1_arm_dof_indices_by_side[side][joint_key] = dof_names.index(match)
                self._g1_arm_joint_names_by_side[side][joint_key] = match

        all_indices = sorted(
            {index for side_indices in self._g1_arm_dof_indices_by_side.values() for index in side_indices.values()}
        )
        self._g1_arm_joint_defaults = {}
        self._g1_arm_joint_limits = {}
        if all_indices:
            try:
                default_pos = self.g1.default_pos.detach().cpu().numpy()
            except Exception:
                default_pos = None
            try:
                lower_limits, upper_limits = self.g1.robot.get_dof_limits(dof_indices=all_indices)
                lower_limits = lower_limits.numpy()[0]
                upper_limits = upper_limits.numpy()[0]
            except Exception:
                lower_limits = None
                upper_limits = None
            for i, dof_index in enumerate(all_indices):
                self._g1_arm_joint_defaults[dof_index] = (
                    float(default_pos[dof_index]) if default_pos is not None else 0.0
                )
                if lower_limits is not None and upper_limits is not None:
                    self._g1_arm_joint_limits[dof_index] = (float(lower_limits[i]), float(upper_limits[i]))

        self._g1_arm_dofs_configured = True
        carb.log_info(f"HumanoidExample G1 DOFs: {dof_names}")
        carb.log_info(f"HumanoidExample G1 hand-tracked arm DOFs: {self._g1_arm_joint_names_by_side}")

    def _get_hand_input_kind(self, input_device) -> str:
        """Classify the current device once per synchronous physics callback."""
        snapshot = self._get_teleop_hand_snapshot(input_device)
        if snapshot is None:
            return self._read_hand_input_kind(input_device)
        if "input_kind" not in snapshot:
            snapshot["input_kind"] = self._read_hand_input_kind(input_device)
        return snapshot["input_kind"]

    def _read_hand_input_kind(self, input_device) -> str:
        """Distinguish optical landmarks from a live controller despite source metadata.

        Kit can report `hand` immediately after its hand component starts, while the
        device still contains only the six Touch interaction poses. Generic `palm`,
        `pinch`, and `poke` poses are not a skeleton. Keep partially present skeletons
        optical, so an occlusion cannot turn stale buttons into a controller grab.
        """
        if input_device is None:
            return "none"
        try:
            source = str(input_device.get_hand_tracking_data_source())
        except (AttributeError, RuntimeError):
            source = ""
        try:
            pose_names = {str(name) for name in input_device.get_pose_names()}
        except (AttributeError, RuntimeError):
            pose_names = set()
        if source == "hand":
            skeletal_names = {"wrist"}
            skeletal_names.update(name for chain in self._finger_curl_joint_chains.values() for name in chain)
            if pose_names.intersection(skeletal_names):
                return "hand_tracking"
            # Accept mislabeled Touch input only with its real grip pose and action
            # components. Hand-interaction pinch/poke poses alone cannot enable this.
            if "grip" not in pose_names or read_world_pose(input_device, "grip") is None:
                return "none"
            try:
                inputs = {str(name) for name in input_device.get_input_names()}
            except (AttributeError, RuntimeError):
                return "none"
            return "controller" if {"trigger", "thumbstick"}.issubset(inputs) else "none"
        # A disconnected controller may keep stale analog values. It cannot keep
        # the fingers closed without any valid controller pose in this frame.
        for name in self._controller_pose_candidates:
            if name and pose_names and name not in pose_names:
                continue
            if read_world_pose(input_device, name) is not None:
                return "controller"
        return "none"

    def _get_hand_tracking_pose(self, input_device):
        """Return a tracked hand pose matrix from the best available hand pose name."""
        if self._get_hand_input_kind(input_device) != "hand_tracking":
            return None

        try:
            pose_names = {str(name) for name in input_device.get_pose_names()}
        except Exception:
            pose_names = set()

        for pose_name in self._hand_pose_candidates:
            if pose_name and pose_names and pose_name not in pose_names:
                continue
            pose = read_world_pose(input_device, pose_name)
            if pose is not None:
                return pose
        return None

    def _get_controller_arm_pose(self, side: str, input_device):
        """Return the valid world controller pose while the grip clutch is held.

        Calibration is done in the robot body frame by
        `_compute_arm_target_body_position`, so moving or turning the robot cannot
        masquerade as operator hand motion.
        """
        if self._optical_hands_only or self._get_hand_input_kind(input_device) != "controller":
            return None
        if not self._is_controller_arm_pose_enabled(input_device):
            self._controller_arm_neutral_positions.pop(side, None)
            self._controller_arm_neutral_targets.pop(side, None)
            return None
        try:
            pose_names = {str(name) for name in input_device.get_pose_names()}
        except Exception:
            pose_names = set()

        for pose_name in self._controller_pose_candidates:
            if pose_name and pose_names and pose_name not in pose_names:
                continue
            pose = read_world_pose(input_device, pose_name)
            if pose is not None:
                return pose
        return None

    def _is_controller_arm_pose_enabled(self, input_device) -> bool:
        """Use controller pose for arm teleop only while the grip/squeeze is held."""
        squeeze = self._get_xr_gesture_value(input_device, "squeeze", "value")
        squeeze_click = self._get_xr_gesture_value(input_device, "squeeze", "click")
        grip = self._get_xr_gesture_value(input_device, "grip", "value")
        return max(squeeze, squeeze_click, grip) >= self._arm_pose_enable_threshold

    def _get_g1_base_pose_for_arms(self):
        """Return G1 base position and yaw for body-frame arm mapping."""
        if not self.g1 or not self.g1.robot.is_physics_tensor_entity_valid():
            return None
        positions, orientations = self.g1.robot.get_world_poses()
        position = self._first_pose_value(positions)
        orientation = self._first_pose_value(orientations)
        if position is None or orientation is None or len(position) < 3 or len(orientation) < 4:
            return None

        qw, qx, qy, qz = (float(orientation[0]), float(orientation[1]), float(orientation[2]), float(orientation[3]))
        yaw = math.atan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        return Gf.Vec3d(float(position[0]), float(position[1]), float(position[2])), yaw

    def _stage_vector_to_g1_body(self, vector: Gf.Vec3d, yaw: float) -> Gf.Vec3d:
        """Rotate a world-space vector into the G1 base frame using base yaw."""
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        return Gf.Vec3d(
            cos_yaw * vector[0] + sin_yaw * vector[1],
            -sin_yaw * vector[0] + cos_yaw * vector[1],
            vector[2],
        )

    def _g1_body_point_to_stage(self, point: Gf.Vec3d, base_position: Gf.Vec3d, yaw: float) -> Gf.Vec3d:
        """Transform a body-frame point into stage coordinates."""
        cos_yaw = math.cos(yaw)
        sin_yaw = math.sin(yaw)
        return base_position + Gf.Vec3d(
            cos_yaw * point[0] - sin_yaw * point[1],
            sin_yaw * point[0] + cos_yaw * point[1],
            point[2],
        )

    def _compute_arm_target_body_position(
        self, side: str, hand_pose: Gf.Matrix4d, base_position: Gf.Vec3d, yaw: float, pose_is_relative: bool = False
    ) -> Gf.Vec3d:
        """Map a controller/hand pose into the visible arm-rig target point."""
        side_sign = 1.0 if side == "left" else -1.0
        hand_position = hand_pose.ExtractTranslation()
        hand_body = self._stage_vector_to_g1_body(hand_position - base_position, yaw)
        if pose_is_relative:
            neutral = self._controller_arm_neutral_positions.get(side)
            if neutral is None:
                self._controller_arm_neutral_positions[side] = Gf.Vec3d(hand_body)
                neutral = hand_body
                # Engage the clutch where the actual palm is, avoiding a jump to a
                # hard-coded pose on every squeeze or tracking reacquisition.
                target = Gf.Vec3d(0.24, 0.24 * side_sign, 0.08)
                hand_prim = self._get_hand_link_prim(side)
                if hand_prim is not None:
                    positions, _ = hand_prim.get_world_poses()
                    value = self._first_pose_value(positions)
                    palm_world = Gf.Vec3d(*[float(v) for v in value[:3]])
                    palm_world += self._palm_offset_world(side, palm_world)
                    target = self._stage_vector_to_g1_body(palm_world - base_position, yaw)
                self._controller_arm_neutral_targets[side] = target
            controller_delta = hand_body - neutral
            hand_body = Gf.Vec3d(self._controller_arm_neutral_targets[side])
            hand_body += Gf.Vec3d(
                self._clamp_value(controller_delta[0] * 1.3, -0.28, 0.42),
                self._clamp_value(controller_delta[1] * 1.2, -0.36, 0.36),
                self._clamp_value(controller_delta[2] * 1.5, -0.40, 0.40),
            )
        return hand_body

    @staticmethod
    def _build_palm_frame(
        side: str, wrist: Gf.Vec3d, middle: Gf.Vec3d, index: Gf.Vec3d, little: Gf.Vec3d
    ) -> Gf.Matrix4d | None:
        """Build a rotation from rigid palm landmarks, independent of finger curl.

        The rows are the distal direction, a side-adjusted transverse direction,
        and the outward palm normal. Side adjustment keeps a proper right-handed
        frame for both hands, with the same physical meaning for the palm normal.
        Collinear or missing landmarks cannot establish a palm orientation.
        """
        if side not in ("left", "right") or any(point is None for point in (wrist, middle, index, little)):
            return None
        if not all(math.isfinite(float(value)) for point in (wrist, middle, index, little) for value in point):
            return None
        forward = middle - wrist
        if forward.GetLength() <= 1e-6:
            return None
        forward.Normalize()
        radial = index - little
        width = radial.GetLength()
        radial -= forward * Gf.Dot(radial, forward)
        if radial.GetLength() <= max(1e-6, width * 0.05):
            return None
        radial.Normalize()
        transverse = radial if side == "left" else -radial
        normal = Gf.Cross(forward, transverse).GetNormalized()
        transverse = Gf.Cross(normal, forward).GetNormalized()
        return Gf.Matrix4d(
            forward[0],
            forward[1],
            forward[2],
            0.0,
            transverse[0],
            transverse[1],
            transverse[2],
            0.0,
            normal[0],
            normal[1],
            normal[2],
            0.0,
            0.0,
            0.0,
            0.0,
            1.0,
        )

    def _get_robot_palm_local_frame(self, side: str) -> Gf.Matrix4d | None:
        """Read the Inspire palm frame from fixed joint anchors in the hand link.

        Proximal joint anchors on the hand base remain fixed when fingers curl.
        Read their USD joint schemas once because no prim wrapper exposes these
        local anchors. Do not calibrate against the robot's initial wrist pose:
        that would preserve an arbitrary flat-palm/vertical-palm mismatch.
        """
        if side in self._robot_palm_local_frames:
            return self._robot_palm_local_frames[side]
        stage = omni.usd.get_context().get_stage()
        hand_path = self._get_hand_link_path(side)
        if stage is None or hand_path is None:
            return None
        letter = "L" if side == "left" else "R"
        points = {}
        for role, joint_role in (("middle", "middle"), ("index", "index"), ("little", "pinky")):
            joint_path = f"{self._g1_prim_path}/{side}_hand/joints/{letter}_{joint_role}_proximal_joint"
            joint = UsdPhysics.Joint.Get(stage, joint_path)
            if not joint or joint.GetBody0Rel().GetTargets() != [Sdf.Path(hand_path)]:
                return None
            anchor = joint.GetLocalPos0Attr().Get()
            if anchor is None:
                return None
            points[role] = Gf.Vec3d(anchor)
        frame = self._build_palm_frame(side, Gf.Vec3d(0.0), points["middle"], points["index"], points["little"])
        if frame is not None:
            self._robot_palm_local_frames[side] = frame
            # Match the middle-metacarpal centre rather than a moving fingertip
            # centroid. This point is rigidly attached to the hand base.
            self._robot_palm_local_centers[side] = points["middle"] * 0.5
        return frame

    def _get_robot_palm_local_center(self, side: str) -> Gf.Vec3d | None:
        """Return the fixed midpoint between the wrist and middle knuckle."""
        if self._get_robot_palm_local_frame(side) is None:
            return None
        return self._robot_palm_local_centers.get(side)

    def _get_optical_palm_frame(self, side: str, input_device: object) -> Gf.Matrix4d | None:
        """Share anatomical orientation within a callback without aliasing its matrix."""
        snapshot = self._get_teleop_hand_snapshot(input_device)
        if snapshot is None:
            return self._measure_optical_palm_frame(side, input_device)
        frames = snapshot.setdefault("palm_frames", {})
        if side not in frames:
            frames[side] = self._measure_optical_palm_frame(side, input_device)
        frame = frames[side]
        return None if frame is None else Gf.Matrix4d(frame)

    def _measure_optical_palm_frame(self, side: str, input_device: object) -> Gf.Matrix4d | None:
        """Measure the operator's anatomical palm frame from world joint positions."""
        names = ("wrist", "middle_proximal", "index_proximal", "little_proximal")
        try:
            available = {str(name) for name in input_device.get_pose_names()}
        except (AttributeError, TypeError, RuntimeError):
            return None
        if not all(name in available for name in names):
            return None
        points = [self._get_hand_joint_position(input_device, name) for name in names]
        return self._build_palm_frame(side, *points)

    def _get_optical_arm_pose(self, side: str, input_device: object) -> Gf.Matrix4d | None:
        """Get a stable palm-centre target from position-valid optical landmarks.

        Runtime palm and wrist pose origins differ. Always use the wrist-to-middle
        midpoint, and reject missing or degenerate endpoints rather than switching
        origins during occlusion. Missing transverse landmarks disable orientation
        tracking separately; they do not discard a usable position target. Raw
        recording poses retain their existing runtime frame and validity semantics.
        """
        if self._get_hand_input_kind(input_device) != "hand_tracking":
            return None
        wrist = self._get_hand_joint_position(input_device, "wrist")
        middle = self._get_hand_joint_position(input_device, "middle_proximal")
        if wrist is None or middle is None or (middle - wrist).GetLength() <= 1e-6:
            return None
        frame = self._get_optical_palm_frame(side, input_device)
        result = Gf.Matrix4d(frame) if frame is not None else Gf.Matrix4d(1.0)
        result.SetTranslateOnly((wrist + middle) * 0.5)
        return result

    def _compute_arm_target_orientation(
        self, side: str, hand_pose: Gf.Matrix4d, yaw: float, input_device: object | None = None
    ) -> Gf.Matrix4d | None:
        """Align optical palms anatomically; retain relative rotation for controllers.

        Optical landmarks give an absolute palm orientation, so an operator's flat
        palm immediately requests a flat robot palm regardless of the robot's
        starting posture. Controller grip axes have no anatomical landmarks; their
        existing clutch calibration continues to preserve the initial wrist pose.
        """
        if not self._arm_track_orientation:
            return None
        if input_device is not None and self._get_hand_input_kind(input_device) == "hand_tracking":
            operator_frame = self._get_optical_palm_frame(side, input_device)
            robot_local_frame = self._get_robot_palm_local_frame(side)
            if operator_frame is None or robot_local_frame is None:
                return None
            # Gf uses row vectors: local anatomy * desired wrist = world anatomy.
            # World landmarks already include the XR rig and robot heading; there
            # is no additional yaw correction or initial operator-pose offset.
            return robot_local_frame.GetInverse() * operator_frame
        body_to_world = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), math.degrees(yaw)))
        hand_rotation = Gf.Matrix4d().SetRotate(hand_pose.ExtractRotationQuat()) * body_to_world.GetInverse()
        anchor = self._arm_orientation_anchors.get(side)
        if anchor is None:
            prim = self._get_hand_link_prim(side)
            if prim is None:
                return None
            _, orientations = prim.get_world_poses()
            quaternion = self._first_pose_value(orientations)
            if quaternion is None:
                return None
            robot_rotation = Gf.Matrix4d().SetRotate(
                Gf.Quatd(float(quaternion[0]), Gf.Vec3d(*[float(v) for v in quaternion[1:4]]))
            )
            anchor = (hand_rotation, robot_rotation * body_to_world.GetInverse())
            self._arm_orientation_anchors[side] = anchor
        return anchor[1] * anchor[0].GetInverse() * hand_rotation * body_to_world

    def _set_arm_rig_target_visible(self, side: str, visible: bool) -> None:
        """Show an active debug target only when enabled; never hide the robot hand."""
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return
        prim = stage.GetPrimAtPath(f"{self._arm_rig_target_paths[side]}/TargetMarker")
        if not prim.IsValid():
            return
        imageable = UsdGeom.Imageable(prim)
        if visible and getattr(self, "_arm_rig_markers_enabled", False):
            if imageable.ComputeVisibility() != UsdGeom.Tokens.inherited:
                imageable.MakeVisible()
        elif imageable.GetVisibilityAttr().Get() != UsdGeom.Tokens.invisible:
            # Input loss may call this every physics step. Reauthoring the same
            # hidden state needlessly notifies USD/Hydra even though no marker is drawn.
            imageable.MakeInvisible()

    def _smooth_arm_rig_target(self, side: str, target_body: Gf.Vec3d) -> Gf.Vec3d:
        """Smooth the arm-rig target in G1 body coordinates."""
        previous = self._smoothed_arm_rig_targets.get(side)
        if previous is None:
            self._smoothed_arm_rig_targets[side] = Gf.Vec3d(target_body)
            return target_body
        alpha = smoothing_alpha(self._arm_rig_smoothing, self._teleop_input_dt)
        smoothed = previous + (target_body - previous) * alpha
        self._smoothed_arm_rig_targets[side] = Gf.Vec3d(smoothed)
        return smoothed

    def _update_arm_rig_target(self, side: str, target_body: Gf.Vec3d, base_position: Gf.Vec3d, yaw: float) -> None:
        """Update the desired hand transform and its optional debug marker."""
        target_op = self._arm_rig_target_ops.get(side)
        target_world = self._g1_body_point_to_stage(target_body, base_position, yaw)
        if side not in self._arm_rig_world_offsets and side in self._manual_arm_rig_target_world_positions:
            self._arm_rig_world_offsets[side] = self._manual_arm_rig_target_world_positions[side] - target_world
            carb.log_info(
                f"HumanoidExample: locked {side} hand rig calibration offset {self._arm_rig_world_offsets[side]}"
            )
        target_world += self._arm_rig_world_offsets.get(side, Gf.Vec3d(0.0, 0.0, 0.0))
        target_matrix = Gf.Matrix4d().SetTranslate(target_world)
        self._active_g1_hand_target_matrices[side] = target_matrix
        # The control path consumes the in-memory target above. Hidden debug
        # geometry does not need 200 Hz USD transform edits; write the latest
        # pose before making a newly enabled marker visible.
        if target_op is not None and getattr(self, "_arm_rig_markers_enabled", False):
            target_op.Set(target_matrix)
        self._set_arm_rig_target_visible(side, True)

    def _get_hand_link_prim(self, side: str):
        """Lazily wrap the robot's actual hand link so its live pose can be read.

        Read through the physics tensor API: when Fabric is enabled, USD may retain
        the authored pose rather than the current simulated pose.
        """
        if side in self._hand_link_prims:
            return self._hand_link_prims[side]

        prim = None
        letter = "L" if side == "left" else "R"
        candidates = (
            f"{self._g1_prim_path}/{side}_hand/{letter}_hand_base_link",  # Inspire
            f"{self._g1_prim_path}/{side}_hand_palm_link",  # Dex3
            f"{self._g1_prim_path}/{side}_wrist_yaw_link",  # bare wrist
        )
        for path in candidates:
            try:
                from isaacsim.core.experimental.prims import RigidPrim

                candidate = RigidPrim(paths=path)
                candidate.get_world_poses()  # probe: raises if the path is wrong
                prim = candidate
                carb.log_info(f"HumanoidExample: grabbing uses the real hand link {path}")
                break
            except Exception:
                continue
        self._hand_link_prims[side] = prim
        if prim is None:
            carb.log_warn(
                f"HumanoidExample: could not resolve the {side} hand link; "
                "grabbing is disabled for that hand until the example is reset."
            )
        return prim

    def _get_active_hand_world_position(self, side: str):
        """Center the grab search on the measured palm/fingers of an active hand.

        The wrist is behind the grasp surface and can be outside the search radius
        even when the fingers touch an object. Use the same live palm point as IK;
        neither the XR pose nor the desired arm target proves physical proximity.
        """
        if self._active_g1_hand_target_matrices.get(side) is None:
            return None  # that hand is not being teleoperated this step

        hand_prim = self._get_hand_link_prim(side)
        if hand_prim is not None:
            try:
                positions, _ = hand_prim.get_world_poses()
                position = self._first_pose_value(positions)
                if position is not None and len(position) >= 3:
                    wrist = Gf.Vec3d(float(position[0]), float(position[1]), float(position[2]))
                    return wrist + self._palm_offset_world(side, wrist)
            except Exception:
                pass
        # A desired target is not a measured hand position and cannot authorize a grasp.
        return None

    def _set_rigid_body_kinematic(self, prim, enabled: bool) -> None:
        """Toggle kinematic mode for an object being carried by the hand."""
        try:
            rigid_body = UsdPhysics.RigidBodyAPI.Apply(prim)
            attr = rigid_body.GetKinematicEnabledAttr()
            if not attr:
                attr = rigid_body.CreateKinematicEnabledAttr()
            attr.Set(enabled)
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not set kinematic={enabled} on {prim.GetPath()}: {e}")

    def _set_prim_world_translation(self, prim, position: Gf.Vec3d) -> None:
        """Move a simple world-parented sample object to a world position."""
        xformable = UsdGeom.Xformable(prim)
        xformable.ClearXformOpOrder()
        xformable.AddTranslateOp().Set(position)

    def _get_grabbable_object_size(self, prim) -> float:
        """Return the authored sample-box size when available."""
        try:
            attr = prim.GetAttribute("g1:packageSize")
            if attr and attr.HasAuthoredValueOpinion():
                return float(attr.Get())
        except Exception:
            pass
        return 0.5

    def _find_nearest_grabbable_object(self, hand_position: Gf.Vec3d, radius: float | None = None):
        """Find the nearest free package within ``radius`` of the hand.

        Args:
            hand_position: World position of the robot's hand link.
            radius: Search radius in metres. Defaults to the firm grasp radius; pass
                ``_grab_assist_radius`` to include packages the operator is clearly
                reaching for but has not landed the hand on.

        Returns:
            ``(prim path, world position)`` of the nearest candidate, or ``(None, None)``.
        """
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return None, None
        root = stage.GetPrimAtPath(self._sample_box_root_path)
        if not root.IsValid():
            return None, None
        search_radius = self._grab_radius if radius is None else radius

        taken_paths = {path for path in self._grabbed_objects_by_side.values() if path is not None}
        best_path = None
        best_position = None
        best_distance = math.inf
        for prim in root.GetChildren():
            path = str(prim.GetPath())
            if path in taken_paths:
                continue
            pose = self._get_object_world_pose(path)
            if pose is None:
                continue
            object_position, _ = pose
            delta = object_position - hand_position
            distance = math.sqrt(delta[0] * delta[0] + delta[1] * delta[1] + delta[2] * delta[2])
            size = self._get_grabbable_object_size(prim)
            grab_radius = max(search_radius, size * 0.65)
            if distance <= grab_radius and distance < best_distance:
                best_path = path
                best_position = object_position
                best_distance = distance

        return best_path, best_position

    def _get_object_world_pose(self, object_path: str) -> tuple[Gf.Vec3d, Gf.Quatd] | None:
        """Read a package through physics, including when Fabric leaves USD poses stale."""
        try:
            from isaacsim.core.experimental.prims import RigidPrim

            rigid = self._object_rigid_prims.get(object_path)
            if rigid is None:
                rigid = RigidPrim(paths=object_path)
                self._object_rigid_prims[object_path] = rigid
            positions, orientations = rigid.get_world_poses()
            position = self._first_pose_value(positions)
            orientation = self._first_pose_value(orientations)
            if position is None or orientation is None:
                return None
            values = [float(v) for v in position[:3]] + [float(v) for v in orientation[:4]]
            if len(values) != 7 or not all(math.isfinite(v) for v in values):
                return None
            return Gf.Vec3d(*values[:3]), Gf.Quatd(values[3], Gf.Vec3d(*values[4:])).GetNormalized()
        except Exception as error:
            self._object_rigid_prims.pop(object_path, None)
            self._log_physics_step_error("package pose read", error)
            return None

    def _release_grabbed_object(self, side: str) -> None:
        """Release an object currently held by one hand."""
        self._physical_grasp_controllers[side].reset()
        self._physical_grasp_results.pop(side, None)
        object_path = self._grabbed_objects_by_side.pop(side, None)
        self._destroy_grasp_joint(side)
        if object_path is None:
            return
        carb.log_info(f"HumanoidExample: released {object_path} from {side} hand")

    def _update_grabbed_object(self, side: str, grip_active: bool) -> None:
        """Attach a nearby sample object to the hand while the hand is closed.

        Args:
            side: ``"left"`` or ``"right"``.
            grip_active: Whether that hand is currently closed enough to hold an object —
                a squeezed controller grip, or fingers curled past
                ``_finger_grab_threshold`` when hand tracking is driving them.
        """
        if self._grasp_mode == "physical":
            # Contact evidence is a diagnostic only. Finger drives and the PhysX
            # friction solver carry the object; neither proximity nor a fist
            # creates a joint, teleports it, or prevents it from slipping.
            result = self._physical_grasp_results.get(side)
            bimanual = self._bimanual_grasp_result
            candidate = bimanual.object_path if bimanual.opposing_contacts else result.object_path if result else None
            self._set_grab_candidate(side, candidate)
            return
        hand_position = self._get_active_hand_world_position(side)

        # Y/drop and tracking loss require a fresh open-then-close gesture. Otherwise
        # a still-held trigger recreates the joint in the very same physics step.
        if self._grab_requires_release.get(side, False):
            if not grip_active:
                self._grab_requires_release[side] = False
            self._set_grab_candidate(side, None)
            return

        if not grip_active:
            self._release_grabbed_object(side)
            # Nothing is being taken, so show what WOULD be taken. Without this the
            # operator is guessing where the robot's hand is relative to a crate, through
            # a heuristic arm map, in a headset -- which is the whole reason grabbing felt
            # impossible even once the radius was generous.
            if hand_position is not None:
                candidate, _ = self._find_nearest_grabbable_object(hand_position, self._grab_assist_radius)
                self._set_grab_candidate(side, candidate)
            else:
                self._set_grab_candidate(side, None)
            return

        self._set_grab_candidate(side, None)
        if hand_position is None:
            self._release_grabbed_object(side)
            self._grab_requires_release[side] = True
            return

        stage = omni.usd.get_context().get_stage()
        object_path = self._grabbed_objects_by_side.get(side)
        if object_path is not None:
            joint_path = self._grasp_joints_by_side.get(side)
            if (
                stage is None
                or not stage.GetPrimAtPath(object_path).IsValid()
                or not joint_path
                or not stage.GetPrimAtPath(joint_path).IsValid()
            ):
                self._release_grabbed_object(side)
                self._grab_requires_release[side] = True
            return
        if object_path is None:
            # The assist radius is for SHOWING what you are near; the grasp itself needs
            # the hand actually at the object, because it creates a physical joint.
            object_path, object_position = self._find_nearest_grabbable_object(hand_position, self._grab_radius)
            if object_path is None or object_position is None:
                self._report_grab_miss(side, hand_position)
                return
            gap = self._grasp_contact_gap(side, object_position)
            if gap > self._grasp_contact_distance:
                # Near enough to aim at, not near enough to hold. Welding here would
                # leave the object floating beside the hand.
                self._report_grasp_gap(side, object_path, gap)
                return
            if not self._create_grasp_joint(side, object_path):
                return
            self._grabbed_objects_by_side[side] = object_path
            print(
                f"[G1] {side} hand grasped {self._friendly_package_name(object_path)} "
                f"(fingers {gap * 100:.1f} cm from it)",
                flush=True,
            )
            carb.log_info(f"HumanoidExample: grasped {object_path} with {side} hand")

        # Nothing else to do while held: the joint carries the object, so it stays a
        # normal dynamic body -- it can knock things over, rest on the table, and be put
        # down rather than only dropped.

    #: Link-name fragments that make up the grasping surface of a hand.
    GRASP_LINK_FRAGMENTS = ("palm", "index", "middle", "thumb", "ring", "little", "hand_base")

    def _get_grasp_link_prims(self, side: str) -> list:
        """Live rigid prims for that hand's palm and finger links, resolved once."""
        if side in self._grasp_link_prims:
            return self._grasp_link_prims[side]
        prims = []
        try:
            from isaacsim.core.experimental.prims import RigidPrim

            names = [str(name) for name in self.g1.robot.link_names]
            paths = self.g1.robot.link_paths[0]
            for index, name in enumerate(names):
                lowered = name.lower()
                if side[0] not in ("l", "r"):
                    continue
                # G1 link names are either "<side>_..." or "L_/R_..." depending on the hand.
                belongs = lowered.startswith(f"{side}_") or lowered.startswith("l_" if side == "left" else "r_")
                if not belongs:
                    continue
                if not any(fragment in lowered for fragment in self.GRASP_LINK_FRAGMENTS):
                    continue
                try:
                    prim = RigidPrim(paths=str(paths[index]))
                    prim.get_world_poses()
                    prims.append(prim)
                except Exception:
                    continue
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not resolve {side} grasp links: {e}")
        if prims:
            print(f"[G1] {side} grasp surface: {len(prims)} palm/finger links", flush=True)
        self._grasp_link_prims[side] = prims
        return prims

    def _palm_offset_world(self, side: str, wrist_world) -> Gf.Vec3d:
        """Live vector from the hand base link to the centre of its grasping surface.

        Prefer a rigid palm point from the asset's knuckle anchors. Averaging moving
        fingertips changes the arm's target as fingers close and also requires many
        individual physics reads. The fallback supports assets without those anchors.
        """
        local_center = self._get_robot_palm_local_center(side)
        if local_center is not None:
            hand_prim = self._get_hand_link_prim(side)
            if hand_prim is not None:
                _, orientations = hand_prim.get_world_poses()
                quaternion = self._first_pose_value(orientations)
                if quaternion is not None:
                    rotation = Gf.Matrix4d().SetRotate(
                        Gf.Quatd(float(quaternion[0]), Gf.Vec3d(*[float(v) for v in quaternion[1:4]]))
                    )
                    return rotation.TransformDir(local_center)
        prims = self._get_grasp_link_prims(side)
        if not prims:
            return Gf.Vec3d(0.0, 0.0, 0.0)
        total = Gf.Vec3d(0.0, 0.0, 0.0)
        count = 0
        for prim in prims:
            try:
                positions, _ = prim.get_world_poses()
                value = self._first_pose_value(positions)
                if value is None or len(value) < 3:
                    continue
                total += Gf.Vec3d(float(value[0]), float(value[1]), float(value[2]))
                count += 1
            except Exception:
                continue
        if not count:
            return Gf.Vec3d(0.0, 0.0, 0.0)
        centre = total / float(count)
        return Gf.Vec3d(
            float(centre[0]) - float(wrist_world[0]),
            float(centre[1]) - float(wrist_world[1]),
            float(centre[2]) - float(wrist_world[2]),
        )

    def _grasp_contact_gap(self, side: str, object_position: Gf.Vec3d) -> float:
        """Nearest palm/finger link-centre distance to the object centre, in metres.

        This proximity heuristic does not measure mesh separation, friction, or contact.
        """
        best = float("inf")
        for prim in self._get_grasp_link_prims(side):
            try:
                positions, _ = prim.get_world_poses()
                value = self._first_pose_value(positions)
                if value is None or len(value) < 3:
                    continue
                delta = Gf.Vec3d(
                    float(value[0]) - float(object_position[0]),
                    float(value[1]) - float(object_position[1]),
                    float(value[2]) - float(object_position[2]),
                )
                best = min(best, float(delta.GetLength()))
            except Exception:
                continue
        return best

    def _create_grasp_joint(self, side: str, object_path: str) -> bool:
        """Create an assisted grasp while preserving the live relative body pose.

        Both joint frames must coincide in world space at creation. Identity local
        frames would constrain the two body origins to coincide and yank the object
        into the wrist. This distance-gated fixed joint is grasp assistance, not a
        friction/contact-validated grasp, and recordings must be interpreted that way.
        """
        if self._grasp_mode != "assisted":
            return False
        stage = omni.usd.get_context().get_stage()
        hand_path = self._get_hand_link_path(side)
        if stage is None or hand_path is None:
            carb.log_warn(f"HumanoidExample: no hand link for {side}; cannot create a grasp joint")
            return False

        object_pose = self._get_object_world_pose(object_path)
        hand_prim = self._get_hand_link_prim(side)
        if object_pose is None or hand_prim is None:
            return False
        positions, orientations = hand_prim.get_world_poses()
        position = self._first_pose_value(positions)
        orientation = self._first_pose_value(orientations)
        if position is None or orientation is None:
            return False
        hand_world = Gf.Matrix4d().SetRotate(
            Gf.Quatd(float(orientation[0]), Gf.Vec3d(*[float(v) for v in orientation[1:4]]))
        )
        hand_world.SetTranslateOnly(Gf.Vec3d(*[float(v) for v in position[:3]]))
        object_world = Gf.Matrix4d().SetRotate(object_pose[1])
        object_world.SetTranslateOnly(object_pose[0])
        # Gf uses row vectors: object-local -> world -> hand-local.
        local_hand_frame = object_world * hand_world.GetInverse()

        self._destroy_grasp_joint(side)
        UsdGeom.Xform.Define(stage, self._grasp_joint_root)
        joint_path = f"{self._grasp_joint_root}/{side}_grasp"
        try:
            joint = UsdPhysics.FixedJoint.Define(stage, joint_path)
            joint.CreateBody0Rel().SetTargets([hand_path])
            joint.CreateBody1Rel().SetTargets([object_path])
            joint.CreateLocalPos0Attr().Set(Gf.Vec3f(local_hand_frame.ExtractTranslation()))
            joint.CreateLocalRot0Attr().Set(Gf.Quatf(local_hand_frame.ExtractRotationQuat().GetNormalized()))
            joint.CreateLocalPos1Attr().Set(Gf.Vec3f(0.0))
            joint.CreateLocalRot1Attr().Set(Gf.Quatf(1.0))
            joint.CreateCollisionEnabledAttr().Set(False)
            joint.CreateExcludeFromArticulationAttr().Set(True)
            self._grasp_joints_by_side[side] = joint_path
            return True
        except Exception as e:
            if stage.GetPrimAtPath(joint_path).IsValid():
                stage.RemovePrim(joint_path)
            carb.log_warn(f"HumanoidExample: could not create the {side} grasp joint: {e}")
            return False

    def _destroy_grasp_joint(self, side: str) -> None:
        """Remove that hand's grasp joint, letting the object go under gravity."""
        joint_path = self._grasp_joints_by_side.pop(side, None)
        if joint_path is None:
            return
        try:
            stage = omni.usd.get_context().get_stage()
            if stage is not None and stage.GetPrimAtPath(joint_path).IsValid():
                stage.RemovePrim(joint_path)
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not remove the {side} grasp joint: {e}")

    def _get_hand_link_path(self, side: str) -> str | None:
        """USD path of the hand link the grasp joint attaches to."""
        letter = "L" if side == "left" else "R"
        stage = omni.usd.get_context().get_stage()
        if stage is None:
            return None
        for path in (
            f"{self._g1_prim_path}/{side}_hand/{letter}_hand_base_link",
            f"{self._g1_prim_path}/{side}_hand_palm_link",
            f"{self._g1_prim_path}/{side}_wrist_yaw_link",
        ):
            if stage.GetPrimAtPath(path).IsValid():
                return path
        return None

    def _friendly_package_name(self, path: str) -> str:
        """Short, readable name for a package prim path."""
        return str(path).rsplit("/", 1)[-1] if path else "nothing"

    def _report_grasp_gap(self, side: str, object_path: str, gap: float) -> None:
        """Say that the hand is close but not touching, at most every few seconds."""
        last = self._grab_miss_report_time.get(side)
        if last is not None and (self._grab_time - last) < self._grab_miss_report_interval:
            return
        self._grab_miss_report_time[side] = self._grab_time
        print(
            f"[G1] {side} hand: {self._friendly_package_name(object_path)} is "
            f"{gap * 100:.0f} cm from your fingers -- needs "
            f"{self._grasp_contact_distance * 100:.0f} cm to close on it. Reach a little further.",
            flush=True,
        )

    def _report_grab_miss(self, side: str, hand_position: Gf.Vec3d) -> None:
        """Say why a trigger pull took nothing, at most every few seconds.

        A grab that silently does nothing is indistinguishable from a broken grab, which
        is exactly how this felt to use.
        """
        last = self._grab_miss_report_time.get(side)
        if last is not None and (self._grab_time - last) < self._grab_miss_report_interval:
            return
        self._grab_miss_report_time[side] = self._grab_time

        nearest_path, nearest_position = self._find_nearest_grabbable_object(hand_position, 1e9)
        if nearest_path is None or nearest_position is None:
            print(f"[G1] {side} hand: no free packages left to grab", flush=True)
            return
        distance = (nearest_position - hand_position).GetLength()
        print(
            f"[G1] {side} hand: nothing within reach — nearest is "
            f"{self._friendly_package_name(nearest_path)} at {distance:.2f} m "
            f"(pickup search is {self._grab_radius:.2f} m). "
            "Move the robot's palm/fingers closer to an object on the near table.",
            flush=True,
        )

    # ------------------------------------------------------- grab candidate tint

    def _ensure_grab_candidate_material(self):
        """Create (once) the green material that marks the package the trigger would take.

        Bound as a material rather than set as ``displayColor`` for the same reason the
        gaze highlight is: the warehouse crates ship bound PBR materials, and in the RTX
        renderer a bound material wins over displayColor, so the tint would simply not
        appear.
        """
        stage = omni.usd.get_context().get_stage()
        prim = stage.GetPrimAtPath(self._grab_candidate_material_path)
        if prim.IsValid():
            return UsdShade.Material(prim)
        try:
            material = UsdShade.Material.Define(stage, self._grab_candidate_material_path)
            shader = UsdShade.Shader.Define(stage, f"{self._grab_candidate_material_path}/Shader")
            shader.CreateIdAttr("UsdPreviewSurface")
            shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(self._grab_candidate_color)
            shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(self._grab_candidate_color)
            shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.6)
            shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
            material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
            return material
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not create the grab-candidate material: {e}")
            return None

    def _set_grab_candidate(self, side: str, path: str | None) -> None:
        """Show the candidate without overwriting gaze or the other hand's selection."""
        if not self._grab_candidate_highlight:
            path = None
        stage = omni.usd.get_context().get_stage()
        material = self._ensure_grab_candidate_material() if path is not None and stage is not None else None
        self._material_highlights.set(stage, f"grab:{side}", path, material, priority=20)
        if path is None:
            self._grab_candidate_by_side.pop(side, None)
        else:
            self._grab_candidate_by_side[side] = path

    def _drop_everything(self) -> None:
        """Release both hands (Y on the left controller). The panic button."""
        held = [path for path in self._grabbed_objects_by_side.values() if path]
        for side in ("left", "right"):
            self._release_grabbed_object(side)
            self._grab_requires_release[side] = True
            if self._grasp_mode == "physical" and self.g1 is not None:
                self.g1.set_finger_curls(side, {role: 0.0 for role in (*self._finger_roles, "thumb_yaw")})
        if self._grasp_mode == "physical":
            print("[G1] both hands commanded open; open your hand or release trigger to rearm", flush=True)
        elif held:
            print(f"[G1] dropped {len(held)} held package(s)", flush=True)
        else:
            print("[G1] nothing was being held", flush=True)

    def _get_arm_link_index(self, side: str) -> int | None:
        """Articulation link index of that hand, matched by name against the link list."""
        if side in self._arm_ik_link_index:
            return self._arm_ik_link_index[side]
        index = None
        try:
            names = [str(name) for name in self.g1.robot.link_names]
            letter = "L" if side == "left" else "R"
            wanted = (
                f"{letter}_hand_base_link",
                f"{side}_hand_palm_link",
                f"{side}_wrist_yaw_link",
            )
            for candidate in wanted:
                if candidate in names:
                    index = names.index(candidate)
                    break
        except Exception as e:
            carb.log_warn(f"HumanoidExample: could not resolve the {side} hand link index: {e}")
        self._arm_ik_link_index[side] = index
        return index

    def _get_arm_target_limits(self, dof_index: int) -> tuple[float, float]:
        """Intersect asset limits with the deployed walking controller's arm range.

        GR00T's teleoperation model keeps each shoulder roll on its own side;
        the asset's broader mechanical range also permits cross-body postures.
        Match the pinned upstream supplemental model rather than inventing a
        new walking posture. Source: ``robots/data/g1_decoupled_policy.json``
        ``source_joint_names_and_initial_arm_pose``, commit
        ``7f151314d4d1606544bf249d2a7a1cb754c64582``.

        These bounds apply while the decoupled actor balances as well as walks,
        so an unsupported arm posture cannot accumulate before walking starts.
        Stationary and other control modes retain the asset's full arm range.
        """
        lower, upper = self._g1_arm_joint_limits.get(dof_index, (-math.inf, math.inf))
        if getattr(self.g1, "walking_policy_name", None) == "decoupled" and getattr(
            self.g1, "uses_explicit_body_efforts", False
        ):
            for side, policy_bounds in (("left", (0.19, 2.2515)), ("right", (-2.2515, -0.19))):
                if self._g1_arm_dof_indices_by_side.get(side, {}).get("shoulder_roll") == dof_index:
                    lower = max(lower, policy_bounds[0])
                    upper = min(upper, policy_bounds[1])
                    break
        return lower, upper

    def _solve_arm_ik_jacobian(
        self,
        side: str,
        hand_body: Gf.Vec3d,
        target_orientation: Gf.Matrix4d | None = None,
        *,
        physics_snapshot: dict | None = None,
    ) -> dict[int, float] | None:
        """One damped-least-squares IK step for that arm, on the live Jacobian.

        Returns ``{dof_index: target_angle}``, or None when the live solve is unavailable
        (physics not up, link not found, degenerate Jacobian) so the caller can fall back.

        Closed loop: it reads where the hand actually is and steps the joints toward the
        target, rather than mapping a target through a fixed linear model. That is the
        difference between the arm tracking your hand and merely correlating with it.
        Both arms may share ``physics_snapshot`` within one synchronous physics
        callback. Omitting it always reads fresh tensors; never retain it across steps.
        """
        indices = self._g1_arm_dof_indices_by_side.get(side, {})
        if not indices or not self.g1 or not self.g1.robot.is_physics_tensor_entity_valid():
            return None
        link_index = self._get_arm_link_index(side)
        if link_index is None:
            return None

        base_pose = self._get_g1_base_pose_for_arms()
        hand_prim = self._get_hand_link_prim(side)
        if base_pose is None or hand_prim is None:
            return None
        base_position, yaw = base_pose

        try:
            import warp as wp

            positions, orientations = hand_prim.get_world_poses()
            hand_world = self._first_pose_value(positions)
            if hand_world is None or len(hand_world) < 3:
                return None
            # The Jacobian is expressed in WORLD axes, so the error has to be too --
            # mixing a body-frame error with a world-frame Jacobian steers the arm sideways
            # the moment the robot is not facing +x.
            target_world = self._g1_body_point_to_stage(hand_body, base_position, yaw)
            # Aim the PALM at the target, not the wrist. The IK controls the hand base
            # link, which sits ~8 cm behind the grasping surface, so driving the wrist to
            # the object leaves the fingers permanently short of it -- measured, they
            # settled 8.6 cm away, which is why a grasp there welded the object into mid
            # air and why lifting it had so little authority. Subtracting the live
            # wrist-to-palm vector makes the operator's hand position mean the robot's
            # palm, which is what they are actually aiming with.
            palm_offset = self._palm_offset_world(side, hand_world)
            error = [
                float(target_world[axis]) - float(hand_world[axis]) - float(palm_offset[axis]) for axis in range(3)
            ]
            length = math.sqrt(sum(component * component for component in error))
            if length > self._arm_ik_max_error > 0.0:
                scale = self._arm_ik_max_error / length
                error = [component * scale for component in error]

            snapshot = {} if physics_snapshot is None else physics_snapshot
            if "arm_jacobians" not in snapshot or "arm_dof_positions" not in snapshot:
                jacobians = snapshot.get("arm_jacobians")
                if jacobians is None:
                    jacobians = wp.to_torch(self.g1.robot.get_jacobian_matrices()).detach().cpu().numpy()
                current = snapshot.get("arm_dof_positions")
                if current is None:
                    current = wp.to_torch(self.g1.robot.get_dof_positions()).reshape(-1).detach().cpu().numpy()
                # Publish both reads together. A failed read must not leave a partial
                # snapshot that a second arm could mistake for a complete observation.
                snapshot.update(arm_jacobians=jacobians, arm_dof_positions=current)
            jacobians = snapshot["arm_jacobians"]
            current = snapshot["arm_dof_positions"]
            joint_order = [
                name for name in (*ARM_IK_JOINT_ORDER, "wrist_roll", "wrist_pitch", "wrist_yaw") if name in indices
            ]
            # Floating base: the first SIX columns are the free root's linear and angular
            # DOFs and the joint columns follow, so joint j lives at column j + 6. Indexing
            # as if the joints came first reads six unrelated columns and the arm creeps in
            # the wrong direction.
            num_dofs = int(self.g1.robot.num_dofs)
            column_offset = 6 if int(jacobians.shape[-1]) == num_dofs + 6 else 0
            # Fixed-base Jacobians omit the root link; floating-base ones include it.
            row_index = link_index - (int(jacobians.shape[1]) == int(self.g1.robot.num_links) - 1)
            if row_index < 0 or int(jacobians.shape[-1]) not in (num_dofs, num_dofs + 6):
                return None
            columns = [indices[name] + column_offset for name in joint_order]
            rows = jacobians[0, row_index, :, :][:, columns]
            full_matrix = rows.astype(float)
        except Exception as e:
            self._log_physics_step_error("arm IK jacobian read", e)
            return None

        try:
            import numpy as np

            # Shift the wrist Jacobian to the palm point used in the residual:
            # v_palm = v_wrist + omega cross r. Without this, wrist rotation moves
            # the controlled point in a direction that the solver does not predict.
            matrix = full_matrix[:3] + np.cross(full_matrix[3:6].T, np.asarray(palm_offset)).T
            arm_positions = np.asarray([current[indices[name]] for name in joint_order], dtype=float)
            if (
                not np.all(np.isfinite(full_matrix))
                or not np.all(np.isfinite(error))
                or not np.all(np.isfinite(arm_positions))
            ):
                return None
            damping = self._arm_ik_damping
            gain = self._arm_ik_gain
            step_cap = self._arm_ik_max_step
            if not all(math.isfinite(value) for value in (damping, gain, step_cap)) or step_cap <= 0:
                return None

            def damped_step(jacobian, residual):
                """Solve the damped least-squares task correction in joint coordinates."""
                return jacobian.T @ np.linalg.solve(
                    jacobian @ jacobian.T + damping * damping * np.eye(jacobian.shape[0]), residual
                )

            # Keep each command within the available joint travel as well as the IK
            # correction cap. If contact pushed a measured joint beyond a limit, do
            # not ask it to move farther outward; the final command limiter restores
            # the control range gradually. Zero remains feasible in this solve,
            # including a measured pose outside the narrower walking arm range.
            lower_step = np.full(len(joint_order), -step_cap)
            upper_step = np.full(len(joint_order), step_cap)
            for index, name in enumerate(joint_order):
                lower, upper = self._get_arm_target_limits(indices[name])
                if math.isnan(lower) or math.isnan(upper) or lower > upper:
                    return None
                lower_step[index] = max(-step_cap, min(0.0, lower - arm_positions[index]))
                upper_step[index] = min(step_cap, max(0.0, upper - arm_positions[index]))

            def budget_fraction(base: np.ndarray, correction: np.ndarray) -> float:
                """Find a common feasible scale that preserves the task direction."""
                fraction = 1.0
                for index, value in enumerate(correction):
                    if value > 1e-12:
                        fraction = min(fraction, (upper_step[index] - base[index]) / value)
                    elif value < -1e-12:
                        fraction = min(fraction, (lower_step[index] - base[index]) / value)
                return max(0.0, min(1.0, fraction))

            def add_within_budget(base: np.ndarray, correction: np.ndarray) -> np.ndarray:
                """Fit a secondary direction without shrinking the primary step."""
                return base + budget_fraction(base, correction) * correction

            # Reaching is the primary task. A blended position/orientation solve can
            # sacrifice the reach to preserve an infeasible wrist angle, eventually
            # twisting the shoulder against its limits during a sustained grip.
            # Consume available travel, then resolve the remaining palm error
            # without exhausted joints. Checking only joints exactly at a limit
            # lets a tiny nonzero budget scale every joint almost to a stop.
            free = np.ones(len(joint_order), dtype=bool)
            step = np.zeros(len(joint_order))
            position_residual = np.asarray(error, dtype=float) * gain
            for _ in range(len(joint_order) + 1):
                correction = np.zeros(len(joint_order))
                correction[free] = damped_step(matrix[:, free], position_residual - matrix @ step)
                fraction = budget_fraction(step, correction)
                step += fraction * correction
                if fraction >= 1.0 - 1e-12:
                    break
                blocked = free & (
                    ((upper_step - step <= 1e-8) & (correction > 1e-12))
                    | ((step - lower_step <= 1e-8) & (correction < -1e-12))
                )
                if not np.any(blocked):
                    break
                free[blocked] = False
            # The final free set also bounds the secondary nullspaces: an
            # exhausted primary joint cannot be pushed outward by wrist/posture.

            def task_nullspace(tasks: np.ndarray, available: np.ndarray | None = None) -> np.ndarray:
                """Preserve task motion using only the currently available joints."""
                available = free if available is None else available
                projector = np.zeros((len(joint_order), len(joint_order)))
                free_indices = np.flatnonzero(available)
                restricted = tasks[:, available]
                projector[np.ix_(free_indices, free_indices)] = (
                    np.eye(len(free_indices)) - np.linalg.pinv(restricted, rcond=1e-4) @ restricted
                )
                return projector

            posture_tasks = matrix
            if target_orientation is not None:
                quaternion = self._first_pose_value(orientations)
                current_rotation = Gf.Matrix4d().SetRotate(
                    Gf.Quatd(float(quaternion[0]), Gf.Vec3d(*[float(v) for v in quaternion[1:4]]))
                )
                rotation_error = (current_rotation.GetInverse() * target_orientation).ExtractRotation()
                angle = self._wrap_angle(math.radians(rotation_error.GetAngle()))
                rotation_vector = np.asarray(rotation_error.GetAxis()) * angle
                weight = self._arm_orientation_weight
                angular = full_matrix[3:6]
                # Use only motion that preserves the primary palm task to first order.
                # The exact SVD projector is intentional: a damped projector leaks the
                # secondary task into the reach when the arm is near a singular pose.
                orientation_free = free.copy()
                for _ in range(len(joint_order) + 1):
                    position_null = task_nullspace(matrix, orientation_free)
                    orientation_matrix = angular @ position_null * weight
                    orientation_residual = (rotation_vector * gain - angular @ step) * weight
                    orientation_step = position_null @ damped_step(orientation_matrix, orientation_residual)
                    fraction = budget_fraction(step, orientation_step)
                    step += fraction * orientation_step
                    if fraction >= 1.0 - 1e-12:
                        break
                    # One saturated wrist must not cancel useful motion from the
                    # other joints. Keep the accepted primary/secondary motion,
                    # lock only newly exhausted directions, and solve the remaining
                    # angle through a fresh exact palm-position nullspace. Every
                    # pass removes at least one joint, so this work is bounded.
                    blocked = orientation_free & (
                        ((upper_step - step <= 1e-8) & (orientation_step > 1e-12))
                        | ((step - lower_step <= 1e-8) & (orientation_step < -1e-12))
                    )
                    if not np.any(blocked):
                        break
                    orientation_free[blocked] = False
                posture_tasks = np.vstack((matrix, angular))

            # The seven-joint arm still has redundant freedom. Resolve it toward the
            # default posture instead of allowing shoulder/wrist branches to drift.
            posture_null = task_nullspace(posture_tasks)
            try:
                # The webcam may guide an elbow only while it owns that arm's
                # fallback position. Valid Quest/controller input keeps the
                # original arm posture solve, independent of camera visibility.
                webcam_elbow = (
                    self._get_webcam_arm_target(side) if self._arm_input_sources.get(side) == "webcam_body" else None
                )
                elbow_entry = self._get_webcam_robot_link(side, "elbow") if webcam_elbow is not None else None
                if elbow_entry is not None:
                    # Webcam elbows only resolve remaining redundancy. They cannot
                    # reduce the Quest palm reach or change its wrist orientation.
                    elbow_index, elbow_prim = elbow_entry
                    elbow_row = elbow_index - (int(jacobians.shape[1]) == int(self.g1.robot.num_links) - 1)
                    if 0 <= elbow_row < int(jacobians.shape[1]):
                        elbow_matrix = jacobians[0, elbow_row, :3, :][:, columns].astype(float)
                        elbow_world = self._first_pose_value(elbow_prim.get_world_poses()[0])
                        elbow_target = self._g1_body_point_to_stage(
                            Gf.Vec3d(*webcam_elbow.elbow_body), base_position, yaw
                        )
                        residual = np.asarray(elbow_target) - np.asarray(elbow_world[:3], dtype=float)
                        if np.all(np.isfinite(elbow_matrix)) and np.all(np.isfinite(residual)):
                            length = float(np.linalg.norm(residual))
                            if length > 0.15:
                                residual *= 0.15 / length
                            projected = elbow_matrix @ posture_null
                            correction = posture_null @ damped_step(
                                projected, residual * gain * self._webcam_elbow_gain - elbow_matrix @ step
                            )
                            step = add_within_budget(step, correction)
                            posture_null = task_nullspace(np.vstack((posture_tasks, elbow_matrix)))
            except Exception as error:
                # A lost optional elbow tensor must not replace the valid palm
                # solve with the degraded linear fallback.
                self._log_physics_step_error("webcam elbow guidance", error)
            rest_error = np.asarray(
                [
                    self._g1_arm_joint_defaults.get(indices[name], float(current[indices[name]]))
                    - float(current[indices[name]])
                    for name in joint_order
                ]
            )
            posture_step = self._arm_posture_gain * gain * (posture_null @ rest_error)
            step = add_within_budget(step, posture_step)
            if not np.all(np.isfinite(step)):
                return None
        except Exception:
            return None

        targets = {}
        for offset, name in enumerate(joint_order):
            dof_index = indices[name]
            targets[dof_index] = float(current[dof_index]) + float(step[offset])

        if not self._arm_ik_logged:
            self._arm_ik_logged = True
            print(
                f"[G1] arm IK: live PhysX Jacobian ({side} hand = link {link_index}, " f"joints {joint_order})",
                flush=True,
            )
        return targets

    def _compute_arm_targets_from_body_position(
        self,
        side: str,
        hand_body: Gf.Vec3d,
        target_orientation: Gf.Matrix4d | None = None,
        *,
        physics_snapshot: dict | None = None,
    ) -> dict[int, float]:
        """Reuse only raw walking IK goals for one intervening 200 Hz step.

        The 100 Hz stationary solver remains unchanged. This cache never retains
        physics tensors or the final filtered/contact-limited motor command:
        those must be recomputed from fresh measurements on every physics step.
        Input loss, source changes, large target changes, and nonmonotonic clocks
        invalidate reuse. Callers receive a copy so later filtering cannot change
        the saved raw solution.
        """
        interval = self._arm_ik_refresh_interval_s
        cache_enabled = (
            self._gesture_locomotion_enabled
            and self._arm_ik_use_jacobian
            and math.isclose(self._last_physics_dt, 0.005, rel_tol=0.0, abs_tol=1e-9)
            and math.isfinite(interval)
            and 0.0 < interval <= 0.010
        )
        now = float(self._grab_time)
        source = self._arm_input_sources.get(side)
        position = orientation = None
        if cache_enabled:
            try:
                cache_enabled = self.g1 is not None and bool(self.g1.robot.is_physics_tensor_entity_valid())
                position = tuple(float(hand_body[axis]) for axis in range(3))
                if target_orientation is not None:
                    rotation = target_orientation.ExtractRotationMatrix()
                    orientation = tuple(float(rotation[row][column]) for row in range(3) for column in range(3))
                    if abs(rotation.GetDeterminant() - 1.0) > 0.01:
                        cache_enabled = False
                cache_enabled = (
                    cache_enabled
                    and math.isfinite(now)
                    and all(math.isfinite(value) for value in (*position, *(orientation or ())))
                )
            except (AttributeError, IndexError, TypeError, ValueError, RuntimeError, OverflowError):
                cache_enabled = False
        cached = self._arm_ik_target_cache.get(side) if cache_enabled else None
        if cached is not None:
            elapsed = now - cached["time"]
            same_rotation = orientation is None and cached["orientation"] is None
            if orientation is not None and cached["orientation"] is not None:
                # trace(R_previous^T R_current) = 1 + 2 cos(rotation angle).
                cosine = (sum(first * second for first, second in zip(orientation, cached["orientation"])) - 1) / 2
                same_rotation = cosine >= math.cos(self._arm_ik_reuse_angle_rad)
            small_motion = sum((first - second) ** 2 for first, second in zip(position, cached["position"])) <= (
                self._arm_ik_reuse_position_m**2
            )
            if (
                0.0 <= elapsed < interval - 1e-12
                and cached["source"] == source
                and cached["reuse_time"] in (None, now)
                and small_motion
                and same_rotation
            ):
                if elapsed > 0.0:
                    cached["reuse_time"] = now
                return dict(cached["targets"])
        self._arm_ik_target_cache.pop(side, None)
        targets = self._compute_raw_arm_targets_from_body_position(
            side, hand_body, target_orientation, physics_snapshot=physics_snapshot
        )
        if cache_enabled and targets and all(math.isfinite(value) for value in targets.values()):
            self._arm_ik_target_cache[side] = {
                "time": now,
                "position": position,
                "orientation": orientation,
                "source": source,
                "targets": dict(targets),
                "reuse_time": None,
            }
        return targets

    def _compute_raw_arm_targets_from_body_position(
        self,
        side: str,
        hand_body: Gf.Vec3d,
        target_orientation: Gf.Matrix4d | None = None,
        *,
        physics_snapshot: dict | None = None,
    ) -> dict[int, float]:
        """Solve live arm IK, using the measured four-joint model only as fallback.

        The preferred solve uses all seven arm joints and the live world-frame
        Jacobian. If it cannot produce targets, the local linear model mirrors
        the right-arm reference and caps its position offset. That fallback
        supplies position targets only; it does not track wrist orientation.
        Both paths still pass through the shared command and contact limiters.

        Args:
            side: ``"left"`` or ``"right"``.
            hand_body: Target hand position in the robot's body frame, relative to the
                pelvis, in metres.
            target_orientation: Desired wrist rotation in world space for the live IK solver.
            physics_snapshot: Optional tensor reads shared by both arms in this physics
                callback only. Use a fresh dictionary for every callback.

        Returns:
            ``{dof_index: target_angle}`` for the seven live arm joints, or the
            four-joint degraded fallback when a live Jacobian is unavailable.
        """
        if self._arm_ik_use_jacobian:
            solved = self._solve_arm_ik_jacobian(side, hand_body, target_orientation, physics_snapshot=physics_snapshot)
            if solved:
                return solved

        indices = self._g1_arm_dof_indices_by_side.get(side, {})
        if not indices:
            return {}

        # Work in right-arm space; the left arm is its mirror image about y.
        mirror = 1.0 if side == "right" else -1.0
        offset = [
            float(hand_body[0]) - ARM_IK_REFERENCE[0],
            float(hand_body[1]) * mirror - ARM_IK_REFERENCE[1],
            float(hand_body[2]) - ARM_IK_REFERENCE[2],
        ]

        # Cap the offset to the radius the linearisation is good for, keeping its
        # direction so the hand still points where the operator is reaching.
        length = math.sqrt(sum(component * component for component in offset))
        if length > ARM_IK_MAX_OFFSET > 0.0:
            scale = ARM_IK_MAX_OFFSET / length
            offset = [component * scale for component in offset]

        targets = {}
        for row, joint in enumerate(ARM_IK_JOINT_ORDER):
            dof_index = indices.get(joint)
            if dof_index is None:
                continue
            delta = sum(ARM_IK_PINV[row][axis] * offset[axis] for axis in range(3))
            angle = ARM_IK_NEUTRAL[row] + delta
            if joint in ("shoulder_roll", "shoulder_yaw"):
                angle *= mirror  # mirrored joints for the left arm
            targets[dof_index] = angle
        return targets

    def _update_teleop_input_clock(self, dt: float, now: float | None = None) -> None:
        """Keep input filtering responsive when rendering slows simulation progress.

        Hand samples arrive in real time. Filtering them using only simulated time
        stretches the filter delay whenever the simulation runs below real time.
        Use bounded wall time for input filters, while physics and joint-speed
        limits continue using the actual physics timestep. A pause or long stall
        starts a fresh filter interval rather than permitting a large catch-up jump.

        Args:
            dt: Positive physics timestep in seconds.
            now: Optional monotonic timestamp for deterministic validation.
        """
        now = time.perf_counter() if now is None else float(now)
        previous = self._last_teleop_wall_time
        self._last_teleop_wall_time = now if math.isfinite(now) else None
        elapsed = 0.0 if previous is None else now - previous
        if not math.isfinite(elapsed) or elapsed <= 0.0 or elapsed > 0.25:
            self._teleop_input_dt = dt
        else:
            self._teleop_input_dt = max(dt, min(elapsed, 0.05))

    def _smooth_and_clamp_arm_targets(
        self, raw_targets: dict[int, float], physics_snapshot: dict | None = None
    ) -> dict[int, float]:
        """Smooth arm commands, returning gradually to the walking posture range."""
        targets = {}
        snapshot = {} if physics_snapshot is None else physics_snapshot
        if "arm_dof_positions" not in snapshot:
            snapshot["arm_dof_positions"] = self._first_pose_value(self.g1.robot.get_dof_positions())
        positions = snapshot["arm_dof_positions"]
        alpha = smoothing_alpha(self._arm_smoothing, self._teleop_input_dt)
        max_step = self._arm_max_joint_speed * self._last_physics_dt
        for dof_index, raw_target in raw_targets.items():
            if not math.isfinite(raw_target):
                continue
            current = float(positions[dof_index])
            previous = self._smoothed_arm_targets.get(dof_index, current)
            lower, upper = self._get_arm_target_limits(dof_index)
            if math.isnan(lower) or math.isnan(upper) or lower > upper:
                raise RuntimeError(f"Invalid arm control limits for DOF {dof_index}: {(lower, upper)}")
            asset_lower, asset_upper = self._g1_arm_joint_limits.get(dof_index, (-math.inf, math.inf))
            walking_bounds = lower != asset_lower or upper != asset_upper
            if walking_bounds:
                # Bound the requested goal before filtering, not the measured pose.
                # A newly selected walking mode or external contact can leave the
                # arm outside this narrower range; pulling it straight to the limit
                # would bypass the joint-speed and tracking-lead protections.
                raw_target = self._clamp_value(raw_target, lower, upper)
            smoothed = previous + alpha * (raw_target - previous)
            # Slew-limit the COMMAND, then bound its lead over the measured joint.
            # Limiting target-current to speed*dt instead starves a position drive:
            # at 100 Hz its persistent 0.025 rad error produces very slow arm motion.
            # A bounded tracking allowance lets the PD drive catch up while preventing
            # a stalled arm from accumulating a distant target behind an obstacle.
            smoothed = self._clamp_value(smoothed, previous - max_step, previous + max_step)
            max_error = self._arm_max_tracking_error
            smoothed = self._clamp_value(smoothed, current - max_error, current + max_error)
            if walking_bounds:
                # Never ask an out-of-range joint to move farther outward. Retire
                # a stale outward command at the measured pose rather than snap
                # the robot to the policy limit. Contact projection may still hold
                # recovery when returning would push through the table.
                smoothed = self._clamp_value(smoothed, min(lower, current), max(upper, current))
            smoothed = self._clamp_value(smoothed, asset_lower, asset_upper)
            self._smoothed_arm_targets[dof_index] = smoothed
            targets[dof_index] = smoothed
        return targets

    def _limit_arm_targets_at_contacts(self, targets: dict[int, float], physics_snapshot: dict) -> dict[int, float]:
        """Yield at scenery and downward-loaded package contacts while walking.

        Apply this after command smoothing so an older, blocked target cannot
        reintroduce inward motion. Each contact's world normal is projected through
        the arm Jacobian at that contact point, including wrist rotation. Tangential
        motion and withdrawal remain available. Graspable props normally remain
        free to move. During physical walking/balancing, an upward contact normal
        on the hand also limits inward arm motion into a package: continuing to
        push it down onto a shelf can destabilize the base. Horizontal side
        contacts remain free for palm squeezing and lifting. The finger controller
        limits finger travel separately; it cannot limit force from arm motion.

        This is a local linear motion constraint, not a collision-free path planner.
        Compliant hand couplings still resolve contact between physics callbacks.
        """
        self._arm_contact_limited.clear()
        if self._grasp_mode != "physical":
            return targets
        import numpy as np

        limited = dict(targets)
        if self._contact_health != "ok":
            # An unavailable contact read is not evidence of free space. Hold
            # every commanded arm joint until fresh contact observations return.
            try:
                if "arm_dof_positions" not in physics_snapshot:
                    physics_snapshot["arm_dof_positions"] = self._first_pose_value(self.g1.robot.get_dof_positions())
                measured = np.asarray(physics_snapshot["arm_dof_positions"], dtype=float)
                if measured.ndim != 1 or not np.isfinite(measured).all():
                    raise RuntimeError("Invalid measured arm state while contact observations are unavailable")
                held = {index: float(measured[index]) for index in targets}
            except Exception as error:
                self._articulation_health_fault = f"Cannot hold arms without valid measurements: {error}"
                self._log_physics_step_error("arm contact limit", error)
                self._pause_faulted_articulation()
                return {}
            for side, joint_indices in self._g1_arm_dof_indices_by_side.items():
                if any(index in held for index in joint_indices.values()):
                    self._arm_contact_limited[side] = True
            self._smoothed_arm_targets.update(held)
            return held
        protect_downward_prop_contacts = getattr(self.g1, "walking_policy_name", None) == "decoupled" and getattr(
            self.g1, "uses_explicit_body_efforts", False
        )
        for side in ("left", "right"):
            # PhysX can already apply a predictive contact force at positive
            # separation. Honor that load before the finger reaches the table;
            # waiting for near-zero separation loses the first braking step.
            contacts = [
                contact
                for contact in self._latest_hand_contacts.get(side, ())
                if (
                    not contact.eligible_for_grasp
                    # The reader supplies unit normals for force ON the hand.
                    # +Z therefore means the arm pushes DOWN on the package.
                    # This is directional yielding, not a support detector or
                    # force regulator; sideways squeeze is intentionally free.
                    or (protect_downward_prop_contacts and contact.normal_world[2] >= 0.5)
                )
                and not contact.object_path.startswith(self._g1_prim_path + "/")
                and contact.normal_force_n >= 0.02
            ]
            indices = sorted(
                index for index in self._g1_arm_dof_indices_by_side.get(side, {}).values() if index in targets
            )
            if not contacts or not indices:
                continue
            current = None
            try:
                if "arm_dof_positions" not in physics_snapshot:
                    physics_snapshot["arm_dof_positions"] = self.g1.robot.get_dof_positions().numpy().reshape(-1)
                current = np.asarray(physics_snapshot["arm_dof_positions"], dtype=float)[indices]
                if "arm_jacobians" not in physics_snapshot:
                    physics_snapshot["arm_jacobians"] = self.g1.robot.get_jacobian_matrices().numpy()
                jacobians = physics_snapshot["arm_jacobians"]
                link_index = self._get_arm_link_index(side)
                if link_index is None:
                    raise RuntimeError(f"Missing {side} arm contact Jacobian")
                num_dofs = int(self.g1.robot.num_dofs)
                column_offset = 6 if jacobians.shape[-1] == num_dofs + 6 else 0
                row = link_index - (jacobians.shape[1] == int(self.g1.robot.num_links) - 1)
                if row < 0 or jacobians.shape[-1] not in (num_dofs, num_dofs + 6):
                    raise RuntimeError("Unexpected arm contact Jacobian layout")
                matrix = np.asarray(jacobians[0, row], dtype=float)[:, [index + column_offset for index in indices]]
                wrist = np.asarray(
                    self._first_pose_value(self._get_hand_link_prim(side).get_world_poses()[0]), dtype=float
                )
                rows = []
                for contact in contacts:
                    offset = np.asarray(contact.point_world, dtype=float) - wrist
                    point_jacobian = matrix[:3] + np.cross(matrix[3:6].T, offset).T
                    rows.append(np.asarray(contact.normal_world, dtype=float) @ point_jacobian)
                requested = np.asarray([targets[index] for index in indices]) - current
                bounds = np.asarray([self._get_arm_target_limits(index) for index in indices])
                # Zero remains feasible even with small measured joint-limit overshoot;
                # the projection must never command farther into a blocked surface.
                lead = self._arm_max_tracking_error
                lower = np.minimum(0.0, np.maximum(-lead, bounds[:, 0] - current))
                upper = np.maximum(0.0, np.minimum(lead, bounds[:, 1] - current))
                step = project_contact_step(requested, rows, lower, upper)
                self._arm_contact_limited[side] = bool(np.max(np.abs(step - requested)) > 1e-8)
                for index, angle in zip(indices, current + step):
                    limited[index] = self._smoothed_arm_targets[index] = float(angle)
            except Exception as error:
                # A contact projection failure must not fall back to pushing through
                # the obstacle. Hold the measured arm and surface the diagnostic.
                self._log_physics_step_error("arm contact limit", error)
                self._arm_contact_limited[side] = True
                try:
                    current = np.asarray(self._first_pose_value(self.g1.robot.get_dof_positions()), dtype=float)[
                        indices
                    ]
                    if not np.all(np.isfinite(current)):
                        raise RuntimeError("Invalid measured arm state during contact limiting")
                except Exception as measurement_error:
                    self._articulation_health_fault = f"Cannot hold contact-loaded arm: {measurement_error}"
                    self._pause_faulted_articulation()
                    return {}
                for index, angle in zip(indices, current):
                    limited[index] = self._smoothed_arm_targets[index] = float(angle)
        return limited

    def _get_inactive_arm_targets(self, side: str, physics_snapshot: dict) -> dict[int, float]:
        """Hold the measured arm posture captured when its input becomes inactive.

        Returning an untracked hand to rest can sweep it through the table. In
        physical mode, capture a fixed joint target once and retain it until input
        resumes or the scene resets. Do not recapture each tick: that would let the
        arm droop under gravity. Finger opening and grasp release remain separate.
        """
        indices = self._g1_arm_dof_indices_by_side.get(side, {}).values()
        if self._grasp_mode != "physical":
            return {index: self._g1_arm_joint_defaults.get(index, 0.0) for index in indices}
        if side not in self._inactive_arm_hold_targets:
            try:
                if "arm_dof_positions" not in physics_snapshot:
                    physics_snapshot["arm_dof_positions"] = self._first_pose_value(self.g1.robot.get_dof_positions())
                positions = physics_snapshot["arm_dof_positions"]
                held = {index: float(positions[index]) for index in indices}
                if not all(math.isfinite(value) for value in held.values()):
                    raise RuntimeError(f"Invalid measured {side} arm state on input loss")
                self._inactive_arm_hold_targets[side] = held
                # Discard any remaining filtered command toward the table. The
                # captured target starts at the actual pose, without a return path.
                self._smoothed_arm_targets.update(held)
            except Exception as error:
                self._articulation_health_fault = f"Cannot hold inactive arm: {error}"
                self._log_physics_step_error("inactive arm hold", error)
                self._pause_faulted_articulation()
                return {}
        return dict(self._inactive_arm_hold_targets[side])

    def _hold_inactive_arms(self) -> None:
        """Stop both arms when XR input or the common arm reference is unavailable."""
        targets = {}
        snapshot = {}
        for side in ("left", "right"):
            self._deactivate_hand(side)
            if self._grasp_mode == "physical":
                targets.update(self._get_inactive_arm_targets(side, snapshot))
        if not targets or self._articulation_health_fault is not None:
            return
        targets = self._smooth_and_clamp_arm_targets(targets, physics_snapshot=snapshot)
        targets = self._limit_arm_targets_at_contacts(targets, snapshot)
        if targets:
            indices = sorted(targets)
            self.g1.robot.set_dof_position_targets([targets[index] for index in indices], dof_indices=indices)

    def _update_g1_arms_from_hand_tracking(self) -> None:
        """Use valid Quest poses first, and optional webcam fallback independently per arm."""
        if not self.g1:
            for side in ("left", "right"):
                self._deactivate_hand(side)
            return
        if self._gesture_locomotion_enabled and not getattr(self.g1, "supports_arm_teleoperation", False):
            # The whole-body velocity actor was not trained for arbitrary arm
            # overrides. Only a decoupled balance controller may give these DOFs
            # to IK while walking; otherwise the actor keeps all body joints.
            return

        self._configure_g1_arm_dofs()
        if not self._g1_arm_dofs_configured:
            return
        if not self._hand_tracking_arm_control_enabled or (self._xr_core is None and not self._webcam_enabled):
            self._hold_inactive_arms()
            return

        left_xr = self._get_xr_input_device("/user/hand/left")
        right_xr = self._get_xr_input_device("/user/hand/right")
        self._log_hand_tracking_status_once(left_xr, right_xr)

        base_pose = self._get_g1_base_pose_for_arms()
        if base_pose is None:
            self._hold_inactive_arms()
            return
        base_position, yaw = base_pose

        raw_targets = {}
        # Both arms observe the same completed physics step. Reuse its full
        # Jacobian/joint snapshot, and discard it before the next callback.
        physics_snapshot = {}
        active_sides = set()
        for side, device in (("left", left_xr), ("right", right_xr)):
            if side == "left" and self._gesture_command.owns_hand:
                continue  # The navigation hand holds its robot arm while steering.
            # POSITION_VALID is the existing Quest control contract. Camera
            # confidence and optional POSITION_TRACKED flags cannot veto it.
            hand_pose = self._get_optical_arm_pose(side, device)
            source = "hand_tracking" if hand_pose is not None else "controller"
            pose_is_relative = False
            if hand_pose is None and self._controller_arm_control_enabled:
                hand_pose = self._get_controller_arm_pose(side, device)
                pose_is_relative = hand_pose is not None
            # A live controller with a released grip deliberately holds its arm.
            # Optical occlusion can fall back to the camera; clutch release cannot.
            webcam_target = None
            if hand_pose is None:
                if not self._optical_hands_only and self._get_hand_input_kind(device) == "controller":
                    continue
                webcam_target = self._get_webcam_arm_target(side)
                if webcam_target is None:
                    continue
                source = "webcam_body"
            previous_source = self._arm_input_sources.get(side)
            if previous_source != source:
                self._inactive_arm_hold_targets.pop(side, None)
                if "webcam_body" not in (previous_source, source):
                    for index in self._g1_arm_dof_indices_by_side.get(side, {}).values():
                        self._smoothed_arm_targets.pop(index, None)
                    self._smoothed_arm_rig_targets.pop(side, None)
                self._controller_arm_neutral_positions.pop(side, None)
                self._controller_arm_neutral_targets.pop(side, None)
                self._arm_orientation_anchors.pop(side, None)
                self._webcam_wrist_hold_rotations.pop(side, None)
                self._arm_input_sources[side] = source
            target_body = (
                Gf.Vec3d(*webcam_target.wrist_body)
                if source == "webcam_body"
                else self._compute_arm_target_body_position(side, hand_pose, base_position, yaw, pose_is_relative)
            )
            target_body = self._limit_webcam_handover_target(side, target_body, source, previous_source)
            if target_body is None:
                continue
            active_sides.add(side)
            target_body = self._smooth_arm_rig_target(side, target_body)
            self._update_arm_rig_target(side, target_body, base_position, yaw)
            self._update_grabbed_object(side, self._is_hand_closed(side, device))
            orientation = (
                self._get_webcam_wrist_hold_rotation(side)
                if source == "webcam_body"
                else self._compute_arm_target_orientation(
                    side, hand_pose, yaw, input_device=device if source == "hand_tracking" else None
                )
            )
            raw_targets.update(
                self._compute_arm_targets_from_body_position(
                    side, target_body, orientation, physics_snapshot=physics_snapshot
                )
            )

        for side in ("left", "right"):
            if side not in active_sides:
                self._deactivate_hand(side)
                raw_targets.update(self._get_inactive_arm_targets(side, physics_snapshot))

        if not raw_targets or self._articulation_health_fault is not None:
            return
        targets = self._smooth_and_clamp_arm_targets(raw_targets, physics_snapshot=physics_snapshot)
        targets = self._limit_arm_targets_at_contacts(targets, physics_snapshot)
        if not targets:
            return
        dof_indices = sorted(targets)
        self.g1.robot.set_dof_position_targets([targets[index] for index in dof_indices], dof_indices=dof_indices)

    def _deactivate_hand(self, side: str) -> None:
        """Release a lost input source and invalidate its clutch calibration."""
        self._arm_ik_target_cache.pop(side, None)
        snapshot = getattr(self, "_teleop_step_hand_samples", None)
        if snapshot is not None:
            device = snapshot["devices"].pop(f"/user/hand/{side}", None)
            if device is not None:
                snapshot["samples"].pop(id(device), None)
        # Discard the moving command once when input disappears. Physical mode
        # then holds a captured pose; assisted mode retains its return-to-rest slew.
        if side in self._arm_input_sources:
            for index in self._g1_arm_dof_indices_by_side.get(side, {}).values():
                self._smoothed_arm_targets.pop(index, None)
        if self._grabbed_objects_by_side.get(side) is not None:
            self._grab_requires_release[side] = True
        # Controller grip owns arm motion only. Valid finger input may still hold
        # contact while the arm clutch is released; do not erase that evidence.
        if self._grasp_mode != "physical" or self._finger_curl_source.get(side) not in (
            "hand_tracking",
            "controller",
            "webcam_hand",
        ):
            self._release_grabbed_object(side)
        self._set_grab_candidate(side, None)
        self._active_g1_hand_target_matrices.pop(side, None)
        self._smoothed_arm_rig_targets.pop(side, None)
        self._controller_arm_neutral_positions.pop(side, None)
        self._controller_arm_neutral_targets.pop(side, None)
        self._arm_orientation_anchors.pop(side, None)
        self._arm_input_sources.pop(side, None)
        self._webcam_handover_targets.pop(side, None)
        self._webcam_wrist_hold_rotations.pop(side, None)
        self._hand_closed_by_side[side] = False
        self._set_arm_rig_target_visible(side, False)

    def _update_g1_fingers(self) -> None:
        """Drive the G1's real finger joints from hand tracking or the controllers.

        Runs every physics step, before arm/grasp decisions. Each hand independently
        prefers OpenXR hand tracking (per-finger flexion measured from the tracked hand
        skeleton), then the controller's trigger, then eligible fresh webcam hand
        landmarks. Thumb opposition has its own target. Requested curls are
        smoothed before contact limits produce the applied actuator commands;
        recording keeps requested and applied values distinguishable.
        """
        self._latest_hand_contacts = {"left": [], "right": []}
        if self._grasp_mode == "physical":  # A skipped or failed update must not inherit the prior step's good read.
            self._contact_health = "not_updated"  # Only a complete current solver read can establish release.
        if not self._finger_control_enabled or not self.g1 or not self.g1.has_finger_control():
            self._bimanual_grasp_monitor.reset()
            self._bimanual_grasp_result = self._bimanual_grasp_monitor.result
            return
        # Contacts describe the simulated robot, independently of whether an XR
        # device is present. Keep them fresh during tracking loss: treating a
        # healthy contact reader as unavailable would recapture measured arm
        # positions each step and let an unanchored robot's arms sag under gravity.
        contacts = {"left": [], "right": []}
        if self._grasp_mode == "physical":
            if self._contact_reader is None:
                self._contact_health = "not_prepared"
            else:
                contacts, self._contact_health = self._contact_reader.read(self._last_physics_dt)
            if self._contact_health != "ok":
                self._log_physics_step_error("hand contact reader", RuntimeError(self._contact_health))
            else:
                self._latest_hand_contacts = contacts
        if self._xr_core is None and not self._webcam_enabled:
            # Also discard previous samples if a runtime disappears during play.
            self._latest_finger_curls.clear()
            self._finger_curl_source.clear()
            self._smoothed_finger_curls.clear()
            self._applied_finger_curls.clear()
            for side in ("left", "right"):
                self._physical_grasp_controllers[side].reset()
                self._physical_grasp_results.pop(side, None)
                self.g1.set_finger_curls(side, {role: 0.0 for role in self._finger_roles})
            self._bimanual_grasp_monitor.reset()
            self._bimanual_grasp_result = self._bimanual_grasp_monitor.result
            return

        for side in ("left", "right"):
            device = self._get_xr_input_device(f"/user/hand/{side}")
            # Navigation reserves the left arm, not the optical skeleton or
            # finger joints. Keep both hands visibly responsive, including the
            # Pointing and its release, through the normal contact-limited path.
            curls = self._get_hand_tracking_finger_curls(device)
            source = "hand_tracking"
            if curls is None:
                curls = self._get_controller_finger_curls(device)
                source = "controller"
            if curls is None and (self._optical_hands_only or self._get_hand_input_kind(device) != "controller"):
                curls = self._get_webcam_finger_curls(side)
                source = "webcam_hand"
            if curls is None:
                # No device on this side: let the hand relax open rather than freezing
                # it in whatever pose it held when tracking was lost.
                curls = {role: 0.0 for role in self._finger_roles}
                source = "none"

            # Check the current tracked digits before smoothing fills missing
            # roles with zeros. An occluded finger is not evidence of an open hand.
            release_requested = self._is_finger_release_requested(curls, source)
            curls = self._smooth_finger_curls(side, curls)
            self._latest_finger_curls[side] = curls
            self._finger_curl_source[side] = source
            applied = self._apply_physical_finger_contacts(
                side, curls, contacts[side], source != "none", release_requested=release_requested
            )
            self._applied_finger_curls[side] = applied
            self.g1.set_finger_curls(side, applied)

        # Existing per-hand pinch/wrap evidence cannot recognize two opposing
        # palms on one carton. This cross-hand diagnostic reads actual contacts;
        # it does not attach the object or manufacture closing force. For side
        # palms, the static support estimate is mu * (N_left + N_right) >= m*g.
        self._bimanual_grasp_result = self._bimanual_grasp_monitor.update(
            dt=self._last_physics_dt,
            contacts_by_side=contacts,
            curls_by_side=self._latest_finger_curls,
            input_valid_by_side={
                side: self._finger_curl_source.get(side) in ("hand_tracking", "controller", "webcam_hand")
                and not self._grab_requires_release.get(side, False)
                for side in ("left", "right")
            },
            object_masses_kg=self._physical_object_masses,
            contact_health=self._contact_health,
            friction_coefficient=0.6,
        )

    def _is_finger_release_requested(self, curls: dict[str, float], source: str) -> bool:
        """Recognize a valid release without requiring a perfectly straight thumb.

        Optical hands naturally retain some bend while open. Use the existing
        optical release threshold on all four fingers; thumb flexion and opposition
        do not veto that gesture. Controllers still require a released trigger.
        Missing or invalid input must never clear an explicit drop latch.
        """
        if source in ("hand_tracking", "webcam_hand"):
            roles = ("index", "middle", "ring", "little")
            threshold = self._finger_release_threshold
        elif source == "controller":
            roles = self._finger_roles
            threshold = 0.15
        else:
            return False
        return all(role in curls and math.isfinite(curls[role]) and 0.0 <= curls[role] < threshold for role in roles)

    def _apply_physical_finger_contacts(
        self,
        side: str,
        curls: dict[str, float],
        contacts: list,
        input_valid: bool,
        *,
        release_requested: bool = False,
    ) -> dict[str, float]:
        """Limit closing travel at actual contact; opening always wins.

        The position lead is in radians before normalization, so the short-travel
        thumb and longer-travel fingers receive the same maximum drive error.
        It bounds static position-drive effort, not measured fingertip pressure.
        """
        if self._grasp_mode != "physical":
            return curls
        measured = self.g1.get_finger_curls(side)
        input_valid = (
            input_valid
            and self._contact_health == "ok"
            and all(role in measured for role in (*self._finger_roles, "thumb_yaw"))
        )
        if self._grab_requires_release.get(side, False):
            if input_valid and release_requested:
                self._grab_requires_release[side] = False
                # Do not replay a smoothed closed target on the release tick.
                # Subsequent valid samples resume individual finger control.
                self._smoothed_finger_curls.pop(side, None)
                input_valid = False
            else:
                input_valid = False
        leads = {}
        for role in (*self._finger_roles, "thumb_yaw"):
            bounds = self.g1.get_finger_joint_range(side, role)
            span = abs(bounds[1] - bounds[0]) if bounds is not None else 0.0
            leads[role] = min(1.0, self._finger_contact_lead_rad / span) if span > 1e-6 else 0.0
        result = self._physical_grasp_controllers[side].update(
            dt=self._last_physics_dt,
            requested_curls=curls,
            measured_curls=measured,
            contacts=contacts,
            closing_lead=leads,
            input_valid=input_valid,
        )
        self._physical_grasp_results[side] = result
        return result.curls

    def _smooth_finger_curls(self, side: str, curls: dict[str, float]) -> dict[str, float]:
        """Low-pass the per-finger curls so tracking jitter does not buzz the joints."""
        previous = self._smoothed_finger_curls.get(side, {})
        alpha = smoothing_alpha(self._finger_smoothing, self._teleop_input_dt)
        smoothed = {}
        for role in (*self._finger_roles, "thumb_yaw"):
            # Controllers close the whole hand, including opposition. Optical input
            # supplies opposition explicitly, so flexing the thumb does not rotate it.
            fallback = curls.get("thumb", 0.0) if role == "thumb_yaw" else 0.0
            target = curls.get(role, fallback)
            if not math.isfinite(float(target)):
                target = 0.0
            target = self._clamp_value(float(target), 0.0, 1.0)
            if target < self._finger_curl_deadzone:
                target = 0.0
            last = previous.get(role, target)
            smoothed[role] = last + (target - last) * alpha
        self._smoothed_finger_curls[side] = smoothed
        return smoothed

    def _get_hand_tracking_finger_curls(self, input_device) -> dict[str, float] | None:
        """Share one optical curl measurement between navigation and finger control."""
        snapshot = self._get_teleop_hand_snapshot(input_device)
        if snapshot is None:
            return self._measure_hand_tracking_finger_curls(input_device)
        if "curls" not in snapshot:
            snapshot["curls"] = self._measure_hand_tracking_finger_curls(input_device)
        curls = snapshot["curls"]
        # A consumer must not alter the raw curl evidence used by another one.
        return None if curls is None else dict(curls)

    def _measure_hand_tracking_finger_curls(self, input_device) -> dict[str, float] | None:
        """Measure each finger's curl from the OpenXR tracked hand skeleton.

        Read each digit independently; a missing joint relaxes only that digit.
        Summing adjacent bone bends is independent of hand size, room position, and
        wrist orientation, and remains closed when a fist folds beyond 180 degrees.
        The six-actuator Inspire hand couples each finger's distal joints mechanically;
        retarget its total bend, with a separate palm-plane thumb opposition target.
        """
        if input_device is None:
            return None
        try:
            if str(input_device.get_hand_tracking_data_source()) != "hand":
                return None
        except Exception:
            return None
        try:
            pose_names = {str(name) for name in input_device.get_pose_names()}
        except Exception:
            return None

        positions_by_name = {}

        def position(name):
            """Read each named landmark at most once during this curl measurement."""
            if name not in positions_by_name:
                positions_by_name[name] = (
                    self._get_hand_joint_position(input_device, name) if name in pose_names else None
                )
            return positions_by_name[name]

        curls = {}
        for role, chain in self._finger_curl_joint_chains.items():
            positions = [position(name) for name in chain]
            if any(position is None for position in positions):
                continue
            bones = [second - first for first, second in zip(positions, positions[1:])]
            angles = [self._angle_between(first, second) for first, second in zip(bones, bones[1:])]
            if any(angle is None for angle in angles):
                continue
            full_flexion = self._finger_curl_full_flexion_rad.get(role, math.radians(150.0))
            curls[role] = self._clamp_value(sum(angles) / full_flexion, 0.0, 1.0)

        if not curls:
            return None
        # Missing opposition landmarks must not substitute thumb curl: that would
        # rotate the thumb merely because its tip flexed during an occlusion.
        curls["thumb_yaw"] = self._get_hand_tracking_thumb_opposition(position)
        if not self._finger_tracking_status_logged:
            self._finger_tracking_status_logged = True
            carb.log_info(f"HumanoidExample: finger teleoperation using hand-tracking joints {sorted(curls)}")
        return curls

    def _get_hand_joint_position(self, input_device, pose_name: str):
        """Reuse validated landmarks only inside the current physics callback."""
        snapshot = self._get_teleop_hand_snapshot(input_device)
        if snapshot is None:
            return self._read_hand_joint_position(input_device, pose_name)
        positions = snapshot.setdefault("positions", {})
        if pose_name not in positions:
            positions[pose_name] = self._read_hand_joint_position(input_device, pose_name)
        position = positions[pose_name]
        return None if position is None else Gf.Vec3d(position)

    def _read_hand_joint_position(self, input_device, pose_name: str):
        """Read a finite world joint position without requiring tracked orientation.

        Finger bend uses translation only. OpenXR may mark a joint's position valid
        while its orientation is unavailable; keep that usable skeletal landmark.
        Invalid descriptors never fall back to a stale matrix or physical-room pose.
        """
        try:
            reader = getattr(input_device, "get_virtual_world_pose_desc", None)
            bulk_reader = getattr(input_device, "get_all_virtual_world_poses", None)
            if not callable(reader) and not callable(bulk_reader):
                pose = read_world_pose(input_device, pose_name)
                return Gf.Vec3d(pose.ExtractTranslation()) if pose is not None else None
            sample = self._get_hand_world_pose_sample(input_device, pose_name)
            if sample is None or sample[0] & 0x2 == 0:
                return None
            return Gf.Vec3d(*sample[1])
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return None

    def _get_hand_tracking_thumb_opposition(self, position) -> float:
        """Measure thumb opposition in the palm plane, independently of tip flexion."""
        landmarks = [
            position(name)
            for name in (
                "wrist",
                "middle_proximal",
                "index_proximal",
                "little_proximal",
                "thumb_metacarpal",
                "thumb_proximal",
            )
        ]
        if any(landmark is None for landmark in landmarks):
            return 0.0
        wrist, middle, index, little, thumb_base, thumb_knuckle = landmarks
        forward = middle - wrist
        outward = index - little
        if forward.GetLength() <= 1e-6:
            return 0.0
        forward.Normalize()
        outward -= forward * Gf.Dot(outward, forward)
        if outward.GetLength() <= 1e-6:
            return 0.0
        outward.Normalize()
        thumb = thumb_knuckle - thumb_base
        thumb_in_plane = forward * Gf.Dot(thumb, forward) + outward * Gf.Dot(thumb, outward)
        angle = self._angle_between(outward, thumb_in_plane)
        if angle is None:
            return 0.0
        travel = self._thumb_opposition_closed_angle - self._thumb_opposition_open_angle
        return self._clamp_value((angle - self._thumb_opposition_open_angle) / travel, 0.0, 1.0)

    def _angle_between(self, first: Gf.Vec3d, second: Gf.Vec3d) -> float | None:
        """Return the unsigned angle in radians between two vectors, or None if degenerate."""
        first_length = first.GetLength()
        second_length = second.GetLength()
        if not math.isfinite(first_length + second_length) or first_length <= 1e-6 or second_length <= 1e-6:
            return None
        cosine = self._clamp_value(Gf.Dot(first, second) / (first_length * second_length), -1.0, 1.0)
        return math.acos(cosine)

    def _get_controller_finger_curls(self, input_device) -> dict[str, float] | None:
        """Close the controller-driven hand with the trigger; grip is the arm clutch.

        Keeping the clutch separate lets the operator reach with an open hand, then
        curl around the target without changing the arm's calibration.
        """
        if self._optical_hands_only or self._get_hand_input_kind(input_device) != "controller":
            return None
        trigger = max(
            self._get_xr_gesture_value(input_device, "trigger", "value"),
            self._get_xr_gesture_value(input_device, "trigger", "click"),
        )
        return {role: trigger for role in self._finger_roles}

    def _get_hand_closure(self, side: str) -> float:
        """Return how closed one hand is, as the mean curl across its fingers."""
        curls = self._latest_finger_curls.get(side)
        if not curls:
            return 0.0
        return sum(curls.get(role, 0.0) for role in self._finger_roles) / len(self._finger_roles)

    def _is_hand_closed(self, side: str, input_device) -> bool:
        """Return whether that hand is deliberately closing on something.

        Grabbing is on the **trigger**, not the grip. It used to be the grip -- the same
        button that enables arm teleoperation -- which meant you could not reach an arm
        toward a table without picking up whatever was within the grab radius. Holding
        grip is how you *move*; pulling the trigger is how you *take*.

        Under hand tracking there are no buttons, so actually closing the fingers is the
        gesture.
        """
        was_closed = self._hand_closed_by_side.get(side, False)
        if self._finger_curl_source.get(side) in ("hand_tracking", "webcam_hand"):
            value = self._get_hand_closure(side)
            threshold = self._finger_release_threshold if was_closed else self._finger_grab_threshold
        elif self._optical_hands_only:
            self._hand_closed_by_side[side] = False
            return False
        else:
            value = max(
                self._get_xr_gesture_value(input_device, "trigger", "value"),
                self._get_xr_gesture_value(input_device, "trigger", "click"),
            )
            threshold = self._grab_trigger_release_threshold if was_closed else self._grab_trigger_threshold
        closed = value >= threshold
        self._hand_closed_by_side[side] = closed
        return closed

    def _get_xr_stick_axis(self, input_device, axis: str) -> float:
        """Read a thumbstick axis, trying the input names different runtimes use.

        Returns 0.0 both when the stick is centred and when the runtime does not expose
        one, which is exactly the fallback behaviour the caller wants.
        """
        for input_name in self._xr_stick_input_candidates:
            value = self._get_xr_gesture_value(input_device, input_name, axis)
            if value != 0.0:
                return value
        return 0.0

    def _read_xr_controller_axes(self) -> tuple[float, float]:
        """Return forward and yaw commands from the XR controllers.

        Every source is read and then combined, largest magnitude wins per axis. It used
        to return early as soon as a thumbstick reported anything, which meant the A/X
        buttons were dead the whole time you were pushing the stick — you could walk or
        turn, never both, and rotation simply stopped responding mid-walk.

        Mapping:
            left stick Y / right trigger  -> forward
            left stick back / left trigger -> brake
            right stick X                 -> turn (analog)
            X button (left controller)    -> turn LEFT
            A button (right controller)   -> turn RIGHT
        """
        left_xr = self._get_xr_input_device("/user/hand/left")
        right_xr = self._get_xr_input_device("/user/hand/right")
        self._log_xr_input_status_once(left_xr, right_xr)

        # --- thumbsticks: the left one is now fully omnidirectional ---
        stick_forward = self._apply_deadzone(self._get_xr_stick_axis(left_xr, "y"))
        # OpenXR +X is stick-right; the robot's +Y velocity is body-left.
        stick_lateral = -self._apply_deadzone(self._get_xr_stick_axis(left_xr, "x"))
        stick_yaw = -self._apply_deadzone(self._get_xr_stick_axis(right_xr, "x"))
        if stick_forward < 0.0:
            # Reverse is on/off at the policy's command limit -- see _max_backward_speed for
            # the sweep. Anything gentler measurably walks the robot FORWARDS.
            stick_forward = -1.0

        # The triggers no longer drive locomotion at all. They were doing double duty as
        # walk-forward AND the grasp, which meant reaching for something and moving were
        # the same button; the stick covers every direction now, so they are free.
        # --- buttons: X turns left, A turns right ---
        turn_left = max(
            self._get_xr_gesture_value(left_xr, "x", "click"),
            self._get_xr_gesture_value(left_xr, "x", "value"),
        )
        turn_right = max(
            self._get_xr_gesture_value(right_xr, "a", "click"),
            self._get_xr_gesture_value(right_xr, "a", "value"),
        )
        button_yaw = self._apply_deadzone(turn_left - turn_right)

        # --- B recenters the VR rig, Y drops whatever is held ---
        # Both are edge-triggered: these fire an action, not a continuous command, and
        # a held button at 100 Hz would fire it a hundred times a second.
        recenter_down = self._get_xr_gesture_value(right_xr, "b", "click") >= 0.5
        if recenter_down and not self._xr_recenter_button_down:
            self._request_xr_recenter()
        self._xr_recenter_button_down = recenter_down

        # Optical hand devices can retain/emulate controller button actions.
        # Only a physical controller owns Y; a hand gesture must not lock both
        # hands open. Keep recenter/camera handling independent and unchanged.
        drop_down = (
            self._get_hand_input_kind(left_xr) == "controller"
            and self._get_xr_gesture_value(left_xr, "y", "click") >= 0.5
        )
        if drop_down and not self._drop_button_down:
            self._drop_everything()
        self._drop_button_down = drop_down

        mode_down = self._get_xr_stick_click(left_xr) >= 0.5
        if mode_down and not self._xr_mode_button_down:
            self._cycle_xr_camera_mode()
        self._xr_mode_button_down = mode_down

        if self._g1_locomotion == "stationary":
            # B/Y/camera actions above still run. Sticks and A/X cannot move the base.
            self._latest_stick_lateral = 0.0
            return 0.0, 0.0

        forward = stick_forward
        yaw = stick_yaw if abs(stick_yaw) > abs(button_yaw) else button_yaw

        self._latest_stick_lateral = stick_lateral
        if (forward != 0.0 or yaw != 0.0 or stick_lateral != 0.0) and not self._locomotion_input_logged:
            self._locomotion_input_logged = True
            using = []
            if stick_forward != 0.0 or stick_yaw != 0.0 or stick_lateral != 0.0:
                using.append("thumbstick")
            if stick_lateral != 0.0:
                using.append("strafe")
            if button_yaw != 0.0:
                using.append("A/X buttons")
            print(f"[G1] locomotion input: {' + '.join(using) or 'none'}", flush=True)
        return forward, yaw

    def _get_xr_stick_click(self, input_device) -> float:
        """Read the thumbstick click, whichever name the runtime gives the stick."""
        for input_name in self._xr_stick_input_candidates:
            value = self._get_xr_gesture_value(input_device, input_name, "click")
            if value != 0.0:
                return value
        return 0.0

    def _cycle_xr_camera_mode(self) -> None:
        """Switch to the next first-person camera mode, from inside the headset.

        Which mode actually works depends on how this Kit build interprets
        ``schedule_set_camera``, and that cannot be settled from outside a live VR
        session -- the "attached" log line only means the call did not raise. Rather than
        guess, the operator cycles the modes while wearing the headset and keeps the one
        that puts them in the robot.
        """
        if self._g1_locomotion == "stationary" or self._gesture_locomotion_enabled:
            self._xr_camera_mode = "robot_head"
            self._log_xr_camera_state("stationary mode keeps the camera fixed to the robot head")
            return
        cycle = self._xr_camera_mode_cycle
        try:
            index = cycle.index(self._xr_camera_mode)
        except ValueError:
            index = -1
        self._xr_camera_mode = cycle[(index + 1) % len(cycle)]
        self._xr_camera_states_logged.clear()  # let the new mode report itself
        self._xr_calibrated = False  # and re-measure the rig for it
        self._xr_calibration_samples = []
        print(
            f"[G1] VR camera mode -> {self._xr_camera_mode} "
            f"({cycle.index(self._xr_camera_mode) + 1} of {len(cycle)}; "
            "click the left thumbstick again to try the next one)",
            flush=True,
        )

    def _read_gamepad_controller_axes(self) -> tuple[float, float]:
        """Return forward and yaw commands from a normal gamepad fallback."""
        left_stick_forward = self._get_gamepad_value(carb.input.GamepadInput.LEFT_STICK_UP)
        left_stick_backward = self._get_gamepad_value(carb.input.GamepadInput.LEFT_STICK_DOWN)
        right_stick_left = self._get_gamepad_value(carb.input.GamepadInput.RIGHT_STICK_LEFT)
        right_stick_right = self._get_gamepad_value(carb.input.GamepadInput.RIGHT_STICK_RIGHT)
        right_trigger = self._get_gamepad_value(carb.input.GamepadInput.RIGHT_TRIGGER)
        button_a = self._get_gamepad_value(carb.input.GamepadInput.A)
        button_x = self._get_gamepad_value(carb.input.GamepadInput.X)

        stick_forward = left_stick_forward - left_stick_backward
        forward = self._apply_deadzone(stick_forward if abs(stick_forward) >= right_trigger else right_trigger)
        stick_yaw = self._apply_deadzone(right_stick_left - right_stick_right)
        button_yaw = self._apply_deadzone(button_x - button_a)
        yaw = stick_yaw if abs(stick_yaw) > abs(button_yaw) else button_yaw
        return forward, yaw

    def _reset_gesture_locomotion(self, *, reason: str = "control_reset") -> None:
        """Require a new deliberate gesture after resets, recentering, or faults."""
        # Stopping must precede optional visual/scene updates, which can fail
        # during stage teardown without leaving a previous command alive.
        if self._gesture_locomotion_enabled or self._gaze_walking_enabled:
            for name in ("_base_command", "_keyboard_command", "_controller_command"):
                command = getattr(self, name, None)
                if command is not None:
                    command[:] = 0.0
        if self._facial_input is not None:  # FACE reset also updates the HUD after disarming.
            try:
                self._facial_input.reset(reason=reason)  # Stop may already have invalidated the toggle's USD handles.
            except Exception as error:  # Keep the original fault latched and let the walking guard pause the timeline.
                self._log_physics_step_error("facial reset", error)
        self._gaze_locomotion.reset()
        self._hybrid_locomotion.reset()
        self._hybrid_controller_velocity = (0.0, 0.0, 0.0)
        self._hybrid_display_status = None
        self._walking_stop_regulator.reset()
        self._gaze_eye_valid = False
        if self._gaze_walking_enabled:
            status = {"state": "fault"} if self._articulation_health_fault else self._gaze_locomotion.command
            try:
                self._gaze_controls.update(status, eye_valid=False)
            except Exception as error:
                self._log_physics_step_error("gaze reset display", error)
        self._controller_locomotion.reset()
        self._controller_walking_status = self._controller_locomotion.command.detail
        self._gesture_command = self._locomotion_gesture.reset()
        self._gesture_input_status = self._gesture_command.detail
        self._navigation_ray = None
        self._navigation_ray_filter.reset()
        self._navigation_query_status = {}
        self._navigation_object_approach_cache = None
        self._navigation_destination_kind = None
        self._navigation_source_object_root = None
        self._navigation_route_planner = None
        self._navigation_plan_time = 0.0
        self._navigation_draw_time = 0.0
        self._navigation_scene.hide()
        self._walking_stop_elapsed = 0.0
        self._walking_residual_motion_time = 0.0
        self._walking_residual_window_time = 0.0
        self._walking_residual_motion_samples = None
        self._walking_support_pose_batch = None
        self._walking_support_samples = None
        self._walking_support_anchor = None
        self._walking_runaway_time = 0.0

    @staticmethod
    def _read_gesture_physical_pose(device, name: str, flags: int = 2):
        """Read uncached playspace input; virtual robot motion must not steer itself."""
        try:
            descriptor = device.get_pose_desc(name)
            if int(descriptor.validity_flags) & flags != flags:
                return None
            source = descriptor.pose_matrix
            if source is None or len(source) != 4 or any(len(row) != 4 for row in source):
                return None
            matrix = Gf.Matrix4d(source)
            if not all(math.isfinite(matrix[row][column]) for row in range(4) for column in range(4)):
                return None
            if flags & 1 and abs(matrix.ExtractRotationMatrix().GetDeterminant() - 1.0) > 0.01:
                return None
            return matrix
        except (AttributeError, TypeError, ValueError, RuntimeError):
            return None

    def _read_navigation_hand(self) -> tuple:
        """Read fresh Quest landmarks in stage coordinates for pointing selection."""
        device = self._get_xr_input_device("/user/hand/left")
        optical = self._get_hand_input_kind(device) == "hand_tracking"
        if optical:
            required = {"wrist"}
            for role in ("index", "middle", "ring", "little"):
                required.update(self._finger_curl_joint_chains[role])
            # VALID alone permits inferred poses after an occlusion. Navigation
            # needs current measured tracking, especially when a slow render
            # frame lengthens the interval between physics/input callbacks.
            try:
                samples = (self._get_hand_world_pose_sample(device, name) for name in required)
                optical = all(sample is not None and sample[0] & 0xA == 0xA for sample in samples)
            except (AttributeError, KeyError, TypeError, ValueError, RuntimeError):
                optical = False
        curls = self._get_hand_tracking_finger_curls(device) if optical else None
        tip = self._get_hand_joint_position(device, "index_tip") if optical else None
        knuckle = self._get_hand_joint_position(device, "index_proximal") if optical else None
        wrist = self._get_hand_joint_position(device, "wrist") if optical else None
        return curls, tip, knuckle, wrist

    def _update_gesture_locomotion(self) -> None:
        """Select a floor destination using only the blue index-finger ray.

        Hold a clear floor hit, or a registered practice object with a clear floor
        approach, to lock a world destination. The blue ray always ends at its
        real nearest hit; the destination ring marks the floor standing goal.
        Eye tracking and its red visualization remain independent of navigation.
        """
        if not self._pointing_navigation_enabled:
            self._navigation_scene.hide()
            return
        now = time.perf_counter()
        previous = self._gesture_command
        curls, tip, knuckle, wrist = self._read_navigation_hand()
        direction = tip - knuckle if tip is not None and knuckle is not None else None
        hand_valid = wrist is not None and direction is not None and 0.015 <= direction.GetLength() <= 0.20
        pointing = hand_valid and is_pointing(curls, retaining=previous.state in ("acquiring", "planning", "active"))
        hit = None
        self._navigation_ray = None
        ray_error = None
        if pointing:
            ray = self._navigation_ray_filter.update(origin=tip, direction=direction, now_s=now)
            if ray is None:
                hand_valid = False
            else:
                origin, direction = (Gf.Vec3d(*value) for value in ray)
                # Selection and visualization must use the same stabilized ray:
                # never smooth only the drawing or project through an obstacle.
                hit = self._navigation_scene.cast_ray(origin, direction)
                ray_error = self._navigation_scene.last_error
                end = Gf.Vec3d(*hit["position"]) if hit else origin + direction * PointNavigationScene.MAX_DISTANCE
                self._navigation_ray = (origin, end)
        else:
            self._navigation_ray_filter.reset()
        point_hit = hit["position"] if hit else None
        base = self._get_g1_base_pose_for_arms()
        position, yaw = base if base is not None else (None, 0.0)
        # The actor stops at the arrival radius. Retain an extra 10 cm of the
        # center route for braking, plus the scene query's unchanged body padding.
        shortfall = max(0.0, self._locomotion_gesture.arrival_radius_m - 0.10)
        point_walkable = bool(hit and hit["walkable"])
        target = previous.target if previous.state in ("planning", "active", "arrived", "blocked") else None
        destination_kind = "floor" if point_walkable else None
        source_object_root = None
        approach_error = None
        blockers = ()
        if target is not None:
            # Locked destinations are world-fixed. Moving the ray across another
            # object must not start a new approach search while walking or latched.
            destination_kind = self._navigation_destination_kind
            source_object_root = self._navigation_source_object_root
            self._navigation_object_approach_cache = None
        elif pointing and hit is not None and not point_walkable and position is not None:
            hit_path = str(hit.get("path", ""))
            registered_root = next(
                (
                    root
                    for root in self._spawned_sample_box_paths
                    if hit_path == root or hit_path.startswith(root + "/")
                ),
                None,
            )
            if registered_root is not None:
                surface = tuple(float(axis) for axis in point_hit)
                base_point = tuple(float(axis) for axis in position)
                cached = self._navigation_object_approach_cache
                reuse = (
                    cached is not None
                    and 0.0 <= now - cached["time"] <= 0.05
                    and cached["object_root"] == registered_root
                    and cached["shortfall"] == shortfall
                    and math.dist(cached["surface"], surface) <= 0.02
                    and math.dist(cached["base"], base_point) <= 0.02
                )
                if not reuse:
                    result = self._navigation_scene.resolve_object_approach(
                        position,
                        hit,
                        self._spawned_sample_box_paths,
                        stopping_shortfall_m=shortfall,
                        allow_routing=self._locomotion_gesture.allow_routing,
                    )
                    cached = {
                        "time": now,
                        "object_root": registered_root,
                        "surface": surface,
                        "base": base_point,
                        "shortfall": shortfall,
                        "result": result,
                        "error": self._navigation_scene.last_error,
                        "blockers": self._navigation_scene.last_blocking_paths,
                    }
                    self._navigation_object_approach_cache = cached
                approach = cached["result"]
                approach_error = cached["error"]
                blockers = cached["blockers"]
                if approach is not None:
                    point_hit = approach["target"]
                    point_walkable = True
                    destination_kind = "object_approach"
                    source_object_root = approach["source_object_root"]
            else:
                self._navigation_object_approach_cache = None
        else:
            self._navigation_object_approach_cache = None
        if target is None and point_hit is not None and point_walkable:
            target = tuple(float(value) for value in point_hit)
        # Reusing a candidate search never reuses movement authorization. Check
        # the current corridor on every step, including during the dwell period.
        waypoint = self._locomotion_gesture.waypoint if previous.state == "active" else target
        segment_shortfall = shortfall if self._locomotion_gesture.is_final_waypoint else 0.0
        path_clear = bool(
            target is not None
            and position is not None
            and self._navigation_scene.is_path_clear(position, waypoint, stopping_shortfall_m=segment_shortfall)
        )
        corridor_error = self._navigation_scene.last_error if target is not None and not path_clear else None
        if target is not None:
            blockers = self._navigation_scene.last_blocking_paths
        # A pointing pose near a held object must not authorize navigation.
        grasp_conflict = bool(
            any(c.eligible_for_grasp for c in self._latest_hand_contacts.get("left", ()))
            or self._grabbed_objects_by_side.get("left")
        )
        if grasp_conflict:
            path_clear = False
            point_walkable = False
        turn_clear = bool(pointing and position is not None and self._navigation_scene.is_turn_clear(position) is True)
        planned_route = None
        planner = self._navigation_route_planner
        if previous.state == "planning" and pointing and hand_valid and not grasp_conflict and position is not None:
            if planner is None or planner.target != tuple(previous.target):
                planner = FactoryRoutePlanner(
                    tuple(position),
                    previous.target,
                    self._navigation_scene.floor_at,
                    self._navigation_scene.is_route_segment_clear,
                    self._navigation_scene.is_turn_clear,
                    corner_clear=self._navigation_scene.is_route_corner_clear,
                )
                self._navigation_route_planner = planner
                self._navigation_plan_time = 0.0
            if now >= self._navigation_plan_time and planner.state == "planning":
                # Scene queries run incrementally at ten wall-clock updates per
                # second, not a whole occupancy grid on every 200 Hz physics step.
                self._navigation_plan_time = now + 0.1
                planner.advance(max_queries=24)
            if planner.state == "ready":
                planned_route = planner.route
        command = self._locomotion_gesture.update(
            curls=curls,
            hand_valid=bool(hand_valid),
            point_hit=point_hit,
            point_walkable=point_walkable,
            path_clear=path_clear,
            robot_position=position,
            robot_yaw=yaw,
            now_s=now,
            route=planned_route,
            route_failed=bool(grasp_conflict or (planner is not None and planner.state == "failed")),
            turn_clear=turn_clear,
        )
        self._gesture_command = command
        previous_detail = self._gesture_input_status
        self._gesture_input_status = command.detail
        if command.state == "planning" and planner is not None:
            self._gesture_input_status = planner.detail + "; keep pointing, or open your hand to cancel"
        if command.state == "acquiring" and destination_kind == "object_approach":
            self._gesture_input_status = "Hold pointing at the object to approach the floor marker"
        elif command.state == "idle" and pointing and isinstance(approach_error, str):
            self._gesture_input_status = approach_error
        elif command.state == "idle" and pointing and not point_walkable and isinstance(ray_error, str):
            self._gesture_input_status = ray_error
        elif command.state in ("idle", "blocked") and isinstance(corridor_error, str):
            self._gesture_input_status = f"{command.detail}: {corridor_error}"
        selected = command.target is not None or command.candidate is not None
        self._navigation_destination_kind = destination_kind if selected else None
        self._navigation_source_object_root = source_object_root if selected else None
        if not pointing or not hand_valid or command.state == "awaiting_release":
            self._navigation_object_approach_cache = None
        if command.state not in ("planning", "active"):
            self._navigation_route_planner = None
            self._navigation_plan_time = 0.0
        self._navigation_query_status = {
            "ray_hit_path": hit.get("path") if hit else None,
            "ray_hit_distance_m": hit.get("distance") if hit else None,
            "ray_walkable": bool(hit and hit["walkable"]),
            "ray_error": ray_error if isinstance(ray_error, str) else None,
            "corridor_error": corridor_error if isinstance(corridor_error, str) else None,
            "approach_error": approach_error if isinstance(approach_error, str) else None,
            "destination_kind": self._navigation_destination_kind,
            "source_object_root": self._navigation_source_object_root,
            "blocking_paths": tuple(blockers),
            "stopping_shortfall_m": segment_shortfall,
            "waypoint": self._locomotion_gesture.waypoint,
            "route_state": planner.state if planner is not None else None,
            "route_waypoints": planner.route if planner is not None else (),
            "route_queries": planner.queries if planner is not None else 0,
            "route_expanded": planner.expanded if planner is not None else 0,
            "turn_clear": turn_clear,
        }
        if command.state != previous.state or (
            self._gesture_input_status != previous_detail and now >= self._navigation_log_time
        ):
            self._navigation_log_time = now + 0.5
            carb.log_info(f"G1 pointing walking: {command.state}. {self._gesture_input_status}")
        for axis, value in enumerate(command.velocity):
            self._controller_command[axis] = value
        self._keyboard_command[:] = 0.0
        if not any(command.velocity):
            # Do not allow command filtering to prolong a released gesture.
            self._base_command[:] = 0.0
        if self._navigation_ray is None:
            self._navigation_scene.hide()
        elif now >= self._navigation_draw_time:
            # At 20 Hz, a ~23 Hz app skipped every other visible update. Allow a
            # fresh blue ray on each VR frame, bounded at 60 edits per second.
            self._navigation_draw_time = now + 1.0 / 60.0
            self._navigation_scene.draw(
                *self._navigation_ray,
                target=command.target or command.candidate,
                progress=command.acquisition_progress,
                state=command.state,
                hit_valid=hit is not None,
            )

    def gesture_locomotion_status(self) -> dict:
        """Report navigation state without changing gaze or input ownership."""
        if self._controller_walking_enabled:
            return {
                "enabled": True,
                "mode": "controller_sticks",
                "state": self._controller_locomotion.command.state,
                "detail": self._articulation_health_fault or self._controller_walking_status,
                "hand_reserved": False,
                "blue_ray_enabled": False,
                "requested_velocity": (
                    self._controller_command.tolist() if self._controller_command is not None else [0, 0, 0]
                ),
                "filtered_velocity": self._base_command.tolist() if self._base_command is not None else [0, 0, 0],
                "fault": self._articulation_health_fault,
            }
        return {
            "enabled": self._gesture_locomotion_enabled,
            "state": self._gesture_command.state,
            "mode": "point_only",
            **self._navigation_query_status,
            "forward": self._gesture_command.velocity[0],
            "turn": self._gesture_command.velocity[2],
            "target": self._gesture_command.target,
            "candidate": self._gesture_command.candidate,
            "acquisition_progress": self._gesture_command.acquisition_progress,
            "hand_reserved": self._gesture_command.owns_hand,
            "detail": self._articulation_health_fault or self._gesture_input_status,
            "requested_velocity": (
                self._controller_command.tolist() if self._controller_command is not None else [0.0, 0.0, 0.0]
            ),
            "filtered_velocity": self._base_command.tolist() if self._base_command is not None else [0.0, 0.0, 0.0],
            "policy_mode": getattr(getattr(self.g1, "_velocity_policy", None), "active_mode", None),
            "fault": self._articulation_health_fault,
        }

    def _read_tracked_controller_stick(self, device) -> tuple[bool, float, float]:
        """Read real stick components with a currently tracked physical grip pose.

        This Quest transport switches between controllers and optical hands.
        Optical input must invalidate sticks even if Kit retains analog actions
        beside its skeleton. Webcam input remains an independent hand source.
        Kit exposes no per-action timestamp here; tracked pose flags, finite
        components and the callback interruption interlock are also required.
        Missing actions never become synthetic zero/valid controller samples.
        """
        if device is None:
            return False, 0.0, 0.0
        if self._get_hand_input_kind(device) == "hand_tracking":
            return False, 0.0, 0.0
        try:
            descriptor = device.get_pose_desc("grip")
            if int(descriptor.validity_flags) & 0xF != 0xF:
                return False, 0.0, 0.0
            if not self._is_valid_rigid_pose(Gf.Matrix4d(descriptor.pose_matrix)):
                return False, 0.0, 0.0
            for name in self._xr_stick_input_candidates:
                if not device.has_input(name) or not all(device.has_input_gesture(name, axis) for axis in ("x", "y")):
                    continue
                x = float(device.get_input_gesture_value(name, "x"))
                y = float(device.get_input_gesture_value(name, "y"))
                if all(math.isfinite(value) and -1.0 <= value <= 1.0 for value in (x, y)):
                    return True, x, y
                return False, 0.0, 0.0
        except (AttributeError, TypeError, ValueError, RuntimeError, OverflowError):
            pass
        return False, 0.0, 0.0

    def _update_joystick_locomotion(self) -> None:
        """Give only the two VR sticks ownership of the physical walking command.

        Arm grip and finger trigger input remain independent of walking; optical
        hands take priority when available. Buttons, stick clicks, keyboard
        movement and the blue pointing selector cannot command locomotion in
        this mode. Returning to neutral or losing a controller stops all axes.
        Existing balance, joint-health and unintended-motion guards still run.
        """
        left = self._read_tracked_controller_stick(self._get_xr_input_device("/user/hand/left"))
        right = self._read_tracked_controller_stick(self._get_xr_input_device("/user/hand/right"))
        command = self._controller_locomotion.update(
            left_x=left[1],
            left_y=left[2],
            right_x=right[1],
            left_valid=left[0],
            right_valid=right[0],
            now_s=time.perf_counter(),
        )
        self._controller_walking_status = command.detail
        forward, lateral, yaw = command.velocity
        forward_cap = self._max_forward_speed if forward >= 0.0 else self._max_backward_speed
        for axis, value in enumerate(
            (forward * forward_cap, lateral * self._max_lateral_speed, yaw * self._max_yaw_speed)
        ):
            self._controller_command[axis] = value
        if self._keyboard_command is not None:
            self._keyboard_command[:] = 0.0
        if not any(command.velocity):
            self._base_command[:] = 0.0
        self._navigation_scene.hide()

    def _update_hybrid_locomotion(self, dt: float, ray: tuple[Gf.Vec3d, Gf.Vec3d] | None) -> None:
        """Select gaze or sticks without mixing commands or reserving either hand.

        Left Y walks forward/backward, left X sidesteps and right X turns. Both
        tracked sticks must first be centered. Diagonal intent is normalized
        before directional speed scaling by the existing stick controller. A source
        handoff clears the old filtered command and cancels gaze selection, but
        never resets the physical stop watchdog. The gaze selector itself enforces
        fresh look-away after sticks release or disconnect. Preview always emits
        zero physical intent, including while its controller preview is active.
        """
        devices = tuple(self._get_xr_input_device(f"/user/hand/{side}") for side in ("left", "right"))
        present = any(self._get_hand_input_kind(device) == "controller" for device in devices)
        left, right = (self._read_tracked_controller_stick(device) for device in devices)
        tracker = self._eye_gaze_tracker
        ready = bool(
            self._physics_ready
            and not self._timeline_stopped
            and self._articulation_health_fault is None
            and tracker is not None
            and tracker.control_session_ready()
        )
        command = self._controller_locomotion.update(
            left_x=left[1],
            left_y=left[2],
            right_x=right[1],
            left_valid=bool(ready and left[0]),
            right_valid=bool(ready and right[0]),
            now_s=time.perf_counter(),
        )
        sticks_deflected = bool(
            (left[0] and max(abs(left[1]), abs(left[2])) > self._controller_locomotion.deadzone)
            or (right[0] and abs(right[1]) > self._controller_locomotion.deadzone)
        )
        selection = self._hybrid_locomotion.select(
            controller_present=present,
            controller_valid=bool(ready and left[0] and right[0]),
            controller_state=command.state,
            sticks_deflected=sticks_deflected,
        )
        self._controller_walking_status = command.detail
        config = self._gaze_locomotion.config
        forward, lateral, yaw = command.velocity
        self._hybrid_controller_velocity = (
            forward * (config.forward_speed if forward >= 0 else config.backward_speed) / self._teleop_speed_scale,
            lateral * 0.30,  # Same supported sidestep cap in preview and physical mode.
            yaw * config.yaw_speed / self._teleop_speed_scale,
        )
        self._hybrid_display_status = None
        if selection.reset_gaze:
            # Do not let a previous forward command survive a stick turn, and
            # do not let an accepted gaze step continue after controller takeover.
            self._base_command[:] = 0.0
        self._update_gaze_locomotion(dt, ray)
        if self._articulation_health_fault is not None:
            self._controller_command[:] = 0.0
            self._base_command[:] = 0.0
            return
        if selection.source == "gaze":
            return
        requested = self._hybrid_controller_velocity if selection.source == "controller" else (0.0, 0.0, 0.0)
        if config.preview:
            requested = (0.0, 0.0, 0.0)
        self._keyboard_command[:] = 0.0
        self._locomotion_brake = False
        for axis, value in enumerate(requested):
            self._controller_command[axis] = value
        if selection.stop_immediately or config.preview or not any(requested):
            self._base_command[:] = 0.0
        state = "controller_preview" if config.preview else "controller"
        if selection.source != "controller":
            state = "controller_wait" if sticks_deflected else "awaiting_release"
        self._hybrid_display_status = {
            "state": state,
            "target": None,
            "progress": 0.0,
            "last_action": None,
            "detail": selection.detail,
            "stop_immediately": selection.stop_immediately,
        }
        self._navigation_scene.hide()
        self._gaze_controls.update(self._hybrid_display_status, eye_valid=self._gaze_eye_valid)

    def _read_gaze_locomotion_config(self) -> GazeLocomotionConfig:
        """Validate optional gaze settings against the direct walking actor's caps."""
        if not self._gaze_walking_enabled:
            return GazeLocomotionConfig()
        preview = os.environ.get("G1_GAZE_PREVIEW", "1").strip().lower()
        if preview not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
            raise ValueError("G1_GAZE_PREVIEW must be a boolean (1 for preview, 0 for movement)")
        heading_hold = os.environ.get("G1_GAZE_HEADING_HOLD", "1").strip().lower()
        if heading_hold not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
            raise ValueError("G1_GAZE_HEADING_HOLD must be a boolean")
        pivot = os.environ.get("G1_GAZE_PIVOT_TURNS", "0").strip().lower()  # Affects direct hold switches only.
        if pivot not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
            raise ValueError("G1_GAZE_PIVOT_TURNS must be a boolean")
        control_mode = os.environ.get("G1_GAZE_MODE", "hold").strip().lower()
        heading_gain = float(os.environ.get("G1_GAZE_HEADING_GAIN", "3.0"))
        heading_cap = float(os.environ.get("G1_GAZE_HEADING_MAX_YAW_SPEED", "0.15"))
        # Validate baseline settings before saturation: min(limit, NaN) can hide
        # an invalid override. Faster translation needs more heading authority,
        # but yaw corrections retain the existing absolute velocity bound.
        for name, value, upper in (
            ("G1_GAZE_HEADING_GAIN", heading_gain, 5.0),
            ("G1_GAZE_HEADING_MAX_YAW_SPEED", heading_cap, 0.4),
        ):
            if not math.isfinite(value) or not 0.0 <= value <= upper:
                raise ValueError(f"{name} must be finite and between 0 and {upper}")
        config = GazeLocomotionConfig(
            control_mode=control_mode,
            dwell_s=float(os.environ.get("G1_GAZE_DWELL_S", "0" if control_mode == "hold" else "0.7")),
            distance_m=float(os.environ.get("G1_GAZE_DISTANCE_M", "0.20")),
            turn_degrees=float(os.environ.get("G1_GAZE_TURN_DEG", "10")),
            forward_speed=float(os.environ.get("G1_GAZE_FORWARD_SPEED", "0.60" if control_mode == "hold" else "0.20"))
            * self._teleop_speed_scale,
            backward_speed=float(os.environ.get("G1_GAZE_BACKWARD_SPEED", "0.35" if control_mode == "hold" else "0.15"))
            * self._teleop_speed_scale,
            yaw_speed=float(os.environ.get("G1_GAZE_YAW_SPEED", "0.40" if control_mode == "hold" else "0.25"))
            * self._teleop_speed_scale,
            preview=preview in ("1", "true", "yes", "on"),
            max_gaze_gap_s=float(os.environ.get("G1_GAZE_MAX_GAP_S", "0.25")),
            heading_hold=heading_hold in ("1", "true", "yes", "on"),
            pivot_turns=pivot in ("1", "true", "yes", "on"),
            heading_gain=min(9.0, heading_gain * self._teleop_speed_scale),
            heading_max_yaw_speed=min(0.4, heading_cap * self._teleop_speed_scale),
            heading_filter_s=0.15 / self._teleop_speed_scale,
        )
        if (
            config.forward_speed > 0.65 * self._teleop_speed_scale
            or config.backward_speed > 0.35 * self._teleop_speed_scale
            or config.yaw_speed > 0.40 * self._teleop_speed_scale
        ):
            raise ValueError(
                "Unscaled gaze speeds exceed baseline caps: forward 0.65 m/s, back 0.35 m/s, yaw 0.40 rad/s"
            )
        return config

    def _update_gaze_locomotion(self, dt: float, ray: tuple[Gf.Vec3d, Gf.Vec3d] | None) -> None:
        """Select with fresh eyes and control the base independently of both hands.

        The panels use the last displayed camera transform, matching their USD
        geometry. The caller supplies this tick's tracked eye ray, independently
        of the visualization's 50 Hz snapshot and optional head-forward fallback.
        Motion uses live root pose and velocity; neither grip state nor a held
        box gates it. Normal balance/contact/arm guards remain downstream.
        """
        inhibited = self._gaze_controller_override_enabled and self._hybrid_locomotion.selection.source != "gaze"
        tracker = self._eye_gaze_tracker
        target = None
        if ray is not None:
            target = self._gaze_controls.hit_test(*ray)
            if target is not None:
                visible_target = self._gaze_controls.hit_test(
                    *ray, max_distance=tracker.control_occlusion_distance(*ray)
                )
                # An occluded button is not a verified look-away. Otherwise a
                # box passing over a held button would silently rearm it.
                target = visible_target if visible_target is not None else "occluded"
        base = self._get_g1_base_pose_for_arms()
        pose = (float(base[0][0]), float(base[0][1]), float(base[1])) if base is not None else None
        linear_speed = yaw_speed = 0.0
        if not self._gaze_locomotion.config.preview:
            linear, angular = self.g1.robot.get_velocities()
            linear = tuple(float(value) for value in self._first_pose_value(linear))
            angular = tuple(float(value) for value in self._first_pose_value(angular))
            if len(linear) != 3 or len(angular) != 3:
                raise ValueError("Invalid gaze walking velocity dimensions")
            linear_speed, yaw_speed = math.hypot(linear[0], linear[1]), abs(angular[2])
        # Distinguish a stopped XR session from an unavailable robot or a stick taking control.
        ready = (
            not inhibited and self._physics_ready and not self._timeline_stopped
            and self._articulation_health_fault is None
        )
        previous = self._gaze_locomotion.command  # The previous active target can differ from historical last_action.
        command = self._gaze_locomotion.update(
            target=target,
            eye_valid=self._gaze_eye_valid,
            now_s=time.perf_counter(),
            dt=dt,
            pose=pose,
            linear_speed_m_s=linear_speed,
            yaw_speed_rad_s=yaw_speed,
            ready=ready and tracker is not None,
            # Never query a stale XR handle during physics teardown or controller takeover.
            xr_ready=ready and tracker is not None and tracker.control_session_ready(),
        )
        if inhibited:
            # Update selection/readiness once, but let the owning input publish
            # buffers and HUD once. Re-zeroing the filter here on every stick tick
            # would prevent acceleration; publishing both states would flicker.
            if command.state == "fault":
                self._articulation_health_fault = f"gaze walking: {command.detail}"
                self._pause_faulted_articulation()
            return
        self._keyboard_command[:] = 0.0
        self._locomotion_brake = False
        for axis, value in enumerate(command.velocity):
            self._controller_command[axis] = value
        smooth_release = (
            self._gaze_locomotion.config.control_mode == "hold"
            and not self._gaze_locomotion.config.preview
            and not command.stop_immediately
        )
        if not any(command.velocity) and not smooth_release:
            # Ordinary hold release uses the existing fast release filter.
            # Tracking/session failures, faults and preview
            # clear the filter immediately. Standing still retains balance control.
            self._base_command[:] = 0.0
        elif (
            self._gaze_locomotion.config.pivot_turns
            and self._gaze_locomotion.config.control_mode == "hold"
            and previous.state == command.state == "active"
            and command.activated_action is not None
        ):
            # Gaze can jump straight between arrows. Clear only a departing axis on that single callback.
            # A turn-to-turn or walk-to-walk reversal still gets the normal brake-through-zero response.
            turning = command.activated_action in ("turn_left", "turn_right")
            was_turning = previous.target in ("turn_left", "turn_right")
            if turning and not was_turning:
                self._base_command[0] = 0.0  # Start the yaw ramp without residual forward/back drive.
            elif was_turning and not turning:
                self._base_command[2] = 0.0  # The new heading controller owns yaw from this tick onward.
        self._navigation_scene.hide()
        self._gaze_controls.update(command, eye_valid=self._gaze_eye_valid)
        if command.activated_action is not None:
            carb.log_info(f"Gaze walking: {command.detail} (selection {command.activation_count})")
        if command.state == "fault":
            self._articulation_health_fault = f"gaze walking: {command.detail}"
            self._pause_faulted_articulation()

    def gaze_locomotion_status(self) -> dict:
        """Report the active body command and this tick's gaze ray availability.

        Facial gestures use a separate tracking stream. While FACE owns motion,
        its progress, history and heading accompany its velocity. The gaze HUD,
        dwell setting and hybrid selector retain their own diagnostics.
        """
        face_enabled = self._facial_input is not None and self._facial_input.enabled
        controller = self._facial_input.controller if face_enabled else self._gaze_locomotion
        command = controller.command
        config = controller.config
        status = {
            "enabled": self._gaze_walking_enabled,
            "preview": config.preview,
            "control_mode": config.control_mode,
            "eye_valid": self._gaze_eye_valid,
            "state": command.state,
            "target": command.target,
            "progress": command.progress,
            "last_action": command.last_action,
            "activation_count": command.activation_count,
            "requested_velocity": command.velocity,
            "stop_immediately": command.stop_immediately,
            "detail": command.detail,
            "last_stop": controller.stop_diagnostics,
            "heading": controller.heading_status,
            "stop_feedback_enabled": self._walking_stop_feedback_enabled,
            "stop_feedback": self._walking_stop_regulator.status,
            "last_motion_fault": deepcopy(getattr(self, "_last_walking_fault_snapshot", None)),
            "dwell_s": self._gaze_locomotion.config.dwell_s,
            "hud_distance_m": self._gaze_hud_distance_m,
            "forward_speed": config.forward_speed,
            "backward_speed": config.backward_speed,
            "yaw_speed": config.yaw_speed,
            "distance_m": config.distance_m,
            "turn_degrees": config.turn_degrees,
            "back_enabled": config.backward_speed > 0.0,
            "robot_locomotion": self._g1_locomotion,
            "fault": self._articulation_health_fault,
        }
        if self._gaze_controller_override_enabled:
            selection = self._hybrid_locomotion.selection
            status["hybrid"] = {
                "source": selection.source,
                "detail": selection.detail,
                "reset_gaze": selection.reset_gaze,
                "stop_immediately": selection.stop_immediately,
            }
            status["controller_requested_velocity"] = self._hybrid_controller_velocity
            status["gaze_requested_velocity"] = self._gaze_locomotion.command.velocity
            if not face_enabled:
                if self._hybrid_display_status is not None:
                    status.update(self._hybrid_display_status)
                status["requested_velocity"] = (
                    tuple(float(value) for value in self._controller_command)
                    if self._controller_command is not None
                    else (0.0, 0.0, 0.0)
                )
        else:
            status["hybrid"] = None
        if face_enabled:
            status["source"] = "face"
        return status

    def set_facial_locomotion_enabled(self, enabled: bool) -> dict:
        """Explicitly enable or disable facial body input in the facial launcher profile.

        The headset's FACE ON/OFF gaze switch calls the same ownership change.
        Enabling requires a fresh neutral face before any expression can move.
        """
        if self._facial_input is None:
            raise RuntimeError("Launch with tools/launch_facial_walking.bat to use facial controls")
        return self._facial_input.set_enabled(enabled)

    def facial_locomotion_status(self) -> dict:
        """Report face recognition and local transport health without changing control state."""
        if self._facial_input is None:
            return {"available": False, "enabled": False}
        return self._facial_input.status()

    def start_facial_eye_calibration(self) -> dict:
        """Start all five eye-calibration steps after an explicit operator request."""
        if self._facial_input is None:
            raise RuntimeError("Launch with tools/launch_facial_walking.bat to calibrate facial controls")
        return self._facial_input.start_calibration()

    def cancel_facial_eye_calibration(self) -> dict:
        """Cancel the guided sequence and leave body commands stopped."""
        if self._facial_input is None:
            raise RuntimeError("Facial controls are not available in this launch profile")
        return self._facial_input.cancel_calibration()

    def _update_controller_command(self, dt: float) -> None:
        """Poll XR actions and recording inputs, optionally allowing locomotion.

        Stationary mode still handles drop/recenter/camera buttons and updates the
        HMD recording clock, but suppresses every base command. Arm and finger input
        is read independently by the teleoperation methods later in the same tick.
        """
        if self._controller_command is None:
            return

        # Cleared before the inputs are polled; any of them may raise it this step.
        self._locomotion_brake = self._keyboard_brake
        if self._gaze_walking_enabled:
            self._update_headset_gait_command(dt)  # Record head motion without using it as intent.
            try:
                # Use one fresh eye pose for every control tested during this tick.
                # A missing pose also applies to all buttons until the next tick.
                tracker = self._eye_gaze_tracker
                ray = tracker.read_control_ray() if tracker is not None else None
                self._gaze_eye_valid = ray is not None
                if self._facial_input is not None and self._facial_input.update(dt, ray):
                    return
                if self._gaze_controller_override_enabled:
                    self._update_hybrid_locomotion(dt, ray)
                else:
                    self._update_gaze_locomotion(dt, ray)
            except Exception as error:
                self._articulation_health_fault = f"gaze walking input failed: {error}"
                self._log_physics_step_error("gaze walking input", error)
                try:
                    self._reset_gesture_locomotion(reason="input_fault")
                except Exception as reset_error:
                    self._log_physics_step_error("gaze fault reset", reset_error)
                self._pause_faulted_articulation()
            return
        if self._controller_walking_enabled:
            self._update_headset_gait_command(dt)  # Preserve the recording clock, never its walking intent.
            self._update_joystick_locomotion()
            return
        xr_forward, xr_yaw = self._read_xr_controller_axes()
        headset_gait_forward = self._update_headset_gait_command(dt)
        if self._gesture_locomotion_enabled:
            try:
                self._update_gesture_locomotion()
            except Exception as error:
                self._reset_gesture_locomotion(reason="input_fault")
                self._controller_command[:] = 0.0
                self._keyboard_command[:] = 0.0
                self._base_command[:] = 0.0
                self._articulation_health_fault = f"walking gesture input failed: {error}"
                self._log_physics_step_error("walking gesture input", error)
                self._pause_faulted_articulation()
            return
        if self._g1_locomotion == "stationary":
            self._controller_command[:] = 0.0
            self._latest_stick_lateral = 0.0
            return
        gamepad_forward, gamepad_yaw = self._read_gamepad_controller_axes()

        forward = xr_forward if abs(xr_forward) > abs(gamepad_forward) else gamepad_forward
        if self._headset_gait_enabled:
            forward = max(forward, headset_gait_forward)
        yaw = xr_yaw if abs(xr_yaw) > abs(gamepad_yaw) else gamepad_yaw

        if self._locomotion_brake:
            # Brake stops TRANSLATION, not rotation. It used to zero the yaw too, which
            # made the most natural way to line up on a package -- hold the stick back to
            # stay put, turn to face it -- do nothing at all. Turning in place is safe now
            # that a yaw-only command holds station (see g1.TURN_HOLD_ENABLED).
            forward = 0.0
        # This branch belongs to legacy/avatar input. Physical pointing and
        # controller profiles return above and apply their own command limits.
        # Keep the separately configured forward and reverse speed caps.
        speed = self._max_forward_speed if forward >= 0.0 else self._max_backward_speed
        self._controller_command[0] = speed * forward
        # Convert normalized lateral input to body-frame speed in m/s.
        self._controller_command[1] = self._max_lateral_speed * float(getattr(self, "_latest_stick_lateral", 0.0))
        self._controller_command[2] = self._max_yaw_speed * yaw

    def _sub_keyboard_event(self, event: object, *args: object, **kwargs: object) -> bool:
        """Handle keyboard input for robot control.

        Args:
            event: The keyboard event.
            *args: Additional positional arguments.
            **kwargs: Additional keyword arguments.

        Returns:
            bool: True to indicate the event was handled.
        """
        torch = import_module("torch")
        key = self._keyboard_event_key(event)
        if key == "C" and event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self.request_webcam_calibration()
            return True
        if key == "B" and event.type == carb.input.KeyboardEventType.KEY_PRESS:
            # Bare-hand operators have no controller B button. Handle heading
            # recenter before modes that intentionally disable keyboard walking.
            self._request_xr_recenter()
            return True
        if self._keyboard_command is None:
            return True
        if self._gesture_locomotion_enabled or self._gaze_walking_enabled:
            self._keyboard_command[:] = 0.0
            self._pressed_keys.clear()
            self._keyboard_brake = False
            return True
        if self._g1_locomotion == "stationary":
            self._keyboard_command[:] = 0.0
            self._pressed_keys.clear()
            self._keyboard_brake = False
            return True
        if key is None:
            return True
        # Rebuild from the pressed-key set. Increment/decrement accounting can leave a
        # nonzero command after repeated presses or an unmatched release event.
        if event.type == carb.input.KeyboardEventType.KEY_PRESS:
            self._pressed_keys.add(key)
        elif event.type == carb.input.KeyboardEventType.KEY_RELEASE:
            self._pressed_keys.discard(key)
        else:
            return True  # key repeat must not release the brake
        self._keyboard_brake = bool(self._pressed_keys.intersection({"DOWN", "NUMPAD_2"}))
        values = [0.0, 0.0, 0.0]
        for pressed in self._pressed_keys:
            for axis, value in enumerate(self._input_keyboard_mapping.get(pressed, (0.0, 0.0, 0.0))):
                values[axis] += value
        self._keyboard_command[:] = torch.tensor(values, device=self._keyboard_command.device)
        return True

    @staticmethod
    def _keyboard_event_key(event: object) -> str | None:
        """Return the key name for a keyboard event, whatever type carb hands us.

        ``event.input`` is documented as a ``carb.input.KeyboardInput`` enum, but in this
        Kit build it arrives as a plain string, so ``event.input.name`` raised
        ``AttributeError: 'str' object has no attribute 'name'`` on EVERY keypress. The
        handler died before it did anything, which killed the whole keyboard control path
        silently -- the traceback goes to the log, not the screen, and the VR controls kept
        working, so nothing pointed at it. Accept both shapes.
        """
        key = getattr(event, "input", None)
        if key is None:
            return None
        return str(getattr(key, "name", key))

    def _unsubscribe_keyboard(self):
        """Unsubscribe from keyboard events if currently subscribed."""
        if self._sub_keyboard is not None:
            self._input.unsubscribe_to_keyboard_events(self._keyboard, self._sub_keyboard)
            self._sub_keyboard = None

    def physics_cleanup(self):
        """Release example-owned resources when the host tears down physics.

        Clear can also invoke equivalent cleanup. Subscription removal, session
        finalization, and setting restoration therefore tolerate repeated calls.
        """
        if getattr(self, "_delivery_challenge", None) is not None:
            self._delivery_challenge.close()
        if self._facial_input is not None:
            self._facial_input.close()
        self._restore_controller_xr_tools()
        self._restore_robot_head_xr_orientation()
        self._timeline_navigation_sub = None
        self._timeline_stopped = True
        self._navigation_scene.cleanup()
        self._gaze_controls.cleanup()
        self._head_camera_update_sub = None
        self._reset_teleoperation_state()
        self._operator_head_visual.clear()
        # Deregister physics callback
        if self._physics_callback_id is not None:
            try:
                SimulationManager.deregister_callback(self._physics_callback_id)
            except Exception as e:
                carb.log_warn(f"Could not deregister callback {self._physics_callback_id}: {e}")
            self._physics_callback_id = None

        self._event_timer_callback = None
        self._unsubscribe_keyboard()
        # Flush the recorded session even when the example is closed without a scene
        # clear (setup_post_clear also saves; the call is idempotent, so both are safe).
        self._save_behavioral_data()
        if self._eye_gaze_tracker is not None:
            self._eye_gaze_tracker.cleanup()
            self._eye_gaze_tracker = None
        self.g1 = None
        self._physics_ready = False
        self._head_camera_transform_op = None  # handles die with the stage; never reuse them
        self._head_camera_mount_body_path = None
        self._head_camera_mount_local = None
        self._xr_anchor_op = None
        self._restore_physics_simulation_state()

    def _restore_physics_simulation_state(self) -> None:
        """Restore the device, Fabric, and exact USD outputs once per loaded scene."""
        if (
            self._prev_physics_sim_device is None
            and self._prev_fabric_enabled is None
            and self._prev_physics_usd_settings is None
        ):
            return
        restore_physics_simulation_state(self._prev_physics_sim_device, self._prev_fabric_enabled)
        self._prev_physics_sim_device = None
        self._prev_fabric_enabled = None
        if self._prev_physics_usd_settings is not None:
            import carb.settings

            # Restore after the shared helper: changing Fabric there writes all
            # four flags again. A failed setting remains available for the next
            # cleanup attempt without repeating device/Fabric changes.
            settings = carb.settings.get_settings()
            remaining = {}
            for path, value in self._prev_physics_usd_settings.items():
                try:
                    if value is None:
                        settings.destroy_item(path)
                    else:
                        settings.set_bool(path, value)
                except Exception as error:
                    remaining[path] = value
                    carb.log_warn(f"HumanoidExample: could not restore {path}: {error}")
            self._prev_physics_usd_settings = remaining or None
