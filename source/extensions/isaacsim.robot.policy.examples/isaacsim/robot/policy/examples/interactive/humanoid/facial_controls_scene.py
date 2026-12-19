# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Display the stereo facial switch, eye diagnostics, and guided calibration controls."""

from __future__ import annotations

import math
import os  # Read the guided preview opt-in once when constructing the scene.

from isaacsim.robot.policy.examples.interactive.humanoid.gaze_controls_scene import (
    GazeControlsScene,
)
from pxr import Gf, Sdf, Usd, UsdGeom


class FacialControlsScene(GazeControlsScene):
    """Show gaze movement buttons only while the separate facial switch is off.

    The switch sits beneath the right-hand movement buttons. The eye readout uses
    an independent depth, with its calibration control to the left of the bars.
    Geometry is created once. Runtime updates only change preauthored materials,
    transforms, visibility, and progress rings. Hidden movement groups also move
    behind the camera, following the existing headset HUD masking strategy.
    """

    FACE_CENTER = (0.55, -0.49)
    FACE_HALF_HEIGHT = 0.085
    # Keep calibration left of the reading panel and between the nearer gaze
    # buttons, so watching the eye bars cannot start or cancel a calibration.
    CALIBRATION_CENTER = (-0.53, 0.0)
    CALIBRATION_HALF_WIDTH = 0.15
    CALIBRATION_HALF_HEIGHT = 0.065
    EYE_BAR_LEFT = -0.04
    EYE_BAR_WIDTH = 0.36
    EYE_ROWS = {
        "EyesClosedL": ("LEFT CLOSE", 0.39),
        "EyesClosedR": ("RIGHT CLOSE", 0.31),
        "LidTightenerL": ("LEFT SQUINT", 0.23),
        "LidTightenerR": ("RIGHT SQUINT", 0.15),
    }
    _EYE_GESTURES = {
        "neutral": "NEUTRAL",
        "left_wink": "LEFT WINK",
        "right_wink": "RIGHT WINK",
        "blink": "BLINK",
        "squint_signal": "SQUINT UNCONFIRMED",
        "partial_squint": "PARTIAL SQUINT",
        "squint": "SQUINT CONFIRMED",
        "ambiguous": "UNCLEAR",
        "tracking": "NO EYE DATA",
        "forward_disabled": "FWD DISABLED",
        "calibration": "CALIBRATION RUNNING",
    }
    _EYE_BLOCKERS = {
        "none": "SIGNAL READY",
        "tracking": "CHECK FACE TRACKING",
        "eye_feed": "WAITING FOR STEAM LINK EYE DATA",
        "eye_confidence": "LOW EYE TRACKING CONFIDENCE",
        "neutral": "OPEN EYES AND RELAX",
        "left_eye": "LEFT ABOVE WINK LIMIT",
        "right_eye": "OPEN RIGHT EYE MORE",
        "squint_strength": "GENTLY NARROW BOTH EYES",
        "left_squint_strength": "LEFT SQUINT BELOW GOLD",
        "right_squint_strength": "RIGHT SQUINT BELOW GOLD",
        "eye_closure": "OPEN BOTH EYES MORE",
        "asymmetry": "SQUINT BOTH EVENLY",
        "release_lids": "RELAX EYELIDS FIRST",
        "confirming": "HOLD THROUGH CONFIRMATION",
        "retry_relax": "RELAX BOTH EYES",  # Return to neutral before making another attempt.
        "retry_now": "REPEAT YOUR GESTURE",  # Let the wearer choose the intended action.
        "retry_accepted": "NEW GESTURE DETECTED",  # Recognition alone cannot establish intention.
        "retry_timeout": "RETRY TIMED OUT",  # The previous attempt can no longer complete.
        "retry_cancelled": "RETRY CANCELLED",  # Clarify why a previous prompt disappeared.
        "retry_check_turn": "CHECK TURN DIRECTION",  # A weakening turn is still active in the preview.
        "session": "CONNECT HEADSET",
        "disabled": "FACE CONTROL OFF",
        "brake": "MOVEMENT BRAKED",
        "fault": "RESET SIMULATION FAULT",
        "calibration": "CALIBRATING EYES",
        "audio": "CHECK HEADSET AUDIO",
        "baseline_shift": "RELAXED BASELINE CHANGED",
        "overlap": "SIGNALS OVERLAP",
        "wink_overlap": "KEEP OTHER EYE OPEN",
        "blink_overlap": "KEEP SQUINT PARTLY OPEN",
        "blink_samples": "BLINK BOTH EYES NORMALLY",
        "blink_interruptions": "HOLD STEADY BETWEEN BLINKS",
        "squint_overlap": "SQUINT BOTH EYES EVENLY",
        "profile": "REPEAT CALIBRATION",
        "insufficient_samples": "REPEAT WITH STEADY TRACKING",
        "samples": "REPEAT WITH STEADY TRACKING",
        "timing": "REPEAT WITH STEADY TIMING",
        "session_lost": "CONNECT HEADSET AND RETRY",
        "invalid_range": "REPEAT CLEAR EXPRESSIONS",
        "save_failed": "PROFILE SAVE FAILED",
        "cancelled": "CALIBRATION CANCELLED",
        "control_reset": "CONTROLS RESET",
        "timeline_pause": "SIMULATION PAUSED",
        "timeline_stop": "SIMULATION STOPPED",
        "scene_reset": "SCENE RESET",
        "scene_closed": "SCENE CLOSED",
        "recentered": "VIEW RECENTERED",
        "input_fault": "INPUT ERROR",
        "articulation_fault": "ROBOT CONTROL ERROR",
        "operator_cancelled": "CANCELLED BY OPERATOR",
        "gaze_cancelled": "CANCELLED BY GAZE",
        "failed": "REPEAT CALIBRATION",
    }
    _CALIBRATION_PHASES = {
        "ready": "SIGNAL STRENGTH",
        "neutral": "RELAX BOTH EYES",
        "blink": "BLINK NORMALLY",
        "left_wink": "HOLD LEFT WINK",
        "right_wink": "HOLD RIGHT WINK",
        "squint": "SMALL EASY SQUINT",
        "winks_ready": "WINKS READY",
        "done": "CALIBRATION COMPLETE",
        "failed": "REPEAT CALIBRATION",
        "failed_neutral": "CHECK RELAXED EYES",
        "failed_blink": "CHECK BLINK CAPTURE",
        "failed_left_wink": "CHECK LEFT WINK",
        "failed_right_wink": "CHECK RIGHT WINK",
        "failed_squint": "CHECK SQUINT CAPTURE",
        "cancelled": "CALIBRATION CANCELLED",
    }
    _STUDY_CUES = {
        "relax": "RELAX BOTH EYES",  # Arm from a neutral expression before each cue.
        "squint": "HOLD A SQUINT",  # A sustained effort is required for Forward.
        "wink_left": "HOLD LEFT WINK",  # Use the wearer's own left and right sides.
        "wink_right": "HOLD RIGHT WINK",  # Explicit direction avoids an ambiguous wink prompt.
        "blink": "BLINK ONCE",  # A single blink is distinct from the calibration sequence.
        "rest": "KEEP EYES OPEN",  # Observe unintended commands at rest.
        "release": "RELAX NOW",  # Mark the start of the release window.
        "interrupted": "RESTART FACE",  # Require an explicit restart after interruption.
        **{f"score_{n}": f"{n} OF 10 MATCHED" for n in range(11)},  # Predefine every ten-cue outcome.
        **{f"wrong_{n}": f"{n} UNEXPECTED" for n in range(11)},  # Separate wrong actions from misses.
    }
    # An urgent blocker must clear any ongoing instruction even while the receiver still reports valid eyes.
    _STUDY_INTERRUPTS = (
        "fault", "session", "brake", "disabled",  # Body control and XR session interruptions.
        "tracking", "eye_feed", "eye_confidence",  # Invalid or incomplete expression coverage.
        "calibration", "audio", "profile", "invalid_range", "save_failed",  # Active calibration issues.
    )
    _STATUS_DESCRIPTIONS = {
        **GazeControlsScene._STATUS_DESCRIPTIONS,
        "face_idle": ("FACE READY", "ready"),
        "face_neutral": ("RELAX FACE", "ready"),
        "face_confirm": ("HOLD FACE", "dwelling"),
        "face_unavailable": ("NO FACE DATA", "no_eye"),
        "blink_pause": ("OPEN EYES", "dwelling"),
        "face_pause_turn_left": ("OPEN R EYE", "dwelling"),
        "face_pause_turn_right": ("OPEN L EYE", "dwelling"),
        "face_confirm_turn_left": ("HOLD L WINK", "dwelling"),
        "face_confirm_turn_right": ("HOLD R WINK", "dwelling"),
        "face_confirm_forward": ("HOLD MOUTH", "dwelling"),
        "face_confirm_squint": ("HOLD SQUINT", "dwelling"),
        "face_confirm_back": ("HOLD PUCKER", "dwelling"),
        "face_confirm_strafe_left": ("HOLD L LIPS", "dwelling"),
        "face_confirm_strafe_right": ("HOLD R LIPS", "dwelling"),
    }
    _ACTION_LABELS = {
        **GazeControlsScene._ACTION_LABELS,
        "strafe_left": "STEP LEFT",
        "strafe_right": "STEP RIGHT",
    }

    def __init__(
        self,
        *,
        backwards_enabled: bool = True,
        preview: bool = True,
        root_path: str = "/World/G1_GazeControls",
        display_distance_m: float = 1.0,
        eye_display_distance_m: float = 1.8,
    ) -> None:
        """Place a fixed-size reading panel at an independently configured depth."""
        try:
            distance = float(eye_display_distance_m)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "Eye panel distance must be finite and between 0.35 and 2.0 meters"
            ) from error
        if (
            isinstance(eye_display_distance_m, bool)
            or not math.isfinite(distance)
            or not 0.35 <= distance <= 2.0
        ):
            raise ValueError(
                "Eye panel distance must be finite and between 0.35 and 2.0 meters"
            )
        self._eye_display_distance_m = distance
        super().__init__(
            backwards_enabled=backwards_enabled,
            preview=preview,
            root_path=root_path,
            display_distance_m=display_distance_m,
        )
        # Capture the launch setting once. A later environment change cannot switch a live walking scene into a study.
        self._study_preview = self.preview and os.environ.get("G1_FACE_STUDY_PREVIEW", "").strip() == "1"
        if self._study_preview and os.environ.get("G1_FACE_VERIFY_TURNS", "").strip() == "1":
            self._EYE_BLOCKERS = {**self._EYE_BLOCKERS, "turn_withheld": "TURN BLOCKED RELAX"}  # Bitmap letters.
            if os.environ.get("G1_FACE_FOLLOW_UP", "").strip() == "1":  # No extra meshes in normal preview.
                self._STUDY_CUES = {  # Only the three distinct positive prompts can recur.
                    **self._STUDY_CUES,  # Reuse identical prompts so the panel does not reveal their roles.
                    **{f"recovered_{n}": f"{n} RECOVERED" for n in range(4)},  # Successful retries only.
                    **{f"extra_wrong_{n}": f"{n} EXTRA WRONG" for n in range(4)},  # Include controls too.
                }

    @property
    def eye_display_distance_m(self) -> float:
        """Return the eye diagnostics and calibration button's camera-forward depth."""
        return self._eye_display_distance_m

    def create(self, stage: Usd.Stage) -> None:
        """Create gaze controls plus preauthored face on/off labels and dwell ring."""
        if self._stage is stage and self._is_created():
            return
        super().create(stage)
        self._face_display = None
        self._face_ring_count = 0
        x, y = self.FACE_CENTER
        self._backing_plate(
            self.root_path + "/FaceToggle", x, y, self.HALF_WIDTH, self.FACE_HALF_HEIGHT
        )
        for enabled, label in ((False, "FACE OFF"), (True, "FACE ON")):
            name = "face_on" if enabled else "face_off"
            self._materials[name] = self._make_material(
                name,
                (0.2, 1.0, 0.35) if enabled else (0.9, 0.95, 1.0),
                opacity=float(not enabled),
            )
            mesh = self._text(
                f"{self.root_path}/{name}", label, x, y + 0.022, 0.005, name
            )
            self._register_mask_transform(mesh, name)
        self._text(
            self.root_path + "/FaceToggleHint",
            "LOOK TO SWITCH",
            x,
            y - 0.023,
            0.0034,
            "text",
        )
        self._face_ring = self._mesh(
            self.root_path + "/FaceToggleProgress",
            self._ring_points(x, y, 0.092, 0.098),
            [],
            "dwelling",
        )
        self._create_eye_diagnostics()
        self._face_control_masks = []
        for path in (
            *self.BUTTON_CENTERS,
            "EyeDiagnostics/CalibrationButton",
            "EyeDiagnostics/Button",
            "EyeDiagnostics/ButtonProgress",
        ):
            # Keep both stereo eyes and gaze hit tests consistent across mode
            # changes. All mask attributes exist before the first switch.
            prim = stage.GetPrimAtPath(f"{self.root_path}/{path}")
            translation = UsdGeom.Xformable(prim).AddTranslateOp()
            translation.Set(Gf.Vec3d(0))
            visibility = UsdGeom.Imageable(prim).CreateVisibilityAttr(UsdGeom.Tokens.inherited)
            self._face_control_masks.append((translation, visibility))
        self.update_face_toggle(False, 0.0)

    def _create_eye_labels(
        self,
        group: str,
        labels: dict[str, str],
        x: float,
        y: float,
        pixel: float,
        initial: str,
    ) -> None:
        """Preauthor each state label with independent masks and a readable metadata value."""
        path = f"{self.root_path}/EyeDiagnostics/{group}"
        parent = UsdGeom.Xform.Define(self._stage, path)
        attribute = parent.GetPrim().CreateAttribute(
            "gazeControls:label", Sdf.ValueTypeNames.String, custom=True
        )
        attribute.Set(labels[initial])
        self._eye_label_attributes[group] = attribute
        self._eye_label_materials[group] = {}
        self._eye_labels[group] = labels
        for key, label in labels.items():
            material = f"eye_{group}_{key}"
            self._materials[material] = self._make_material(
                material, (0.9, 0.95, 1.0), opacity=float(key == initial)
            )
            mesh = self._text(f"{path}/option_{key}", label, x, y, pixel, material)
            self._register_mask_transform(mesh, material)
            self._eye_label_materials[group][key] = material
        self._eye_label_selection[group] = initial

    def _select_eye_label(self, group: str, key: str) -> None:
        """Switch preauthored text only when its selected state changes."""
        previous = self._eye_label_selection[group]
        if previous == key:
            return
        self._set_opacity(self._eye_label_materials[group][previous], False)
        self._set_opacity(self._eye_label_materials[group][key], True)
        self._eye_label_selection[group] = key
        self._eye_label_attributes[group].Set(self._eye_labels[group][key])

    def _create_eye_diagnostics(self) -> None:
        """Create nonphysical signal bars, threshold markers and calibration guidance once."""
        self._eye_bar_scales = {}
        self._eye_marker_translations = {}
        self._eye_label_attributes = {}
        self._eye_label_materials = {}
        self._eye_label_selection = {}
        self._eye_labels = {}
        self._eye_last_update_s = -math.inf
        self._eye_last_valid = None
        self._eye_last_calibration_state = None
        self._eye_last_calibration_required = None
        self._eye_last_face_enabled = None
        self._eye_blink_until_s = -math.inf
        self._calibration_ring_count = 0
        path = self.root_path + "/EyeDiagnostics"
        panel = UsdGeom.Xform.Define(self._stage, path)
        # Cancel the parent's layout scale in x/y so moving this fixed-size
        # reading panel farther away makes it occupy less of the view. Its z
        # scale controls depth independently, including the text-mask offsets.
        panel.AddScaleOp().Set(
            Gf.Vec3f(
                self.DEPTH / self.display_distance_m,
                self.DEPTH / self.display_distance_m,
                self.eye_display_distance_m / self.display_distance_m,
            )
        )
        for name, color in {
            "eye_bar": (0.2, 0.85, 0.92),
            "eye_track": (0.10, 0.16, 0.22),
            "eye_activation": (1.0, 0.8, 0.15),
            "eye_release": (0.25, 0.50, 1.0),
            "eye_opposite": (1.0, 0.35, 0.35),
        }.items():
            self._materials[name] = self._make_material(name, color)
        self._backing_plate(path + "/Panel", 0.0, 0.25, 0.35, 0.31)
        self._create_eye_labels(
            "Title",
            {"normal": "EYE SIGNALS", "eye_only": "EYES ONLY. LIPS OFF"},
            -0.12,
            0.525,
            0.0037,
            "normal",
        )
        self._create_eye_labels(
            "Profile",
            {
                "default": "DEFAULT",
                "calibrated": "CALIBRATED",
                "required": "CALIBRATE FWD",
            },
            0.22,
            0.525,
            0.003,
            "default",
        )
        self._normal_phase = "ready"  # Restore the latest calibration outcome on disarm, even without a new poll.
        phases = self._CALIBRATION_PHASES  # Leave ordinary and physical scenes unchanged.
        if self._study_preview:  # Author additional meshes only for the explicitly requested preview.
            phases = phases.copy()  # Never modify a different scene's calibration labels.
            phases.update({f"study_{cue}": text for cue, text in self._STUDY_CUES.items()})  # Avoid key collisions.
        self._create_eye_labels("Phase", phases, 0.0, 0.465, 0.0038, "ready")  # Reuse the original phase row.
        for name, (label, y) in self.EYE_ROWS.items():
            row_path = f"{path}/Bars/{name}"
            UsdGeom.Xform.Define(self._stage, row_path)
            self._text(row_path + "/Label", label, -0.205, y, 0.0034, "text")
            self._backing_plate(
                row_path + "/Track",
                self.EYE_BAR_LEFT + self.EYE_BAR_WIDTH / 2,
                y,
                self.EYE_BAR_WIDTH / 2,
                0.014,
                material="eye_track",
                depth_offset=0.001,
            )
            fill = self._mesh(
                row_path + "/Value",
                [
                    (0, -0.011, 0),
                    (self.EYE_BAR_WIDTH, -0.011, 0),
                    (self.EYE_BAR_WIDTH, 0.011, 0),
                    (0, 0.011, 0),
                ],
                [4],
                "eye_bar",
            )
            fill.AddTranslateOp().Set(
                Gf.Vec3d(self.EYE_BAR_LEFT, y, -self.DEPTH + 0.002)
            )
            scale = fill.AddScaleOp()
            scale.Set(Gf.Vec3f(0, 1, 1))
            self._eye_bar_scales[name] = scale
            for marker, material in (
                ("activation", "eye_activation"),
                ("release", "eye_release"),
                ("opposite_limit", "eye_opposite"),
            ):
                if marker == "opposite_limit" and not name.startswith("EyesClosed"):
                    continue
                mesh = self._mesh(
                    row_path + "/" + marker,
                    [
                        (-0.002, -0.019, 0),
                        (0.002, -0.019, 0),
                        (0.002, 0.019, 0),
                        (-0.002, 0.019, 0),
                    ],
                    [4],
                    material,
                )
                translation = mesh.AddTranslateOp()
                translation.Set(Gf.Vec3d(0, 0, self.DEPTH))
                self._eye_marker_translations[name, marker] = translation
        for index, label in enumerate(("0", "0.5", "1")):
            self._text(
                path + f"/Scale{index}",
                label,
                self.EYE_BAR_LEFT + index * self.EYE_BAR_WIDTH / 2,
                0.108,
                0.0028,
                "text",
            )
        for name, label, x, material in (
            ("Activation", "ON", -0.255, "eye_activation"),
            ("Release", "RELEASE", -0.07, "eye_release"),
            ("Opposite", "OTHER EYE", 0.19, "eye_opposite"),
        ):
            self._text(path + "/Legend" + name, label, x, 0.065, 0.0032, material)
        self._create_eye_labels(
            "Gesture", self._EYE_GESTURES, 0.0, 0.012, 0.0042, "tracking"
        )
        self._create_eye_labels(
            "Blocker", self._EYE_BLOCKERS, 0.0, -0.031, 0.0033, "tracking"
        )
        x, y = self.CALIBRATION_CENTER
        self._backing_plate(
            path + "/CalibrationButton",
            x,
            y,
            self.CALIBRATION_HALF_WIDTH,
            self.CALIBRATION_HALF_HEIGHT,
        )
        self._create_eye_labels(
            "Button",
            {"start": "CALIBRATE", "cancel": "CANCEL"},
            x,
            y,
            0.0038,
            "start",
        )
        ellipse = [
            (x + (a - x) * 2.0, y + (b - y) * 0.8, c)
            for a, b, c in self._ring_points(x, y, 0.066, 0.070)
        ]
        self._calibration_ring = self._mesh(
            path + "/ButtonProgress", ellipse, [], "dwelling"
        )
        self._create_eye_labels(
            "Capture",
            {"off": "", "preparing": "GET READY", "capturing": "FOLLOW CUE"},
            -0.07,
            -0.25,
            0.0036,
            "off",
        )
        self._create_eye_labels(
            "Seconds",
            {"off": "", **{str(n): f"{n} S" for n in range(61)}},
            0.20,
            -0.25,
            0.0036,
            "off",
        )
        progress = self._mesh(
            path + "/CalibrationProgress",
            [(0, -0.004, 0), (0.60, -0.004, 0), (0.60, 0.004, 0), (0, 0.004, 0)],
            [4],
            "eye_activation",
        )
        progress.AddTranslateOp().Set(Gf.Vec3d(-0.30, -0.285, -self.DEPTH + 0.002))
        self._calibration_progress_scale = progress.AddScaleOp()
        self._calibration_progress_scale.Set(Gf.Vec3f(0, 1, 1))

    @staticmethod
    def _eye_unit(value: object) -> float:
        """Clamp and quantize normalized display values without trusting malformed samples."""
        if (
            isinstance(value, bool)
            or not isinstance(value, (float, int))
            or not math.isfinite(value)
        ):
            return 0.0
        return round(max(0.0, min(1.0, value)), 2)

    def update_eye_diagnostics(
        self, diagnostics: dict, *, calibration: dict | None = None, now_s: float
    ) -> None:
        """Update normalized signal bars and preauthored guidance at a nominal ten times per second.

        Tracking loss, study cues and calibration-state changes update immediately. A brief
        blink remains labelled for 0.45 seconds so it can be read after reopening.
        The bars show normalized tracker weights. The confirmed squint label
        requires the controller to accept Forward in movement or preview mode.

        Args:
            diagnostics: Current tracker readings, thresholds, controller state and optional study cue.
            calibration: Guided phase and outcome for the headset. None selects
                the idle calibration display.
            now_s: Monotonic time used to throttle display updates and retain blink feedback.
        """
        if (
            not self._is_created()
            or not isinstance(diagnostics, dict)
            or not math.isfinite(now_s)
        ):
            return
        calibration = calibration if isinstance(calibration, dict) else {}
        valid = diagnostics.get("valid") is True
        calibration_required = diagnostics.get("calibration_required") is True
        face_enabled = self._face_display
        state = calibration.get("state", "idle")
        running = state == "running"
        # Keep the sensor coverage visible alongside wink and confirmation
        # feedback. Calibration uses its own eye snapshot in either mode.
        title = "eye_only" if valid and diagnostics.get("eye_only") is True and not running else "normal"
        gesture = diagnostics.get("gesture", "ambiguous") if valid else "tracking"
        # A stale lid-tightener baseline affects squint Forward. Wink and blink
        # feedback still comes from the independently measured eye closures.
        if running:
            gesture = "calibration"
        elif calibration_required and gesture in ("squint", "squint_signal", "partial_squint"):
            gesture = "forward_disabled"
        elif gesture == "squint" and not (
            diagnostics.get("action") == "forward"
            and diagnostics.get("state") in ("active", "preview")
        ):
            # A single above-threshold reading can reach the panel before the
            # movement controller has confirmed the gesture.
            gesture = "squint_signal"
        if gesture == "blink":
            self._eye_blink_until_s = now_s + 0.45
        elif gesture == "neutral" and now_s < self._eye_blink_until_s:
            gesture = "blink"
        previous = self._eye_label_selection["Blocker"]  # Clear stale retry instructions without display lag.
        leaving_retry = previous.startswith("retry_") and previous != diagnostics.get("blocker")
        cue = diagnostics.get("study_cue")  # The protocol owns timing and intent. This panel only renders the cue.
        study_phase = None  # Missing, invalid and unknown cues restore the normal phase immediately.
        if (
            self._study_preview and self.preview and face_enabled and valid  # Require armed, valid preview input.
            and diagnostics.get("preview", True) is True  # An explicit live mode always rules out a study cue.
            and not running and not calibration_required  # Calibration always owns the panel while active.
            and diagnostics.get("state") not in ("active", "stopping", "fault", "unavailable")  # No live motion.
            and diagnostics.get("blocker") not in self._STUDY_INTERRUPTS  # Keep emergency feedback unambiguous.
            and isinstance(cue, str) and cue in self._STUDY_CUES  # Never author arbitrary text on a tracking tick.
        ):
            study_phase = f"study_{cue}"  # Separate squint and blink instructions from calibration's versions.
        selected = self._eye_label_selection["Phase"]  # A changed or removed cue bypasses the bar refresh limit.
        prior_study = selected if selected.startswith("study_") else None
        if (
            valid == self._eye_last_valid
            and study_phase == prior_study  # Keep cue onset aligned to the protocol's observation window.
            and not leaving_retry  # Prioritize interruptions such as brake, fault and session loss.
            and title == self._eye_label_selection["Title"]
            and state == self._eye_last_calibration_state
            and calibration_required == self._eye_last_calibration_required
            and face_enabled == self._eye_last_face_enabled
            and 0 <= now_s - self._eye_last_update_s < 0.1
        ):
            return
        self._eye_last_update_s = now_s
        self._eye_last_valid = valid
        self._eye_last_calibration_state = state
        self._eye_last_calibration_required = calibration_required
        self._eye_last_face_enabled = face_enabled
        self._select_eye_label("Title", title)
        bars = diagnostics.get("bars", {})
        for name, (_, y) in self.EYE_ROWS.items():
            row = bars.get(name, {}) if isinstance(bars, dict) else {}
            row = row if isinstance(row, dict) else {}
            value = self._eye_unit(row.get("value", 0.0)) if valid else 0.0
            scale = Gf.Vec3f(value, 1, 1)
            if self._eye_bar_scales[name].Get() != scale:
                self._eye_bar_scales[name].Set(scale)
            for marker in ("activation", "release", "opposite_limit"):
                operation = self._eye_marker_translations.get((name, marker))
                if operation is None:
                    continue
                raw = row.get(marker)
                shown = (
                    isinstance(raw, (float, int))
                    and not isinstance(raw, bool)
                    and math.isfinite(raw)
                    and not (calibration_required and name in ("LidTightenerL", "LidTightenerR"))
                )
                position = (
                    Gf.Vec3d(
                        self.EYE_BAR_LEFT + self._eye_unit(raw) * self.EYE_BAR_WIDTH,
                        y,
                        -self.DEPTH + 0.006,
                    )
                    if shown
                    else Gf.Vec3d(0, 0, self.DEPTH)
                )
                if operation.Get() != position:
                    operation.Set(position)
        profile = "calibrated" if diagnostics.get("calibrated") is True else "default"
        if calibration_required:
            profile = "required"
        self._select_eye_label("Profile", profile)
        self._select_eye_label(
            "Gesture", gesture if gesture in self._EYE_GESTURES else "ambiguous"
        )
        blocker = diagnostics.get("blocker", "none")
        if not valid and blocker not in ("session", "fault", "eye_feed", "eye_confidence"):
            blocker = "tracking"
        if running:
            blocker = "audio" if calibration.get("audio_error") else "calibration"
        # Preserve the outcome in `Phase`, but show current recognition blockers
        # as soon as facial control is reenabled after a failed/cancelled run.
        elif state == "failed" and not face_enabled:
            issue = calibration.get("issue", "failed")
            blocker = (
                issue
                if isinstance(issue, str) and issue in self._EYE_BLOCKERS
                else "failed"
            )
        elif state == "cancelled" and not face_enabled:
            issue = calibration.get("issue", "cancelled")
            blocker = (
                issue
                if isinstance(issue, str) and issue in self._EYE_BLOCKERS
                else "cancelled"
            )
        self._select_eye_label(
            "Blocker", blocker if blocker in self._EYE_BLOCKERS else "failed"
        )
        phase = (
            calibration.get("phase", "ready")
            if running
            else {"complete": "done", "failed": "failed", "cancelled": "cancelled"}.get(
                state, "ready"
            )
        )
        if state == "failed":
            # Fitting happens after capture, so the final prompt may not be the
            # gesture that failed. Display the fitter's actual source phase.
            failed_phase = calibration.get("failure_phase") or calibration.get("phase")
            phase = (
                f"failed_{failed_phase}"
                if f"failed_{failed_phase}" in self._CALIBRATION_PHASES
                else "failed"
            )
            if calibration.get("winks_updated"):
                phase = "winks_ready"
        self._normal_phase = phase if phase in self._CALIBRATION_PHASES else "ready"  # Preserve terminal outcomes.
        self._select_eye_label("Phase", study_phase or self._normal_phase)  # Never replace Gesture or Blocker.
        self._select_eye_label(
            "Button",
            "cancel" if running else "start",
        )
        self._select_eye_label(
            "Capture",
            (
                ("preparing" if calibration.get("preparing") else "capturing")
                if running
                else "off"
            ),
        )
        remaining = calibration.get("time_remaining_s", 0)
        remaining = (
            int(max(0, min(60, remaining)))
            if isinstance(remaining, (float, int)) and math.isfinite(remaining)
            else 0
        )
        self._select_eye_label("Seconds", str(remaining) if running else "off")
        progress = self._eye_unit(calibration.get("progress", 0.0)) if running else 0.0
        scale = Gf.Vec3f(progress, 1, 1)
        if self._calibration_progress_scale.Get() != scale:
            self._calibration_progress_scale.Set(scale)
        self._set_calibration_dwell(0.0 if face_enabled else calibration.get("button_progress", 0.0))

    def _set_calibration_dwell(self, progress: float) -> None:
        """Show the current dwell ring on the calibration control."""
        count = int(self._eye_unit(progress) * self.RING_SEGMENTS)
        if count != self._calibration_ring_count:
            self._calibration_ring.GetFaceVertexCountsAttr().Set([4] * count)
            self._calibration_ring.GetFaceVertexIndicesAttr().Set(
                list(range(4 * count))
            )
            self._calibration_ring_count = count

    def hit_test(
        self, origin: object, direction: object, max_distance: float | None = None
    ) -> str | None:
        """Exclude hidden movement buttons while leaving the separate face toggle usable."""
        if getattr(self, "_face_display", False):
            return None
        return super().hit_test(origin, direction, max_distance)

    def cleanup(self) -> None:
        """Release diagnostic USD handles together with the owned gaze subtree."""
        super().cleanup()
        for name in (
            "_eye_bar_scales",
            "_eye_marker_translations",
            "_eye_label_attributes",
            "_eye_label_materials",
            "_eye_label_selection",
            "_eye_labels",
            "_face_control_masks",
        ):
            handles = getattr(self, name, None)
            if handles is not None:
                handles.clear()
        self._calibration_ring = None
        self._calibration_progress_scale = None

    def hit_test_face_toggle(
        self, origin: object, direction: object, max_distance: float | None = None
    ) -> bool:
        """Test the same displayed camera frame and occlusion rules as the gaze buttons."""
        return self._hit_test_panel(
            origin,
            direction,
            self.FACE_CENTER,
            self.HALF_WIDTH,
            self.FACE_HALF_HEIGHT,
            max_distance,
        )

    def hit_test_calibration(
        self, origin: object, direction: object, max_distance: float | None = None
    ) -> bool:
        """Select the rendered calibration button with the same world-distance occlusion bound."""
        if getattr(self, "_face_display", False):
            return False
        return self._hit_test_panel(
            origin,
            direction,
            self.CALIBRATION_CENTER,
            self.CALIBRATION_HALF_WIDTH,
            self.CALIBRATION_HALF_HEIGHT,
            max_distance,
            plane_scale=self.eye_display_distance_m / self.display_distance_m,
            layout_scale=self.DEPTH / self.display_distance_m,
        )

    def _hit_test_panel(
        self,
        origin: object,
        direction: object,
        center: tuple[float, float],
        half_width: float,
        half_height: float,
        max_distance: float | None,
        *,
        plane_scale: float = 1.0,
        layout_scale: float = 1.0,
    ) -> bool:
        """Intersect a rectangular control in the exact displayed HUD transform."""
        if self._camera_inverse is None or not self._is_created():
            return False
        try:
            if len(origin) != 3 or len(direction) != 3:
                return False
            origin, direction = Gf.Vec3d(*origin), Gf.Vec3d(*direction)
            if not all(math.isfinite(value) for value in (*origin, *direction)):
                return False
            length = direction.GetLength()
            if length <= 1e-9:
                return False
            if max_distance is not None and (
                not math.isfinite(max_distance) or max_distance <= 0
            ):
                return False
            local_origin = self._camera_inverse.Transform(origin)
            local_direction = self._camera_inverse.TransformDir(direction / length)
            if local_direction[2] >= -1e-9:
                return False
            distance = (-self.DEPTH * plane_scale - local_origin[2]) / local_direction[
                2
            ]
            if distance <= 0 or (max_distance is not None and distance >= max_distance):
                return False
            hit = local_origin + distance * local_direction
            return bool(
                abs(hit[0] - center[0] * layout_scale) <= half_width * layout_scale
                and abs(hit[1] - center[1] * layout_scale) <= half_height * layout_scale
            )
        except (TypeError, ValueError, RuntimeError):
            return False

    def update_face_toggle(self, enabled: bool, progress: float) -> None:
        """Display the actual mode and switch dwell progress without repeated stage edits."""
        if not self._is_created():
            return
        if self._face_display != enabled:
            self._set_opacity("face_on", enabled)
            self._set_opacity("face_off", not enabled)
            translation = Gf.Vec3d(0, 0, 2 * self.DEPTH if enabled else 0)
            token = UsdGeom.Tokens.invisible if enabled else UsdGeom.Tokens.inherited
            for transform, visibility in self._face_control_masks:
                if transform.Get() != translation:
                    transform.Set(translation)
                if visibility.Get() != token:
                    visibility.Set(token)
            self._face_display = enabled
            if enabled:
                self._set_calibration_dwell(0.0)
            elif self._eye_label_selection["Phase"].startswith("study_"):  # A reset can end polling immediately.
                self._select_eye_label("Phase", self._normal_phase)  # Remove the last instruction on that tick.
        count = (
            int(max(0.0, min(1.0, progress)) * self.RING_SEGMENTS)
            if math.isfinite(progress)
            else 0
        )
        if count != self._face_ring_count:
            self._face_ring.GetFaceVertexCountsAttr().Set([4] * count)
            self._face_ring.GetFaceVertexIndicesAttr().Set(list(range(4 * count)))
            self._face_ring_count = count

    def update_facial(self, command: object, *, forward_gesture: str = "jaw") -> None:
        """Show facial state independently of eye closure, which is itself a control."""
        state = {
            "idle": "face_idle",
            "awaiting_neutral": "face_neutral",
            "awaiting_release": "face_neutral",
            "confirming": "face_confirm",
            "unavailable": "face_unavailable",
        }.get(command.state, command.state)
        if command.state == "confirming" and command.target in self._ACTION_LABELS:
            state = f"face_confirm_{command.target}"
            if command.target == "forward" and forward_gesture == "squint":
                state = "face_confirm_squint"
        elif command.state == "blink_pause" and command.target in (
            "turn_left",
            "turn_right",
        ):
            state = f"face_pause_{command.target}"
        self.update(
            {
                "state": state,
                "target": command.target,
                "progress": command.progress,
                "last_action": command.last_action,
            },
            eye_valid=True,
        )
