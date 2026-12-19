# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check real USD facial-toggle geometry and stable headset feedback."""

from __future__ import annotations

import math
import os  # Isolate study opt-in from the environment launching the test runner.
import types
import unittest
from unittest.mock import patch  # Restore the launch setting after each scene is constructed.

from humanoid_test_support import load_source
from pxr import Gf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade

GAZE = load_source("interactive/humanoid/gaze_controls_scene.py")
FACE = load_source(
    "interactive/humanoid/facial_controls_scene.py",
    GazeControlsScene=GAZE.GazeControlsScene,
)


class TestFacialSceneControls(unittest.TestCase):
    """Verify facial feedback and mode masking without rebuilding gaze geometry."""

    def setUp(self) -> None:
        self.stage = Usd.Stage.CreateInMemory()
        with patch.dict(os.environ, {"G1_FACE_STUDY_PREVIEW": "0"}):  # Start with the ordinary preview geometry.
            self.scene = FACE.FacialControlsScene()
        self.scene.create(self.stage)
        self.scene.set_camera_pose(Gf.Matrix4d(1))
        self._notice_callbacks = []
        self.addCleanup(self.scene.cleanup)

    def ray(
        self,
        *,
        eye_x: float = 0.0,
        pose: Gf.Matrix4d | None = None,
        button: str | None = None,
    ) -> tuple:
        """Aim an eye at a displayed face toggle or ordinary gaze-button center."""
        pose = Gf.Matrix4d(1) if pose is None else pose
        x, y = (
            self.scene.FACE_CENTER
            if button is None
            else self.scene.BUTTON_CENTERS[button]
        )
        origin = pose.Transform(Gf.Vec3d(eye_x, 0, 0))
        target = pose.Transform(
            Gf.Vec3d(x, y, -self.scene.DEPTH)
            * (self.scene.display_distance_m / self.scene.DEPTH)
        )
        return origin, target - origin

    def is_drawn(self, suffix: str) -> bool:
        """Read the actual bound shader and preauthored text-mask transform."""
        prim = self.stage.GetPrimAtPath(f"{self.scene.root_path}/{suffix}")
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        shader = UsdShade.Shader(
            self.stage.GetPrimAtPath(f"{material.GetPath()}/Shader")
        )
        visible = (
            shader.GetInput("opacity").Get()
            >= shader.GetInput("opacityThreshold").Get()
        )
        operations = UsdGeom.Xformable(prim).GetOrderedXformOps()
        if operations:
            self.assertEqual(
                operations[0].Get(),
                Gf.Vec3d(0, 0, 0 if visible else 2 * self.scene.DEPTH),
            )
        return visible

    def status_label(self) -> str:
        """Read the visible status mesh and its text metadata together."""
        root = self.stage.GetPrimAtPath(f"{self.scene.root_path}/Status")
        visible = [
            prim.GetAttribute("gazeControls:label").Get()
            for prim in root.GetChildren()
            if prim.IsA(UsdGeom.Mesh) and self.is_drawn(f"Status/{prim.GetName()}")
        ]
        self.assertEqual(len(visible), 1)
        self.assertEqual(root.GetAttribute("gazeControls:label").Get(), visible[0])
        return visible[0]

    def command(
        self, state: str, action: str | None = None, progress: float = 0.0
    ) -> object:
        """Provide the public facial-command display fields without simulating physics."""
        return types.SimpleNamespace(
            state=state, target=action, last_action=action, progress=progress
        )

    def observe_changes(self) -> list:
        """Collect notices to detect unnecessary stage writes and topology changes."""
        changes = []

        def changed(notice, sender) -> None:
            changes.append(
                (
                    tuple(notice.GetResyncedPaths()),
                    tuple(notice.GetChangedInfoOnlyPaths()),
                )
            )

        # `Tf.Notice` keeps a weak callable reference. Retain the callback after
        # this helper returns so silence cannot masquerade as an idempotent HUD.
        self._notice_callbacks.append(changed)
        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, changed, self.stage)
        self.addCleanup(listener.Revoke)
        return changes

    def test_create_is_idempotent_and_preserves_selected_mode(self) -> None:
        self.scene.update_face_toggle(True, 0.5)
        self.scene.update_facial(self.command("active", "forward", 1.0))
        before = self.stage.GetRootLayer().ExportToString()
        changes = self.observe_changes()
        self.scene.create(self.stage)
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), before)
        self.assertEqual(changes, [])
        self.assertTrue(self.is_drawn("face_on"))
        self.assertFalse(self.is_drawn("face_off"))

    def test_forward_confirmation_names_selected_gesture_without_rebuilding(
        self,
    ) -> None:
        changes = self.observe_changes()
        command = self.command("confirming", "forward", 0.5)
        self.scene.update_facial(command, forward_gesture="squint")
        self.assertEqual(self.status_label(), "HOLD SQUINT")
        self.scene.update_facial(command, forward_gesture="jaw")
        self.assertEqual(self.status_label(), "HOLD MOUTH")
        self.assertFalse(any(resynced for resynced, _ in changes))

    def eye_diagnostics(self, **overrides) -> dict:
        """Provide distinct live signal and threshold values for all four displayed rows."""
        result = {
            "valid": True,
            "calibrated": False,
            "gesture": "right_wink",
            "blocker": "confirming",
            "bars": {
                "EyesClosedL": {
                    "value": 0.12,
                    "activation": 0.45,
                    "release": 0.35,
                    "opposite_limit": 0.15,
                },
                "EyesClosedR": {
                    "value": 0.62,
                    "activation": 0.30,
                    "release": 0.20,
                    "opposite_limit": 0.20,
                },
                "LidTightenerL": {"value": 0.42, "activation": 0.55, "release": 0.30},
                "LidTightenerR": {"value": 0.68, "activation": 0.60, "release": 0.25},
            },
        }
        result.update(overrides)
        return result

    def eye_label(self, group: str) -> str:
        """Read the label actually selected in the diagnostic panel."""
        parent = self.stage.GetPrimAtPath(
            f"{self.scene.root_path}/EyeDiagnostics/{group}"
        )
        label = parent.GetAttribute("gazeControls:label").Get()
        visible = [
            prim.GetAttribute("gazeControls:label").Get()
            for prim in parent.GetChildren()
            if prim.IsA(UsdGeom.Mesh)
            and self.is_drawn(f"EyeDiagnostics/{group}/{prim.GetName()}")
        ]
        self.assertEqual(visible, [label])
        return label

    def calibration_ray(self, pose: Gf.Matrix4d, eye_x: float = 0.0) -> tuple:
        """Aim a synthetic stereo eye at the current calibration button plane."""
        x, y = self.scene.CALIBRATION_CENTER
        origin = pose.Transform(Gf.Vec3d(eye_x, 0, 0))
        target = pose.Transform(Gf.Vec3d(x, y, -self.scene.eye_display_distance_m))
        return origin, target - origin

    def test_eye_bars_render_actual_values_and_all_calibrated_threshold_markers(
        self,
    ) -> None:
        diagnostics = self.eye_diagnostics(calibrated=True)
        self.scene.update_eye_diagnostics(diagnostics, now_s=1.0)
        self.assertEqual(self.eye_label("Profile"), "CALIBRATED")
        self.assertEqual(self.eye_label("Gesture"), "RIGHT WINK")
        self.assertEqual(self.eye_label("Blocker"), "HOLD THROUGH CONFIRMATION")
        cache = UsdGeom.XformCache()
        for name, (_, y) in self.scene.EYE_ROWS.items():
            row = diagnostics["bars"][name]
            prim = self.stage.GetPrimAtPath(
                f"{self.scene.root_path}/EyeDiagnostics/Bars/{name}/Value"
            )
            points = [
                cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(p))
                for p in UsdGeom.Mesh(prim).GetPointsAttr().Get()
            ]
            self.assertAlmostEqual(
                min(p[0] for p in points), self.scene.EYE_BAR_LEFT, places=6
            )
            self.assertAlmostEqual(
                max(p[0] for p in points),
                self.scene.EYE_BAR_LEFT + row["value"] * self.scene.EYE_BAR_WIDTH,
                places=6,
            )
            for marker, value in row.items():
                if marker == "value":
                    continue
                position = self.scene._eye_marker_translations[name, marker].Get()
                self.assertAlmostEqual(
                    position[0],
                    self.scene.EYE_BAR_LEFT + value * self.scene.EYE_BAR_WIDTH,
                )
                self.assertEqual(position[1], y)
                self.assertLess(position[2], 0)

    def test_eye_updates_throttle_but_tracking_loss_clears_bars_immediately(
        self,
    ) -> None:
        diagnostics = self.eye_diagnostics()
        self.scene.update_eye_diagnostics(diagnostics, now_s=1.0)
        changes = self.observe_changes()
        for step in range(1, 10):
            self.scene.update_eye_diagnostics(
                self.eye_diagnostics(gesture="left_wink"), now_s=1 + step * 0.01
            )
        self.assertEqual(changes, [])
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(valid=False), now_s=1.095
        )
        self.assertEqual(self.eye_label("Gesture"), "NO EYE DATA")
        self.assertEqual(self.eye_label("Blocker"), "CHECK FACE TRACKING")
        for scale in self.scene._eye_bar_scales.values():
            self.assertEqual(scale.Get()[0], 0)
        self.scene.update_eye_diagnostics(diagnostics, now_s=1.10)
        self.assertEqual(self.eye_label("Gesture"), "RIGHT WINK")
        self.assertGreater(self.scene._eye_bar_scales["EyesClosedR"].Get()[0], 0)
        self.assertTrue(all(not resynced for resynced, _ in changes))

    def create_study_panel(self, *, preview: bool = True) -> None:
        """Opt in before construction, with a separate USD root for checking geometry isolation."""
        with patch.dict(os.environ, {"G1_FACE_STUDY_PREVIEW": "1"}):  # Read the setting only during construction.
            self.scene = FACE.FacialControlsScene(preview=preview, root_path="/World/StudyPanel")
        self.scene.create(self.stage)  # Generate every allowed cue once on the same in-memory stage.
        self.addCleanup(self.scene.cleanup)  # Release this panel separately from the ordinary one.
        self.scene.set_camera_pose(Gf.Matrix4d(1))  # Give the visible-label checks a valid head pose.

    def test_study_cues_use_fixed_phase_meshes_and_change_immediately(self) -> None:
        """Read the selected USD mesh for every cue and score without waiting for the bar throttle."""
        self.create_study_panel()  # Enable the additional Phase options before arming.
        self.scene.update_face_toggle(True, 0.0)  # FACE must own the anchored preview.
        labels = {
            "relax": "RELAX BOTH EYES",  # The pre-cue period is distinct from the final release.
            "squint": "HOLD A SQUINT",  # Avoid the calibration prompt with the same input key.
            "wink_left": "HOLD LEFT WINK",
            "wink_right": "HOLD RIGHT WINK",
            "blink": "BLINK ONCE",  # The calibration blink instruction differs.
            "rest": "KEEP EYES OPEN",
            "release": "RELAX NOW",
            "interrupted": "RESTART FACE",
            **{f"score_{n}": f"{n} OF 10 MATCHED" for n in range(11)},  # Include zero and ten.
            **{f"wrong_{n}": f"{n} UNEXPECTED" for n in range(11)},  # Verify every possible error count.
        }
        changes = self.observe_changes()  # Begin after scene creation to detect any runtime geometry work.
        for index, (cue, text) in enumerate(labels.items()):
            diagnostics = self.eye_diagnostics(study_cue=cue)  # A requested cue can differ from the actual wink.
            self.scene.update_eye_diagnostics(diagnostics, now_s=1.0 + index * 0.001)  # Faster than the 10 Hz HUD.
            self.assertEqual(self.scene._eye_label_selection["Phase"], f"study_{cue}")  # Native validator key.
            self.assertEqual(self.eye_label("Phase"), text)  # Verify visibility, shader mask and text metadata.
        self.assertEqual(self.eye_label("Gesture"), "RIGHT WINK")  # Keep recognition feedback independent.
        self.assertEqual(self.eye_label("Blocker"), "HOLD THROUGH CONFIRMATION")  # Retain actionable guidance.
        self.scene.update_eye_diagnostics(self.eye_diagnostics(), now_s=1.04)  # Omission ends the protocol.
        self.assertEqual(self.eye_label("Phase"), "SIGNAL STRENGTH")  # Clear the last score without a lag.
        self.assertTrue(changes)  # Ensure USD notifications were delivered.
        self.assertFalse(any(resync for resync, _ in changes))  # Preauthored options never rebuild the stage.

    def test_optional_turn_withholding_uses_supported_bitmap_letters(self) -> None:
        """Exercise the opt-in label with the real mesh font and make sure other scenes do not inherit it."""
        self.assertNotIn("turn_withheld", self.scene._EYE_BLOCKERS)  # No additional mesh on the original panel.
        with patch.dict(os.environ, {"G1_FACE_VERIFY_TURNS": "1"}):  # Opt into the comparison at creation time.
            self.create_study_panel()  # Unsupported characters would fail during real text mesh creation.
        self.scene.update_face_toggle(True, 0.0)  # Enable the anchored display.
        blocked = self.eye_diagnostics(study_cue="squint", blocker="turn_withheld")  # Act on the competing cue.
        self.scene.update_eye_diagnostics(blocked, now_s=1.0)  # Keep cue and response separate.
        self.assertEqual(self.eye_label("Blocker"), "TURN BLOCKED RELAX")  # Tell the wearer to return to neutral.
        self.assertEqual(self.eye_label("Phase"), "HOLD A SQUINT")  # Keep the original instruction visible.
        self.assertNotIn("turn_withheld", FACE.FacialControlsScene._EYE_BLOCKERS)  # Instance-local labels only.

    def test_follow_up_meshes_are_bounded_and_specific_to_the_paired_scene(self) -> None:
        """Author only supported labels on the optional panel and never rebuild them in a tracking tick."""
        flags = {"G1_FACE_VERIFY_TURNS": "1", "G1_FACE_FOLLOW_UP": "1"}  # Both opt-ins at construction.
        with patch.dict(os.environ, flags):  # Leave global settings and ordinary preview unaffected.
            self.create_study_panel()  # Resolve all bitmap glyphs on an in-memory stage.
        self.scene.update_face_toggle(True, 0.0)  # Only an enabled preview may show these pages.
        changes = self.observe_changes()  # Start monitoring after mesh construction.
        for count in range(4):  # There are at most three distinct movement requests.
            for key, label in (("recovered", "RECOVERED"), ("extra_wrong", "EXTRA WRONG")):
                cue = f"{key}_{count}"  # Echo the live protocol's actual lookup key.
                self.scene.update_eye_diagnostics(self.eye_diagnostics(study_cue=cue), now_s=1.0 + count / 100)
                self.assertEqual(self.eye_label("Phase"), f"{count} {label}")  # Check selected USD geometry.
                self.assertNotIn(cue, FACE.FacialControlsScene._STUDY_CUES)  # Never mutate the common table.
        self.assertNotIn("recovered_4", self.scene._STUDY_CUES)  # No fabricated fourth retry.
        self.assertFalse(any(resync for resync, _ in changes))  # Merely switch the preauthored selections.

    def test_study_cues_require_opted_in_preview(self) -> None:
        """No study meshes or cue selection in ordinary preview or physical mode."""
        for physical in (False, True):  # Ordinary preview exists before the explicit live-mode opt-in.
            if physical:
                self.create_study_panel(preview=False)  # The environment flag alone cannot enable a physical scene.
            self.scene.update_face_toggle(True, 0.0)  # Exercise the strongest allowed input state.
            self.scene.update_eye_diagnostics(self.eye_diagnostics(study_cue="blink"), now_s=1.0)
            self.assertEqual(self.eye_label("Phase"), "SIGNAL STRENGTH")  # The unsolicited cue is ignored.
            self.assertEqual(self.scene._eye_labels["Phase"], self.scene._CALIBRATION_PHASES)  # No extra meshes.

    def test_study_cues_yield_to_calibration_faults_and_disarm(self) -> None:
        """Ensure a cue cannot mask an urgent warning or survive the loss of valid preview input."""
        self.create_study_panel()  # Start with the optional geometry present and FACE still off.
        cue = self.eye_diagnostics(study_cue="squint")  # Reuse the same requested instruction across interruptions.
        self.scene.update_eye_diagnostics(cue, now_s=1.0)  # A disarmed preview must never invite an action.
        self.assertEqual(self.eye_label("Phase"), "SIGNAL STRENGTH")
        self.scene.update_face_toggle(True, 0.0)  # Authorize a cue on the next valid update.
        for index, overrides in enumerate((
            {"valid": False}, {"calibration_required": True}, {"state": "active"}, {"state": "fault"},
            {"preview": False},  # Explicit movement diagnostics override the launch setting.
            {"blocker": "brake"}, {"blocker": "session"}, {"blocker": "fault"}, {"blocker": "eye_feed"},
            {"study_cue": "score_11"}, {"study_cue": "unknown"}, {"study_cue": []},  # Malformed input is ignored.
        )):
            now = 2.0 + index * 0.01  # Each transition occurs within a normal throttle interval.
            self.scene.update_eye_diagnostics(cue, now_s=now)  # Restore the cue before stressing the next gate.
            self.assertEqual(self.eye_label("Phase"), "HOLD A SQUINT")
            self.scene.update_eye_diagnostics({**cue, **overrides}, now_s=now + 0.001)  # Interrupt immediately.
            self.assertEqual(self.eye_label("Phase"), "SIGNAL STRENGTH", overrides)  # No stale instruction.
        running = {"state": "running", "phase": "squint"}  # The same key has a distinct calibration label.
        self.scene.update_eye_diagnostics(cue, calibration=running, now_s=3.0)
        self.assertEqual(self.eye_label("Phase"), "SMALL EASY SQUINT")  # Calibration owns the row.
        self.assertEqual(self.eye_label("Blocker"), "CALIBRATING EYES")  # Keep its guidance as well.
        self.scene.update_eye_diagnostics(cue, calibration={"state": "cancelled"}, now_s=3.01)
        self.assertEqual(self.eye_label("Phase"), "HOLD A SQUINT")  # A prior cancelled fit can still use a profile.
        self.scene.update_face_toggle(False, 0.0)  # Disarming can stop polling immediately.
        self.assertEqual(self.eye_label("Phase"), "CALIBRATION CANCELLED")  # Restore the outcome without a poll.

    def test_retry_labels_clear_immediately_for_brake_and_calibration(self) -> None:
        """Select each advisory label in the existing row and yield promptly to interruptions."""
        self.scene.update_face_toggle(True, 0.0)  # Display feedback while FACE owns the preview.
        for index, (key, text) in enumerate((
            ("retry_relax", "RELAX BOTH EYES"),  # Neutral must come first.
            ("retry_now", "REPEAT YOUR GESTURE"),  # No direction is inferred.
            ("retry_accepted", "NEW GESTURE DETECTED"),  # A detection cannot prove intent.
            ("retry_timeout", "RETRY TIMED OUT"),  # Distinguish expiration from cancellation.
            ("retry_cancelled", "RETRY CANCELLED"),  # End the current invitation.
            ("retry_check_turn", "CHECK TURN DIRECTION"),  # An existing hold has become ambiguous.
        )):
            self.scene.update_eye_diagnostics(self.eye_diagnostics(blocker=key), now_s=index + 1.0)
            self.assertEqual(self.eye_label("Blocker"), text)  # Verify the visible USD mesh and label agree.
        self.scene.update_eye_diagnostics(self.eye_diagnostics(blocker="brake"), now_s=5.01)  # Within the throttle.
        self.assertEqual(self.eye_label("Blocker"), "MOVEMENT BRAKED")  # Drop stale advice immediately.
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(blocker="retry_now"), calibration={"state": "running"}, now_s=5.02
        )
        self.assertEqual(self.eye_label("Blocker"), "CALIBRATING EYES")  # The calibration guide has priority.

    def test_invalid_eyes_show_feed_and_confidence_failures(self) -> None:
        for now, blocker, label in (
            (1.0, "eye_feed", "WAITING FOR STEAM LINK EYE DATA"),
            (1.5, "eye_confidence", "LOW EYE TRACKING CONFIDENCE"),
        ):
            with self.subTest(blocker=blocker):
                self.scene.update_eye_diagnostics(self.eye_diagnostics(valid=False, blocker=blocker), now_s=now)
                self.assertEqual(self.eye_label("Gesture"), "NO EYE DATA")
                self.assertEqual(self.eye_label("Blocker"), label)

    def test_eye_only_tracking_shows_lip_availability_alongside_gesture_feedback(self) -> None:
        tracked = self.eye_diagnostics(calibrated=True, gesture="right_wink", blocker="confirming")
        self.scene.update_eye_diagnostics(tracked, now_s=1.0)
        self.assertEqual(self.eye_label("Title"), "EYE SIGNALS")
        changes = self.observe_changes()
        partial = dict(tracked, eye_only=True)
        self.scene.update_eye_diagnostics(partial, now_s=1.01)
        self.assertEqual(self.eye_label("Title"), "EYES ONLY. LIPS OFF")
        self.assertEqual(self.eye_label("Gesture"), "RIGHT WINK")
        self.assertEqual(self.eye_label("Blocker"), "HOLD THROUGH CONFIRMATION")
        self.assertEqual(self.eye_label("Profile"), "CALIBRATED")
        self.scene.update_eye_diagnostics(dict(partial, blocker="fault"), now_s=1.2)
        self.assertEqual(self.eye_label("Blocker"), "RESET SIMULATION FAULT")
        self.assertEqual(self.eye_label("Title"), "EYES ONLY. LIPS OFF")
        self.assertTrue(all(not resynced for resynced, _ in changes))
        changes.clear()
        self.scene.update_eye_diagnostics(dict(partial, blocker="fault"), now_s=1.4)
        self.assertEqual(changes, [])

        self.scene.update_eye_diagnostics(tracked, now_s=1.41)
        self.assertEqual(self.eye_label("Title"), "EYE SIGNALS")
        self.scene.update_eye_diagnostics(partial, now_s=1.42)
        self.scene.update_eye_diagnostics(dict(partial, valid=False), now_s=1.43)
        self.assertEqual(self.eye_label("Title"), "EYE SIGNALS")
        self.assertEqual(self.eye_label("Gesture"), "NO EYE DATA")
        self.scene.update_eye_diagnostics(
            partial, calibration={"state": "running", "phase": "neutral"}, now_s=1.44
        )
        self.assertEqual(self.eye_label("Title"), "EYE SIGNALS")
        self.assertEqual(self.eye_label("Blocker"), "CALIBRATING EYES")

    def test_eye_blink_remains_readable_after_reopening_and_values_are_bounded(
        self,
    ) -> None:
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(gesture="blink"), now_s=1.0
        )
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(gesture="neutral"), now_s=1.2
        )
        self.assertEqual(self.eye_label("Gesture"), "BLINK")
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(gesture="neutral"), now_s=1.6
        )
        self.assertEqual(self.eye_label("Gesture"), "NEUTRAL")
        diagnostics = self.eye_diagnostics()
        for row, value in zip(diagnostics["bars"].values(), (math.nan, -1, 3, True)):
            row["value"] = value
            row["activation"] = math.inf
        self.scene.update_eye_diagnostics(diagnostics, now_s=2.0)
        self.assertEqual(
            [scale.Get()[0] for scale in self.scene._eye_bar_scales.values()],
            [0, 0, 1, 0],
        )
        for name in self.scene.EYE_ROWS:
            self.assertGreater(
                self.scene._eye_marker_translations[name, "activation"].Get()[2], 0
            )

    def test_calibration_button_uses_stereo_scaled_pose_and_world_occlusion(
        self,
    ) -> None:
        self.scene.cleanup()
        self.scene = FACE.FacialControlsScene(display_distance_m=0.45)
        self.scene.create(self.stage)
        pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 2, 3), 47))
        pose.SetTranslateOnly(Gf.Vec3d(4, -2, 1.8))
        self.scene.set_camera_pose(pose)
        for face_enabled in (False, True, False):
            self.scene.update_face_toggle(face_enabled, 0)
            for eye_x in (-0.032, 0, 0.032):
                origin, direction = self.calibration_ray(pose, eye_x)
                self.assertEqual(self.scene.hit_test_calibration(origin, direction), not face_enabled)
                self.assertFalse(
                    self.scene.hit_test_calibration(
                        origin, direction, max_distance=direction.GetLength() - 0.001
                    )
                )
                self.assertEqual(
                    self.scene.hit_test_calibration(
                        origin, direction, max_distance=direction.GetLength() + 0.001
                    ),
                    not face_enabled,
                )
                self.assertFalse(
                    self.scene.hit_test_calibration(origin, direction, max_distance=0.6)
                )
                self.assertFalse(self.scene.hit_test_face_toggle(origin, direction))
                self.assertIsNone(self.scene.hit_test(origin, direction))
            self.assertFalse(self.scene.hit_test_calibration(*self.ray(pose=pose)))
            for button in self.scene.BUTTON_CENTERS:
                self.assertFalse(
                    self.scene.hit_test_calibration(*self.ray(button=button, pose=pose))
                )
        self.assertFalse(self.scene.hit_test_calibration(None, (0, 0, -1)))
        self.assertFalse(self.scene.hit_test_calibration((0, 0, 0), (0, 0, 1)))
        self.assertFalse(
            self.scene.hit_test_calibration(
                *self.calibration_ray(pose), max_distance=math.nan
            )
        )

    def test_face_on_hides_calibration_only_and_off_restores_cancel(self) -> None:
        path = self.scene.root_path + "/EyeDiagnostics"
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(), calibration={"button_progress": 0.75}, now_s=1.0
        )
        self.assertGreater(self.scene._calibration_ring_count, 0)
        changes = self.observe_changes()
        for enabled in (True, False):
            self.scene.update_face_toggle(enabled, 0.0)
            for suffix in ("CalibrationButton", "Button/option_start", "Button/option_cancel", "ButtonProgress"):
                prim = self.stage.GetPrimAtPath(f"{path}/{suffix}")
                self.assertEqual(
                    UsdGeom.Imageable(prim).ComputeVisibility(),
                    UsdGeom.Tokens.invisible if enabled else UsdGeom.Tokens.inherited,
                )
            for suffix in ("Phase", "Bars/EyesClosedR", "Blocker", "CalibrationProgress"):
                prim = self.stage.GetPrimAtPath(f"{path}/{suffix}")
                self.assertEqual(UsdGeom.Imageable(prim).ComputeVisibility(), UsdGeom.Tokens.inherited)
            self.assertTrue(self.scene.hit_test_face_toggle(*self.ray()))
            if enabled:
                self.scene.update_eye_diagnostics(
                    self.eye_diagnostics(), calibration={"button_progress": 0.5}, now_s=1.2
                )
            self.assertEqual(self.scene._calibration_ring_count, 0)
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(), calibration={"state": "running", "phase": "blink"}, now_s=1.4
        )
        self.assertEqual(self.eye_label("Button"), "CANCEL")
        self.assertTrue(self.scene.hit_test_calibration(*self.calibration_ray(Gf.Matrix4d(1))))
        self.assertTrue(all(not resynced for resynced, _ in changes))
        self.scene.update_face_toggle(True, 0)
        self.scene.cleanup()
        self.assertFalse(self.scene.hit_test_calibration(*self.calibration_ray(Gf.Matrix4d(1))))
        self.scene.create(self.stage)
        self.scene.set_camera_pose(Gf.Matrix4d(1))
        self.assertEqual(self.eye_label("Button"), "CALIBRATE")
        self.assertTrue(self.scene.hit_test_calibration(*self.calibration_ray(Gf.Matrix4d(1))))

    def test_partial_squint_label_identifies_the_eye_below_activation(self) -> None:
        for index, (blocker, label) in enumerate((
            ("left_squint_strength", "LEFT SQUINT BELOW GOLD"),
            ("right_squint_strength", "RIGHT SQUINT BELOW GOLD"),
            ("squint_strength", "GENTLY NARROW BOTH EYES"),
        )):
            with self.subTest(blocker=blocker):
                self.scene.update_eye_diagnostics(
                    self.eye_diagnostics(gesture="partial_squint", blocker=blocker), now_s=index + 1.0
                )
                self.assertEqual(self.eye_label("Gesture"), "PARTIAL SQUINT")
                self.assertEqual(self.eye_label("Blocker"), label)

    def test_eye_depth_is_independent_and_farther_panel_is_angularly_smaller(
        self,
    ) -> None:
        pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 2, 3), 47))
        pose.SetTranslateOnly(Gf.Vec3d(4, -2, 1.8))
        angular_extents = []
        for depth in (0.8, 1.8):
            self.scene.cleanup()
            self.scene = FACE.FacialControlsScene(
                display_distance_m=0.45, eye_display_distance_m=depth
            )
            self.scene.create(self.stage)
            self.scene.set_camera_pose(pose)
            cache = UsdGeom.XformCache()
            eye_root = self.stage.GetPrimAtPath(
                self.scene.root_path + "/EyeDiagnostics"
            )
            eye_pose = cache.GetLocalToWorldTransform(eye_root)
            point = Gf.Vec3d(0.30, 0.40, -self.scene.DEPTH)
            camera_point = pose.GetInverse().Transform(eye_pose.Transform(point))
            self.assertAlmostEqual(camera_point[2], -depth)
            self.assertAlmostEqual(camera_point[0], 0.30)
            self.assertAlmostEqual(camera_point[1], 0.40)
            angular_extents.append(math.atan2(camera_point[0], -camera_point[2]))
            gaze_root = self.stage.GetPrimAtPath(self.scene.root_path)
            gaze_point = pose.GetInverse().Transform(
                cache.GetLocalToWorldTransform(gaze_root).Transform(point)
            )
            self.assertAlmostEqual(gaze_point[2], -0.45)
        self.assertLess(angular_extents[1], angular_extents[0])
        for eye_x in (-0.032, 0, 0.032):
            self.assertTrue(
                self.scene.hit_test_face_toggle(
                    *self.ray(pose=pose, eye_x=eye_x), max_distance=0.6
                )
            )
            for action in self.scene.BUTTON_CENTERS:
                self.assertEqual(
                    self.scene.hit_test(
                        *self.ray(pose=pose, eye_x=eye_x, button=action),
                        max_distance=0.6,
                    ),
                    action,
                )
        changes = self.observe_changes()
        self.scene.set_camera_pose(pose)
        self.scene.create(self.stage)
        self.assertEqual(changes, [])

    def test_far_calibration_button_edges_align_for_each_stereo_eye(self) -> None:
        pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 1, 0), 31))
        pose.SetTranslateOnly(Gf.Vec3d(2, 1, 1.7))
        self.scene.set_camera_pose(pose)
        x, y = self.scene.CALIBRATION_CENTER
        for eye_x in (-0.032, 0.032):
            origin = pose.Transform(Gf.Vec3d(eye_x, 0, 0))
            for axis, half_extent in (
                (0, self.scene.CALIBRATION_HALF_WIDTH),
                (1, self.scene.CALIBRATION_HALF_HEIGHT),
            ):
                for sign in (-1, 1):
                    for margin, expected in ((-0.001, True), (0.001, False)):
                        point = Gf.Vec3d(x, y, -self.scene.eye_display_distance_m)
                        point[axis] += sign * (half_extent + margin)
                        target = pose.Transform(point)
                        with self.subTest(
                            eye_x=eye_x, axis=axis, sign=sign, margin=margin
                        ):
                            self.assertEqual(
                                self.scene.hit_test_calibration(
                                    origin, (target - origin) * 7
                                ),
                                expected,
                            )

    def test_left_calibration_geometry_matches_hit_area_and_keeps_reading_panel_clear(
        self,
    ) -> None:
        pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 2, 3), 47))
        pose.SetTranslateOnly(Gf.Vec3d(4, -2, 1.8))
        self.scene.set_camera_pose(pose)
        cache = UsdGeom.XformCache()
        button = self.stage.GetPrimAtPath(
            self.scene.root_path + "/EyeDiagnostics/CalibrationButton"
        )
        points = [
            pose.GetInverse().Transform(
                cache.GetLocalToWorldTransform(button).Transform(Gf.Vec3d(point))
            )
            for point in UsdGeom.Mesh(button).GetPointsAttr().Get()
        ]
        center_x, center_y = self.scene.CALIBRATION_CENTER
        left = center_x - self.scene.CALIBRATION_HALF_WIDTH
        right = center_x + self.scene.CALIBRATION_HALF_WIDTH
        bottom = center_y - self.scene.CALIBRATION_HALF_HEIGHT
        top = center_y + self.scene.CALIBRATION_HALF_HEIGHT
        self.assertLess(right, -0.35)
        self.assertAlmostEqual(min(p[0] for p in points), left, places=6)
        self.assertAlmostEqual(max(p[0] for p in points), right, places=6)
        self.assertAlmostEqual(min(p[1] for p in points), bottom, places=6)
        self.assertAlmostEqual(max(p[1] for p in points), top, places=6)
        self.assertTrue(
            all(abs(p[2] + self.scene.eye_display_distance_m) < 1e-6 for p in points)
        )
        for suffix in (
            "Button/option_start",
            "Button/option_cancel",
            "ButtonProgress",
        ):
            prim = self.stage.GetPrimAtPath(
                self.scene.root_path + "/EyeDiagnostics/" + suffix
            )
            for point in UsdGeom.Mesh(prim).GetPointsAttr().Get():
                self.assertTrue(left <= point[0] <= right)
                self.assertTrue(bottom <= point[1] <= top)
        # Check the reading area, including the former centered button location.
        for eye_x in (-0.032, 0, 0.032):
            origin = pose.Transform(Gf.Vec3d(eye_x, 0, 0))
            for x in (-0.34, -0.205, self.scene.EYE_BAR_LEFT, 0, 0.32):
                for y in (-0.14, -0.031, 0.012, 0.15, 0.23, 0.31, 0.39, 0.465, 0.525):
                    target = pose.Transform(
                        Gf.Vec3d(x, y, -self.scene.eye_display_distance_m)
                    )
                    self.assertFalse(
                        self.scene.hit_test_calibration(origin, target - origin)
                    )

    def test_left_calibration_control_has_no_stereo_overlap_with_movement_buttons(
        self,
    ) -> None:
        self.scene.cleanup()
        self.scene = FACE.FacialControlsScene(display_distance_m=0.45)
        self.scene.create(self.stage)
        self.scene.set_camera_pose(Gf.Matrix4d(1))
        center_x, center_y = self.scene.CALIBRATION_CENTER
        for eye_x in (-0.032, 0, 0.032):
            origin = Gf.Vec3d(eye_x, 0, 0)
            for x_sign in (-1, 0, 1):
                for y_sign in (-1, 0, 1):
                    target = Gf.Vec3d(
                        center_x + x_sign * (self.scene.CALIBRATION_HALF_WIDTH - 0.001),
                        center_y
                        + y_sign * (self.scene.CALIBRATION_HALF_HEIGHT - 0.001),
                        -self.scene.eye_display_distance_m,
                    )
                    self.assertTrue(
                        self.scene.hit_test_calibration(origin, target - origin)
                    )
                    self.assertIsNone(self.scene.hit_test(origin, target - origin))
                    for x, y in self.scene.BUTTON_CENTERS.values():
                        target = (
                            Gf.Vec3d(
                                x + x_sign * (self.scene.HALF_WIDTH - 0.001),
                                y + y_sign * (self.scene.HALF_HEIGHT - 0.001),
                                -self.scene.DEPTH,
                            )
                            * self.scene.display_distance_m
                        )
                        self.assertFalse(
                            self.scene.hit_test_calibration(origin, target - origin)
                        )

    def test_eye_depth_rejects_invalid_values_and_accepts_supported_bounds(
        self,
    ) -> None:
        self.assertEqual(self.scene.eye_display_distance_m, 1.8)
        for value in (
            None,
            True,
            False,
            0,
            -1,
            0.349,
            2.001,
            math.nan,
            math.inf,
            "invalid",
        ):
            with self.subTest(value=value), self.assertRaises(ValueError):
                FACE.FacialControlsScene(eye_display_distance_m=value)
        for value in (0.35, 1.8, 2.0):
            with self.subTest(value=value):
                self.assertEqual(
                    FACE.FacialControlsScene(
                        eye_display_distance_m=value
                    ).eye_display_distance_m,
                    value,
                )

    def test_calibration_guidance_countdown_and_progress_preserve_authored_geometry(
        self,
    ) -> None:
        paths = tuple(str(prim.GetPath()) for prim in self.stage.Traverse())
        changes = self.observe_changes()
        calibration = {
            "state": "running",
            "phase": "right_wink",
            "preparing": True,
            "time_remaining_s": 5,
            "progress": 0.40,
            "button_progress": 0.5,
        }
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(), calibration=calibration, now_s=1.0
        )
        self.assertEqual(self.eye_label("Phase"), "HOLD RIGHT WINK")
        self.assertEqual(self.eye_label("Button"), "CANCEL")
        self.assertEqual(self.eye_label("Capture"), "GET READY")
        self.assertEqual(self.eye_label("Seconds"), "5 S")
        self.assertEqual(
            len(self.scene._calibration_ring.GetFaceVertexCountsAttr().Get()), 32
        )
        self.assertAlmostEqual(self.scene._calibration_progress_scale.Get()[0], 0.4)
        calibration.update(phase="squint", preparing=False, time_remaining_s=3)
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(), calibration=calibration, now_s=1.2
        )
        self.assertEqual(self.eye_label("Phase"), "SMALL EASY SQUINT")
        self.assertEqual(self.eye_label("Capture"), "FOLLOW CUE")
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(calibrated=True),
            calibration={"state": "complete"},
            now_s=1.21,
        )
        self.assertEqual(self.eye_label("Phase"), "CALIBRATION COMPLETE")
        self.assertEqual(self.eye_label("Button"), "CALIBRATE")
        self.assertEqual(self.eye_label("Seconds"), "")
        self.assertEqual(
            tuple(str(prim.GetPath()) for prim in self.stage.Traverse()), paths
        )
        self.assertTrue(all(not resynced for resynced, _ in changes))
        changes.clear()
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(calibrated=True),
            calibration={"state": "complete"},
            now_s=1.4,
        )
        self.assertEqual(changes, [])

    def test_calibration_audio_warning_clears_and_keeps_outcome_priority(self) -> None:
        calibration = {
            "state": "running",
            "phase": "squint",
            "audio_error": "No headset audio device",
        }
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(), calibration=calibration, now_s=1.0
        )
        self.assertEqual(self.eye_label("Blocker"), "CHECK HEADSET AUDIO")
        self.assertEqual(self.eye_label("Phase"), "SMALL EASY SQUINT")
        calibration["audio_error"] = None
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(), calibration=calibration, now_s=1.2
        )
        self.assertEqual(self.eye_label("Blocker"), "CALIBRATING EYES")
        calibration.update(
            state="failed", issue="overlap", audio_error="No headset audio device"
        )
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(), calibration=calibration, now_s=1.21
        )
        self.assertEqual(self.eye_label("Blocker"), "SIGNALS OVERLAP")
        calibration.update(state="cancelled", issue="operator_cancelled")
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(), calibration=calibration, now_s=1.22
        )
        self.assertEqual(self.eye_label("Blocker"), "CANCELLED BY OPERATOR")

    def test_calibration_failure_has_visible_reason_and_cleanup_releases_handles(
        self,
    ) -> None:
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(),
            calibration={"state": "failed", "issue": "overlap"},
            now_s=1,
        )
        self.assertEqual(self.eye_label("Blocker"), "SIGNALS OVERLAP")
        self.scene.cleanup()
        self.assertEqual(self.scene._eye_bar_scales, {})
        self.assertIsNone(self.scene._calibration_ring)
        self.assertFalse(self.scene.hit_test_calibration((0, 0, 0), (0, -0.14, -1)))
        self.scene.update_eye_diagnostics(self.eye_diagnostics(), now_s=2)
        self.scene.create(self.stage)
        self.scene.set_camera_pose(Gf.Matrix4d(1))
        self.assertEqual(self.eye_label("Profile"), "DEFAULT")

    def test_stale_profile_replaces_gesture_immediately_for_valid_and_invalid_eyes(
        self,
    ) -> None:
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(calibrated=True, gesture="squint"), now_s=1.0
        )
        self.assertEqual(self.eye_label("Gesture"), "SQUINT UNCONFIRMED")
        changes = self.observe_changes()
        for index, valid in enumerate((True, False)):
            with self.subTest(valid=valid):
                diagnostics = self.eye_diagnostics(
                    valid=valid,
                    calibrated=True,
                    calibration_required=True,
                    gesture="squint",
                    blocker="baseline_shift",
                )
                self.scene.update_eye_diagnostics(
                    diagnostics, now_s=1.01 + index * 0.01
                )
                self.assertEqual(self.eye_label("Gesture"), "FWD DISABLED" if valid else "NO EYE DATA")
                self.assertEqual(self.eye_label("Profile"), "CALIBRATE FWD")
                self.assertEqual(
                    self.eye_label("Blocker"),
                    "RELAXED BASELINE CHANGED" if valid else "CHECK FACE TRACKING",
                )
                for marker in ("activation", "release"):
                    for name in ("LidTightenerL", "LidTightenerR"):
                        position = self.scene._eye_marker_translations[name, marker].Get()
                        self.assertEqual(position[2], self.scene.DEPTH)
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(calibrated=True, gesture="neutral"), now_s=1.03
        )
        self.assertEqual(self.eye_label("Gesture"), "NEUTRAL")
        self.assertEqual(self.eye_label("Profile"), "CALIBRATED")
        self.assertLess(self.scene._eye_marker_translations["LidTightenerL", "activation"].Get()[2], 0)
        self.assertTrue(all(not resynced for resynced, _ in changes))

    def test_stale_squint_keeps_remaining_gesture_and_region_feedback(self) -> None:
        self.scene.update_face_toggle(True, 0.0)
        for index, (gesture, label, blocker, cue) in enumerate((
            ("neutral", "NEUTRAL", "neutral", "OPEN EYES AND RELAX"),
            ("left_wink", "LEFT WINK", "confirming", "HOLD THROUGH CONFIRMATION"),
            ("right_wink", "RIGHT WINK", "none", "SIGNAL READY"),
            ("blink", "BLINK", "eye_closure", "OPEN BOTH EYES MORE"),
        )):
            with self.subTest(gesture=gesture):
                diagnostics = self.eye_diagnostics(gesture=gesture, blocker=blocker, calibration_required=True)
                for eye_only in (False, True):
                    self.scene.update_eye_diagnostics(dict(diagnostics, eye_only=eye_only), now_s=2.0 + index)
                    self.assertEqual(self.eye_label("Profile"), "CALIBRATE FWD")
                    self.assertEqual(self.eye_label("Gesture"), label)
                    self.assertEqual(self.eye_label("Blocker"), cue)
                    self.assertEqual(self.eye_label("Title"), "EYES ONLY. LIPS OFF" if eye_only else "EYE SIGNALS")
        diagnostics = self.eye_diagnostics(valid=False, blocker="fault", calibration_required=True)
        self.scene.update_eye_diagnostics(diagnostics, now_s=8.0)
        self.assertEqual(self.eye_label("Gesture"), "NO EYE DATA")
        self.assertEqual(self.eye_label("Blocker"), "RESET SIMULATION FAULT")

    def test_squint_label_follows_forward_confirmation(self) -> None:
        for index, (state, action, label) in enumerate((
            ("confirming", "forward", "SQUINT UNCONFIRMED"),
            ("active", "forward", "SQUINT CONFIRMED"),
            ("preview", "forward", "SQUINT CONFIRMED"),
            ("active", "turn_right", "SQUINT UNCONFIRMED"),
        )):
            with self.subTest(state=state, action=action):
                diagnostics = self.eye_diagnostics(gesture="squint")
                diagnostics.update(state=state, action=action)
                self.scene.update_eye_diagnostics(diagnostics, now_s=1.0 + index)
                self.assertEqual(self.eye_label("Gesture"), label)

    def test_running_calibration_replaces_stale_gesture_with_capture_state(
        self,
    ) -> None:
        for index, valid in enumerate((True, False)):
            self.scene.update_eye_diagnostics(
                self.eye_diagnostics(
                    valid=valid,
                    calibrated=True,
                    calibration_required=True,
                    gesture="squint",
                ),
                calibration={"state": "running", "phase": "neutral"},
                now_s=1.0 + index,
            )
            self.assertEqual(self.eye_label("Gesture"), "CALIBRATION RUNNING")
            self.assertEqual(self.eye_label("Profile"), "CALIBRATE FWD")
            self.assertEqual(self.eye_label("Phase"), "RELAX BOTH EYES")

    def test_cancelled_calibration_reports_specific_cause_and_unknown_fallback(
        self,
    ) -> None:
        causes = {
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
            "unknown": "CALIBRATION CANCELLED",
            None: "CALIBRATION CANCELLED",
        }
        changes = self.observe_changes()
        for index, (issue, expected) in enumerate(causes.items()):
            with self.subTest(issue=issue):
                self.scene.update_eye_diagnostics(
                    self.eye_diagnostics(),
                    calibration={"state": "cancelled", "issue": issue},
                    now_s=1.0 + index * 0.2,
                )
                self.assertEqual(self.eye_label("Blocker"), expected)
                self.assertEqual(self.eye_label("Phase"), "CALIBRATION CANCELLED")
        self.assertTrue(all(not resynced for resynced, _ in changes))

    def test_calibration_names_failed_gesture_and_keeps_full_calibration_button(
        self,
    ) -> None:
        # Fitting can fail on an earlier wink after the final squint prompt.
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(calibrated=True),
            calibration={
                "state": "failed",
                "phase": "squint",
                "failure_phase": "left_wink",
                "issue": "overlap",
            },
            now_s=1.0,
        )
        self.assertEqual(self.eye_label("Phase"), "CHECK LEFT WINK")
        self.assertEqual(self.eye_label("Blocker"), "SIGNALS OVERLAP")
        self.assertEqual(self.eye_label("Button"), "CALIBRATE")
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(calibrated=True),
            calibration={"state": "failed", "phase": "squint", "issue": "squint_overlap", "winks_updated": True},
            now_s=1.1,
        )
        self.assertEqual(self.eye_label("Phase"), "WINKS READY")
        self.scene.update_eye_diagnostics(
            self.eye_diagnostics(calibrated=True),
            calibration={"state": "complete", "mode": "full"},
            now_s=1.2,
        )
        self.assertEqual(self.eye_label("Phase"), "CALIBRATION COMPLETE")
        self.assertEqual(self.eye_label("Button"), "CALIBRATE")

    def test_blink_capture_failures_show_instructions_for_the_actual_issue(
        self,
    ) -> None:
        for now, phase, issue, expected in (
            (1.0, "blink", "blink_samples", "BLINK BOTH EYES NORMALLY"),
            (1.2, "neutral", "blink_interruptions", "HOLD STEADY BETWEEN BLINKS"),
        ):
            with self.subTest(issue=issue):
                self.scene.update_eye_diagnostics(
                    self.eye_diagnostics(),
                    calibration={"state": "failed", "phase": phase, "issue": issue},
                    now_s=now,
                )
                self.assertEqual(self.eye_label("Blocker"), expected)

    def test_reenabled_face_shows_live_blocker_and_preserves_calibration_outcome(
        self,
    ) -> None:
        for index, (state, outcome, reason) in enumerate(
            (
                ("failed", "REPEAT CALIBRATION", "SIGNALS OVERLAP"),
                ("cancelled", "CALIBRATION CANCELLED", "SIGNALS OVERLAP"),
            )
        ):
            with self.subTest(state=state):
                now = 1.0 + index
                calibration = {"state": state, "issue": "overlap"}
                diagnostics = self.eye_diagnostics(blocker="left_eye")
                self.scene.update_face_toggle(False, 0.0)
                self.scene.update_eye_diagnostics(
                    diagnostics, calibration=calibration, now_s=now
                )
                self.assertEqual(self.eye_label("Blocker"), reason)
                self.assertEqual(self.eye_label("Phase"), outcome)
                self.scene.update_face_toggle(True, 0.0)
                self.scene.update_eye_diagnostics(
                    diagnostics, calibration=calibration, now_s=now + 0.01
                )
                self.assertEqual(self.eye_label("Blocker"), "LEFT ABOVE WINK LIMIT")
                self.assertEqual(self.eye_label("Phase"), outcome)
                self.scene.update_eye_diagnostics(
                    self.eye_diagnostics(valid=False),
                    calibration=calibration,
                    now_s=now + 0.02,
                )
                self.assertEqual(self.eye_label("Blocker"), "CHECK FACE TRACKING")
                self.assertEqual(self.eye_label("Phase"), outcome)
                self.scene.update_face_toggle(False, 0.0)
                self.scene.update_eye_diagnostics(
                    diagnostics, calibration=calibration, now_s=now + 0.03
                )
                self.assertEqual(self.eye_label("Blocker"), reason)

    def test_toggle_matches_stereo_rays_after_camera_translation_and_rotation(
        self,
    ) -> None:
        pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 2, 3), 73))
        pose.SetTranslateOnly(Gf.Vec3d(5, -2, 1.7))
        self.scene.set_camera_pose(pose)
        for eye_x in (-0.032, 0, 0.032):
            with self.subTest(eye_x=eye_x):
                origin, direction = self.ray(eye_x=eye_x, pose=pose)
                self.assertTrue(self.scene.hit_test_face_toggle(origin, direction * 9))
                self.assertIsNone(self.scene.hit_test(origin, direction))

    def test_toggle_and_ordinary_buttons_never_select_each_other(self) -> None:
        for button in self.scene.BUTTON_CENTERS:
            origin, direction = self.ray(button=button)
            self.assertFalse(self.scene.hit_test_face_toggle(origin, direction))
            self.assertEqual(self.scene.hit_test(origin, direction), button)
        self.assertFalse(self.scene.hit_test_face_toggle((0, 0, 0), (0, 0, -1)))
        self.assertTrue(self.scene.hit_test_face_toggle(*self.ray()))
        self.assertIsNone(self.scene.hit_test(*self.ray()))

    def test_near_facial_hud_preserves_stereo_occlusion_and_button_masks(self) -> None:
        self.scene.cleanup()
        self.scene = FACE.FacialControlsScene(display_distance_m=0.45)
        self.scene.create(self.stage)
        pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(1, 2, 3), 73))
        pose.SetTranslateOnly(Gf.Vec3d(5, -2, 1.7))
        self.scene.set_camera_pose(pose)
        for enabled in (True, False):
            self.scene.update_face_toggle(enabled, 0.5)
            cache = UsdGeom.XformCache()
            for eye_x in (-0.032, 0, 0.032):
                origin, direction = self.ray(eye_x=eye_x, pose=pose)
                self.assertFalse(
                    self.scene.hit_test_face_toggle(
                        origin, direction * 9, max_distance=0.2
                    )
                )
                self.assertTrue(
                    self.scene.hit_test_face_toggle(
                        origin, direction * 9, max_distance=0.6
                    )
                )
                world_distance = direction.GetLength()
                self.assertFalse(
                    self.scene.hit_test_face_toggle(
                        origin, direction, world_distance - 0.001
                    )
                )
                self.assertTrue(
                    self.scene.hit_test_face_toggle(
                        origin, direction, world_distance + 0.001
                    )
                )
                for button in self.scene.BUTTON_CENTERS:
                    self.assertEqual(
                        self.scene.hit_test(
                            *self.ray(button=button, pose=pose, eye_x=eye_x),
                            max_distance=0.6,
                        ),
                        None if enabled else button,
                    )
            for button in self.scene.BUTTON_CENTERS:
                group = self.stage.GetPrimAtPath(f"{self.scene.root_path}/{button}")
                for prim in group.GetChildren():
                    self.assertEqual(
                        UsdGeom.Imageable(prim).ComputeVisibility(),
                        (
                            UsdGeom.Tokens.invisible
                            if enabled
                            else UsdGeom.Tokens.inherited
                        ),
                    )
                    point = UsdGeom.Mesh(prim).GetPointsAttr().Get()[0]
                    camera_point = pose.GetInverse().Transform(
                        cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(point))
                    )
                    (
                        self.assertGreater(camera_point[2], 0)
                        if enabled
                        else self.assertLess(camera_point[2], -0.3)
                    )
            self.assertTrue(self.is_drawn("face_on" if enabled else "face_off"))

    def test_occluder_distance_is_world_space_and_equal_depth_is_occluded(self) -> None:
        for eye_x in (-0.032, 0.032):
            origin, direction = self.ray(eye_x=eye_x)
            distance = direction.GetLength()
            self.assertFalse(
                self.scene.hit_test_face_toggle(origin, direction * 5, distance - 0.01)
            )
            self.assertFalse(
                self.scene.hit_test_face_toggle(origin, direction, distance)
            )
            self.assertTrue(
                self.scene.hit_test_face_toggle(origin, direction, distance + 0.01)
            )

    def test_bad_rays_backward_rays_and_distances_fail_closed(self) -> None:
        for origin, direction in (
            (None, (0, 0, -1)),
            ((0, 0), (0, 0, -1)),
            ((0, 0, 0), (0, 0)),
            ((math.nan, 0, 0), (0, 0, -1)),
            ((0, 0, 0), (math.inf, 0, -1)),
            ((0, 0, 0), (0, 0, 0)),
            ((0, 0, 0), (0, 0, 1)),
            ((0.55, -0.49, -2), (0, 0, -1)),
        ):
            with self.subTest(origin=origin, direction=direction):
                self.assertFalse(self.scene.hit_test_face_toggle(origin, direction))
        for distance in (math.nan, math.inf, 0, -1):
            self.assertFalse(
                self.scene.hit_test_face_toggle(*self.ray(), max_distance=distance)
            )

    def test_invalid_camera_prevents_toggle_and_recovery_restores_hit(self) -> None:
        with self.assertRaises(ValueError):
            self.scene.set_camera_pose(Gf.Matrix4d().SetScale(Gf.Vec3d(1, 2, 1)))
        self.assertFalse(self.scene.hit_test_face_toggle(*self.ray()))
        self.scene.set_camera_pose(Gf.Matrix4d(1))
        self.assertTrue(self.scene.hit_test_face_toggle(*self.ray()))

    def test_toggle_labels_mask_and_progress_updates_are_bounded(self) -> None:
        ring = UsdGeom.Mesh(
            self.stage.GetPrimAtPath(f"{self.scene.root_path}/FaceToggleProgress")
        )
        for enabled, progress, count in (
            (False, 0, 0),
            (True, 0.5, 32),
            (True, 3, 64),
            (False, math.nan, 0),
        ):
            self.scene.update_face_toggle(enabled, progress)
            self.assertEqual(self.is_drawn("face_on"), enabled)
            self.assertEqual(self.is_drawn("face_off"), not enabled)
            self.assertEqual(len(ring.GetFaceVertexCountsAttr().Get()), count)
            self.assertEqual(len(ring.GetFaceVertexIndicesAttr().Get()), 4 * count)

    def test_facial_states_show_commands_without_an_eye_sample(self) -> None:
        # A wink can invalidate gaze. `update_facial` deliberately uses face
        # state instead of overwriting valid face feedback with NO EYE.
        self.scene.update({"state": "idle"}, eye_valid=False)
        self.assertEqual(self.status_label(), "NO EYE")
        for state, label in (
            ("idle", "FACE READY"),
            ("awaiting_neutral", "RELAX FACE"),
            ("awaiting_release", "RELAX FACE"),
            ("confirming", "HOLD L LIPS"),
            ("blink_pause", "OPEN EYES"),
            ("unavailable", "NO FACE DATA"),
            ("preview", "PREVIEW"),
            ("active", "REQUESTED"),  # The shared HUD reports intent before the body moves.
            ("stopping", "STOPPING"),
            ("fault", "FAULT"),
        ):
            with self.subTest(state=state):
                self.scene.update_facial(self.command(state, "strafe_left", 0.5))
                self.assertEqual(self.status_label(), label)
                feedback = self.stage.GetPrimAtPath(
                    f"{self.scene.root_path}/FeedbackAction"
                )
                self.assertEqual(
                    feedback.GetAttribute("gazeControls:label").Get(), "STEP LEFT"
                )

    def test_confirmation_feedback_names_the_pending_expression(self) -> None:
        for action, label in (
            ("turn_left", "HOLD L WINK"),
            ("turn_right", "HOLD R WINK"),
            ("forward", "HOLD MOUTH"),
            ("back", "HOLD PUCKER"),
            ("strafe_right", "HOLD R LIPS"),
        ):
            self.scene.update_facial(self.command("confirming", action, 0.5))
            self.assertEqual(self.status_label(), label)
        for action, label in (
            ("turn_left", "OPEN R EYE"),
            ("turn_right", "OPEN L EYE"),
        ):
            self.scene.update_facial(self.command("blink_pause", action, 0.0))
            self.assertEqual(self.status_label(), label)

    def test_facial_updates_preserve_meshes_and_bindings_without_resync(self) -> None:
        def geometry() -> dict:
            return {
                str(prim.GetPath()): (
                    tuple(UsdGeom.Mesh(prim).GetPointsAttr().Get()),
                    tuple(prim.GetRelationship("material:binding").GetTargets()),
                )
                for prim in self.stage.Traverse()
                if prim.IsA(UsdGeom.Mesh)
            }

        before = geometry()
        changes = self.observe_changes()
        for state in (
            "idle",
            "confirming",
            "preview",
            "active",
            "awaiting_neutral",
            "unavailable",
        ):
            self.scene.update_face_toggle(True, 0.5)
            self.scene.update_facial(self.command(state, "strafe_right", 0.5))
        self.scene.update_face_toggle(False, 0)
        self.assertEqual(geometry(), before)
        self.assertTrue(changes)
        self.assertTrue(all(not resynced for resynced, _ in changes))
        changes.clear()
        self.scene.update_facial(self.command("idle"))
        changes.clear()
        for _ in range(5):
            self.scene.update_face_toggle(False, 0)
            self.scene.update_facial(self.command("idle"))
        self.assertEqual(changes, [])

    def test_face_mode_hides_whole_button_groups_and_restores_them(self) -> None:
        # Include a populated progress ring: masking only labels/arrows or the
        # unfilled ring would leave parts of the movement controls in the headset.
        self.scene.update({"state": "active", "target": "forward", "progress": 1.0})
        prim_paths = tuple(str(prim.GetPath()) for prim in self.stage.Traverse())
        materials = self.stage.GetPrimAtPath(f"{self.scene.root_path}/Materials")
        colors = {
            str(prim.GetPath()): UsdShade.Shader(prim).GetInput("emissiveColor").Get()
            for prim in Usd.PrimRange(materials)
            if prim.IsA(UsdShade.Shader)
        }
        notices = self.observe_changes()
        for enabled in (True, False, True, False):
            self.scene.update_face_toggle(enabled, 0)
            cache = UsdGeom.XformCache()
            for button in self.scene.BUTTON_CENTERS:
                group = self.stage.GetPrimAtPath(f"{self.scene.root_path}/{button}")
                operations = UsdGeom.Xformable(group).GetOrderedXformOps()
                self.assertEqual(len(operations), 1)
                self.assertEqual(
                    operations[0].Get(),
                    Gf.Vec3d(0, 0, 2 * self.scene.DEPTH if enabled else 0),
                )
                children = list(group.GetChildren())
                self.assertEqual(
                    {prim.GetName() for prim in children},
                    {"Panel", "Label", "Arrow", "Ring", "Progress"},
                )
                for mesh in children:
                    self.assertEqual(
                        UsdGeom.Imageable(mesh).ComputeVisibility(),
                        (
                            UsdGeom.Tokens.invisible
                            if enabled
                            else UsdGeom.Tokens.inherited
                        ),
                    )
                    point = UsdGeom.Mesh(mesh).GetPointsAttr().Get()[0]
                    camera_point = cache.GetLocalToWorldTransform(mesh).Transform(
                        Gf.Vec3d(point)
                    )
                    (
                        self.assertGreater(camera_point[2], 0)
                        if enabled
                        else self.assertLess(camera_point[2], 0)
                    )
                self.assertEqual(
                    self.scene.hit_test(*self.ray(button=button)),
                    None if enabled else button,
                )
            for name in ("FaceToggle", "FaceToggleHint", "Title", "StatusBacking"):
                prim = self.stage.GetPrimAtPath(f"{self.scene.root_path}/{name}")
                self.assertEqual(
                    UsdGeom.Imageable(prim).ComputeVisibility(),
                    UsdGeom.Tokens.inherited,
                )
                point = UsdGeom.Mesh(prim).GetPointsAttr().Get()[0]
                self.assertLess(
                    cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(point))[2],
                    0,
                )
            self.assertTrue(self.scene.hit_test_face_toggle(*self.ray()))
            self.assertEqual(
                tuple(str(prim.GetPath()) for prim in self.stage.Traverse()), prim_paths
            )
        self.assertEqual(
            {
                path: UsdShade.Shader(self.stage.GetPrimAtPath(path))
                .GetInput("emissiveColor")
                .Get()
                for path in colors
            },
            colors,
        )
        self.assertTrue(notices)
        self.assertTrue(all(not resynced for resynced, _ in notices))

    def test_hidden_controls_stay_hidden_during_face_feedback_and_camera_motion(
        self,
    ) -> None:
        self.scene.update_face_toggle(True, 0.5)
        pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 60))
        pose.SetTranslateOnly(Gf.Vec3d(2, -1, 1.5))
        self.scene.set_camera_pose(pose)
        for action in self.scene.BUTTON_CENTERS:
            self.scene.update_facial(self.command("active", action, 1.0))
            self.assertEqual(self.status_label(), "REQUESTED")
            self.assertTrue(self.is_drawn(f"FeedbackAction/{action}"))
            for eye_x in (-0.032, 0.032):
                self.assertIsNone(
                    self.scene.hit_test(
                        *self.ray(button=action, pose=pose, eye_x=eye_x)
                    )
                )
                self.assertTrue(
                    self.scene.hit_test_face_toggle(*self.ray(pose=pose, eye_x=eye_x))
                )
            for button in self.scene.BUTTON_CENTERS:
                group = self.stage.GetPrimAtPath(f"{self.scene.root_path}/{button}")
                self.assertEqual(
                    UsdGeom.Imageable(group).ComputeVisibility(),
                    UsdGeom.Tokens.invisible,
                )
        self.scene.update_face_toggle(False, 0)
        for button in self.scene.BUTTON_CENTERS:
            self.assertEqual(
                self.scene.hit_test(*self.ray(button=button, pose=pose)), button
            )

    def test_disabled_back_annotation_is_hidden_and_remains_disabled_after_restore(
        self,
    ) -> None:
        self.scene.cleanup()
        self.scene = FACE.FacialControlsScene(backwards_enabled=False)
        self.addCleanup(self.scene.cleanup)
        self.scene.create(self.stage)
        self.scene.set_camera_pose(Gf.Matrix4d(1))
        disabled = self.stage.GetPrimAtPath(f"{self.scene.root_path}/back/Disabled")
        for enabled in (True, False):
            self.scene.update_face_toggle(enabled, 0)
            self.assertEqual(
                UsdGeom.Imageable(disabled).ComputeVisibility(),
                UsdGeom.Tokens.invisible if enabled else UsdGeom.Tokens.inherited,
            )
            self.assertIsNone(self.scene.hit_test(*self.ray(button="back")))
            self.assertTrue(self.scene.hit_test_face_toggle(*self.ray()))

    def test_hud_remains_nonphysical_and_survives_recreate(self) -> None:
        for prim in self.stage.Traverse():
            self.assertFalse(prim.HasAPI(UsdPhysics.CollisionAPI))
            self.assertFalse(prim.HasAPI(UsdPhysics.RigidBodyAPI))
        self.scene.cleanup()
        self.assertFalse(self.scene.hit_test_face_toggle((0, 0, 0), (0.55, -0.49, -1)))
        self.scene.update_face_toggle(True, 1)
        self.scene.update_facial(self.command("idle"))
        self.scene.create(self.stage)
        self.scene.set_camera_pose(Gf.Matrix4d(1))
        self.assertTrue(self.scene.hit_test_face_toggle(*self.ray()))
        self.assertTrue(self.is_drawn("face_off"))


if __name__ == "__main__":
    unittest.main()
