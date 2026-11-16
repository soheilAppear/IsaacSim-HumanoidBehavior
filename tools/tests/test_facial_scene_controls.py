# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check real USD facial-toggle geometry and stable headset feedback."""

from __future__ import annotations

import math
import types
import unittest

from humanoid_test_support import load_source
from pxr import Gf, Tf, Usd, UsdGeom, UsdPhysics, UsdShade

GAZE = load_source("interactive/humanoid/gaze_controls_scene.py")
FACE = load_source("interactive/humanoid/facial_controls_scene.py", GazeControlsScene=GAZE.GazeControlsScene)


class TestFacialSceneControls(unittest.TestCase):
    """Verify facial feedback and mode masking without rebuilding gaze geometry."""

    def setUp(self) -> None:
        self.stage = Usd.Stage.CreateInMemory()
        self.scene = FACE.FacialControlsScene()
        self.scene.create(self.stage)
        self.scene.set_camera_pose(Gf.Matrix4d(1))
        self._notice_callbacks = []
        self.addCleanup(self.scene.cleanup)

    def ray(self, *, eye_x: float = 0.0, pose: Gf.Matrix4d | None = None, button: str | None = None) -> tuple:
        """Aim an eye at a displayed face toggle or ordinary gaze-button center."""
        pose = Gf.Matrix4d(1) if pose is None else pose
        x, y = self.scene.FACE_CENTER if button is None else self.scene.BUTTON_CENTERS[button]
        origin = pose.Transform(Gf.Vec3d(eye_x, 0, 0))
        target = pose.Transform(Gf.Vec3d(x, y, -self.scene.DEPTH) * (self.scene.display_distance_m / self.scene.DEPTH))
        return origin, target - origin

    def is_drawn(self, suffix: str) -> bool:
        """Read the actual bound shader and preauthored text-mask transform."""
        prim = self.stage.GetPrimAtPath(f"{self.scene.root_path}/{suffix}")
        material, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()
        shader = UsdShade.Shader(self.stage.GetPrimAtPath(f"{material.GetPath()}/Shader"))
        visible = shader.GetInput("opacity").Get() >= shader.GetInput("opacityThreshold").Get()
        operations = UsdGeom.Xformable(prim).GetOrderedXformOps()
        if operations:
            self.assertEqual(operations[0].Get(), Gf.Vec3d(0, 0, 0 if visible else 2 * self.scene.DEPTH))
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

    def command(self, state: str, action: str | None = None, progress: float = 0.0) -> object:
        """Provide the public facial-command display fields without simulating physics."""
        return types.SimpleNamespace(state=state, target=action, last_action=action, progress=progress)

    def observe_changes(self) -> list:
        """Collect notices to detect unnecessary stage writes and topology changes."""
        changes = []

        def changed(notice, sender) -> None:
            changes.append((tuple(notice.GetResyncedPaths()), tuple(notice.GetChangedInfoOnlyPaths())))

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

    def test_forward_confirmation_names_selected_gesture_without_rebuilding(self) -> None:
        changes = self.observe_changes()
        command = self.command("confirming", "forward", 0.5)
        self.scene.update_facial(command, forward_gesture="squint")
        self.assertEqual(self.status_label(), "HOLD SQUINT")
        self.scene.update_facial(command, forward_gesture="jaw")
        self.assertEqual(self.status_label(), "HOLD MOUTH")
        self.assertFalse(any(resynced for resynced, _ in changes))

    def test_toggle_matches_stereo_rays_after_camera_translation_and_rotation(self) -> None:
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
                self.assertFalse(self.scene.hit_test_face_toggle(origin, direction * 9, max_distance=0.2))
                self.assertTrue(self.scene.hit_test_face_toggle(origin, direction * 9, max_distance=0.6))
                world_distance = direction.GetLength()
                self.assertFalse(self.scene.hit_test_face_toggle(origin, direction, world_distance - 0.001))
                self.assertTrue(self.scene.hit_test_face_toggle(origin, direction, world_distance + 0.001))
                for button in self.scene.BUTTON_CENTERS:
                    self.assertEqual(
                        self.scene.hit_test(*self.ray(button=button, pose=pose, eye_x=eye_x), max_distance=0.6),
                        None if enabled else button,
                    )
            for button in self.scene.BUTTON_CENTERS:
                group = self.stage.GetPrimAtPath(f"{self.scene.root_path}/{button}")
                for prim in group.GetChildren():
                    self.assertEqual(
                        UsdGeom.Imageable(prim).ComputeVisibility(),
                        UsdGeom.Tokens.invisible if enabled else UsdGeom.Tokens.inherited,
                    )
                    point = UsdGeom.Mesh(prim).GetPointsAttr().Get()[0]
                    camera_point = pose.GetInverse().Transform(
                        cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(point))
                    )
                    self.assertGreater(camera_point[2], 0) if enabled else self.assertLess(camera_point[2], -0.3)
            self.assertTrue(self.is_drawn("face_on" if enabled else "face_off"))

    def test_occluder_distance_is_world_space_and_equal_depth_is_occluded(self) -> None:
        for eye_x in (-0.032, 0.032):
            origin, direction = self.ray(eye_x=eye_x)
            distance = direction.GetLength()
            self.assertFalse(self.scene.hit_test_face_toggle(origin, direction * 5, distance - 0.01))
            self.assertFalse(self.scene.hit_test_face_toggle(origin, direction, distance))
            self.assertTrue(self.scene.hit_test_face_toggle(origin, direction, distance + 0.01))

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
            self.assertFalse(self.scene.hit_test_face_toggle(*self.ray(), max_distance=distance))

    def test_invalid_camera_prevents_toggle_and_recovery_restores_hit(self) -> None:
        with self.assertRaises(ValueError):
            self.scene.set_camera_pose(Gf.Matrix4d().SetScale(Gf.Vec3d(1, 2, 1)))
        self.assertFalse(self.scene.hit_test_face_toggle(*self.ray()))
        self.scene.set_camera_pose(Gf.Matrix4d(1))
        self.assertTrue(self.scene.hit_test_face_toggle(*self.ray()))

    def test_toggle_labels_mask_and_progress_updates_are_bounded(self) -> None:
        ring = UsdGeom.Mesh(self.stage.GetPrimAtPath(f"{self.scene.root_path}/FaceToggleProgress"))
        for enabled, progress, count in ((False, 0, 0), (True, 0.5, 32), (True, 3, 64), (False, math.nan, 0)):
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
            ("active", "RUNNING"),
            ("stopping", "STOPPING"),
            ("fault", "FAULT"),
        ):
            with self.subTest(state=state):
                self.scene.update_facial(self.command(state, "strafe_left", 0.5))
                self.assertEqual(self.status_label(), label)
                feedback = self.stage.GetPrimAtPath(f"{self.scene.root_path}/FeedbackAction")
                self.assertEqual(feedback.GetAttribute("gazeControls:label").Get(), "STEP LEFT")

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
        for action, label in (("turn_left", "OPEN R EYE"), ("turn_right", "OPEN L EYE")):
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
        for state in ("idle", "confirming", "preview", "active", "awaiting_neutral", "unavailable"):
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
                self.assertEqual(operations[0].Get(), Gf.Vec3d(0, 0, 2 * self.scene.DEPTH if enabled else 0))
                children = list(group.GetChildren())
                self.assertEqual({prim.GetName() for prim in children}, {"Panel", "Label", "Arrow", "Ring", "Progress"})
                for mesh in children:
                    self.assertEqual(
                        UsdGeom.Imageable(mesh).ComputeVisibility(),
                        UsdGeom.Tokens.invisible if enabled else UsdGeom.Tokens.inherited,
                    )
                    point = UsdGeom.Mesh(mesh).GetPointsAttr().Get()[0]
                    camera_point = cache.GetLocalToWorldTransform(mesh).Transform(Gf.Vec3d(point))
                    self.assertGreater(camera_point[2], 0) if enabled else self.assertLess(camera_point[2], 0)
                self.assertEqual(self.scene.hit_test(*self.ray(button=button)), None if enabled else button)
            for name in ("FaceToggle", "FaceToggleHint", "Title", "StatusBacking"):
                prim = self.stage.GetPrimAtPath(f"{self.scene.root_path}/{name}")
                self.assertEqual(UsdGeom.Imageable(prim).ComputeVisibility(), UsdGeom.Tokens.inherited)
                point = UsdGeom.Mesh(prim).GetPointsAttr().Get()[0]
                self.assertLess(cache.GetLocalToWorldTransform(prim).Transform(Gf.Vec3d(point))[2], 0)
            self.assertTrue(self.scene.hit_test_face_toggle(*self.ray()))
            self.assertEqual(tuple(str(prim.GetPath()) for prim in self.stage.Traverse()), prim_paths)
        self.assertEqual(
            {path: UsdShade.Shader(self.stage.GetPrimAtPath(path)).GetInput("emissiveColor").Get() for path in colors},
            colors,
        )
        self.assertTrue(notices)
        self.assertTrue(all(not resynced for resynced, _ in notices))

    def test_hidden_controls_stay_hidden_during_face_feedback_and_camera_motion(self) -> None:
        self.scene.update_face_toggle(True, 0.5)
        pose = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), 60))
        pose.SetTranslateOnly(Gf.Vec3d(2, -1, 1.5))
        self.scene.set_camera_pose(pose)
        for action in self.scene.BUTTON_CENTERS:
            self.scene.update_facial(self.command("active", action, 1.0))
            self.assertEqual(self.status_label(), "RUNNING")
            self.assertTrue(self.is_drawn(f"FeedbackAction/{action}"))
            for eye_x in (-0.032, 0.032):
                self.assertIsNone(self.scene.hit_test(*self.ray(button=action, pose=pose, eye_x=eye_x)))
                self.assertTrue(self.scene.hit_test_face_toggle(*self.ray(pose=pose, eye_x=eye_x)))
            for button in self.scene.BUTTON_CENTERS:
                group = self.stage.GetPrimAtPath(f"{self.scene.root_path}/{button}")
                self.assertEqual(UsdGeom.Imageable(group).ComputeVisibility(), UsdGeom.Tokens.invisible)
        self.scene.update_face_toggle(False, 0)
        for button in self.scene.BUTTON_CENTERS:
            self.assertEqual(self.scene.hit_test(*self.ray(button=button, pose=pose)), button)

    def test_disabled_back_annotation_is_hidden_and_remains_disabled_after_restore(self) -> None:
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
