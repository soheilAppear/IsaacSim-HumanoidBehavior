# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the warehouse delivery signs on a real USD stage without an XR runtime."""

import unittest

from humanoid_test_support import GAZE_CONTROLS_SCENE, PACKAGE_SHELVES, load_source
from pxr import Gf, Tf, Usd, UsdGeom, UsdPhysics

SCENE = load_source(
    "interactive/humanoid/warehouse_delivery_scene.py",
    _FONT=GAZE_CONTROLS_SCENE._FONT,
    SHELF_DEPTH=PACKAGE_SHELVES.SHELF_DEPTH,
    SHELF_SPECS=PACKAGE_SHELVES.SHELF_SPECS,
)


class TestWarehouseDeliveryScene(unittest.TestCase):
    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        UsdGeom.Xform.Define(self.stage, "/World")
        self.original = self.stage.GetRootLayer().ExportToString()
        self.original_session = self.stage.GetSessionLayer().ExportToString()
        self.pickup = (1.275, -0.28, 1.06)
        self.destination = (3.5, 3.37, 0.94)
        self.half_extents = (0.14, 0.15)
        self.scene = SCENE.DeliveryMarkers(self.stage, self.pickup, self.destination, self.half_extents)
        self.root = self.scene.ROOT_PATH

    def visible_signs(self, station):
        signs = self.stage.GetPrimAtPath(f"{self.root}/{station}/Sign")
        return [
            prim.GetAttribute("delivery:label").Get()
            for prim in signs.GetChildren()
            if prim.HasAttribute("delivery:label") and UsdGeom.Imageable(prim).ComputeVisibility() != "invisible"
        ]

    def test_geometry_is_world_anchored_and_text_faces_the_aisle(self):
        cache = UsdGeom.XformCache()
        for station, center in (("Pickup", self.pickup), ("Destination", self.destination)):
            sign = self.stage.GetPrimAtPath(f"{self.root}/{station}/Sign/pickup")
            matrix = cache.GetLocalToWorldTransform(sign)
            pts = [matrix.Transform(Gf.Vec3d(p)) for p in UsdGeom.Mesh(sign).GetPointsAttr().Get()]
            # The front of each glyph faces the -X aisle. Reading right means
            # moving toward world -Y; up stays world +Z for a standing operator.
            self.assertLess(Gf.Cross(pts[1] - pts[0], pts[2] - pts[0])[0], 0)
            self.assertLess(pts[1][1], pts[0][1])
            self.assertGreater(pts[2][2], pts[1][2])
            self.assertLess(max(p[0] for p in pts), center[0] - 0.09)
            self.assertLess(max(p[2] for p in pts), center[2])
        corners = self.stage.GetPrimAtPath(self.root + "/Destination/Corners")
        transform = cache.GetLocalToWorldTransform(corners)
        pts = [transform.Transform(Gf.Vec3d(p)) for p in UsdGeom.Mesh(corners).GetPointsAttr().Get()]
        for axis, extent in enumerate(self.half_extents):
            self.assertAlmostEqual(min(p[axis] for p in pts), self.destination[axis] - extent)
            self.assertAlmostEqual(max(p[axis] for p in pts), self.destination[axis] + extent)
        self.assertAlmostEqual(min(p[2] for p in pts), self.destination[2] + 0.003)
        for prim in Usd.PrimRange(self.stage.GetPrimAtPath(self.root)):
            self.assertFalse(prim.HasAPI(UsdPhysics.CollisionAPI))
            self.assertFalse(prim.HasAPI(UsdPhysics.RigidBodyAPI))

    def test_phase_updates_switch_labels_without_rebuilding_the_stage(self):
        changes = []

        def changed(notice, sender):
            changes.append((notice.GetResyncedPaths(), notice.GetChangedInfoOnlyPaths()))

        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, changed, self.stage)
        self.addCleanup(listener.Revoke)
        for phase, source, dest in (
            ("pickup", "LIFT BOX", "DELIVER HERE"),
            ("carry", "FOLLOW ARROWS", "PLACE BOX HERE"),
            ("settling", "FOLLOW ARROWS", "LET BOX SETTLE"),
            ("delivered", "DELIVERED", "DELIVERED"),
        ):
            self.scene.update(phase)
            self.assertEqual(self.visible_signs("Pickup"), [source])
            self.assertEqual(self.visible_signs("Destination"), [dest])
            marker = self.stage.GetPrimAtPath(self.root + "/Pickup/Corners")
            marker_visibility = UsdGeom.Imageable(marker).ComputeVisibility()
            self.assertEqual(marker_visibility == UsdGeom.Tokens.inherited, phase == "pickup")
            arrows = UsdGeom.Imageable(self.stage.GetPrimAtPath(self.root + "/RouteArrows"))
            self.assertEqual(arrows.ComputeVisibility() == UsdGeom.Tokens.inherited, phase in ("carry", "settling"))
            self.assertTrue(all(not paths for paths, _ in changes))
            changes.clear()
            self.scene.update(phase)
            self.assertEqual(changes, [])

    def test_carry_hints_only_switch_prebuilt_receiving_text(self) -> None:
        """Changing guidance can only touch visibility on the receiving sign and the public hint token."""
        labels = {  # Keep the operator wording independent of the implementation's mapping.
            "hands": "CLEAR HANDS",
            "contact": "CHECK CONTACT",
            "center": "CENTER BOX",
            "upright": "LEVEL BOX",
            "lower": "LOWER BOX",
            "regrip": "LIFT AGAIN",
        }
        root = self.stage.GetPrimAtPath(self.root)  # Observe the actual session-layer prim.
        token = root.GetAttribute("delivery:hint")  # Each hint has a categorical counterpart for validation.
        self.assertEqual(token.Get(), "none")  # Nothing competes with the pickup label.
        path = self.root + "/Destination/Sign/"  # Expect every future label before carrying even starts.
        for key, label in labels.items():
            mesh = UsdGeom.Mesh(self.stage.GetPrimAtPath(path + "hint_" + key))  # No lazy geometry creation.
            self.assertEqual(mesh.GetPrim().GetAttribute("delivery:label").Get(), label)
            self.assertEqual(mesh.ComputeVisibility(), UsdGeom.Tokens.invisible)  # Hidden until selected.
            self.assertLessEqual(len(label), 15)  # The shared bitmap plaque has a fixed character limit.
            points = mesh.GetPointsAttr().Get()  # Check the physical bounds of the rendered glyphs.
            self.assertTrue(points)  # An empty text mesh cannot guide an operator.
            self.assertLess(max(abs(point[1]) for point in points), 0.24)  # Inside both lateral edges.
            self.assertLess(max(abs(point[2]) for point in points), 0.038)  # Inside the top and bottom edges.
        self.scene.update("carry")  # Establish the normal route before measuring hint-only updates.
        changes = []  # Capture actual USD edits, including accidental mesh or material changes.

        def changed(notice: Usd.Notice.ObjectsChanged, sender: Usd.Stage) -> None:
            changes.extend(str(p) for p in notice.GetResyncedPaths())  # A rebuild would add a prim path.
            changes.extend(str(p) for p in notice.GetChangedInfoOnlyPaths())  # Track individual property edits.

        listener = Tf.Notice.Register(Usd.Notice.ObjectsChanged, changed, self.stage)  # Observe this stage alone.
        self.addCleanup(listener.Revoke)  # Do not retain a callback after the test.
        previous = "carry"  # The default receiving label has the same name as the phase.
        for key, label in (*labels.items(), (None, "PLACE BOX HERE")):  # Finish by clearing the final hint.
            with self.subTest(hint=key):
                current = "hint_" + key if key else "carry"  # Both meshes already exist.
                self.scene.update("carry", hint=key)  # Select only the advisory label.
                self.assertEqual(self.visible_signs("Destination"), [label])  # Exactly one visible message.
                self.assertEqual(self.visible_signs("Pickup"), ["FOLLOW ARROWS"])  # Keep the source legible.
                self.assertEqual(root.GetAttribute("delivery:phase").Get(), "carry")  # Progress is independent.
                self.assertEqual(token.Get(), key or "none")  # The external token matches the visible cue.
                expected = {
                    self.root + ".delivery:hint",  # Root metadata is the only change outside the destination.
                    path + previous + ".visibility",  # Hide the old sign.
                    path + current + ".visibility",  # Reveal the chosen one.
                }
                self.assertEqual(set(changes), expected)  # No source, route, geometry or phase edits.
                changes.clear()  # Check duplicate guidance on the next physics tick.
                self.scene.update("carry", hint=key)
                self.assertEqual(changes, [])  # Identical observations issue no USD notices.
                previous = current  # The next transition starts with the sign that is now visible.
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), self.original)  # Session edits only.

    def test_phase_change_and_cleanup_remove_carry_hints(self) -> None:
        """A stale advisory cue cannot obscure a new phase or persist across attempts."""
        root = self.stage.GetPrimAtPath(self.root)
        for phase, label in (("settling", "LET BOX SETTLE"), ("delivered", "DONE 12.0 S"), ("pickup", "DELIVER HERE")):
            self.scene.update("carry", hint="center")  # Request the hint on the first carry observation.
            self.assertEqual(self.visible_signs("Destination"), ["CENTER BOX"])
            self.scene.update(phase, hint="center", elapsed_s=12.0, best_s=10.0)  # Old cue arrives with a new phase.
            self.assertEqual(self.visible_signs("Destination"), [label])  # Phase always takes priority.
            self.assertEqual(root.GetAttribute("delivery:hint").Get(), "none")  # Erase stale validation state.
            self.scene.update("carry")  # Begin again without another explicit hint.
            self.assertEqual(self.visible_signs("Destination"), ["PLACE BOX HERE"])  # No inherited advice.
        self.scene.update("carry", hint="hands")  # Close the scene with advice still visible.
        self.scene.cleanup()  # Remove session-layer geometry and metadata.
        self.scene.update("carry", hint="center")  # An already detached observer must stay inert.
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), self.original)
        self.assertEqual(self.stage.GetSessionLayer().ExportToString(), self.original_session)

    def test_unrecognized_labels_are_rejected_before_any_stage_edit(self) -> None:
        self.scene.update("carry", hint="lower")  # Preserve an active cue through invalid input.
        snapshot = self.stage.GetSessionLayer().ExportToString()  # Include every attribute on the marker prims.
        for phase, hint in (("carry", "private"), ("delivered", "private"), ("private", None), ("carry", [])):
            with self.assertRaises(ValueError) as error:  # An unhashable key is invalid too.
                self.scene.update(phase, hint=hint)
            self.assertNotIn("private", str(error.exception))  # Never echo arbitrary text.
            self.assertEqual(self.stage.GetSessionLayer().ExportToString(), snapshot)  # No partial updates.

    def test_route_arrows_point_down_each_outer_aisle_leg(self):
        route = SCENE.suggested_route(self.pickup, self.destination)
        self.assertEqual(tuple(route[1]), (-2.10, self.pickup[1], 0))
        self.assertEqual(tuple(route[2]), (-2.10, self.destination[1], 0))
        points = UsdGeom.Mesh(self.stage.GetPrimAtPath(self.root + "/RouteArrows")).GetPointsAttr().Get()
        index = 0
        for start, end in zip(route, route[1:]):
            leg = Gf.Vec3d(*end) - Gf.Vec3d(*start)
            count = max(1, round(leg.GetLength()))
            for arrow in range(count):
                tip = Gf.Vec3d(points[index])
                inside = Gf.Vec3d(points[index + 3])
                self.assertGreater(Gf.Dot((tip - inside).GetNormalized(), leg.GetNormalized()), 0.999)
                center = Gf.Vec3d(*start) + leg * ((arrow + 0.5) / count)
                self.assertLess((tip - center).GetLength(), 0.15)
                self.assertAlmostEqual(tip[2], 0.005)
                index += 8
        self.assertEqual(len(points), index)

    def test_elapsed_time_is_latched_on_the_receiving_sign_at_completion(self):
        result = self.stage.GetPrimAtPath(self.root + "/Destination/Sign/delivered")
        initial_points = UsdGeom.Mesh(result).GetPointsAttr().Get()
        self.scene.update("delivered", elapsed_s=21.43, best_s=19.72)
        self.assertEqual(self.visible_signs("Pickup"), ["BEST 19.7 S"])
        self.assertEqual(self.visible_signs("Destination"), ["DONE 21.4 S"])
        self.assertNotEqual(UsdGeom.Mesh(result).GetPointsAttr().Get(), initial_points)
        snapshot = self.stage.GetSessionLayer().ExportToString()
        self.scene.update("delivered", elapsed_s=28.2, best_s=18.0)
        self.assertEqual(self.stage.GetSessionLayer().ExportToString(), snapshot)
        for elapsed, expected in ((1200, "DONE 20 MIN"), (None, "DELIVERED")):
            self.scene.update("pickup")
            self.scene.update("delivered", elapsed_s=elapsed)
            self.assertEqual(self.visible_signs("Pickup"), ["DELIVERED"])
            self.assertEqual(self.visible_signs("Destination"), [expected])
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), self.original)

    def test_cleanup_preserves_authored_warehouse_and_refuses_existing_root(self):
        with self.assertRaisesRegex(ValueError, "already exists"):
            SCENE.DeliveryMarkers(self.stage, self.pickup, self.destination, self.half_extents)
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), self.original)
        self.scene.cleanup()
        self.scene.cleanup()
        self.assertFalse(self.stage.GetPrimAtPath(self.root))
        self.assertEqual(self.stage.GetRootLayer().ExportToString(), self.original)
        self.assertEqual(self.stage.GetSessionLayer().ExportToString(), self.original_session)
        with self.assertRaisesRegex(ValueError, "half extents"):
            SCENE.DeliveryMarkers(self.stage, self.pickup, self.destination, (-1, 0.14))
        self.assertFalse(self.stage.GetPrimAtPath(self.root))

    def test_cleanup_keeps_other_session_edits(self):
        layer = self.stage.GetSessionLayer()
        with Usd.EditContext(self.stage, layer):
            self.stage.DefinePrim("/World/ExtraMarker", "Xform")
        self.scene.cleanup()
        self.assertTrue(self.stage.GetPrimAtPath("/World/ExtraMarker"))
