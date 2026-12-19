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
