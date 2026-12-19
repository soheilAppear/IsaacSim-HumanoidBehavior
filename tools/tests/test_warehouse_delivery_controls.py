# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check delivery observation wiring with a real USD stage and simulated hand contacts."""

import math
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from humanoid_test_support import PACKAGE_SHELVES, load_source
from pxr import Gf, Sdf, Usd, UsdGeom

RULES = load_source("interactive/humanoid/carton_delivery.py")
DELIVERY = load_source(
    "interactive/humanoid/warehouse_delivery.py",
    CartonDelivery=RULES.CartonDelivery,
    POST_WIDTH=PACKAGE_SHELVES.POST_WIDTH,
    SHELF_DEPTH=PACKAGE_SHELVES.SHELF_DEPTH,
    SHELF_WIDTH=PACKAGE_SHELVES.SHELF_WIDTH,
    SHELF_SPECS=PACKAGE_SHELVES.SHELF_SPECS,
    SHELF_PACKAGE_SPECS=PACKAGE_SHELVES.SHELF_PACKAGE_SPECS,
    IsaacEvents=SimpleNamespace(POST_PHYSICS_STEP=1),
)


def contact(path=None, supported=False):
    return SimpleNamespace(object_path=path, contact_supported=supported)


class TestWarehouseDeliveryObserver(unittest.TestCase):
    CARTON = "/World/Boxes/Box_20"
    OTHER = "/World/Boxes/Box_21"

    def setUp(self):
        self.stage = Usd.Stage.CreateInMemory()
        box = UsdGeom.Xform.Define(self.stage, self.CARTON).GetPrim()
        box.CreateAttribute("g1:shelfIndex", Sdf.ValueTypeNames.Int).Set(2)
        box.CreateAttribute("g1:shelfLevel", Sdf.ValueTypeNames.Int).Set(1)
        UsdGeom.Xform.Define(self.stage, "/World/G1_PackageShelves/Shelf_00/Deck_1")
        self.host = SimpleNamespace(
            _sample_box_root_path="/World/Boxes",
            _delivery_challenge=None,
            _bimanual_grasp_result=contact(),
            _physical_grasp_results={},
            _grabbed_objects_by_side={},
            _get_object_world_pose=Mock(),
            _physics_ready=True,
            _timeline_stopped=False,
            _articulation_health_fault=None,
            g1=object(),
        )
        omni = Mock()
        omni.timeline.TimelineEventType.STOP = 1
        omni.usd.StageEventType.CLOSING = 1
        omni.usd.get_context.return_value.get_stage.return_value = self.stage
        self.manager = Mock()
        self.manager.register_callback.return_value = 7
        self.signs = Mock()
        modules = patch.multiple(
            DELIVERY, omni=omni, SimulationManager=self.manager, DeliveryMarkers=self.signs, create=True
        )
        modules.start()
        self.addCleanup(modules.stop)
        self.round = DELIVERY.enable_delivery(self.host)
        self.addCleanup(self.round.close)

    def test_held_checks_exact_carton_and_support_for_each_grasp_method(self):
        self.host._bimanual_grasp_result = contact(self.OTHER, True)
        self.host._physical_grasp_results = {"left": contact(self.CARTON), "right": contact(self.OTHER, True)}
        self.host._grabbed_objects_by_side = {"left": self.OTHER}
        self.assertFalse(self.round._is_held())
        for side in ("left", "right"):
            with self.subTest(side=side):
                self.host._physical_grasp_results[side] = contact(self.CARTON, True)
                self.assertTrue(self.round._is_held())
                self.host._physical_grasp_results[side] = contact(self.OTHER, True)
        self.host._bimanual_grasp_result = contact(self.CARTON, True)
        self.assertTrue(self.round._is_held())
        self.host._bimanual_grasp_result = contact(self.CARTON, False)
        self.assertFalse(self.round._is_held())
        self.host._grabbed_objects_by_side["right"] = self.CARTON
        self.assertTrue(self.round._is_held())

    def test_rotated_footprint_and_margin_are_forwarded_with_the_observed_pose(self):
        x, y, z = self.round.task.target_center
        q90 = Gf.Quatd(math.sqrt(0.5), Gf.Vec3d(0, 0, math.sqrt(0.5)))
        # The carton is 18 cm along X and 24 cm along Y at zero yaw. At
        # 90 degrees its wider dimension can overhang at the same center.
        cases = (
            (0.06, Gf.Quatd(1), True),
            (0.06, q90, False),
            (0.04, q90, True),
            (-0.06, q90, False),
        )
        with patch.object(self.round.task, "update", wraps=self.round.task.update) as update:
            for dx, rotation, expected in cases:
                with self.subTest(dx=dx, rotation=rotation):
                    pos = Gf.Vec3d(x + dx, y, z)
                    self.host._get_object_world_pose.return_value = pos, rotation
                    self.round.update(1 / 30)
                    self.host._get_object_world_pose.assert_called_with(self.CARTON)
                    args = update.call_args
                    self.assertEqual(args.args, (1 / 30, self.CARTON, pos))
                    self.assertEqual(args.kwargs["fits_on_pad"], expected)
                    self.assertTrue(args.kwargs["upright"])

    def test_pause_and_incomplete_pose_do_not_accumulate_settle_credit(self):
        self.host._timeline_stopped = True
        self.round.update(0.2)
        self.host._get_object_world_pose.assert_not_called()
        self.host._timeline_stopped = False
        self.host._get_object_world_pose.return_value = None
        self.round.update(0.02)
        self.host._get_object_world_pose.assert_not_called()
        self.round.update(0.02)
        self.host._get_object_world_pose.assert_called_once_with(self.CARTON)
        self.assertEqual(self.round.status()["phase"], "pickup")
        self.assertEqual(self.round.status()["settle_progress"], 0.0)

    def test_repeated_enable_stop_and_close_are_idempotent(self):
        self.assertIs(DELIVERY.enable_delivery(self.host), self.round)
        self.manager.register_callback.assert_called_once_with(self.round.update, 1, order=1)
        self.assertEqual(self.signs.call_count, 1)
        self.round.task.phase = "delivered"
        self.round._on_stop(None)
        self.assertEqual(self.round.status()["phase"], "pickup")
        self.signs.return_value.update.assert_called_with("pickup")
        self.round._on_close(None)
        self.round.close()
        self.manager.deregister_callback.assert_called_once_with(7)
        self.signs.return_value.cleanup.assert_called_once()
        self.assertIsNone(self.host._delivery_challenge)

    def _run_delivery(self, wait_steps: int, offset_xy: tuple[float, float], yaw: float = 0) -> dict:
        """Follow the real task phases using only pose and hand-support inputs."""
        dt = 0.04  # Step just above the observer's 30 Hz sampling threshold.
        source = self.round.task.pickup_center  # Start at the authored pickup shelf.
        target = self.round.task.target_center  # Use the real deck height.
        placed = (target[0] + offset_xy[0], target[1] + offset_xy[1], target[2])  # Offset the landing center.
        half_angle = math.radians(yaw) / 2  # Convert the yaw angle to an upright unit quaternion.
        rotation = Gf.Quatd(math.cos(half_angle), Gf.Vec3d(0, 0, math.sin(half_angle)))  # Rotate about world Z.

        def tick(xyz: tuple[float, ...]) -> None:
            self.host._get_object_world_pose.return_value = Gf.Vec3d(*xyz), rotation  # Measure the selected yaw.
            self.round.update(dt)  # Exercise the full observer and scorer.

        def move(start: tuple[float, ...], end: tuple[float, ...]) -> None:
            steps = max(1, math.ceil(math.dist(start, end) / 0.04))  # Avoid teleport rejection.
            for i in range(1, steps + 1):  # Visit each endpoint once.
                tick(tuple(a + (b - a) * i / steps for a, b in zip(start, end)))  # Move at bounded speed.

        self.host._grabbed_objects_by_side = {"left": self.CARTON}  # Support the selected carton.
        tick(source)  # Arm the pickup at the source.
        lifted = (*source[:2], source[2] + 0.12)  # Clear the minimum lift requirement.
        move(source, lifted)  # Start the timed carry.
        self.assertEqual(self.round.status()["phase"], "carry")  # Validate the fixture before placement.
        for _ in range(wait_steps):  # Vary time without changing the final pose.
            tick(lifted)  # Keep the carton supported while waiting.
        above_target = (*placed[:2], lifted[2])  # Approach above the deck.
        move(lifted, above_target)  # Supply hand-supported progress toward the goal.
        move(above_target, placed)  # Lower the carton with support.
        self.host._grabbed_objects_by_side = {}  # Release over the marked pad.
        for _ in range(20):  # Allow more than 600 ms to settle.
            tick(placed)  # Keep the pose stable after release.
        return self.round.status()  # Return both successful deliveries and rejected overhangs.

    def test_scoring_uses_the_rotated_footprint_at_both_pad_edges(self) -> None:
        """The same six-centimeter offset can fit or overhang depending on carton orientation."""
        for sign in (-1, 1):  # Check both sides of the marked area.
            offset = sign * 0.06  # Larger than the former fixed Y tolerance of 4.45 cm.
            for xy, yaw, fits in (
                ((0, offset), 90, True),  # The 9 cm half-width fits the 16.45 cm Y half-extent.
                ((0, offset), 0, False),  # The same center with a 12 cm half-width overhangs.
                ((offset, 0), 90, False),  # Swapping axes must reject a genuine X overhang.
                ((offset, 0), 0, True),  # The narrow edge still fits at the same X offset.
            ):
                with self.subTest(offset=xy, yaw=yaw):
                    self.round.reset()  # Start another supported pickup at the source.
                    count = self.round.completed_deliveries  # Keep the cumulative score across rounds.
                    result = self._run_delivery(0, xy, yaw)  # Traverse every scoring phase.
                    self.assertEqual(result["phase"], "delivered" if fits else "carry")  # Require the right verdict.
                    self.assertEqual(result["completed_deliveries"], count + int(fits))  # Count each delivery once.

    def test_completed_rounds_count_once_and_keep_the_fastest_time_across_resets(self):

        self.assertEqual(self.round.status()["completed_deliveries"], 0)
        best = math.inf
        last_times = []
        for count, (wait, offset) in enumerate(((30, (0.01, 0)), (0, (0, 0.02)), (50, (-0.012, 0.016))), 1):
            result = self._run_delivery(wait, offset)  # Keep the original timing scenario at zero yaw.
            self.assertEqual(result["phase"], "delivered")  # Every ordinary placement must score.
            self.assertEqual(result["completed_deliveries"], count)
            last = result["last_delivery"]
            self.assertGreater(last["elapsed_s"], 0.0)
            self.assertAlmostEqual(last["placement_error_cm"], 100 * math.hypot(*offset), delta=0.1)
            last_times.append(last["elapsed_s"])
            best = min(best, last["elapsed_s"])
            self.assertAlmostEqual(result["best_time_s"], best, places=2)
            # Later callbacks from the already-finished episode cannot add a result.
            self.round.update(0.1)
            self.assertEqual(self.round.status()["completed_deliveries"], count)
            self.round.reset()
            reset = self.round.status()
            self.assertEqual(reset["phase"], "pickup")
            self.assertEqual(reset["completed_deliveries"], count)
            self.assertEqual(reset["last_delivery"], last)
            self.assertEqual(reset["best_time_s"], best)
        self.assertLess(last_times[1], last_times[0])
        self.assertGreater(last_times[2], last_times[1])
