# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the shelf-delivery score using deterministic carton trajectories."""

import importlib.util
import math
import unittest
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[2]
    / "source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples"
    / "interactive/humanoid/carton_delivery.py"
)
SPEC = importlib.util.spec_from_file_location("carton_delivery", MODULE_PATH)
DELIVERY = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(DELIVERY)


class TestCartonDelivery(unittest.TestCase):
    CARTON = "/World/Carton"
    SOURCE = (1.0, -0.2, 1.1)
    DESTINATION = (2.2, 0.3, 0.94)
    DT = 0.02

    def setUp(self):
        self.game = DELIVERY.CartonDelivery(self.CARTON, self.SOURCE, self.DESTINATION)
        self.position = self.SOURCE

    def step(self, *, held=False, upright=True, orientation=(1.0, 0.0, 0.0, 0.0), dt=DT, fits_on_pad=True):
        return self.game.update(
            dt, self.CARTON, self.position, held=held, upright=upright, orientation=orientation, fits_on_pad=fits_on_pad
        )

    def move(self, end, *, held=True, upright=True):
        start = self.position
        steps = max(1, math.ceil(math.dist(start, end) / 0.015))
        for step in range(1, steps + 1):
            self.position = tuple(a + (b - a) * step / steps for a, b in zip(start, end))
            self.step(held=held, upright=upright)

    def lift(self):
        self.step()
        self.step(held=True)
        self.move((self.SOURCE[0], self.SOURCE[1], self.SOURCE[2] + 0.09))
        self.assertEqual(self.game.phase, "carry")

    def wait(self, seconds, **kwargs):
        for _ in range(math.ceil(seconds / self.DT) + 1):
            self.step(**kwargs)

    def test_supported_transfer_requires_complete_settled_release(self):
        self.lift()
        self.move(self.DESTINATION)
        self.wait(1.0, held=True)
        self.assertEqual(self.game.phase, "carry")
        self.wait(0.3)
        self.assertEqual(self.game.phase, "settling")
        self.assertAlmostEqual(self.game.settle_progress, 0.5)
        self.wait(0.3)
        self.assertEqual(self.game.phase, "delivered")
        time = self.game.elapsed_s
        self.move(self.SOURCE)
        self.assertEqual(self.game.phase, "delivered")
        self.assertEqual(self.game.elapsed_s, time)
        self.game.reset()
        self.assertEqual((self.game.phase, self.game.elapsed_s, self.game.settle_progress), ("pickup", 0.0, 0.0))
        self.lift()

    def test_wrong_carton_spawned_at_target_and_pushing_cannot_score(self):
        for _ in range(100):
            self.game.update(self.DT, "/World/Other", self.SOURCE, held=True, upright=True)
        self.position = self.DESTINATION
        self.wait(1.0, held=True)
        self.wait(1.0)
        self.assertEqual(self.game.phase, "pickup")
        self.move(self.SOURCE)
        self.step(held=True)
        self.move((self.SOURCE[0], self.SOURCE[1], self.SOURCE[2] + 0.09), held=False)
        self.move(self.DESTINATION)
        self.wait(1.0)
        self.assertEqual(self.game.phase, "pickup")

    def test_teleport_and_missing_interval_cannot_complete_a_carry(self):
        for bad in ("teleport", "missing", "gap"):
            with self.subTest(bad=bad):
                self.setUp()
                self.lift()
                if bad == "missing":
                    self.game.update(self.DT, self.CARTON, None, held=False, upright=False)
                elif bad == "gap":
                    self.step(held=True, dt=0.75)
                self.position = self.DESTINATION
                self.step(held=True)
                self.wait(1.0)
                self.assertEqual(self.game.phase, "pickup")
                self.assertEqual(self.game.settle_progress, 0.0)

    def test_throw_landing_and_release_above_pad_need_deliberate_setdown(self):
        self.lift()
        x, y, z = self.DESTINATION
        self.move((x, y, z + 0.12))
        self.move(self.DESTINATION, held=False)
        self.wait(1.0)
        self.assertEqual(self.game.phase, "carry")
        self.step(held=True)
        self.wait(1.0)
        self.assertEqual(self.game.phase, "carry")
        self.step(held=True)
        self.position = (x, y, z + 0.035)
        self.step(held=True)
        self.wait(1.0)
        self.assertEqual(self.game.phase, "carry")
        self.move(self.DESTINATION, held=False)
        self.wait(1.0)
        self.assertEqual(self.game.phase, "delivered")

    def test_unsupported_travel_followed_by_a_touch_cannot_count_as_carry(self):
        self.lift()
        self.move(self.DESTINATION, held=False)
        self.wait(1.0, held=True)
        self.wait(1.0)
        self.assertEqual(self.game.phase, "carry")

    def test_regrasp_tilt_or_motion_restarts_settling_time(self):
        self.lift()
        self.move(self.DESTINATION)
        for interruption in ("regrasp", "tilt", "slide", "spin"):
            with self.subTest(interruption=interruption):
                self.wait(0.35)
                self.assertGreater(self.game.settle_progress, 0.15)
                if interruption == "slide":
                    self.position = (self.position[0] + 0.004, *self.position[1:])
                    self.step()
                elif interruption == "spin":
                    self.step(orientation=(math.cos(0.08), 0.0, 0.0, math.sin(0.08)))
                else:
                    self.step(held=interruption == "regrasp", upright=interruption != "tilt")
                self.assertEqual(self.game.settle_progress, 0.0)
        self.wait(1.0, orientation=(-1, 0, 0, 0))
        self.assertEqual(self.game.phase, "delivered")

    def test_pause_does_not_advance_simulation_timer(self):
        self.lift()
        self.move(self.DESTINATION)
        self.wait(0.2)
        initial = self.game.settle_progress, self.game.elapsed_s
        for _ in range(1000):
            self.step(dt=0)
        self.assertEqual((self.game.settle_progress, self.game.elapsed_s), initial)
        self.wait(0.5)
        self.assertEqual(self.game.phase, "delivered")

    def test_overhanging_footprint_prevents_settling_after_supported_carry(self):
        self.lift()
        self.move(self.DESTINATION)
        self.wait(0.2)
        self.assertGreater(self.game.settle_progress, 0.0)
        self.wait(1.0, fits_on_pad=False)
        self.assertEqual((self.game.phase, self.game.settle_progress), ("carry", 0.0))
        # Correct the placement by hand. The previous overhanging release
        # cannot become a delivery just because the carton subsequently slips.
        self.wait(1.0)
        self.assertEqual(self.game.phase, "carry")
        self.step(held=True)
        raised = (*self.position[:2], self.position[2] + 0.04)
        self.move(raised)
        self.move(self.DESTINATION)
        self.wait(1.0)
        self.assertEqual(self.game.phase, "delivered")

    def test_invalid_layout_and_nan_observation(self):
        for destination in (self.SOURCE, (0, math.inf, 0), (0, 0)):
            with self.assertRaises(ValueError):
                DELIVERY.CartonDelivery(self.CARTON, self.SOURCE, destination)
        self.lift()
        self.step(held=True, orientation=(float("nan"), 0, 0, 0))
        self.assertEqual(self.game.phase, "pickup")
