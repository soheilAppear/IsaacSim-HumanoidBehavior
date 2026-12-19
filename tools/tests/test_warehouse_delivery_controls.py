# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check delivery observation wiring with a real USD stage and simulated hand contacts."""

import math
import unittest
from dataclasses import replace  # Corrupt one reading without modifying the immutable original sample.
from types import SimpleNamespace
from unittest.mock import Mock, patch

from humanoid_test_support import BIMANUAL_GRASP, GRASP, PACKAGE_SHELVES, load_source  # Actual grasp classifiers.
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
    DT = 0.04  # A single sample comfortably exceeds the observer's 30 Hz pose interval.
    HANDS = ("left", "right")  # Physical contact sensors report both sides even with no tracked inputs.

    def setUp(self) -> None:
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
            _grasp_mode="physical",  # Default to the warehouse's contact-driven hand controls.
            _contact_health="ok",  # A healthy reader explicitly reports both hands below.
            _latest_hand_contacts={side: [] for side in self.HANDS},  # Empty lists mean measured clearance.
            _finger_curl_source={},  # Optical input can disappear independently of physics contacts.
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
        self.controllers = {side: GRASP.ContactGraspController() for side in self.HANDS}  # Independent finger limits.
        self.monitor = BIMANUAL_GRASP.BimanualGraspMonitor()  # Opposite palms only qualify after a sustained dwell.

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

    def _read_hands(
        self,
        loaded: tuple[str, ...] = (),  # List the sides with measured palm contact.
        *,
        tracking: bool = True,  # Tracking can fail independently of the physics sensors.
        health: str = "ok",  # Forward the current reader health to the classifiers.
        path: str | None = None,  # Default to the nominated shipping carton.
        force: float = 2.0,  # Normal force in newtons per loaded palm.
        gap: float = 0.0,  # Signed separation in metres.
        dt: float = DT,  # Physics time in seconds, including short substeps.
    ) -> None:
        """Run the real classifiers on measured palms before the delivery callback reads this physics step."""
        host = self.host  # Publish evidence in the same fields the walking example refreshes each step.
        host._contact_health = health  # A reader failure can coexist with an apparently empty contact list.
        x, y, z = host._get_object_world_pose.return_value[0]  # Place each palm on the current carton's side.
        valid = dict.fromkeys(self.HANDS, tracking)  # Tracking loss invalidates grip intent, even while touching.
        curls = {}  # Collect the same finger inputs for both the per-hand and cross-hand detectors.
        for side, sign in zip(self.HANDS, (1, -1)):  # Opposite normal directions establish a bimanual hold.
            sample = GRASP.ContactSample(  # Use production units and the authored 24 cm carton width.
                path or self.CARTON, "palm", (x, y + sign * 0.12, z), (0, sign, 0), force, gap
            )
            contacts = [sample] if side in loaded and health == "ok" else []  # Reader faults discard raw data.
            host._latest_hand_contacts[side] = contacts  # Keep measured force independent of inferred intent.
            host._finger_curl_source[side] = "hand_tracking" if tracking else "none"  # Match the host's labels.
            curls[side] = dict.fromkeys(GRASP.ACTUATOR_ROLES, 0.65 if tracking else 0.0)  # Curved or untracked.
            host._physical_grasp_results[side] = self.controllers[side].update(  # One palm alone is not a wrap.
                dt=dt,  # Use simulated time for contact classification.
                requested_curls=curls[side],  # Pass the tracked finger commands.
                measured_curls=curls[side],  # Assume the simulated joints followed those commands.
                contacts=contacts,  # Observe only the side being evaluated.
                closing_lead=dict.fromkeys(GRASP.ACTUATOR_ROLES, 0.05),  # Bound each closing target.
                input_valid=tracking and health == "ok",  # Mirror physical finger control on a failed read.
            )
        host._bimanual_grasp_result = self.monitor.update(  # Recompute two-hand evidence for this step.
            dt=dt,  # Advance the independent opposing-contact dwell.
            contacts_by_side=host._latest_hand_contacts,  # Match the exact raw sensor readings.
            curls_by_side=curls,  # Intent alone cannot support a carton.
            input_valid_by_side=valid,  # Loss of tracking suppresses inferred support.
            object_masses_kg={self.CARTON: 0.15},  # Use the selected shelf carton's mass in kilograms.
            contact_health=health,  # Keep unavailable and healthy empty reads distinct.
        )

    def _place_carton(
        self,
        wait_steps: int = 0,  # Additional supported observations after lifting clear of the source.
        offset_xy: tuple[float, float] = (0, 0),  # Offset from the receiving pad center in metres.
        yaw: float = 0,  # Angle about the vertical axis in degrees.
        *,
        physical: bool = True,  # Enable physical classifiers unless testing an assisted attachment.
    ) -> None:
        """Follow the same measured trajectory up to the last supported sample on the pad."""
        dt = self.DT  # Both grasp paths share the same pose sampling schedule.
        source = self.round.task.pickup_center  # Start at the authored pickup shelf.
        target = self.round.task.target_center  # Use the real deck height.
        placed = (target[0] + offset_xy[0], target[1] + offset_xy[1], target[2])  # Offset the landing center.
        half_angle = math.radians(yaw) / 2  # Convert the yaw angle to an upright unit quaternion.
        rotation = Gf.Quatd(math.cos(half_angle), Gf.Vec3d(0, 0, math.sin(half_angle)))  # Rotate about world Z.

        def tick(xyz: tuple[float, ...]) -> None:
            self.host._get_object_world_pose.return_value = Gf.Vec3d(*xyz), rotation  # Measure the selected yaw.
            if physical:  # An assisted attachment does not require a physical palm classifier.
                self._read_hands(self.HANDS)  # Refresh both loaded palms before each pose sample.
            self.round.update(dt)  # Exercise the full observer and scorer.

        def move(start: tuple[float, ...], end: tuple[float, ...]) -> None:
            steps = max(1, math.ceil(math.dist(start, end) / 0.04))  # Avoid teleport rejection.
            for i in range(1, steps + 1):  # Visit each endpoint once.
                tick(tuple(a + (b - a) * i / steps for a, b in zip(start, end)))  # Move at bounded speed.

        self.host._grasp_mode = "physical" if physical else "assisted"  # Exercise one support mechanism at a time.
        if physical:  # The two-hand monitor needs more than one 40 ms observation.
            tick(source)  # Start the 60 ms dwell on the pickup shelf.
        else:
            self.host._grabbed_objects_by_side = {"left": self.CARTON}  # Simulate a valid assisted attachment.
        tick(source)  # Arm the pickup at the source.
        lifted = (*source[:2], source[2] + 0.12)  # Clear the minimum lift requirement.
        move(source, lifted)  # Start the timed carry.
        self.assertEqual(self.round.status()["phase"], "carry")  # Validate the fixture before placement.
        for _ in range(wait_steps):  # Vary time without changing the final pose.
            tick(lifted)  # Keep the carton supported while waiting.
        above_target = (*placed[:2], lifted[2])  # Approach above the deck.
        move(lifted, above_target)  # Supply hand-supported progress toward the goal.
        move(above_target, placed)  # Lower the carton with support.
        self.assertEqual(self.round.status()["release_gate"], "held")  # A loaded placement must remain pending.
        if physical:  # The physical tests must reach the target through actual sustained palm evidence.
            self.assertTrue(self.host._bimanual_grasp_result.contact_supported)  # Neither hand can wrap alone.

    def _run_delivery(self, wait_steps: int, offset_xy: tuple[float, float], yaw: float = 0) -> dict:
        """Release the assisted attachment and wait on the same observed pad pose."""
        self._place_carton(wait_steps, offset_xy, yaw, physical=False)  # Reuse the original assisted trajectory.
        self.host._grabbed_objects_by_side = {}  # Release over the marked pad.
        for _ in range(20):  # Allow more than 600 ms to settle.
            self.round.update(self.DT)  # The host still reports the last placement pose.
        return self.round.status()  # Return both successful deliveries and rejected overhangs.

    def _observe(self, count: int, *, dt: float = DT, **inputs: tuple[str, ...] | str | float | bool) -> dict:
        """Hold the last observed pose while refreshing the simulated hand evidence at every physics step."""
        for _ in range(count):  # Use the simulation clock even when wall-clock execution is much faster.
            self._read_hands(dt=dt, **inputs)  # Feed both production classifiers before the observer callback.
            self.round.update(dt)  # Observe the stationary carton and current hand evidence.
        return self.round.status()  # Include any changes to the persistent score.

    def _assert_blocked(self, status: dict, reason: str) -> None:
        """A blocked release resets continuous credit and never publishes a result."""
        self.assertEqual(status["release_gate"], reason)  # Distinguish sensor failure from a measured touch.
        hint = "contact" if reason == "contact_unavailable" else "hands"  # Give the operator the right action.
        self.assertEqual(status["placement_hint"], hint)  # The status and shelf sign must agree.
        self.signs.return_value.update.assert_called_with("carry", hint=hint)  # Check the actual marker dispatch.
        self.assertEqual(status["phase"], "carry")  # Preserve the previous supported lift and placement.
        self.assertEqual(status["settle_progress"], 0.0)  # Require new, continuous clearance after recovery.
        self.assertEqual(status["completed_deliveries"], 0)  # Never increment a round prematurely.
        self.assertIsNone(status["best_time_s"])  # Keep interrupted attempts off the scoreboard.
        self.assertIsNone(status["last_delivery"])  # No placement result should exist either.

    def test_lost_tracking_and_one_remaining_palm_do_not_release_a_supported_carton(self) -> None:
        self._place_carton()  # Use real single-hand and opposing-palm support diagnostics through the carry.
        start = self.round.status()["elapsed_s"]  # The delivery timer should run while a hand is in the way.
        for sides, tracked in ((("left",), True), (("right",), True), (self.HANDS, False)):  # Test both hands.
            with self.subTest(sides=sides, tracked=tracked):  # Each case lasts longer than the settle time.
                status = self._observe(20, loaded=sides, tracking=tracked)  # Maintain 2 N per remaining palm.
                self.assertFalse(self.round._is_held())  # Contact alone cannot become positive grip evidence.
                self._assert_blocked(status, "hand_contact")  # An unsupported carton can still be touched.
        self.assertAlmostEqual(status["elapsed_s"], start + 60 * self.DT)  # Keep the attempt clock honest.
        clearing = self._observe(15, tracking=False)  # Healthy raw readings show 560 ms since first clearance.
        self.assertEqual(clearing["release_gate"], "clear")  # Hand tracking need not recover to prove clearance.
        self.assertIsNone(clearing["placement_hint"])  # Stop asking the wearer to remove unloaded hands.
        self.assertEqual(clearing["phase"], "settling")  # A full clean interval has not yet elapsed.
        self.assertAlmostEqual(clearing["settle_progress"], 0.56 / 0.60)  # Credit starts at observed clearance.
        final = self._observe(1, tracking=False)  # Reach the full 600 ms without a fresh pickup.
        self.assertEqual(final["phase"], "delivered")  # The pending placement now qualifies.
        self.assertEqual(final["completed_deliveries"], 1)  # Award exactly one completion.

    def test_contact_fault_cannot_substitute_for_release(self) -> None:
        self._place_carton()  # Start with a real supported set-down.
        status = self._observe(20, health="contact_read_error")  # Faults return empty hand lists for 800 ms.
        self._assert_blocked(status, "contact_unavailable")  # Absence of sensor data proves no clearance.
        recovered = self._observe(16)  # Healthy empty samples permit a fresh 600 ms settling interval.
        self.assertEqual(recovered["phase"], "delivered")  # No restart of the entire round is necessary.

    def test_substep_touch_or_fault_interrupts_partial_settling(self) -> None:
        self._place_carton()  # Leave the observed pose unchanged across every interruption.
        for reason, inputs in (  # Interrupt a window shorter than the observer's pose sampling period.
            ("hand_contact", {"loaded": ("left",), "force": 0.02, "gap": 0.002}),  # Inclusive sensor limits.
            ("contact_unavailable", {"health": "contact_buffer_full_or_overflow"}),  # Truncated sensor data.
        ):
            with self.subTest(reason=reason):  # Progress must return to zero after each interruption.
                partial = self._observe(10)  # Accumulate 360 ms of clear placement.
                self.assertGreater(partial["settle_progress"], 0.5)  # Confirm this is an in-progress placement.
                self._observe(1, dt=0.005, **inputs)  # A single bad physics step precedes the pose sample.
                blocked = self._observe(1, dt=0.035)  # The final read alone would look clear.
                self._assert_blocked(blocked, reason)  # Remember the blocker across the full 40 ms window.
        self.assertEqual(self._observe(15)["phase"], "settling")  # Never resume partial credit.
        self.assertEqual(self._observe(1)["phase"], "delivered")  # A complete uninterrupted dwell scores.

    def test_unrelated_or_unloaded_contact_allows_clearance(self) -> None:
        self._place_carton()  # Only the marked carton affects release evidence.
        for inputs in (  # Each case must leave an uninterrupted clear interval.
            {"path": self.OTHER},  # Even a supported grip on another carton is unrelated.
            {"force": 0.0},  # No measured load.
            {"force": 0.019},  # Below the minimum force for an occupied hand contact.
            {"gap": 0.0021},  # A predictive report outside the 2 mm threshold.
        ):
            with self.subTest(inputs=inputs):  # Four groups of four samples give 600 ms since clearance.
                status = self._observe(4, loaded=self.HANDS, **inputs)  # Exercise both hands on every sample.
                self.assertEqual(status["release_gate"], "clear")  # Ignore nonqualifying contact reports.
        self.assertEqual(status["phase"], "delivered")  # No spurious interruption is allowed.

    def test_assisted_mode_does_not_require_physical_sensors(self) -> None:
        self.host._contact_health = "not_prepared"  # Assisted mode does not initialize hand contact views.
        self.host._latest_hand_contacts = None  # No independent physical measurement is available.
        status = self._run_delivery(0, (0, 0))  # Attach and release the exact designated carton.
        self.assertEqual(status["release_gate"], "clear")  # Releasing the assisted joint is sufficient.
        self.assertEqual(status["phase"], "delivered")  # Keep the original assisted path working.

    def test_placement_hints_track_pose_regrip_and_clearance_without_repeated_writes(self) -> None:
        self._place_carton(physical=False)  # Use a supported placement to isolate the pose and release cues.
        x, y, z = self.round.task.target_center  # Move relative to the actual receiving deck.
        tilted = Gf.Quatd(math.cos(0.2), Gf.Vec3d(math.sin(0.2), 0, 0))  # Outside the 12-degree upright limit.
        display = self.signs.return_value.update  # Check the receiving sign without requiring a Kit viewport.

        def check(hint: str | None, *, dx: float = 0.0, dz: float = 0.0, tilt: bool = False) -> None:
            position = Gf.Vec3d(x + dx, y, z + dz)  # Keep consecutive moves inside the teleport threshold.
            rotation = tilted if tilt else Gf.Quatd(1)  # The ordinary pose is upright.
            self.host._get_object_world_pose.return_value = position, rotation  # Supply one observed pose.
            self.round.update(self.DT)  # Recompute the hint during the same timed attempt.
            status = self.round.status()  # Query the same values the operator sees via the status command.
            self.assertEqual(status["phase"], "carry")  # Guidance never awards placement credit.
            self.assertEqual(status["placement_hint"], hint)  # Compare observed pose with the resulting advice.
            display.assert_called_with("carry", hint=hint)  # Match the last shelf update exactly.

        check("hands")  # Correct pose, still attached.
        check("lower", dz=0.09)  # A high but centered carton needs lowering.
        check("center", dx=0.10, dz=0.09)  # Correct the overhang before lowering.
        check("upright", dx=0.10, dz=0.09, tilt=True)  # Prioritize tilt over footprint and height.
        check("lower", dz=0.09)  # Return above the deck while still supported.
        self.host._grabbed_objects_by_side.clear()  # Drop too high for a valid hand placement.
        check(None, dz=0.09)  # A falling carton cannot be lowered by the hand.
        check("regrip")  # Merely landing on the target is insufficient.
        writes = display.call_count  # A repeated cue should incur no new USD work.
        check("regrip")  # The landing pose remains unchanged.
        self.assertEqual(display.call_count, writes)  # Suppress unnecessary repeated shelf edits.
        self.host._grabbed_objects_by_side["left"] = self.CARTON  # Pick the same carton up again.
        check("regrip")  # A tap at rest cannot legitimize the preceding drop.
        check("lower", dz=0.04)  # Raise while supported before a deliberate set-down.
        check("hands")  # Releasing on the deck is now the only remaining action.
        self.host._grabbed_objects_by_side.clear()  # Detach the assisted joint on the target.
        self.round.update(self.DT)  # Begin the uninterrupted settling interval.
        display.assert_called_with("settling", hint=None)  # Remove the release advice immediately.
        self.assertIsNone(self.round.status()["placement_hint"])  # Status must clear with the sign.
        for _ in range(15):  # Finish the remaining 600 ms of stable placement.
            self.round.update(self.DT)  # No further motion or hand contacts.
        self.assertEqual(self.round.status()["phase"], "delivered")  # Recovery earns one valid completion.
        self.assertIsNone(self.round.status()["placement_hint"])  # No stale guidance on the result screen.

    def test_partial_or_invalid_hand_readings_cannot_prove_clearance(self) -> None:
        self._place_carton()  # Begin with a correctly supported placement.
        sample = self.host._latest_hand_contacts["right"][0]  # Keep one valid immutable palm as a template.
        self._read_hands()  # Clear all inferred support before exercising corrupted sensor data.
        malformed = (  # Hand contact records must supply the fields needed to establish clearance.
            replace(sample, normal_force_n=math.nan),  # NaN comparisons must not silently pass.
            replace(sample, normal_force_n=-1.0),  # A negative normal force is not a valid measurement.
            replace(sample, separation_m=math.inf),  # Infinite distance cannot establish a real gap.
            SimpleNamespace(object_path=self.CARTON),  # A truncated contact lacks force and separation.
            SimpleNamespace(normal_force_n=2.0, separation_m=0.0),  # Unknown contact identity.
        )
        unreadable = [None, {"left": []}, {"left": None, "right": []}]  # Both hands must have a valid list.
        unreadable.extend({"left": [], "right": [bad]} for bad in malformed)  # Corrupt the second hand only.
        for readings in unreadable:  # Verify all malformed forms fail closed without disabling the challenge.
            with self.subTest(readings=readings):
                self.host._latest_hand_contacts = readings  # Simulate missing or truncated physical evidence.
                self.round.update(self.DT)  # Leave a healthy reader status to exercise field validation.
                self._assert_blocked(self.round.status(), "contact_unavailable")  # Never treat it as empty.
                self.assertIs(self.host._delivery_challenge, self.round)  # Keep the observer active for recovery.

    def test_stale_supported_result_cannot_arm_pickup_on_contact_fault(self) -> None:
        source = self.round.task.pickup_center  # The supported result belongs to the marked carton.
        self.host._get_object_world_pose.return_value = Gf.Vec3d(*source), Gf.Quatd(1)  # Start on the shelf.
        for _ in range(2):  # Complete a genuine 60 ms support dwell before the observer starts.
            self._read_hands(self.HANDS)  # Build valid evidence without giving the task any armed sample.
        self.assertTrue(self.host._bimanual_grasp_result.contact_supported)  # Simulate a cached success.
        self.host._contact_health = "contact_read_error"  # The current read failed to refresh that result.
        self.host._latest_hand_contacts = {side: [] for side in self.HANDS}  # No valid supporting contacts.
        for height in (0.0, 0.06):  # This would be a valid supported pickup given fresh evidence.
            xyz = (*source[:2], source[2] + height)  # Cross the 5 cm lift threshold without teleporting.
            self.host._get_object_world_pose.return_value = Gf.Vec3d(*xyz), Gf.Quatd(1)  # Pose remains available.
            self.round.update(self.DT)  # Preserve the stale inferred support throughout both callbacks.
        status = self.round.status()  # Neither the lift nor the timer may have been credited.
        self.assertEqual(status["release_gate"], "contact_unavailable")  # Faults override stale support.
        self.assertEqual(status["phase"], "pickup")  # The sample cannot start a timed carry.
        self.assertEqual(status["elapsed_s"], 0.0)  # Keep the attempt clock unarmed.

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
