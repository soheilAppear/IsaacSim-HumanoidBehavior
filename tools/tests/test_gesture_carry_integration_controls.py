# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Drive the delivery eye check through the host's FACE dispatch and physical grasp monitors without Kit."""

from __future__ import annotations

import math  # Keep the measured shelf transfer below the scorer's teleport threshold.
import os  # Verify the feature is opt-in even if the test runner inherited launcher settings.
import sys  # Resolve the same controller sources used by the offline gesture lab.
import unittest  # Keep the production observer and classifiers in the test.
from dataclasses import replace  # Vary the eye packet counter independently of full-face refreshes.
from pathlib import Path  # Resolve the tools directory independently of the current working directory.
from types import SimpleNamespace  # Supply the simulated contact reader boundary.
from unittest.mock import Mock, patch  # Substitute only external sensor, actuator and scene services.

import test_facial_integration_controls as facial  # Reuse the counted receiver and actual host command dispatch.
from humanoid_test_support import GRASP  # Create physical contacts in the same format as the solver.
from pxr import Gf, Sdf, Usd, UsdGeom  # Exercise the production observer's designated-carton lookup.
from test_warehouse_delivery_controls import DELIVERY  # Reuse the observer with Kit imports isolated.

_RAY = (Gf.Vec3d(0, 0, 1.5), Gf.Vec3d(1, 0, 0))  # Valid forward gaze, away from the FACE toggle.
_TIGHT = {"LidTightenerL": 0.55, "LidTightenerR": 0.54}  # Both eyes clear the ordinary activation thresholds.
_DT = 0.005  # The existing FACE fixture dispatches a 200 Hz physics step.


class TestCarryEyeIntegration(unittest.TestCase):
    """Pair an already-dispatched FACE command with the contacts measured later in the same physics callback."""

    def _start(self, *, enabled: bool = True, preview: bool = True) -> None:
        """Construct the real host, an in-memory warehouse and the normal order-one delivery callback."""
        self.face = facial.TestFacialIntegrationControls()  # Compose the fixture without inheriting its tests.
        with patch.dict(os.environ, {"G1_DELIVERY_CHALLENGE": "1"}):  # Isolate each launcher configuration.
            os.environ.pop("G1_DELIVERY_EYE_CHECK", None)  # Test the actual absent-variable default.
            if enabled:
                os.environ["G1_DELIVERY_EYE_CHECK"] = "1"  # Exercise the constructor's opt-in.
            self.face.setUp()  # Supply fresh neutral eye packets and a live simulated XR session.
            mode = "1" if preview else "0"  # Align both gaze and FACE ownership modes.
            self.face.use_retry_preview(G1_FACE_RETRY_PREVIEW="0", G1_FACE_PREVIEW=mode, G1_GAZE_PREVIEW=mode)
        self.host = host = self.face.ex  # Dispatch all subsequent commands through this same production host.
        self.assertEqual(host._delivery_eye_check, enabled)  # Verify the environment reaches the host.

        def fresh_eyes(*, now_s: float) -> object:
            frame = self.face.sample(now_s=now_s)  # The shared fixture also supports legacy full-face counters.
            return replace(frame, eye_sequence=frame.sequence)  # Each complete squint packet refreshes both eyes.

        host._facial_input.receiver.poll.side_effect = fresh_eyes  # Match SteamLinkFaceInput in squint mode.
        self.path = host._sample_box_root_path + "/Box_20"  # Match the actual shelf slot used by WarehouseDelivery.
        stage = Usd.Stage.CreateInMemory()  # Supply the minimum authored shelf metadata required by the observer.
        box = UsdGeom.Xform.Define(stage, self.path).GetPrim()  # Make the designated carton discoverable.
        box.CreateAttribute("g1:shelfIndex", Sdf.ValueTypeNames.Int).Set(2)  # Center rack.
        box.CreateAttribute("g1:shelfLevel", Sdf.ValueTypeNames.Int).Set(1)  # Upper deck.
        UsdGeom.Xform.Define(stage, "/World/G1_PackageShelves/Shelf_00/Deck_1")  # Receiving shelf.
        omni = Mock()  # Timeline, stage events and simulation callbacks are external Kit services.
        omni.timeline.TimelineEventType.STOP = 1  # Register the real observer's round reset callback.
        omni.usd.StageEventType.CLOSING = 1  # Register the observer's scene cleanup callback.
        omni.usd.get_context.return_value.get_stage.return_value = stage  # Return the real in-memory stage.
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
            from gesture_lab.runtime.carry_eye_study import CarryEyeStudy  # Supply the stripped runtime import.

        services = patch.multiple(
            DELIVERY,  # Restore the test loader's original namespace when this test is done.
            omni=omni,  # No USD application or timeline service is required.
            SimulationManager=Mock(),  # Manually dispatch the registered observer after each contact refresh.
            DeliveryMarkers=Mock(),  # The scene tests independently cover sign geometry.
            CarryEyeStudy=CarryEyeStudy,  # Use the production accumulator rather than a mock.
            create=True,  # Module imports are intentionally removed by the offline loader.
        )
        services.start()  # Install the local stand-ins before constructing the real observer.
        self.addCleanup(services.stop)  # Restore the fixture after its observer closes.
        self.delivery = DELIVERY.enable_delivery(host)  # Register through the standard opt-in entry point.
        self.addCleanup(self.delivery.close)  # Remove this observer without disturbing other tests.
        self.assertIs(host._delivery_challenge, self.delivery)  # The host must see the exact registered instance.
        self.assertEqual(isinstance(self.delivery.eye_study, CarryEyeStudy), enabled)  # No implicit study.
        self.xyz = self.delivery.task.pickup_center  # Begin on the actual source shelf.
        host._get_object_world_pose = Mock(side_effect=lambda path: (Gf.Vec3d(*self.xyz), Gf.Quatd(1)))
        host._last_physics_dt = _DT  # Both grasp controllers use the real simulation interval.
        host._xr_core = object()  # Enable the ordinary two-hand input path.
        host._get_xr_input_device = Mock(return_value=object())  # Both hands are optically tracked.
        curls = dict.fromkeys(GRASP.ACTUATOR_ROLES, 0.65)  # Curved intent alone does not count as support.
        host._get_hand_tracking_finger_curls = Mock(return_value=curls)  # Supply normalized optical flexion.
        host.g1.has_finger_control = Mock(return_value=True)  # Exercise the physical finger update.
        host.g1.get_finger_curls = Mock(return_value=curls)  # Return valid measured joints on both sides.
        host.g1.get_finger_joint_range = Mock(return_value=(0.0, 1.6))  # Bound the production compliance leads.
        host.g1.set_finger_curls = Mock()  # Stop at the actuator boundary.
        host._physical_object_masses = {self.path: 0.15}  # Match the authored mass in kilograms.
        self.sides = ()  # Both hands start clear of the carton.
        self.role = "palm"  # Individual cases can move the same opposing contacts onto the index fingers.
        self.object_path = self.path  # Swap only the contacted body for wrong-carton control cases.
        host._contact_reader = SimpleNamespace(read=Mock(side_effect=self._contacts))  # One read per physics tick.

    def _contacts(self, dt: float) -> tuple[dict, str]:
        """Supply measured contact forces, leaving both grasp decisions to the production monitors."""
        self.assertEqual(dt, _DT)  # A reused wall-clock interval would manufacture an earlier grasp.
        x, y, z = self.xyz  # Keep both contact points at the current observed carton height.
        hands = {"left": [], "right": []}  # Empty lists represent a healthy, unloaded measurement.
        for side, sign in (("left", 1), ("right", -1)):  # Opposing normals across the 24 cm wide box.
            if side in self.sides:  # One loaded hand interrupts a free baseline without qualifying a two-hand grip.
                hands[side].append(
                    GRASP.ContactSample(self.object_path, self.role, (x, y + sign * 0.12, z), (0, sign, 0), 2.0)
                )  # Two newtons on each side exceed the opposing-contact threshold.
        return hands, "ok"  # No tracked input or release verdict is invented here.

    def _steps(self, count: int, *, ray: bool = True, **weights: float) -> list[tuple]:
        """Supply fresh 25 Hz eye samples while following production FACE, fingers, delivery ordering."""
        host = self.host  # Use the host's receiver, tracked ray and existing contact reader.
        readers = (host._facial_input.receiver.poll, host._eye_gaze_tracker.read_control_ray, host._contact_reader.read)
        before = [reader.call_count for reader in readers]  # Repeated status calls must be observational too.
        host._eye_gaze_tracker.read_control_ray.return_value = _RAY if ray else None  # Keep the XR session active.
        trace = []  # Compare the actual decisions and velocities with an entirely disabled study.
        for _ in range(count):
            command = self.face.tick(elapsed=0.04, **weights)  # Dispatch a fresh FACE sample before reading hands.
            host._update_g1_fingers()  # Refresh the host's single-hand and two-hand classifiers.
            self.delivery.update(_DT)  # Consume exactly that offered decision after the current hand measurement.
            host.delivery_challenge_status()  # Reading the summary must not touch any sensor again.
            velocity = tuple(host._controller_command.tolist())  # Capture the buffer sent to the base controller.
            trace.append((command.state, command.target, command.velocity, velocity))  # Preserve each control tick.
            if host._facial_input.controller.config.preview:  # No pose may authorize motion during preview.
                self.face.assert_zero_buffers()  # Cover keyboard, controller and base velocity buffers.
        for reader, start in zip(readers, before):  # Count every dispatch source independently.
            self.assertEqual(reader.call_count - start, count)  # Never repoll eyes, face or hands for a report.
        self.assertIsNone(host._articulation_health_fault)  # A failed dispatch cannot masquerade as zero motion.
        return trace  # Return only command evidence for the on/off comparison.

    def _lift(self) -> None:
        self.sides = ("left", "right")  # Load both opposing contacts on the nominated carton.
        self._steps(24)  # Earn 60 ms of contact dwell and at least one supported pickup observation.
        self.assertTrue(self.host._bimanual_grasp_result.contact_supported)  # Verify the real monitor qualified.
        self.xyz = (*self.xyz[:2], self.xyz[2] + 0.08)  # Lift above 5 cm without teleporting.
        self._steps(8)  # Complete the next 30 Hz pose interval.
        self.assertEqual(self.delivery.status()["phase"], "carry")  # Verify the actual scorer owns the phase.

    def _pair(self) -> list[tuple]:
        trace = self._steps(18)  # Establish a fresh, relaxed baseline with the gaze ray present.
        trace.extend(self._steps(18, ray=False, **_TIGHT))  # Lose only gaze while both lids qualify for Forward.
        trace.extend(self._steps(5))  # Release the squint to close the observed episode.
        return trace  # Include all pending, active and release decisions.

    def _finish_delivery(self) -> None:
        """Use measured poses and the current two-hand grip to complete the production score."""
        target = self.delivery.task.target_center  # Follow the actual authored destination rather than a stub phase.
        for end in ((*target[:2], self.xyz[2]), target):  # Approach over the receiving deck, then lower by hand.
            start = self.xyz  # Interpolate each leg from its own initial position.
            intervals = math.ceil(math.dist(start, end) / 0.10)  # Bound each 35 ms displacement by ten centimeters.
            for step in range(1, intervals + 1):
                self.xyz = tuple(a + (b - a) * step / intervals for a, b in zip(start, end))  # Include the endpoint.
                self._steps(7)  # Seven physics ticks supply a complete observed pose window.
        self.sides = ()  # Both hands leave the designated box.
        self._steps(140)  # Allow a complete 600 ms clear placement after the first released pose sample.
        self.assertEqual(self.delivery.status()["phase"], "delivered")  # The research path never controls scoring.

    def test_preview_pairs_free_and_supported_with_missing_tight_gaze(self) -> None:
        self._start()  # Use anchored FACE preview without either of the earlier eye exercises.
        self._pair()  # Observe the neutral and tight intervals on the pickup shelf.
        self._lift()  # Move into the supported arm of this comparison through a genuine two-palm grasp.
        self._pair()  # Repeat exactly the same eye and gaze signals with the carton supported.
        check = self.host.delivery_challenge_status()["carry_eyes"]  # Use the public delivery status path.
        self.assertEqual(check["mode"], "preview")  # Never report an anchored trial as actual motion.
        self.assertEqual([row["support"] for row in check["rows"]], ["free", "supported"])  # One of each.
        for row in check["rows"]:
            self.assertEqual(row["baseline_samples"], 14)  # Thirteen 40 ms intervals cover the 500 ms reference.
            self.assertEqual(row["tight_samples"], 14)  # Count both boundary observations once per effort.
            self.assertEqual(row["baseline_missing"], 0)  # Every neutral reading included a tracked ray.
            self.assertEqual(row["tight_missing"], row["tight_samples"])  # Count every missing ray while tight.
            self.assertTrue(row["forward"])  # Recognition still selected Forward during loss of gaze.
            self.assertFalse(row["turn"] or row["other"])  # No turn or unrelated action was introduced.
        self.assertFalse(check["complete"])  # The open attempt remains available for more observations.
        self._finish_delivery()  # Freeze only when the normal placement and release requirements are met.
        final = self.host.delivery_challenge_status()["carry_eyes"]  # The score owns the completion flag.
        self.assertTrue(final["complete"])  # A delivered attempt has a final summary.
        self.assertEqual(final["rows"], check["rows"])  # Completing the task invents no additional eye observations.
        self.delivery.reset()  # Simulate a fresh delivery attempt with the same observer.
        reset = self.host.delivery_challenge_status()["carry_eyes"]  # No previous support or mode may leak.
        self.assertEqual(reset["rows"], [])  # Clear stored aggregates on reset.
        self.assertIsNone(reset["mode"])  # The next attempt can run a different control configuration.
        self.assertFalse(reset["complete"] or reset["limited"])  # Reopen the recording budget.
        self.assertFalse(any(reset["excluded"].values()))  # Independent attempts start with clean counters.

    def test_default_off_and_opted_in_move_commands_are_identical(self) -> None:
        self._start(enabled=False, preview=False)  # Use a missing opt-in variable, including during construction.
        self.assertIsNone(self.delivery.eye_study)  # Ordinary delivery allocates no research observer.
        ordinary = self._pair()  # Capture actual control transitions before enabling the experiment.
        self.assertIsNone(self.host.delivery_challenge_status().get("carry_eyes"))  # No study payload by default.
        self.assertTrue(any(row[3][0] > 0 for row in ordinary))  # Exercise a genuine forward velocity request.
        self._start(preview=False)  # Rebuild the same physical control configuration with the experiment enabled.
        self.assertEqual(self._pair(), ordinary)  # No additional motion, inhibited command or timing change.
        check = self.host.delivery_challenge_status()["carry_eyes"]  # This run should also have collected data.
        self.assertEqual(check["mode"], "move")  # Label the observed motion configuration correctly.
        self.assertEqual(len(check["rows"]), 1)  # The disabled control supplied no baseline to this run.
        self.assertTrue(check["rows"][0]["forward"])  # Observe the real Forward decision without affecting it.

    def test_lost_offer_or_brief_palm_cannot_bridge_incomplete_intervals(self) -> None:
        self._start()  # Begin with healthy free hands and fresh neutral evidence.
        for reason in ("coverage", "support"):  # Separate missing FACE dispatch from changed physical support.
            self._steps(18)  # Earn another complete neutral baseline for each interruption.
            self._steps(7, **_TIGHT)  # Remain below the required 500 ms of continuous tight evidence.
            if reason == "coverage":
                self.delivery.update(_DT)  # No new FACE offer on this step, despite a valid last command.
            else:
                self.sides = ("left",)  # One loaded palm invalidates free hands without ever lifting the box.
                self._steps(1, **_TIGHT)  # One 5 ms contact can fall between two 30 Hz pose samples.
                self.sides = ()  # Return to empty hands before finishing the partial hold.
            self._steps(8, **_TIGHT)  # The two pieces together exceed the minimum only if wrongly joined.
            self._steps(5)  # Close any unfinished episode.
            check = self.delivery.status()["carry_eyes"]  # Read the rejection through the public observer.
            self.assertEqual(check["rows"], [])  # A lost interval cannot become a complete pair.
            self.assertGreater(check["excluded"][reason], 0)  # Record the correct interruption cause.

    def test_supported_phase_requires_both_hands_on_the_selected_carton(self) -> None:
        self._start()  # Keep the same physical scene and active FACE controller throughout.
        self._steps(18)  # A complete free baseline must expire when the grasp starts.
        self._lift()  # Establish an authentic carry before removing target support.
        self._steps(18, **_TIGHT)  # Tighten immediately, before a full supported reference is available.
        check = self.delivery.status()["carry_eyes"]  # A quiet pre-lift window cannot qualify a loaded effort.
        self.assertEqual(check["excluded"]["baseline"], 1)  # Exclude the prolonged effort only once.
        self.assertEqual(check["rows"], [])  # Never mix hands-free and supported samples in one pair.
        self.sides = ("right",)  # The carry phase alone must not substitute for opposing hand contacts.
        self._pair()  # Attempt a recording with only one loaded palm.
        self.sides = ("left", "right")  # Reestablish two-handed support on the wrong object.
        self.object_path = self.host._sample_box_root_path + "/Box_21"  # Distinct neighboring carton.
        self._pair()  # A real but unrelated bimanual grip still cannot qualify.
        grip = self.host._bimanual_grasp_result  # Validate the negative control itself.
        self.assertTrue(grip.contact_supported)  # The grasp detector did recognize support.
        self.assertEqual(grip.object_path, self.object_path)  # Verify the supporting contacts' actual identity.
        self.assertEqual(self.delivery.status()["carry_eyes"]["rows"], [])  # Reject both ineligible conditions.

    def test_opposing_index_fingers_qualify_but_one_hand_cannot_add_a_pair(self) -> None:
        self._start(preview=False)  # Check real movement requests without attaching a walking actor.
        self.role = "index"  # Neither palm contacts the designated carton.
        self._lift()  # Require the normal two-hand dwell and the scorer's supported lift.
        grip = self.host._bimanual_grasp_result  # Inspect the actual production classification.
        self.assertEqual(grip.contact_count_by_side, {"left": 1, "right": 1})  # Exactly one finger per hand.
        self.assertEqual(grip.normal_force_n_by_side, {"left": 2.0, "right": 2.0})  # Both contacts are loaded.
        self.assertFalse(any(g.contact_supported for g in self.host._physical_grasp_results.values()))
        supported = self._pair()  # Supply the ordinary neutral and squint intervals during this grip.
        self.assertTrue(any(target == "forward" and v[0] > 0 for _, target, _, v in supported))  # Real command.
        rows = self.delivery.status()["carry_eyes"]["rows"]  # The measured pair must retain this hand context.
        self.assertEqual([(row["support"], row["forward"]) for row in rows], [("supported", True)])
        self.sides = ("left",)  # The right index finger lets go while the mission remains in carry.
        self.assertEqual(self._pair(), supported)  # Losing support alone cannot change the FACE command trace.
        self.assertFalse(self.host._bimanual_grasp_result.contact_supported)  # Verify the single-hand control.
        self.assertEqual(self.delivery.status()["carry_eyes"]["rows"], rows)  # No second supported observation.

    def test_blink_and_mouth_only_refreshes_cannot_count_as_sustained_tightening(self) -> None:
        self._start()  # Feed the same validated controller used for ordinary squint recognition.
        self._steps(18)  # Establish a clean neutral reference.
        self._steps(18, EyesClosedL=0.9, EyesClosedR=0.9, **_TIGHT)  # Bilateral closure takes blink priority.
        self.assertEqual(self.delivery.status()["carry_eyes"]["rows"], [])  # High tension alone is insufficient.
        self._steps(24)  # Recover from the blink and build another full reference.
        eye = self.face.sequence + 1  # Simulate one fresh eye packet followed by mouth-only refreshes.

        def mouth_only(*, now_s: float) -> object:
            frame = self.face.sample(now_s=now_s)  # Advance the full-face counter and receipt clock normally.
            return replace(frame, eye_sequence=eye)  # Reuse the eye generation on every later refresh.

        self.host._facial_input.receiver.poll.side_effect = mouth_only  # Keep the existing counted receiver.
        self._steps(18, ray=False, **_TIGHT)  # Outlast both the stale interval and minimum observation duration.
        check = self.delivery.status()["carry_eyes"]  # This effort had only one distinct tight eye sample.
        self.assertEqual(check["rows"], [])  # Cached eye values cannot create 500 ms of fresh effort.
        self.assertGreater(check["excluded"]["coverage"], 0)  # Explain the gap separately from gaze loss.

    def test_optional_observer_failure_preserves_active_motion_and_delivery(self) -> None:
        for boundary in ("offer", "consume"):  # Isolate both the FACE callback and the later hand callback.
            with self.subTest(boundary=boundary):
                self._start(preview=False)  # Exercise the moving configuration with the optional study enabled.
                self._steps(18)  # Build a clear neutral reference.
                prior = self._steps(12, **_TIGHT)[-1]  # Execute the real Forward command before inducing failure.
                self.assertGreater(prior[3][0], 0.0)  # Confirm a nonzero velocity was published.
                with patch.object(self.delivery.eye_study, boundary, side_effect=RuntimeError("test failure")):
                    after = self._steps(1, **_TIGHT)[0]  # Fail during an active, unchanged input.
                self.assertEqual(after, prior)  # Analysis cannot stop or change the movement request.
                self.assertIsNone(self.delivery.eye_study)  # Retire the failed observer and any partial evidence.
                self.assertIs(self.host._delivery_challenge, self.delivery)  # Leave the scoring callback attached.
                self._lift()  # A subsequent supported pickup still starts a real delivery.
