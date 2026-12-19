# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify that an OSC mouth completion cannot extend the observed duration of an eye gesture."""

from __future__ import annotations

import sys  # Resolve repository modules without installing the simulator package.
import unittest  # Run the same cases in the standalone and bundled Python suites.
from collections.abc import Callable  # Share one armed stream across distinct split-packet scenarios.
from dataclasses import replace  # Keep the launcher's recognition settings fixed across controller modes.
from pathlib import Path  # Find the local gesture lab from either test entry point.
from unittest.mock import patch  # Restore the import path immediately after loading the fixtures.

_TESTS = Path(__file__).resolve().parent  # Allow standalone discovery without assuming a working directory.
with patch.object(sys, "path", [str(_TESTS.parent), str(_TESTS), *sys.path]):
    from gesture_lab.engine import STARTER  # Ordinary hold thresholds from the facial launcher.
    from gesture_lab.hold_audit import _reference, _WEIGHTS  # Reuse the calibrated pulse before a deliberate wink.
    from gesture_lab.runtime import FacialLocomotion, FacialLocomotionConfig  # Actual decision and velocity logic.
    from gesture_lab.runtime.eye_calibration import _fit_full  # Apply measured eye timestamps to every prompt.
    from gesture_lab.runtime.face_tracking_input import EXPRESSION_NAMES, SteamLinkFaceInput  # Real packet counters.
    from test_face_tracking_input_controls import bundle, eye_frame, frame, message  # Encode OSC in memory.

_CASES = (  # At 20 Hz, these are the first ticks at or after each launcher's confirmation deadline.
    ("squint", "forward", 7),  # The last early eye packet spans 300 ms instead of the required 350 ms.
    ("left_wink", "turn_left", 4),  # A 150 ms closure falls short of 180 ms.
    ("right_wink", "turn_right", 5),  # A 200 ms closure falls short of 250 ms.
)


def _mouth_packet(left: float) -> bytes:
    """Complete the lower-face region without sending a single eye channel or upper confidence."""
    names = (name for name in EXPRESSION_NAMES if not name.startswith("EyesClosed"))  # Only mouth controls.
    return bundle(
        *(message(f"/sl/xrfb/facew/{name}", left if name == "MouthLeft" else 0.0) for name in names),
        message("/sl/xrfb/facec/LowerFace", 0.95),  # Complete the full counter with valid lower confidence.
    )


class TestFacialSplitDeadline(unittest.TestCase):
    """Drive the production Steam Link receiver and controller without sockets, Kit or an XR device."""

    def _stream(self, config: FacialLocomotionConfig, *, arm: bool = True) -> Callable[[int, bytes], tuple]:
        """Return a single-packet dispatcher, optionally armed by eight initial neutral observations."""
        receiver = SteamLinkFaceInput(require_squint=True)  # Enable independent eye and full-face generations.
        controller = FacialLocomotion(config)  # Never carry intent from a preceding mode or test.

        def dispatch(tick: int, packet: bytes) -> tuple:
            now = 10.0 + tick / 20  # Space complete or regional observations by 50 ms of wall time.
            self.assertTrue(receiver.ingest_packet(packet, now_s=now))  # Exercise the real OSC parser.
            full = receiver.snapshot(now_s=now)  # Verify that cached mouth data remains available.
            self.assertTrue(full.valid)  # This isolates split updates from eye-only fallback or tracking loss.
            sample = receiver.movement_snapshot(full, now_s=now)  # Match production coverage selection.
            command = controller.update(
                sample=sample,  # Preserve the receiver's independent generation counters.
                now_s=now,  # Gesture timing uses receipt time.
                dt=0.005,  # The moving policy uses simulation time.
                pose=(0.0, 0.0, 0.0),  # Fixed measured base permits physical step commands.
                linear_speed_m_s=0.0,  # Exclude drift from the confirmation boundary.
                yaw_speed_rad_s=0.0,  # Exclude uncommanded rotation.
                ready=True,  # Keep the XR session valid.
                enabled=True,  # FACE owns this entire replay.
            )
            return sample, command  # Check transport and action independently.

        if arm:  # The interrupted-rest test needs access to the unarmed controller.
            for tick in range(-8, 0):  # Supply more than the required 250 ms of observed rest.
                _, armed = dispatch(tick, frame(**_WEIGHTS["neutral"]))  # Refresh both regions together.
            self.assertTrue(armed.neutral_ready)  # An unarmed controller cannot demonstrate correct rejection.
        return dispatch  # Keep the independent upper and full counters for the duration of the scenario.

    def _split(
        self,
        config: FacialLocomotionConfig,
        pose: str,
        eye_tick: int,
        *,
        mouth_left: float = 0.0,
        next_pose: str = "neutral",
    ) -> tuple:
        """Return commands at the eye packet, its delayed mouth completion and the following complete sample."""
        dispatch = self._stream(config)  # Start from a freshly armed controller in the selected mode.
        weights = _WEIGHTS[pose]  # Each synthetic pose contains all four eye fields and no mouth input.
        for tick in range(eye_tick):  # Begin confirmation on a fresh whole-face sample at t=0.
            prior, pending = dispatch(tick, frame(**weights, MouthLeft=mouth_left))
            self.assertEqual(pending.activation_count, 0)  # No earlier sample reaches this deadline.
        eyes, early = dispatch(eye_tick, eye_frame(**weights))  # Refresh only the upper region.
        self.assertEqual(eyes.eye_sequence, prior.eye_sequence + 1)  # A genuine new pair arrived.
        self.assertEqual(eyes.sequence, prior.sequence)  # The lower region has yet to complete this frame.
        full, late = dispatch(eye_tick + 1, _mouth_packet(mouth_left))  # No new eye pair on this tick.
        self.assertEqual(full.sequence, eyes.sequence + 1)  # A complete face can now advance mouth commands.
        self.assertEqual(full.eye_sequence, eyes.eye_sequence)  # The eyes still describe the earlier time.
        _, following = dispatch(eye_tick + 2, frame(**_WEIGHTS[next_pose]))  # Reopen or begin a real wink.
        return early, late, following  # A step-mode wink can only fire on the subsequent reopening.

    def test_short_eye_effort_cannot_finish_on_a_late_mouth_packet(self) -> None:
        for mode in ("hold", "step"):  # Hold acts directly, while step turns require reopening.
            for preview in (True, False):  # Check action events as well as live velocity requests.
                config = replace(STARTER, control_mode=mode, preview=preview)  # Preserve the launcher's timing.
                for pose, action, deadline in _CASES:
                    with self.subTest(mode=mode, preview=preview, action=action):
                        for command in self._split(config, pose, deadline - 1):  # Only the mouth reaches deadline.
                            self.assertEqual(command.activation_count, 0)  # Never publish even a transient action.
                            self.assertNotEqual(command.state, "wink_release")  # Never arm a turn on reopening.
                            self.assertFalse(any(command.velocity))  # Physical mode must remain motionless too.

    def test_eye_packet_at_deadline_survives_a_later_mouth_completion(self) -> None:
        for mode in ("hold", "step"):  # Keep legitimate split gestures responsive in either mode.
            for preview in (True, False):
                config = replace(STARTER, control_mode=mode, preview=preview)  # Use exactly the previous settings.
                for pose, action, deadline in _CASES:
                    with self.subTest(mode=mode, preview=preview, action=action):
                        early, late, reopened = self._split(config, pose, deadline)  # Timely pair, later mouth.
                        self.assertEqual(early.activation_count, 0)  # The selected full-face clock still governs.
                        release = mode == "step" and action.startswith("turn")  # Step winks wait for reopening.
                        if release:
                            self.assertEqual(late.state, "wink_release")  # The completed eye interval qualifies.
                        active = reopened if release else late  # Inspect the first eligible output tick.
                        self.assertEqual(active.activated_action, action)  # No extra eye sample is required.
                        self.assertEqual(any(active.velocity), not preview)  # Only the moving profile emits intent.
                        self.assertEqual(reopened.activation_count, 1)  # One physical effort gets one activation.

    def test_valid_lower_face_command_still_finishes_on_its_own_packet(self) -> None:
        for mode in ("hold", "step"):  # A sidestep relies on the fresh mouth region.
            with self.subTest(mode=mode):
                config = replace(STARTER, control_mode=mode, preview=False)  # Inspect the actual motion request.
                _, late, _ = self._split(config, "neutral", 3, mouth_left=0.90)  # Mouth spans 200 ms, eyes 150.
                self.assertEqual(late.activated_action, "strafe_left")  # Do not impose an eye-action deadline.
                self.assertGreater(late.velocity[1], 0.0)  # Preserve the body-left axis and speed sign.

    def test_accepted_pre_wink_pulse_cannot_trigger_forward_when_the_mouth_lags(self) -> None:
        captures = _reference(20)  # Use complete five-prompt captures at 20 Hz.
        rows = captures["right_wink"]  # The wearer briefly tightens both lids before a deliberate right wink.
        rows[:7] = [_WEIGHTS["pulse"]] * 7  # The first and last tight observations span 300 ms.
        rows.pop(7)  # Only the mouth updates at 350 ms. The next eye pair arrives at 400 ms.
        times = {"right_wink": [i / 20 for i in range(80) if i != 7]}  # Preserve that missing eye observation.
        fit = _fit_full(captures, captures, times, STARTER.squint_confirm_s, {})  # Validate the measured timing.
        config = replace(STARTER, **fit["overrides"], preview=False)  # Replay with the actual fitted markers.
        for command in self._split(config, "pulse", 6, next_pose="right_wink"):  # Match the original onset.
            self.assertEqual(command.activation_count, 0)  # No Forward before the intended turn can confirm.
            self.assertFalse(any(command.velocity))  # The delayed mouth must not cause even a brief forward step.

    def test_split_eye_interruption_cannot_bridge_a_pending_step(self) -> None:
        config = replace(STARTER, control_mode="step", preview=False)  # A false step can outlast the gesture.
        for pose, action, deadline in _CASES:
            competing = "right_wink" if pose == "left_wink" else "left_wink"  # Supply a different direction.
            for interruption in ("neutral", "blink", competing):  # Reopening, closing or switching breaks intent.
                for split in (False, True):  # Restore the old expression in one or two regional packets.
                    with self.subTest(action=action, interruption=interruption, split=split):
                        dispatch = self._stream(config)  # Reproduce the same head start for each interruption.
                        for tick in range(deadline - 1):
                            prior, pending = dispatch(tick, frame(**_WEIGHTS[pose]))  # Establish a candidate.
                        self.assertEqual(pending.target, action)  # A real confirmation timer must have started.
                        change, stopped = dispatch(deadline - 1, eye_frame(**_WEIGHTS[interruption]))
                        self.assertEqual(change.sequence, prior.sequence)  # The mouth has yet to refresh.
                        self.assertEqual(change.eye_sequence, prior.eye_sequence + 1)  # The eyes have changed.
                        self.assertEqual(stopped.activation_count, 0)  # A regional conflict is never a command.
                        send = eye_frame if split else frame  # Exercise both ways of returning to the first pose.
                        _, returned = dispatch(deadline, send(**_WEIGHTS[pose]))  # Hit the old deadline exactly.
                        if split:  # Finish this second upper-face packet without updating the eyes once more.
                            self.assertEqual(returned.activation_count, 0)  # No action on the upper packet.
                            _, returned = dispatch(deadline + 1, _mouth_packet(0.0))  # Full clock advances.
                        self.assertEqual(returned.activation_count, 0)  # A stale squint cannot issue Forward.
                        self.assertNotEqual(returned.state, "wink_release")  # Never preserve a disjoint wink.
                        for tick in range(deadline + 2, deadline + 9):  # Let both eyes reopen and rest.
                            _, rest = dispatch(tick, frame(**_WEIGHTS["neutral"]))  # A turn would now fire.
                            self.assertEqual(rest.activation_count, 0)  # Include release-triggered movements.
                        self.assertTrue(rest.neutral_ready)  # A genuine new neutral restores normal operation.

    def test_complete_eye_update_can_interrupt_initial_neutral_before_the_mouth_arrives(self) -> None:
        for mode in ("step", "hold"):  # Both modes require uninterrupted relaxation before accepting a request.
            for interruption in ("blink", "squint"):  # Neither closure nor bilateral tightening is rest.
                with self.subTest(mode=mode, interruption=interruption):
                    config = replace(STARTER, control_mode=mode, preview=False)  # Use the ordinary 250 ms rest.
                    dispatch = self._stream(config, arm=False)  # No prior arming or controller history.
                    for tick in range(4):  # Complete neutral samples from 0 to 150 ms.
                        dispatch(tick, frame(**_WEIGHTS["neutral"]))  # Both regions are valid.
                    dispatch(4, eye_frame(**_WEIGHTS[interruption]))  # A complete eye change at 200 ms.
                    _, rest = dispatch(5, frame(**_WEIGHTS["neutral"]))  # The original deadline has passed.
                    self.assertFalse(rest.neutral_ready)  # The neutral interval must restart here.
                    for tick in range(6, 15):  # Even a long enough squint cannot activate while disarmed.
                        _, command = dispatch(tick, frame(**_WEIGHTS["squint"]))  # More than 350 ms.
                        self.assertEqual(command.activation_count, 0)  # Never emit a startup movement.

    def test_split_blink_cancels_confirmed_step_wink_but_real_reopening_still_works(self) -> None:
        config = replace(STARTER, control_mode="step", preview=False)  # A confirmed step wink waits for release.
        for pose, action, deadline in _CASES[1:]:  # Only left and right wink steps act on reopening.
            opposite = "left_wink" if pose == "right_wink" else "right_wink"  # The other lid must remain open.
            for ending in ("blink", opposite, "neutral"):  # A genuine reopening is the positive control.
                for split in (False, True):  # Follow the upper packet by full neutral or lower completion.
                    with self.subTest(action=action, ending=ending, split=split):
                        dispatch = self._stream(config)  # Establish a separate confirmed wink every time.
                        for tick in range(deadline + 1):
                            _, confirmed = dispatch(tick, frame(**_WEIGHTS[pose]))  # Meet the full duration.
                        self.assertEqual(confirmed.state, "wink_release")  # This is no longer a pending gesture.
                        _, upper = dispatch(deadline + 1, eye_frame(**_WEIGHTS[ending]))  # Reopen or conflict.
                        self.assertEqual(upper.activation_count, 0)  # Upper observations cannot launch a step.
                        if split:
                            _, lower = dispatch(deadline + 2, _mouth_packet(0.0))  # Complete the split sample.
                        _, rest = dispatch(deadline + 3, frame(**_WEIGHTS["neutral"]))  # Clear any remaining load.
                        command = lower if split else rest  # Only the first complete reopening should launch.
                        expected = action if ending == "neutral" else None  # Earlier conflicts cancel the turn.
                        self.assertEqual(command.activated_action, expected)  # Test the true activation event.
                        self.assertEqual(rest.activation_count, int(expected is not None))  # No delayed false turn.
                        self.assertEqual(any(rest.velocity), expected is not None)  # Check the moving output too.
