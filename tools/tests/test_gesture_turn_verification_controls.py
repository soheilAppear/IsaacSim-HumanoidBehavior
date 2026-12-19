# SPDX-License-Identifier: Apache-2.0

"""Compare voluntary winks and competing squints using the actual preview recognizer."""

from __future__ import annotations

import sys  # Locate the checkout's offline runtime without importing Kit.
import unittest  # Run these deterministic replays without a headset.
from dataclasses import replace  # Change only the experiment setting or one timing threshold.
from pathlib import Path  # Allow discovery from any working directory.
from unittest.mock import patch  # Restore the surrounding runner's import path.

_TOOLS = Path(__file__).resolve().parents[1]  # Keep the test independent of the installed Isaac Sim.
with patch.object(sys, "path", [str(_TOOLS), *sys.path]):  # Scope the local package lookup to these imports.
    from gesture_lab.engine import STARTER  # Match the launcher thresholds used by the comparison lab.
    from gesture_lab.runtime import FacialLocomotion, FacialLocomotionConfig  # Exercise the actual state machine.
    from gesture_lab.runtime.face_tracking_input import FaceTrackingSample  # Preserve both receiver clocks.
    from gesture_lab.runtime.facial_locomotion import REQUIRED_WEIGHTS  # Include a quiet mouth in full-face mode.

_OPEN = dict(EyesClosedL=0.05, EyesClosedR=0.05, LidTightenerL=0.05, LidTightenerR=0.05)  # Arm both directions.
_TIGHT = dict(_OPEN, LidTightenerL=0.48, LidTightenerR=0.48)  # Meets both squint activation markers.
_BLINK = dict(_TIGHT, EyesClosedL=0.90, EyesClosedR=0.90)  # Trigger the longer post-blink confirmation.
_SIDES = (("L", "turn_left", 18, 0.40), ("R", "turn_right", 25, 0.24))  # Normal delay in ticks and held closure.


def _wink(side: str, closure: float = 0.65, *, tight: bool = True) -> dict:
    """Make the opposite lid independently relaxed or tight while keeping that eye open."""
    weights = dict(_TIGHT if tight else _OPEN)  # Give each pose independent channels.
    weights["EyesClosed" + side] = closure  # The wink and held levels use different markers on each side.
    weights["LidTightener" + side] = 0.48  # A unilateral wink naturally tightens its own lid.
    return weights  # Pass no gesture label into the controller.


class _Preview:
    """Replay one armed controller at 100 Hz so all launcher deadlines land on exact polls."""

    def __init__(self, verify: bool = True, *, full: bool = False, **options: object) -> None:
        config = replace(STARTER, verify_turns=verify, **options)  # Keep both branches in anchored preview.
        self.controller = FacialLocomotion(config)  # Never share recognition history between comparisons.
        self.full = full  # Full-face snapshots may complete later than their eye packets.
        self.tick = self.eye = self.face = 0  # Distinguish poll time from the most recent observations.
        self.hold(_OPEN, 26)  # Cover the full 250 ms neutral interval before the first test expression.

    def hold(self, weights: dict, count: int = 1, *, source: str = "both") -> list[str | None]:
        """Return every active action so even a single unwanted confirmation fails the comparison."""
        actions = []  # Preserve each poll, including silence.
        for _ in range(count):  # Elapsed time advances on cached polls too.
            self.tick += 1  # Avoid accumulating timing error at the comparison boundaries.
            if source in ("both", "eyes"):  # A mouth-only refresh cannot prove new closure.
                self.eye = self.tick
            if source in ("both", "mouth"):  # Independent eye packets can arrive before the full snapshot.
                self.face = self.tick
            now = 10 + self.tick / 100  # Use a realistic positive origin for both clocks.
            age = (self.tick - min(self.eye, self.face)) / 100  # The oldest required region governs freshness.
            sample = FaceTrackingSample(
                weights={**dict.fromkeys(REQUIRED_WEIGHTS, 0.0), **weights} if self.full else weights,  # Quiet mouth.
                valid=True,  # Test recognition independently of tracking loss.
                reason="synthetic",  # No device metadata or expected response enters the sample.
                received_at=now - age,  # A cached read keeps the original receipt time.
                age_s=age,  # Enforce real input validation on duplicate packets.
                confidence_upper=1.0,  # All four eye channels are present.
                confidence_lower=float(self.full),  # Only full snapshots contain valid mouth data.
                sequence=self.face if self.full else self.eye,  # Use the selected coverage clock.
                eye_only=not self.full,  # Exercise both receiver modes.
                eye_sequence=self.eye,  # A late full-face completion reuses the preceding eyes.
            )
            command = self.controller.update(  # Exercise the real preview, including its sample checks.
                sample=sample, now_s=now, dt=0.01, pose=None, linear_speed_m_s=0.0, yaw_speed_rad_s=0.0
            )
            if command.velocity != (0.0, 0.0, 0.0) or command.state == "fault":  # Silence must be intentional.
                raise AssertionError(command)  # Surface motion or a fault on the first offending poll.
            actions.append(command.target if command.state == "preview" else None)  # Ignore pending candidates.
        return actions  # Preserve exact timing for the baseline comparison.


class TestTurnVerification(unittest.TestCase):
    """Only disputed turn starts should require a fresh, late activation crossing."""

    def test_only_explicit_squint_hold_preview_can_opt_in(self) -> None:
        self.assertIs(FacialLocomotionConfig().verify_turns, False)  # Leave existing controllers unchanged.
        self.assertIs(STARTER.verify_turns, False)  # Keep an independent launch-like baseline.
        for invalid in (0, 1, "true", None):  # Even integer lookalikes must not alter recognition.
            with self.subTest(value=invalid), self.assertRaises(ValueError):
                replace(STARTER, verify_turns=invalid)  # Reject invalid types at configuration time.
        for change in ({"preview": False}, {"control_mode": "step"}, {"forward_gesture": "jaw"}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                replace(STARTER, verify_turns=True, **change)  # Exclude physical or unrelated gesture mappings.

    def test_unilateral_tightening_keeps_normal_wink_timing(self) -> None:
        for side, turn, delay, _ in _SIDES:  # Verify the independent left and right confirmation periods.
            for verify in (False, True):  # A clearly unilateral start should be unchanged.
                with self.subTest(side=side, verify=verify):
                    actions = _Preview(verify).hold(_wink(side, tight=False), delay + 1)  # Include the deadline.
                    self.assertEqual(actions, [None] * delay + [turn])  # Neither early nor delayed activation.

    def test_overlap_delays_strong_turn_then_preserves_held_release_band(self) -> None:
        for side, turn, delay, held in _SIDES:  # Each eye has its own activation and release markers.
            with self.subTest(side=side):
                baseline = _Preview(False).hold(_wink(side), delay + 1)  # Prove these poses normally turn early.
                self.assertEqual(baseline, [None] * delay + [turn])
                trial = _Preview()  # The optional branch must reconsider the same bilateral signal.
                self.assertEqual(trial.hold(_wink(side), 36), [None] * 35 + [turn])  # Verify after 350 ms.
                self.assertEqual(trial.hold(_wink(side, held), 10), [turn] * 10)  # Retain established hysteresis.
                self.assertEqual(trial.hold(_OPEN), [None])  # Relaxation still ends the turn immediately.

    def test_weakened_turn_requires_new_neutral_and_never_becomes_forward(self) -> None:
        for side, turn, delay, held in _SIDES:  # Reproduce an activation spike followed by a weaker held signal.
            with self.subTest(side=side):
                baseline = _Preview(False)  # First demonstrate the original turn on this exact sequence.
                baseline.hold(_wink(side))  # One strong observation seeds the original confirmation.
                self.assertEqual(baseline.hold(_wink(side, held), delay)[-1], turn)  # Original accepts the band.
                trial = _Preview()  # Replay the same spike with the additional check.
                self.assertEqual(trial.hold(_wink(side)), [None])  # No immediate activation.
                self.assertEqual(trial.hold(_wink(side, held), 35), [None] * 35)  # No transient unwanted action.
                command = trial.controller.command  # Inspect the published outcome at the exact deadline.
                self.assertEqual((command.state, command.target), ("awaiting_neutral", None))  # Veto both intents.
                self.assertEqual(trial.hold(_TIGHT, 50), [None] * 50)  # Opening only the eyes cannot yield Forward.
                trial.hold(_OPEN, 25)  # This spans 240 ms, one tick short of a fresh neutral interval.
                self.assertEqual(trial.hold(_wink(side), 40), [None] * 40)  # Do not reuse the old neutral interval.
                trial.hold(_OPEN, 26)  # A complete release permits an independent deliberate retry.
                self.assertEqual(trial.hold(_TIGHT, 36), [None] * 35 + ["forward"])  # A new genuine squint works.

    def test_mid_confirmation_overlap_survives_later_lid_relaxation(self) -> None:
        trial = _Preview()  # Start without competing lid tension.
        self.assertEqual(trial.hold(_wink("R", tight=False), 24), [None] * 24)  # Strong from the first packet.
        trial.hold(_wink("R"))  # One bilateral observation just before ordinary confirmation adds verification.
        actions = trial.hold(_wink("R", tight=False), 11)  # The same strongly held eye continues through 350 ms.
        self.assertEqual(actions, [None] * 10 + ["turn_right"])  # Credit prior intervals of this same candidate.

    def test_late_activation_uses_the_correct_eye_marker(self) -> None:
        for side, threshold, turn in (("L", 0.45, "turn_left"), ("R", 0.30, "turn_right")):
            with self.subTest(side=side):  # Apply the correct activation marker to a well-supported wink.
                trial = _Preview()  # Each eye has independent activation and release settings.
                self.assertEqual(trial.hold(_wink(side), 25), [None] * 25)  # Supply 240 ms of strong support.
                waiting = trial.hold(_wink(side, threshold - 0.01), 10)  # Dip into the release band through 340 ms.
                self.assertEqual(waiting, [None] * 10)  # Wait for a strong closing observation.
                self.assertEqual(trial.hold(_wink(side, threshold)), [turn])  # Exact activation at 350 ms counts.

    def test_isolated_peaks_cannot_substitute_for_a_sustained_wink(self) -> None:
        trial = _Preview()  # Both the first and last packets cross the right activation marker.
        trial.hold(_wink("R"))  # The first peak starts the timer.
        self.assertEqual(trial.hold(_wink("R", 0.24), 34), [None] * 34)  # No strong interval connects the peaks.
        self.assertEqual(trial.hold(_wink("R")), [None])  # Another peak at 350 ms must still be vetoed.
        self.assertEqual(trial.controller.command.state, "awaiting_neutral")  # Require a deliberate new attempt.

    def test_exactly_half_the_interval_needs_two_strong_endpoints(self) -> None:
        for ticks, expected in ((20, None), (21, "turn_left")):  # At 100 Hz, 21 observations span 200 ms.
            with self.subTest(strong_ticks=ticks):
                trial = _Preview(full=True, squint_confirm_s=0.40)  # Set an exact half-window boundary at 200 ms.
                trial.hold(_wink("L"), ticks)  # Count only intervals bracketed by strong fresh observations.
                trial.hold(_wink("L", 0.40))  # Neither transition into nor out of weakness counts.
                trial.hold(_wink("L", 0.40), 39 - ticks, source="cached")  # Few weak packets span much of the time.
                trial.hold(_wink("L"), source="eyes")  # The final isolated peak at 400 ms adds no duration.
                result = trial.hold(_wink("L"), source="mouth")  # The delayed face must not extend the eye span.
                self.assertEqual(result, [expected])  # Only 200 ms of support reaches the inclusive threshold.

    def test_early_eye_packets_cannot_pad_full_face_confirmation(self) -> None:
        trial = _Preview(full=True)  # Count strong duration only during the actual pending turn.
        trial.hold(_wink("R"), 10, source="eyes")  # The eyes lead the first complete face by 100 ms.
        trial.hold(_wink("R"), source="mouth")  # The ordinary candidate starts now.
        trial.hold(_wink("R"), 10)  # Only 100 ms of strong closure now lies within the window.
        trial.hold(_wink("R", 0.24), 24)  # Stay above release until just before the deadline.
        self.assertEqual(trial.hold(_wink("R")), [None])  # Counting the 100 ms lead would incorrectly qualify.

    def test_post_blink_and_squint_use_the_longer_deadline(self) -> None:
        for squint, delay in ((0.35, 50), (0.65, 65)):  # Either interval can dominate the post-blink decision.
            with self.subTest(squint=squint):
                trial = _Preview(squint_confirm_s=squint)  # Keep the launcher blink guard at 500 ms.
                self.assertEqual(trial.hold(_BLINK), [None])  # Bilateral closure must not start a command.
                actions = trial.hold(_wink("R"), delay + 1)  # Reopen one eye without a neutral sample.
                self.assertEqual(actions, [None] * delay + ["turn_right"])  # Never shorten either guard.

    def test_cached_and_split_face_polls_need_late_eye_evidence(self) -> None:
        for full in (False, True):  # Cover repeated snapshots and delayed full-face completion.
            with self.subTest(full=full):
                trial = _Preview(full=full)  # Advance to just before the verification deadline.
                wink = _wink("R")  # Strong closure must remain plausible on all packets.
                self.assertEqual(trial.hold(wink, 34), [None] * 34)  # Last ordinary poll at 330 ms.
                trial.hold(wink, source="eyes" if full else "both")  # Complete the eyes at 340 ms.
                cached = trial.hold(wink, source="mouth" if full else "cached")  # No new eyes at 350 ms.
                self.assertEqual(cached, [None])  # Neither poll may manufacture late confirmation.
                self.assertEqual(trial.hold(wink), ["turn_right"])  # A new pair after the deadline can qualify.

    def test_eye_overlap_before_first_face_completion_is_preserved(self) -> None:
        trial = _Preview(full=True)  # Full-face confirmation cannot yet begin on the eye clock alone.
        trial.hold(_wink("R"), source="eyes")  # The first complete eye packet shows both lids tight.
        trial.hold(_wink("R", tight=False), source="eyes")  # The same eye stays closed as the other lid relaxes.
        trial.hold(_wink("R", tight=False), source="mouth")  # This is the first complete face of that wink.
        actions = trial.hold(_wink("R", 0.24, tight=False), 35)  # Stay above release through verification.
        self.assertEqual(actions, [None] * 35)  # The early overlap must still prevent an unsupported turn.
        self.assertEqual(trial.controller.command.state, "awaiting_neutral")  # The veto requires a new release.

    def test_early_overlap_ends_on_fresh_release_or_direction_change(self) -> None:
        for next_pose in (_OPEN, _wink("L", tight=False)):  # Neither sample continues the original right wink.
            with self.subTest(next_pose=next_pose):
                trial = _Preview(full=True)  # Keep the full-face counter fixed until a new intent arrives.
                trial.hold(_wink("R"), source="eyes")  # Record an early overlap during a right wink.
                trial.hold(next_pose, source="eyes")  # A fresh eye pair ends that gesture before completion.
                actions = trial.hold(_wink("R", tight=False), 26)  # A new clean right turn begins on a full face.
                self.assertEqual(actions, [None] * 25 + ["turn_right"])  # Discard the earlier conflict.

    def test_split_reversal_requires_a_new_crossing_and_confirmation(self) -> None:
        for verify in (False, True):  # The ordinary and experimental previews share the candidate clock.
            for side, turn, delay, weak in _SIDES:  # Test both sides of the asymmetric wink settings.
                other = "L" if side == "R" else "R"  # The opposite gesture is a clear change of intent.
                for strength in (weak, 0.65):  # Check release-band retention and elapsed time independently.
                    with self.subTest(verify=verify, side=side, strength=strength):
                        trial = _Preview(verify, full=True)  # Keep the mouth clock separate from the eyes.
                        trial.hold(_wink(side), delay - 1)  # Stop just before the original turn could start.
                        trial.hold(_wink(other, tight=False), source="eyes")  # Reverse before the mouth updates.
                        result = trial.hold(_wink(side, strength, tight=False), delay + 1)  # Return immediately.
                        expected = turn if strength > weak else None  # Weak closure cannot seed another attempt.
                        self.assertEqual(result, [None] * delay + [expected])  # Never reuse the earlier timer.

    def test_fresh_eyes_can_interrupt_but_never_finish_neutral_on_their_own(self) -> None:
        trial = _Preview(full=True)  # Start from an armed controller with a separate mouth counter.
        trial.hold(_wink("R"))  # Seed a wink with a competing squint.
        trial.hold(_wink("R", 0.24), 35)  # Require a fresh neutral after the weak confirmation.
        trial.hold(_OPEN, 25)  # Observe 240 ms of relaxation, just shy of the required interval.
        trial.hold(_wink("R", tight=False), source="eyes")  # A complete eye pair interrupts the rest.
        trial.hold(_OPEN, 25)  # The old neutral period cannot contribute to this one.
        self.assertFalse(trial.controller.command.neutral_ready)  # Only 240 ms since the last interruption.
        trial.hold(_OPEN, source="eyes")  # The independent eye clock alone cannot complete full-face arming.
        self.assertFalse(trial.controller.command.neutral_ready)  # Still waiting for full coverage.
        trial.hold(_OPEN, source="mouth")  # A complete relaxed snapshot can now finish the new interval.
        self.assertTrue(trial.controller.command.neutral_ready)  # The participant may try another gesture.

    def test_partial_eye_update_cannot_invent_overlap(self) -> None:
        trial = _Preview(full=True)  # Start from an undisputed unilateral wink.
        trial.hold(_wink("R", tight=False))  # Begin the ordinary 250 ms confirmation period.
        trial.hold(_wink("R"), source="cached")  # A partial lid field changed without a complete eye packet.
        actions = trial.hold(_wink("R", tight=False), 24)  # Every complete packet still shows only one tight lid.
        self.assertEqual(actions, [None] * 23 + ["turn_right"])  # A partial reading cannot add verification delay.

    def test_partial_release_cannot_erase_observed_overlap(self) -> None:
        trial = _Preview(full=True)  # Only complete eye packets can establish a real release.
        trial.hold(_wink("R"))  # A complete frame contains the disputed right wink.
        trial.hold(_TIGHT, source="cached")  # Only EyesClosedR falls before the next complete packet.
        trial.hold(_wink("R", tight=False))  # Both complete observations still show strong right closure.
        actions = trial.hold(_wink("R", 0.24, tight=False), 35)  # Allow time for a restarted timer to finish.
        self.assertEqual(actions, [None] * 35)  # One intermediate field cannot exempt this turn from verification.
        self.assertEqual(trial.controller.command.state, "awaiting_neutral")  # Require a genuine release now.

    def test_reset_forgets_overlap_and_requires_rearming(self) -> None:
        trial = _Preview()  # Start a disputed left turn, then reset during verification.
        self.assertEqual(trial.hold(_wink("L"), 30), [None] * 30)  # The normal deadline has passed.
        trial.controller.reset()  # Mirror a controller restart without restarting the incoming eye clock.
        self.assertEqual(trial.hold(_wink("L"), 40), [None] * 40)  # Continued closure cannot reactivate itself.
        trial.hold(_OPEN, 26)  # Establish a completely new neutral interval.
        actions = trial.hold(_wink("L", tight=False), 19)  # No bilateral evidence belongs to this attempt.
        self.assertEqual(actions, [None] * 18 + ["turn_left"])  # Old overlap cannot delay an ordinary wink.
