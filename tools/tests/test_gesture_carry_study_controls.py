# SPDX-License-Identifier: Apache-2.0

"""Exercise the boundaries between a reference, a lid effort, a repeated eye packet and a hand transition."""

from __future__ import annotations

import sys  # Find the pure runtime adapter in this checkout.
import unittest  # Exercise the observer without Kit or sensors.
from pathlib import Path  # Keep test discovery independent of the working directory.
from types import SimpleNamespace  # Isolate the published fields that can influence this observer.
from unittest.mock import patch  # Restore module search paths immediately after loading the adapter.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from gesture_lab.runtime.carry_eye_study import CarryEyeStudy  # Use the exact installed observer.


class TestCarryEyeStudy(unittest.TestCase):
    """Verify new packet timing separately from FACE classification and hand inference."""

    def setUp(self) -> None:
        self.study = CarryEyeStudy()  # No profile, camera, simulator or shared observation state.
        self.sequence = 0  # The producer owns the eye counter independently of the physics clock.
        self.now = 0.0  # Exact endpoints and floating-point sums should receive identical treatment.

    def tick(
        self,
        gesture: str = "neutral",
        *,
        step: float = 0.1,
        fresh: bool = True,
        support: str | None = "free",
        action: str | None = None,
        ray: bool = True,
        valid: bool = True,
        preview: bool = True,
        profile: int = 1,
        join: bool = True,
    ) -> None:
        """Dispatch the panel and then the contacts that the production host observes in one callback."""
        self.now += step  # Advance wall time on both fresh and repeated packets.
        self.sequence += int(fresh)  # Only fresh regional eye updates change the numerator or denominator.
        state = "preview" if preview else "active"  # Match the published controller mode.
        if action is None:
            state = "idle" if gesture == "neutral" else "confirming"  # Effort alone need not be a success.
        command = SimpleNamespace(state=state, neutral_ready=gesture == "neutral", target=action)
        right = 0.1 if gesture in ("neutral", "partial_squint") else 0.4  # Even a blink may have high lid bars.
        bars = {
            "LidTightenerL": dict(value=0.0 if gesture == "neutral" else 0.3, activation=0.3),
            "LidTightenerR": dict(value=right, activation=0.4),  # Check each eye against its own activation.
        }
        diagnostic = dict(gesture=gesture, valid=valid, bars=bars)  # Match the panel contract only.
        self.study.offer(command, diagnostic, self.now, self.sequence, ray, preview=preview, profile_token=profile)
        if join:
            self.study.consume(support)  # A skipped consumer is a real discontinuity in hand evidence.

    def run_ticks(self, count: int, gesture: str = "neutral", **options: object) -> None:
        for _ in range(count):  # At 10 Hz a half-second window includes six observed endpoints.
            self.tick(gesture, **options)

    def test_cached_polls_change_command_flags_but_never_the_eye_denominator(self) -> None:
        self.run_ticks(15, ray=False)  # Discard older rest and keep the nearest half second.
        self.tick("squint", action="turn_right")  # Capture a turn before confirmation of Forward.
        self.tick("squint", fresh=False, step=0.02, action="back", ray=False)  # Mouth-only action.
        self.tick("squint", fresh=False, step=0.01, action="forward")  # Overlap must survive aggregation.
        self.run_ticks(20, "squint", ray=False)  # A prolonged hold gets one row, never a moving average.
        result = self.study.status()
        self.assertEqual(len(result["rows"]), 1)
        row = result["rows"][0]
        self.assertEqual((row["baseline_samples"], row["baseline_missing"]), (6, 6))
        self.assertEqual((row["tight_samples"], row["tight_missing"]), (6, 5))
        self.assertTrue(row["turn"] and row["forward"] and row["other"])
        row.clear()  # Mutating a copy must leave the study and the next export intact.
        result["excluded"].clear()
        self.assertTrue(self.study.status()["rows"][0]["forward"])
        self.assertEqual(len(self.study.status()["excluded"]), 4)

    def test_aborted_rise_and_blink_cannot_bridge_quiet_time(self) -> None:
        for interruption in ("partial_squint", "blink"):
            with self.subTest(interruption=interruption):
                self.setUp()
                self.run_ticks(5)  # Only 400 ms before the disturbance.
                self.tick(interruption)
                self.run_ticks(3)  # Only 200 ms after it.
                self.run_ticks(15, "squint")
                self.assertEqual(self.study.status()["rows"], [])
                self.assertEqual(self.study.status()["excluded"]["baseline"], 1)

    def test_bounded_rise_and_irregular_endpoint_timing(self) -> None:
        self.run_ticks(3, step=0.25)  # The largest accepted gap gives a three-packet reference.
        self.tick("partial_squint", step=0.09)
        self.tick("squint", step=0.16)  # Exactly 250 ms after the last quiet frame.
        self.run_ticks(2, "squint", step=0.25)
        row = self.study.status()["rows"][0]
        self.assertEqual((row["baseline_samples"], row["tight_samples"]), (3, 3))
        self.assertFalse(any(row[key] for key in ("turn", "forward", "other")))  # Count misses too.
        self.run_ticks(6)
        self.tick("partial_squint", step=0.2)
        self.run_ticks(9, "squint")  # 300 ms after rest is too late.
        self.assertEqual(self.study.status()["excluded"]["baseline"], 1)
        self.assertEqual(len(self.study.status()["rows"]), 1)

    def test_unknown_hand_packet_cannot_be_reused_at_the_new_support_boundary(self) -> None:
        self.tick(support=None)  # The current packet arrived without sufficient hand evidence.
        self.tick(fresh=False, support="supported")  # A cached poll must not start the supported reference.
        self.run_ticks(5, support="supported")
        self.run_ticks(8, "squint", support="supported")
        self.assertEqual(self.study.status()["rows"], [])
        self.assertEqual(self.study.status()["excluded"]["baseline"], 1)

    def test_single_tick_interruptions_never_finish_an_earlier_effort(self) -> None:
        cases = (
            ("coverage", dict(valid=False)),  # Missing face tracking differs from a missing gaze ray.
            ("coverage", dict(step=0.251)),  # A new sample cannot heal a stale interval.
            ("coverage", dict(step=-0.002)),  # Reversed clocks require a new reference.
            ("coverage", dict(join=False)),  # A second offer cannot conceal a skipped hand callback.
            ("support", dict(support="supported")),  # A change of hands splits the observation.
            ("support", dict(support=None)),  # One unclassified contact tick is enough.
        )
        for reason, interruption in cases:
            with self.subTest(interruption=interruption):
                self.setUp()
                self.run_ticks(6)
                self.run_ticks(5, "squint")  # Stop one sample before completion.
                self.tick("squint", **interruption)
                self.run_ticks(10, "squint")
                self.assertEqual(self.study.status()["rows"], [])
                self.assertEqual(sum(self.study.status()["excluded"].values()), 1)
                self.assertEqual(self.study.status()["excluded"][reason], 1)

    def test_restarted_sequence_and_repeated_packet_break_an_ongoing_effort(self) -> None:
        self.run_ticks(6)
        self.run_ticks(4, "squint")
        self.sequence = 0  # Simulate the face receiver restarting.
        self.run_ticks(12, "squint")
        self.run_ticks(6)
        self.tick("squint")
        self.run_ticks(9, "squint", fresh=False)  # No fresh lids through the whole interval.
        self.run_ticks(6)
        self.run_ticks(3, "squint")
        self.tick("blink")  # High lid bars on a classified blink end the effort.
        self.assertEqual(self.study.status()["rows"], [])
        self.assertEqual(self.study.status()["excluded"], dict(coverage=2, short=1, support=0, baseline=0))

    def test_mode_and_profile_changes_start_separate_evidence(self) -> None:
        for preview, token in ((True, 1), (True, 2), (False, 2)):
            self.run_ticks(6, preview=preview, profile=token)
            self.run_ticks(6, "squint", action="forward", preview=preview, profile=token)
            result = self.study.status()
            self.assertEqual(result["mode"], "preview" if preview else "move")
            self.assertEqual(len(result["rows"]), 1)  # A prior fit or motion mode would bias this comparison.
            self.assertTrue(result["rows"][0]["forward"])
            self.assertNotIn("profile", result)  # Do not export any identifier.

    def test_finish_freezes_partial_attempt_and_reset_reopens_with_a_bounded_history(self) -> None:
        self.run_ticks(6)
        self.run_ticks(5, "squint")
        self.study.finish()  # Freeze before a late sample can complete the window.
        result = self.study.status()
        self.assertTrue(result["complete"])
        self.assertEqual(result["excluded"]["coverage"], 1)
        self.run_ticks(6)
        self.run_ticks(6, "squint")
        self.assertEqual(self.study.status(), result)
        self.study.reset()  # Reopen the next delivery with no results from the first.
        for _ in range(65):
            self.run_ticks(6)
            self.run_ticks(6, "squint")
        capped = self.study.status()
        self.assertFalse(capped["complete"])
        self.assertTrue(capped["limited"])
        self.assertEqual(len(capped["rows"]), 64)
        self.assertEqual(sum(capped["excluded"].values()), 0)
