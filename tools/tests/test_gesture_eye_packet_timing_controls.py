# SPDX-License-Identifier: Apache-2.0

"""Exercise the preview's aggregate FACE timing observer without Kit or a network connection."""

from __future__ import annotations

import math  # Include invalid local timing readings.
import sys  # Import the production observer through the existing offline package.
import unittest  # Keep these regressions available under ordinary Python.
from pathlib import Path  # Find tools from any working directory.
from types import SimpleNamespace  # Supply generation-only samples for unusual stream transitions.
from unittest.mock import patch  # Restore the import path after loading test dependencies.

_TESTS = Path(__file__).resolve().parent  # Resolve both the packet encoder and the gesture lab.
with patch.object(sys, "path", [str(_TESTS.parent), str(_TESTS), *sys.path]):
    from gesture_lab.runtime.eye_packet_timing import EyePacketTiming  # Observe actual production counting.
    from gesture_lab.runtime.face_tracking_input import SteamLinkFaceInput  # Parse real OSC addresses in memory.
    from test_face_tracking_input_controls import bundle, eye_frame, frame, message  # Encode regional packets.


def _sample(full: int, eye: int | None, *, upper: bool = False, valid: bool = True) -> SimpleNamespace:
    """Supply only fields used by the observer and an unrelated private value that must never be exported."""
    return SimpleNamespace(sequence=full, eye_sequence=eye, eye_only=upper, valid=valid, private="ignore me")


class TestEyePacketTiming(unittest.TestCase):
    def test_real_split_stream_counts_one_completion_from_the_most_recent_pair(self) -> None:
        receiver = SteamLinkFaceInput(require_squint=True)  # Enable independent upper and full generations.
        timing = EyePacketTiming()  # The observer never obtains a socket or receiver reference.
        mouth = bundle(
            *(
                message("/sl/xrfb/facew/" + name, 0.0)
                for name in ("JawDrop", "MouthLeft", "MouthRight", "LipPuckerL", "LipPuckerR")
            ),  # Send all five lower-face weights without changing the eyes.
            message("/sl/xrfb/facec/LowerFace", 0.9),  # Complete the pending lower region.
        )
        complete = frame(LidTightenerL=0.1, LidTightenerR=0.1)  # All required eyes and mouth fields.
        for now, packet in (
            (1.00, complete),  # First observed generation is unknown.
            (1.05, complete),  # Both advance together.
            (1.10, eye_frame()),  # An eye pair arrives before the lower region.
            (1.13, eye_frame()),  # A newer pair supersedes the first pending observation.
            (1.14, None),  # A cached poll must not shift the timestamp.
            (1.15, mouth),  # Full frame completes 20 ms after the last observed eye pair.
            (1.16, None),  # Do not count a repeated full frame.
            (1.18, eye_frame()),  # A new pending pair can also be replaced by a complete frame.
            (1.21, complete),  # A newer eye pair and full face advance together on this poll.
        ):
            if packet is not None:
                self.assertTrue(receiver.ingest_packet(packet, now_s=now))  # Exercise real field assembly.
            sample = receiver.movement_snapshot(receiver.snapshot(now_s=now), now_s=now)  # Reuse one observation.
            self.assertTrue(sample.valid)  # No missing confidence or stale controls in this replay.
            timing.observe(sample, now)  # Consume only current counters.
        self.assertEqual(
            timing.status(),
            dict(full=4, together=2, delayed=1, unknown=1, upper_only=0, max_delay_ms=20),  # Exact public fields.
        )

    def test_fallback_does_not_recount_cached_eyes_or_join_a_previous_full_face(self) -> None:
        timing = EyePacketTiming()  # Keep upper-only counts independent of mouth completions.
        timing.observe(_sample(3, 8), 1.0)  # First full sample.
        timing.observe(_sample(3, 9), 1.1)  # New eyes while the full-frame counter is unchanged.
        timing.observe(_sample(9, 9, upper=True), 1.2)  # The same upper observation survives mouth loss.
        timing.observe(_sample(10, 10, upper=True), 1.3)  # Count just one genuinely new fallback pair.
        timing.observe(_sample(10, 10, upper=True), 1.4)  # Repeated fallback poll.
        timing.observe(_sample(4, 10), 1.5)  # A returning mouth starts an unknown timing interval.
        timing.observe(_sample(5, 11), 1.6)  # Ordinary pairing resumes here.
        self.assertEqual(
            timing.status(),
            dict(full=3, together=1, delayed=0, unknown=2, upper_only=1, max_delay_ms=None),
        )

    def test_interruptions_cannot_reuse_a_pending_timestamp(self) -> None:
        for reason, sample, now in (
            ("invalid", _sample(8, 12, valid=False), 1.12),  # A sensor failure clears the prior observation.
            ("missing", None, 1.12),  # The observer can be called while no sample is available.
            ("bad counter", _sample(8, True), 1.12),  # A flag cannot serve as a sequence number.
            ("nonfinite", _sample(8, 12), math.nan),  # Ignore impossible poll times.
            ("rewind", _sample(8, 12), 1.05),  # The poll clock reverses before full completion.
            ("eye restart", _sample(8, 1), 1.12),  # Only the upper counter restarts.
        ):
            with self.subTest(reason=reason):
                timing = EyePacketTiming()  # Isolate each interruption.
                timing.observe(_sample(8, 11), 1.0)  # Establish the full and upper reference.
                timing.observe(_sample(8, 12), 1.1)  # Start a pending delay.
                timing.observe(sample, now)  # Break continuity with the chosen interruption.
                eye = 1 if reason == "eye restart" else 12  # Preserve only the current upper generation.
                timing.observe(_sample(9, eye), 1.15)  # The old timestamp is no longer usable.
                self.assertEqual(timing.status()["unknown"], 2)  # Count no spurious timing samples.
                self.assertEqual(timing.status()["delayed"], 0)  # Never bridge a broken observation.
                self.assertIsNone(timing.status()["max_delay_ms"])  # Do not report a fabricated zero delay.

    def test_legacy_restarts_and_skipped_generations_count_only_observed_changes(self) -> None:
        timing = EyePacketTiming()  # Legacy inputs do not expose an independent upper counter.
        legacy = SimpleNamespace(sequence=0, valid=True)  # Counter zero and absent optional fields are valid.
        timing.observe(legacy, 1.0)  # First legacy observation.
        timing.observe(legacy, 1.01)  # A cached report adds nothing.
        timing.observe(_sample(5, 15), 1.02)  # The first dual counter has no comparable eye baseline.
        timing.observe(_sample(5, 16), 1.03)  # A pending upper observation precedes a full restart.
        timing.observe(_sample(0, 16), 1.04)  # The full counter alone restarts.
        timing.observe(_sample(4, 20), 1.05)  # Count one observed jump without inventing skipped polls.
        timing.observe(_sample(5, 20), 1.06)  # No pending upper observation remains.
        self.assertEqual(
            timing.status(),
            dict(full=5, together=1, delayed=0, unknown=4, upper_only=0, max_delay_ms=None),
        )

    def test_rounded_zero_maximum_and_finish_discard_private_state(self) -> None:
        timing = EyePacketTiming()  # Start with no timing data.
        timing.observe(_sample(1, 1), 0.0)  # Count an initial full face.
        for index, delay in enumerate((0.0, 0.0003, 0.0176, 0.005), 2):  # Include equal poll times.
            timing.observe(_sample(index - 1, index), float(index))  # Observe a fresh upper region first.
            timing.observe(_sample(index, index), index + delay)  # Complete with unchanged eye generation.
            expected = 0 if index < 4 else 18  # Round to the nearest millisecond, retaining the maximum.
            self.assertEqual(timing.status()["max_delay_ms"], expected)  # Zero and absent are distinct.
        timing.observe(_sample(5, 6), 5.2)  # Leave an incomplete pair at the end of the exercise.
        timing.finish()  # Drop pending times and identifiers.
        timing.finish()  # Repeated disarm and cleanup must be harmless.
        timing.observe(_sample(6, 6), 5.3)  # Never resume an ended study.
        timing.status()["full"] = 999  # The caller cannot mutate the live counters.
        self.assertEqual(
            timing.status(),
            dict(full=5, together=0, delayed=4, unknown=1, upper_only=0, max_delay_ms=18),
        )
        self.assertIsNone(timing._pending)  # Remove the incomplete observation's timestamp.
        self.assertIsNone(timing._last_full_poll)  # Remove the local poll clock.
        self.assertIsNone(timing._full_id)  # No full-face identifier survives.
        self.assertIsNone(timing._eye_id)  # No independent upper identifier survives.
