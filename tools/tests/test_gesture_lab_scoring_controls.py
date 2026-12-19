# SPDX-License-Identifier: Apache-2.0

"""Exercise gesture lab metrics using short synthetic eye-command timelines."""

from __future__ import annotations

import math  # Supply a nonfinite timestamp in the malformed-trace regression.
import sys  # Discover tools without requiring an installed package.
import unittest  # Run with either host Python or the Isaac Sim test runner.
from pathlib import Path  # Locate the repository even when discovery runs elsewhere.
from unittest.mock import patch  # Restore the test runner's import path after loading the scorer.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from gesture_lab.scoring import score_trial, summarize  # Use the actual host implementation.


def _trace(action: str | None = "forward") -> list[dict]:
    """Create an armed trial with a 200 ms first response and 100 ms release delay."""
    return [
        {
            "t": (tick - 2) / 10,  # The cue begins on the third observation.
            "phase": "arm" if tick < 2 else "prompt" if tick < 6 else "release",  # Release begins at 400 ms.
            "valid": True,  # Start with complete coverage.
            "fresh": True,  # Each tick represents a new receiver sequence.
            "ready": tick > 0,  # The final arm frame establishes readiness.
            "action": action if 4 <= tick <= 6 else None,  # Carry the active command one tick into release.
        }
        for tick in range(9)
    ]


class TestGestureLabScoring(unittest.TestCase):
    """Separate recognition errors from tracking loss and missing evidence."""

    def test_correct_reaction_and_release(self) -> None:
        """Check cue-relative times, including true zero latency."""
        row = score_trial("squint", _trace())  # Measure a normal delayed hold.
        self.assertTrue(row["correct"])  # A short carryover into release is allowed.
        self.assertEqual(row["latency_ms"], 200.0)  # Latency starts at the cue, after arming.
        self.assertEqual(row["release_ms"], 100.0)  # Release starts with the first release tick.
        frames = _trace("turn_left")  # Keep the same durations but change direction.
        frames[2]["action"] = "turn_left"  # Make the first in-prompt observation a hit.
        frames[6]["action"] = None  # Clear at the release boundary.
        immediate = score_trial("left_wink", frames)
        self.assertEqual(immediate["latency_ms"], 0.0)  # Zero must survive serialization.
        self.assertEqual(immediate["release_ms"], 0.0)  # Immediate release has a real measurement.

    def test_turn_after_correct_forward_is_an_error(self) -> None:
        """A first-response confusion matrix alone would miss this failure."""
        frames = _trace()  # First activate the correct command.
        frames[5]["action"] = "turn_right"  # An unintended turn follows during the same prompt.
        row = score_trial("squint", frames)
        self.assertEqual(row["observed"], "forward")  # Preserve the first response.
        self.assertEqual(row["outcome"], "wrong")  # Reject the entire trial.
        self.assertEqual(row["unexpected"], ["turn_right"])  # Preserve the offending direction.
        summary = summarize([row])
        self.assertEqual(summary["confusion"]["squint"]["forward"], 1)  # One first response.
        self.assertEqual(summary["squint_turns"], 1)  # One unintended turn.
        self.assertIsNone(summary["latency_median_ms"])  # Failed trials cannot lower latency.

    def test_one_tick_pulse_and_continuous_hold(self) -> None:
        """Preserve activation success while distinguishing brief output from a sustained hold."""
        clean = score_trial("squint", _trace())  # Active from 200 ms to the 400 ms release cue.
        self.assertEqual(clean["hold_ms"], 200.0)  # The 100 ms of release lag lies outside the cue.
        self.assertIs(clean["held_at_release"], True)  # The final prompt poll still requested Forward.
        self.assertEqual(clean["continuity"], 1.0)  # The reaction delay is excluded from continuity.
        frames = _trace(None)  # Introduce a pulse shorter than the nominal 100 ms polling interval.
        frames[4]["action"] = "forward"  # Start the pulse at 200 ms.
        frames[5]["t"] = 0.225  # Observe the stop 25 ms later.
        pulse = score_trial("squint", frames)  # One active tick still counts as an activation.
        self.assertTrue(pulse["correct"])  # Preserve the original classification.
        self.assertEqual(pulse["hold_ms"], 25.0)  # Integrate the actual irregular interval.
        self.assertIs(pulse["held_at_release"], False)  # The pulse ended before the release cue.
        self.assertAlmostEqual(pulse["continuity"], 0.125)  # Only 25 of 200 ms were active.

    def test_blink_pause_and_resume(self) -> None:
        """Count both active intervals but exclude the intervening blink."""
        frames = _trace()  # Forward resumes at 200 ms and persists until release.
        frames[2]["action"] = "forward"  # An initial hold lasts from 0 to 100 ms before the blink pause.
        resumed = score_trial("squint", frames)  # A blink can briefly interrupt an otherwise successful hold.
        self.assertEqual(resumed["hold_ms"], 300.0)  # Sum both intervals through the first release poll.
        self.assertIs(resumed["held_at_release"], True)  # The action did recover before release.
        self.assertAlmostEqual(resumed["continuity"], 0.75)  # Exclude the 100 ms pause from active time.
        frames[3]["action"] = "turn_left"  # An unintended turn during the pause fails the trial.
        wrong = score_trial("squint", frames)  # Still measure the requested action independently.
        self.assertEqual(wrong["hold_ms"], 300.0)  # Wrong-direction motion must not earn active time.
        summary = summarize([resumed, wrong, score_trial("squint", _trace())])  # Two passes and one failure.
        self.assertEqual(summary["held_at_release"], 3)  # All three ended with the expected output.
        self.assertAlmostEqual(summary["continuity_median"], 0.875)  # Median of the two correct trials.

    def test_hold_eligibility_includes_misses(self) -> None:
        """A valid miss contributes zero time while missing evidence has no duration."""
        miss = score_trial("right_wink", _trace(None))  # A fully observed cue elicited no response.
        self.assertEqual(miss["hold_ms"], 0.0)  # The wearer had an opportunity to activate.
        self.assertIs(miss["held_at_release"], False)  # A miss remains in the final hold denominator.
        self.assertIsNone(miss["continuity"])  # There is no onset from which to measure continuity.
        unarmed = _trace()  # Test arming separately from tracking health.
        unarmed[1]["ready"] = False  # The cue began before arming finished.
        rows = [score_trial("squint", unarmed), score_trial("squint", _trace()[:6])]  # Missing release coverage.
        rows.append(score_trial("rest", _trace(None)))  # Silence cannot demonstrate a sustained movement.
        for row in rows:  # Ineligible records must not bias a hold summary.
            for key in ("hold_ms", "held_at_release", "continuity"):
                self.assertIsNone(row[key], key)  # Blank measurements differ from genuine zero-duration holds.
        summary = summarize([miss, *rows])  # Only the missed wink was eligible.
        self.assertEqual(summary["hold_eligible"], 1)  # Preserve the failed opportunity.
        self.assertEqual(summary["held_at_release"], 0)  # No eligible command persisted.
        self.assertIsNone(summary["continuity_median"])  # No correct motion trial contributed a value.

    def test_no_command_requires_tracking_and_readiness(self) -> None:
        """Silence cannot count as reliable rejection during an interruption."""
        for prompt in ("blink", "rest"):  # Both intended no-action controls need evidence.
            with self.subTest(prompt=prompt):
                self.assertTrue(score_trial(prompt, _trace(None))["correct"])  # Tracked neutral behavior.
                frames = _trace(None)
                frames[3]["valid"] = False  # Missing tracking during the cue.
                self.assertEqual(score_trial(prompt, frames)["outcome"], "invalid")
                frames = _trace(None)
                frames[1]["ready"] = False  # The pre-cue neutral requirement was never met.
                self.assertEqual(score_trial(prompt, frames)["outcome"], "unarmed")
        self.assertEqual(score_trial("squint", _trace(None))["outcome"], "miss")  # Valid, armed and silent.

    def test_stale_or_missing_windows_are_inconclusive(self) -> None:
        """Check stale polling within a window, across its tail and across an absent phase."""
        for stale in ((3, 4), (6, 7, 8), (0, 1)):  # Include a 300 ms gap with otherwise fresh prompt frames.
            frames = _trace(None)
            for index in stale:
                frames[index]["fresh"] = False  # Repeated polls do not refresh the observation.
            self.assertEqual(score_trial("rest", frames)["outcome"], "invalid")
        for frames in ([], _trace(None)[:6], _trace(None)[2:]):  # Empty, no release and no arm.
            self.assertFalse(score_trial("blink", frames)["coverage_ok"])

    def test_wrong_phase_and_held_past_end(self) -> None:
        """Disallow early starts, release-only activations, restarts and stuck commands."""
        for active, outcome in (
            ((1, 4), "premature"),  # Before the cue and again during it.
            ((6,), "late"),  # Only during release.
            ((4, 7), "late"),  # An otherwise correct response followed by a restart.
            ((4, 5, 6, 7, 8), "stuck"),  # Still active in the final release frame.
        ):
            with self.subTest(active=active):
                frames = _trace(None)
                for index in active:
                    frames[index]["action"] = "turn_right"  # Correct direction with invalid timing.
                self.assertEqual(score_trial("right_wink", frames)["outcome"], outcome)

    def test_summary_retains_overlapping_failures(self) -> None:
        """Include failed attempts in the denominator and count wrong actions once per trial."""
        false_start = _trace("turn_right")
        false_start[0]["valid"] = False  # A gesture can be wrong and have incomplete tracking.
        false_start[1]["ready"] = False  # Arming failure is independently visible.
        rows = [score_trial("blink", false_start), score_trial("rest", _trace("turn_left"))]
        rows.append(score_trial("right_wink", _trace("turn_right")))  # A single valid active trial.
        rows.append(score_trial("rest", _trace(None)))  # A single valid inactive trial.
        result = summarize(rows)
        self.assertEqual(result["accuracy"], 0.5)  # Two passes from four trials.
        self.assertEqual(result["outcomes"]["wrong"], 2)  # Both unintended movements are retained.
        for key in ("blink_false_starts", "rest_false_starts", "invalid", "unarmed"):
            self.assertEqual(result[key], 1, key)  # Overlapping failures need separate counts.
        self.assertEqual(result["latency_p95_ms"], 200.0)  # One sample has a defined nearest rank.
        self.assertEqual(result["release_median_ms"], 100.0)
        self.assertIsNone(summarize([])["accuracy"])  # Empty data cannot imply measured performance.

    def test_latency_percentiles_use_measured_values(self) -> None:
        """Check an even median and a nearest-rank tail with a slower outlier."""
        rows = []  # Generate one distinct latency per measurement.
        for index in range(20):  # Nearest-rank p95 should select measurement 19.
            frames = _trace()  # Place each onset between two neighboring polls.
            frames[4]["t"] = (150 + index) / 1000  # Span 150 through 169 ms.
            rows.append(score_trial("squint", frames))  # Keep all samples successful.
        summary = summarize(rows[::-1])  # Recording order must not influence percentiles.
        self.assertEqual(summary["latency_median_ms"], 159.5)  # Average of the two center samples.
        self.assertEqual(summary["latency_p95_ms"], 168.0)  # Exclude the single slowest response.

    def test_invalid_trace_cannot_be_quietly_reordered(self) -> None:
        """Reject malformed times, reversed phases and unknown commands."""
        for change in ({"t": -0.3}, {"t": math.nan}, {"phase": "arm"}, {"action": "none"}):
            frames = _trace()
            frames[4].update(change)  # Damage a frame in the middle of the prompt.
            with self.subTest(change=change), self.assertRaises(ValueError):
                score_trial("squint", frames)
