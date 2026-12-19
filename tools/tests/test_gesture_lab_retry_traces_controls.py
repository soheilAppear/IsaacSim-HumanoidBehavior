# SPDX-License-Identifier: Apache-2.0

"""Check timing and ground truth of continuous scripted recovery trials."""

from __future__ import annotations  # Defer type hint evaluation during test discovery.

import sys  # Expose the command's own package without installing dependencies.
import unittest  # Run on a standard Python interpreter.
from pathlib import Path  # Locate the checkout relative to this test.
from unittest.mock import patch  # Restore the original import path after importing the generator.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):  # Prefer local tools.
    from gesture_lab.retry_traces import retry_trials  # Test the same stream consumed by preview.


def _block(hz: int = 60) -> dict:
    """Index one block by condition while ignoring its shuffled schedule."""
    return {case: frames for case, _, frames in retry_trials(42, 1, hz)}  # Fixed seed for exact comparisons.


def _retry(frames: list[dict]) -> list[dict]:
    """Return the observations from the second effort only."""
    return [f["weights"] for f in frames if f["phase"] == "retry"]  # Exclude the neutral interval.


class TestGestureLabRetryTraces(unittest.TestCase):
    """Keep sample evidence and intended prompts independent of coach decisions."""

    def test_reproducibility_and_complete_blocks(self) -> None:
        trials = list(retry_trials(9, 2, 16))  # Two independent randomized blocks.
        self.assertEqual(trials, list(retry_trials(9, 2, 16)))  # Exact timing, noise and order replay.
        labels = [(case, prompt) for case, prompt, _ in trials]  # Check membership separately from timing.
        self.assertEqual(len(set(labels[:22])), 22)  # Every condition appears once.
        self.assertCountEqual(labels[:22], labels[22:])  # Neither block skips a prompt.
        self.assertNotEqual(labels[:22], labels[22:])  # Independently shuffle each block.
        self.assertIn(("retry_squint", "squint"), labels)  # Distinguish matched first efforts.
        self.assertIn(("retry_right_wink", "right_wink"), labels)  # Same signal with the other intent.
        self.assertIn(("sustained_spike_wink", "right_wink"), labels)  # The turn is intended here.
        self.assertIn(("sustained_spike_squint", "squint"), labels)  # The identical turn is a mistake here.

    def test_sustained_spike_pair_matches_through_final_release(self) -> None:
        for hz in (10, 37, 240):  # Match sparse, fractional and high-rate runs.
            cases = _block(hz)  # Compare trials from the same randomized block.
            squint = cases["sustained_spike_squint"]  # An unintended turn for a squint request.
            wink = cases["sustained_spike_wink"]  # A deliberately held right wink.
            self.assertEqual(squint, wink)  # All timings, jitter, flags and release evidence are identical.
            self.assertIsNot(squint[0]["weights"], wink[0]["weights"])  # Keep trial storage independent.

    def test_single_clock_and_packet_stream(self) -> None:
        for hz in (10, 37, 240):  # Exercise sparse, fractional-window and dense sampling.
            for name, frames in _block(hz).items():  # Include all altered windows and missing packets.
                phases = list(dict.fromkeys(f["phase"] for f in frames))  # Check boundary order.
                self.assertEqual(phases, ["arm", "prompt", "retry", "release"])  # Preserve every phase.
                self.assertEqual(frames[0]["sequence"], 1)  # New trial starts with its own packet.
                cached = []  # Identify all unchanged sequence numbers.
                for i, frame in enumerate(frames):  # One timeline applies even to delayed attempts.
                    self.assertEqual(frame["t"], (i - round(hz * 0.65)) / hz)  # No missing or repeated times.
                    if i == 0:  # No prior sequence on the first observation.
                        continue
                    previous = frames[i - 1]  # Compare adjacent polls across boundaries too.
                    if frame["sequence"] == previous["sequence"]:  # A previously delivered sample.
                        cached.append(frame)  # Inspect the interruption below.
                        self.assertEqual(frame["weights"], previous["weights"])  # No independent jitter.
                    else:
                        self.assertEqual(frame["sequence"], previous["sequence"] + 1)  # No mid-trial reset.
                        self.assertTrue(frame["valid"])  # Invalid frames cannot become fresh evidence.
                self.assertEqual(bool(cached), name in ("duplicate_neutral", "lost_neutral"))  # Only two stalls.
                for frame in cached:  # Both interruptions must be inside the middle neutral interval.
                    self.assertEqual(frame["phase"], "prompt")  # Never label a stall as a second attempt.
                    self.assertEqual(frame["valid"], name == "duplicate_neutral")  # Distinguish tracking loss.
                    self.assertLess(max(frame["weights"].values()), 0.15)  # Cached effort is fully relaxed.

    def test_identical_evidence_until_distinct_retry(self) -> None:
        cases = _block()  # Align the matched pair by the same seed and sampling rate.
        squint, wink = cases["retry_squint"], cases["retry_right_wink"]  # Opposite intended responses.
        start = next(i for i, f in enumerate(squint) if f["phase"] == "retry")  # First new effort.
        self.assertEqual(squint[:start], wink[:start])  # No onset, noise or timing cues reveal the answer.
        self.assertIsNot(squint[0]["weights"], wink[0]["weights"])  # Comparisons cannot mutate each other.
        self.assertTrue(all(w["LidTightenerR"] > 0.30 for w in _retry(squint)))  # Strong second squint.
        self.assertTrue(all(w["EyesClosedR"] > 0.30 for w in _retry(wink)))  # Clear second right wink.
        self.assertTrue(all(w["EyesClosedL"] > 0.45 for w in _retry(cases["wrong_direction"])))  # Wrong turn.
        self.assertTrue(all(w["LidTightenerR"] < 0.30 for w in _retry(cases["weak_retry"])))  # Miss.
        # Count second-attempt activations independently of first-attempt timing.
        peaks = [i for i, w in enumerate(_retry(cases["repeated_ambiguity"])) if w["EyesClosedR"] >= 0.30]
        self.assertEqual(peaks, [0])  # The disputed second effort must have its own fresh spike.

    def test_recovery_and_retry_deadlines(self) -> None:
        cases = _block()  # Inspect quantized durations at 60 Hz.
        for name, gap in (("retry_squint", 0.55), ("short_neutral", 0.12), ("no_neutral", 0), ("late_retry", 2.8)):
            cue = [f for f in cases[name] if f["phase"] == "prompt"]  # Includes the middle relaxation.
            end = max(i for i, f in enumerate(cue) if f["weights"]["LidTightenerL"] > 0.30)  # Last effort.
            self.assertEqual(len(cue) - end - 1, round(60 * gap))  # Quantize without overlapping retry.
        start = next(f["t"] for f in cases["no_neutral"] if f["phase"] == "retry")  # No relaxation.
        self.assertGreater(start, 3.30)  # The recovery deadline must pass.
        quiet = _retry(cases["no_retry"])  # Silence continues past the second response deadline.
        self.assertGreater(len(quiet) / 60, 2.0)  # A shortened trace cannot certify timeout.
        self.assertTrue(all(max(w.values()) < 0.15 for w in quiet))  # No concealed response.
        self.assertEqual(len(_retry(cases["weak_retry"])), len(quiet))  # Both include the full timeout.

    def test_late_wrong_turn_follows_a_clear_second_squint(self) -> None:
        for hz in (10, 37, 60, 240):  # Both holds must have time to confirm at sparse and dense rates.
            attempt = _retry(_block(hz)["late_wrong_turn"])  # Inspect one continuous retry interval.
            first, last = attempt[: round(0.55 * hz)], attempt[round(0.55 * hz) :]  # Intended transition.
            self.assertGreater((len(first) - 1) / hz, 0.35)  # Time between the first and last squint samples.
            self.assertGreater((len(last) - 1) / hz, 0.18)  # Leave enough time for left confirmation.
            self.assertTrue(all(w["LidTightenerR"] > 0.30 for w in first))  # Begin with bilateral effort.
            self.assertTrue(all(w["EyesClosedL"] < 0.15 for w in first))  # No premature left closure.
            self.assertTrue(all(w["EyesClosedL"] > 0.45 for w in last))  # Follow with a left turn.
            self.assertTrue(all(w["EyesClosedR"] < 0.20 for w in last))  # Keep the opposite eye open.

    def test_first_attempt_blockers_are_distinct(self) -> None:
        first = {}  # Compare attempts after removing the randomized cue delay and relaxed packets.
        for case, frames in _block().items():  # The first high lid marks an effort on either side.
            cue = [f["weights"] for f in frames if f["phase"] == "prompt"]  # Exclude the response window.
            first[case] = [w for w in cue if max(w["LidTightenerL"], w["LidTightenerR"]) > 0.30]
        left = first["blocked_left_wink"]  # Strong left closure with too much right closure.
        right = first["blocked_right_wink"]  # Mirror the conflict at the stricter opposite limit.
        self.assertEqual((len(left), len(right)), (60, 60))  # Both persist longer than 0.20 s.
        self.assertTrue(all(w["EyesClosedL"] > 0.45 and 0.20 < w["EyesClosedR"] < 0.30 for w in left))
        self.assertTrue(all(w["EyesClosedR"] > 0.30 and 0.15 < w["EyesClosedL"] < 0.45 for w in right))
        dropped = first["dropped_wink_squint"]  # One strong sample followed by an actual wink release.
        self.assertGreater(dropped[0]["EyesClosedR"], 0.30)  # Start confirmation.
        self.assertTrue(all(w["EyesClosedR"] < 0.20 for w in dropped[1:]))  # Abort without relaxing lids.
        for case, count in (("retry_squint", 1), ("sustained_spike_squint", 14)):  # Isolated and long spikes.
            self.assertEqual(sum(w["EyesClosedR"] > 0.30 for w in first[case]), count)  # Distinct support.

    def test_invalid_parameters(self) -> None:
        for args in ((None, 1, 60), (1, 0, 60), (1, True, 60), (1, 1, 9), (1, 1, 241)):  # Match base limits.
            with self.assertRaises(ValueError):  # Reject invalid parameters before emitting a trial.
                next(retry_trials(*args))  # Trigger validation in the lazy generator.
