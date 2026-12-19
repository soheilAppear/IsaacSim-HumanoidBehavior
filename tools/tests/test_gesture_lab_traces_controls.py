# SPDX-License-Identifier: Apache-2.0

"""Check synthetic eye evidence independently of either recognition policy."""

from __future__ import annotations  # Keep deferred annotations consistent with the module under test.

import math  # Locate confirmation ticks without floating-point clock accumulation.
import random  # Detect accidental changes to the application's random stream.
import sys  # Expose the local tooling only during import.
import unittest  # Keep this suite runnable without Kit or a headset.
from pathlib import Path  # Find tools relative to the test file.
from unittest.mock import patch  # Restore the import path before other suites run.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):  # Prefer this checkout.
    from gesture_lab.traces import synthetic_trials  # Load the same generator used by the experiment.


def _block(hz: int) -> dict:
    """Index one reproducible block without relying on randomized trial order."""
    return {case: (cue, frames) for case, cue, frames in synthetic_trials(89, 1, hz)}  # One trial per case.


def _effort(trial: tuple) -> list[dict]:
    """Align bilateral efforts to their first strong left-lid sample."""
    return [f["weights"] for f in trial[1] if f["weights"]["LidTightenerL"] >= 0.30]  # Remove neutral tails.


class TestGestureLabTraces(unittest.TestCase):
    """Exercise the trial generator at launcher thresholds."""

    def test_reproducible_independent_blocks(self) -> None:
        state = random.getstate()  # Preserve the caller's initial state for comparison.
        trials = list(synthetic_trials(37, 2, 30))  # Draw two complete blocks from the same seed.
        self.assertEqual(trials, list(synthetic_trials(37, 2, 30)))  # Order and jitter both replay.
        self.assertNotEqual(trials, list(synthetic_trials(38, 2, 30)))  # Another seed changes the run.
        self.assertEqual(random.getstate(), state)  # The experiment must not affect unrelated simulation noise.
        self.assertEqual(len(trials), 36)  # Two blocks of eighteen cases.
        first, second = trials[:18], trials[18:]  # Compare membership independently from order.
        names = [case for case, _, _ in first]  # Inspect the first shuffled schedule.
        self.assertEqual(len(set(names)), 18)  # No substitutions within a block.
        self.assertCountEqual(names, [case for case, _, _ in second])  # Both cover the same conditions.
        self.assertNotEqual(names, [case for case, _, _ in second])  # Shuffle each repeat separately.
        cues = {cue for _, cue, _ in first}  # A stress case must map to a known intended gesture.
        self.assertEqual(cues, {"squint", "left_wink", "right_wink", "blink", "rest"})  # All five cues.

    def test_sample_contract_and_packet_gaps(self) -> None:
        channels = {"EyesClosedL", "EyesClosedR", "LidTightenerL", "LidTightenerR"}  # No hidden labels.
        for hz in (10, 13, 37, 60, 240):  # Cover limits and awkward fractional durations.
            arm, prompt, tail = [round(hz * seconds) for seconds in (0.65, 1.20, 0.60)]  # Nearest sample.
            phases = ["arm"] * arm + ["prompt"] * prompt + ["release"] * tail  # Expected cue windows.
            for case, (_, frames) in _block(hz).items():  # Each case must supply the entire timeline.
                self.assertEqual([f["phase"] for f in frames], phases)  # Catch missing or reordered polls.
                self.assertEqual(frames[0]["sequence"], 1)  # A new trial starts with its own packet.
                invalid = any(not f["valid"] for f in frames)  # Distinguish invalid data from valid repeats.
                self.assertEqual(invalid, case == "lost_squint")  # Only tracking loss is explicitly invalid.
                fresh = []  # Accumulate arrival times without counting cached observations.
                for i, f in enumerate(frames):  # Validate the exact wire contract consumed by replay.
                    self.assertEqual(f["t"], (i - arm) / hz)  # The first prompt tick is exactly zero.
                    self.assertEqual(set(f["weights"]), channels)  # All four channels are mandatory.
                    self.assertTrue(all(0 <= v <= 1 for v in f["weights"].values()))  # Include noise bounds.
                    if i and f["sequence"] == frames[i - 1]["sequence"]:  # No fresh packet on this poll.
                        self.assertEqual(f["weights"], frames[i - 1]["weights"])  # No new noise on repeats.
                        continue  # Do not credit duplicate evidence.
                    self.assertTrue(f["valid"])  # Missing packets cannot advance the sequence.
                    fresh.append(f["t"])  # Record the arrival time for freshness checks.
                    self.assertEqual(f["sequence"], len(fresh))  # Advance by exactly one per arrival.
                gap = max(b - a for a, b in zip(fresh, fresh[1:]))  # Longest wait between packets.
                self.assertEqual(gap > 0.25 + 1e-12, invalid)  # A stall stays within the receiver timeout.
                # Only these two cases can intentionally reuse a sequence number.
                self.assertEqual(len(fresh) < len(frames), case in ("lost_squint", "repeated_squint"))

    def test_matched_prompts_expose_identical_observations(self) -> None:
        cases = _block(60)  # Use one shared random block for both labels.
        cue, squint = cases["squint_closure_spike"]  # Intended Forward despite a right closure spike.
        other, wink = cases["matched_right_wink"]  # Intended Right with the same measured signal.
        self.assertEqual((cue, other), ("squint", "right_wink"))  # Ground truth differs by design.
        self.assertEqual(squint, wink)  # Timing and noise cannot leak which prompt was shown.
        self.assertIsNot(squint[0]["weights"], wink[0]["weights"])  # Replays may annotate independently.
        effort = _effort(cases["squint_closure_spike"])  # Remove the randomized reaction delay.
        self.assertGreater(len(effort) / 60, 0.35)  # Long enough for both confirmations.
        for i, w in enumerate(effort):  # Every sample must also satisfy the squint envelope.
            self.assertGreaterEqual(w["LidTightenerR"], 0.30)  # Keep the second lid tight.
            self.assertLessEqual(w["EyesClosedL"], 0.15)  # Right wink can begin.
            self.assertLessEqual(abs(w["EyesClosedR"] - w["EyesClosedL"]), 0.20)  # Still symmetrical.
            self.assertGreater(w["EyesClosedR"], 0.20)  # Stay above the hysteresis release.
            self.assertEqual(w["EyesClosedR"] >= 0.30, i == 0)  # Only the first packet starts a wink.

    def test_brief_peaks_and_deliberate_dip(self) -> None:
        for hz in (10, 13, 37, 60, 240):  # Confirm timing is independent of polling rate.
            cases = _block(hz)  # Align all poses by response onset.
            left = _effort(cases["left_closure_spike"])  # Exercise the higher left activation threshold.
            self.assertTrue(all(w["EyesClosedR"] <= 0.20 for w in left))  # Opposite eye stays open.
            self.assertTrue(all(w["EyesClosedL"] > 0.35 for w in left))  # Left wink can persist.
            self.assertEqual([i for i, w in enumerate(left) if w["EyesClosedL"] >= 0.45], [0])  # One peak.
            double = _effort(cases["double_spike_squint"])  # Check a second misleading activation.
            peaks = [i for i, w in enumerate(double) if w["EyesClosedR"] >= 0.30]  # Locate strong packets.
            self.assertEqual(peaks, [0, round(0.20 * hz)])  # One renewed peak late in confirmation.
            right = _effort(cases["tight_right_wink_dip"])  # An intended wink dips at confirmation.
            target = math.ceil(0.25 * hz)  # First sample that can complete the right-wink hold.
            self.assertTrue(all(w["EyesClosedR"] > 0.20 for w in right))  # Never release the wink.
            self.assertGreaterEqual(right[target - 1]["EyesClosedR"], 0.30)  # Fresh late evidence.
            self.assertLess(right[target]["EyesClosedR"], 0.30)  # A single-tick retest would reject it.
            self.assertGreaterEqual(right[-1]["EyesClosedR"], 0.30)  # Effort recovers before release.

    def test_effort_near_threshold_and_broken_holds(self) -> None:
        maxima = []  # Record the strongest weak-lid reading in each repeat.
        for case, _, frames in synthetic_trials(88, 16, 30):  # Exercise a fixed range of effort levels.
            if case == "asymmetric_squint":  # Other cases have intentionally different thresholds.
                maxima.append(max(f["weights"]["LidTightenerR"] for f in frames))  # Include jitter.
        self.assertLess(min(maxima), 0.30)  # Some attempts never cross the marker.
        self.assertGreater(max(maxima), 0.30)  # Stronger attempts can qualify.
        count = 0  # Count uninterrupted samples above the release band.
        for w in _effort(_block(60)["interrupted_squint"]):  # The left lid remains strong throughout.
            count = count + 1 if w["LidTightenerR"] > 0.15 else 0  # Reset on every actual release.
            self.assertLess(count / 60, 0.35)  # No single interval can confirm Forward.

    def test_invalid_parameters(self) -> None:
        # Cover accidental automatic seeding, empty or boolean blocks and unsupported rates.
        for args in ((None, 1, 60), (1, 0, 60), (1, True, 60), (1, 1, 9), (1, 1, 241), (1, 1, 30.5)):
            with self.assertRaises(ValueError):  # Reject invalid settings before producing any samples.
                next(synthetic_trials(*args))  # Advance the lazy generator to run input validation.
