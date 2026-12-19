# SPDX-License-Identifier: Apache-2.0

"""Check the offline report against real paired scores, without Isaac Sim or a browser."""

from __future__ import annotations

import sys  # Make discovery independent of the caller's working directory.
import unittest  # Keep tests runnable with the standard library alone.
from pathlib import Path  # Locate the tools directory relative to this test file.
from unittest.mock import patch  # Restore the original import path after loading the modules.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from gesture_lab.report import render_report  # Exercise the same renderer as the CLI.
    from gesture_lab.scoring import score_trial, summarize  # Keep the fixture aligned with real result fields.


def _pair(case: str, prompt: str, baseline: str | None, guarded: str | None, *, early: bool = False) -> dict:
    """Score two decisions on the same short cue with immediate release."""
    trial = {"case": case, "prompt": prompt}  # Associate both scores with one intended gesture.
    for mode, action in (("baseline", baseline), ("guarded", guarded)):  # Vary only the selected command.
        frames = [
            {
                "phase": phase,  # Cover all three scoring windows.
                "t": (tick - 1) / 10,  # The prompt starts at zero, with a fresh packet every 100 ms.
                "fresh": True,  # Exclude repeated polls from these examples.
                "valid": True,  # Keep tracking failures out of the comparison.
                "ready": True,  # Both modes have armed by cue onset.
                "action": action if phase == "prompt" else None,  # Clear immediately on release.
            }
            for tick, phase in enumerate(("arm", "prompt", "prompt", "release"))
        ]
        if early:  # Stop early to create a correct but only half-sustained command.
            frames[2]["action"] = None  # The final prompt sample no longer contains the expected action.
        trial[mode] = score_trial(prompt, frames)  # Score both responses using the real outcome rules.
    return trial  # Return decisions only, with no sample traces.


def _run(*trials: dict, source: str = "synthetic") -> dict:
    """Summarize the same trial set for each mode."""
    return {
        "source": source,  # Distinguish generated cases from prompted sessions.
        "profile": "starter",  # Show the profile label without including calibration values.
        "hz": 10,  # Match the frame spacing in the fixture.
        "seed": 42,  # Make run metadata easy to identify.
        "repeats": 1,  # One complete block suffices here.
        "trials": list(trials),  # Preserve the pairings used to count gains and losses.
        "baseline": summarize([t["baseline"] for t in trials]),  # Aggregate the first mode.
        "guarded": summarize([t["guarded"] for t in trials]),  # Aggregate the experimental mode.
    }


class TestGestureLabReport(unittest.TestCase):
    """Exercise interpretation, paired changes and offline rendering."""

    def test_equal_accuracy_keeps_gain_loss_and_confusion(self) -> None:
        """Exchanging a false turn for a missed wink must remain visible."""
        report = _run(
            _pair("squint_closure_spike", "squint", "turn_right", None),  # Replace a turn with a miss.
            _pair("matched_right_wink", "right_wink", "turn_right", None),  # Lose the matched wink.
            _pair("uneven_blink", "blink", "turn_left", None),  # Prevent a false activation.
            _pair("clean_squint", "squint", "forward", "forward"),  # Preserve an unambiguous command.
        )
        for trial in report["trials"]:  # Only the clean squint passed through without a veto.
            trial["vetoes"] = int(trial["case"] != "clean_squint")
        html = render_report(report)  # Render the same aggregate score for both modes.
        self.assertEqual(html.count("2 (50.0%)"), 2)  # Neither mode has a higher total.
        self.assertIn('Gained</dt><dd class="gain">1', html)  # Preserve the recovered trial.
        self.assertIn('Lost</dt><dd class="loss">1', html)  # Preserve the corresponding regression.
        self.assertIn("1 of 2", html)  # The baseline turns on one squint here.
        self.assertIn("0 of 2", html)  # The guard prevents the false turn.
        self.assertIn("missed Forward in 1 trial", html)  # A withheld turn can still be a failed squint.
        self.assertIn("identical samples", html)  # Explain the conflicting labels behind this tradeoff.
        self.assertIn("Synthetic input", html)  # Do not suggest wearer validation.
        self.assertEqual(html.count('class="target"'), 10)  # Mark one expected cell per cue and mode.
        self.assertIn('Squint</th><td class="target">1', html)  # The guarded first response was forward.
        self.assertIn("Matched right wink</th><td>Right wink", html)  # Retain scenario and requested cue.
        self.assertIn('class="loss">1</td><td>1</td>', html)  # A veto cost one otherwise successful turn.

    def test_paired_timing_uses_median_of_within_trial_changes(self) -> None:
        """A difference of medians would report a speedup despite the typical delay."""
        trials = []  # Build successful pairs whose response times have different rankings.
        for initial, delayed in ((100, 140), (200, 100), (420, 430)):
            trial = _pair("clean_squint", "squint", "forward", "forward")  # Both modes have a timing sample.
            trial["baseline"]["latency_ms"] = initial  # The baseline median is 200 ms.
            trial["guarded"]["latency_ms"] = delayed  # The guarded median is 140 ms.
            trials.append(trial)  # Paired differences are +40 ms, -100 ms and +10 ms.
        trials.append(_pair("lost", "right_wink", "turn_right", None))  # No release comparison here.
        trials.append(_pair("rest", "rest", None, None))  # Correct silence is never a movement.
        html = render_report(_run(*trials))  # Include all trials in accuracy, only shared hits in the comparison.
        self.assertIn("3 correct movement pairs", html)  # Confirm the timing denominator.
        self.assertIn("+10.0 ms", html)  # Positive values indicate a longer typical delay.

    def test_guard_rule_explains_when_silence_replaces_a_turn(self) -> None:
        """Display all criteria and the recovery requirement even with no detected veto."""
        html = " ".join(render_report(_run()).split())  # Ignore formatting newlines within prose.
        self.assertIn("both lids tighten", html)  # A normal wink does not require additional evidence.
        self.assertIn("at or above the wink start threshold", html)  # Ignore the lower release threshold.
        self.assertIn("at least two fresh samples", html)  # Require distinct packets.
        self.assertIn("more than half of all fresh samples", html)  # Ties must not approve two isolated peaks.
        self.assertIn("second half of the interval", html)  # Late evidence must also exist.
        self.assertIn("until a new neutral interval", html)  # Blocking persists after the rejected turn.
        self.assertIn("never substitutes Forward", html)  # A veto only removes output.

    def test_hold_continuity_distinguishes_partial_activation_from_misses(self) -> None:
        """An early stop can earn a hit while failing the final hold check."""
        report = _run(
            _pair("brief", "squint", "forward", None, early=True),  # Half a cue for one mode and a miss for the other.
            _pair("held", "left_wink", "turn_left", "turn_left"),  # A sustained movement for both.
            _pair("quiet", "rest", None, None),  # Correct silence contributes to neither hold statistic.
        )
        html = render_report(report)  # Average the two middle values for the baseline median.
        self.assertIn("Baseline</th><td>1 of 2</td><td>75.0%", html)  # Combine a half and a full hold.
        self.assertIn("Guarded</th><td>1 of 2</td><td>100.0%", html)  # Only the correct hold has continuity.
        self.assertIn("Accuracy can credit a brief correct activation", html)  # Clarify the scoring convention.
        self.assertIn("does not measure physical braking", html)  # Distinguish recognition from robot motion.
        report["baseline"].pop("continuity_median")  # Also allow scores generated before this metric.
        self.assertIn("Baseline</th><td>1 of 2</td><td>—", render_report(report))  # Leave missing data blank.

    def test_osc_keeps_grouped_cues_and_distinguishes_zero_from_missing(self) -> None:
        """Use separate rows for each prompt even if the case names are identical."""
        report = _run(
            _pair("wearer", "left_wink", "turn_left", None),  # Only the baseline has a measured movement time.
            _pair("wearer", "rest", None, None),  # Neither mode should move at rest.
            source="osc",  # Check the prompted-session caveat.
        )
        html = render_report(report)  # Include the cue source in the result itself.
        self.assertIn("Live OSC input", html)  # Preserve the experiment type.
        self.assertIn("intent is unverified", html)  # Prompted gestures may be performed differently.
        self.assertIn("raw eye samples, profile thresholds and file paths", html)  # Explain excluded inputs.
        self.assertIn("OSC cue results and derived timings as personal data", html)  # Remaining data needs care.
        self.assertNotIn("identical samples", html)  # Never claim matching signals for a live session.
        self.assertEqual(html.count("Wearer</th>"), 2)  # Retain a row per distinct prompt.
        self.assertIn("0.0 / 0.0", html)  # Zero latency is an actual measurement.
        self.assertIn("— / —", html)  # Missing timing is a different result.
        self.assertIn("paired timing is unavailable", html)  # There were no shared movement hits.
        self.assertIn("No squint cues", html)  # Avoid a zero denominator on this run.

    def test_stays_offline_and_escapes_names(self) -> None:
        """Treat labels as data and omit unrelated fields even when supplied."""
        report = _run(_pair("a_<script>&", "blink", None, None))  # Simulate a label containing markup.
        report["profile"] = 'a"<img>'  # Test run metadata separately.
        report["trials"][0]["weights"] = {"private_value": 0.73}  # Include an unrequested sample.
        html = render_report(report)  # Render only the allowlisted result fields.
        self.assertIn("A &lt;script&gt;&amp;", html)  # Preserve readable, escaped labels.
        self.assertIn("a&quot;&lt;img&gt;", html)  # Escape profile markup too.
        self.assertNotIn("private_value", html)  # Never copy arbitrary trial payloads.
        self.assertNotRegex(html, r"(?i)<(script|img|link|iframe)\b|@import|url\(")  # No active or remote assets.
        self.assertIn("default-src 'none'", html)  # Restrict resource loading in the saved file.

    def test_empty_run_has_no_implied_success(self) -> None:
        """Do not treat an empty data set as a successful run."""
        html = render_report(_run())  # No cues means no accuracy or timing estimate.
        self.assertIn("0 paired trials", html)  # State the missing denominator.
        self.assertNotIn("0 of 0", html)  # Suppress meaningless progress bars.
        self.assertNotIn("0 (0.0%)", html)  # Leave both accuracy cells unavailable.
