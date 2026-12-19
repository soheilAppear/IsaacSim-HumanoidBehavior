# SPDX-License-Identifier: Apache-2.0

"""Check the three-way preview experiment against the real recognizer and known pulse boundaries."""

from __future__ import annotations  # Keep discovery independent of simulator modules.

import io  # Capture the terminal comparison separately from the HTML output.
import json  # Check the strict export contract without writing any files.
import sys  # Resolve the local experiment package.
import unittest  # Run all checks with the standard library.
from contextlib import redirect_stdout  # Confirm that the CLI shows lost winks even without a browser.
from dataclasses import replace  # Test configuration isolation without changing launcher defaults.
from pathlib import Path  # Resolve imports from the checkout.
from tempfile import TemporaryDirectory  # Keep report rendering separate from real session output.
from unittest.mock import patch  # Restore the caller's imports and test grid after each check.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):  # Load local tools.
    import run_eye_study as cli  # Check the operator-visible report command.
    from gesture_lab import turn_experiment as turns  # Exercise the original three recognition alternatives.
    from gesture_lab.engine import STARTER, compare_trial  # Check equivalence with the original lab runner.
    from gesture_lab.traces import synthetic_trials  # Build a later wrong turn after an otherwise correct squint.
    from gesture_lab.turn_report import render_comparison  # Load the formatter with the checkout on sys.path.


class TestTurnExperiment(unittest.TestCase):
    """Account for the costs of suppressing ambiguous turns alongside the avoided errors."""

    @classmethod  # Reuse the complete deterministic grid across independent assertions.
    def setUpClass(cls) -> None:
        cls.report = turns.compare_turns()  # Run all standard traces and pulse widths without a socket.
        cls.timing = turns.compare_timing(repeats=1)  # Exercise one reproducible jitter clock per rate.
        cls.methods = cls.report["methods"]  # Never alter the shared report.

    def test_comparison_exports_counts_chart_and_costs_offline(self) -> None:
        """Keep the CLI's comparison consistent with measured counts and per-width observations."""
        with (
            TemporaryDirectory() as root,  # Render into a temporary local directory.
            patch.object(turns, "compare_turns", return_value=self.report) as run,  # Reuse the measured grid.
            patch.object(turns, "compare_timing", return_value=self.timing) as timed,  # Reuse shifted clocks.
        ):
            path = Path(root) / "comparison.html"  # Never write to a wearer's output directory.
            with redirect_stdout(io.StringIO()) as output, patch.object(cli, "_live_study") as live:
                self.assertEqual(cli.main(["--compare-turns", "--html", str(path)]), 0)  # Emit both views.
            live.assert_not_called()  # An offline comparison never queries Kit.
            run.assert_called_once_with(STARTER)  # Keep the ordinary controller as the reference.
            timed.assert_called_once_with(STARTER)  # Never change the settings between clock experiments.
            page = path.read_text(encoding="utf-8")  # Validate the exact artifact that a browser opens.
            self.assertIn("240 / 240 | 125 / 240 | 0 / 240", output.getvalue())  # All three pulse counts.
            self.assertIn("15 / 16", output.getvalue())  # Disclose the missed deliberate tight wink.
            self.assertIn("+150.0 ms (15 pairs)", page)  # Include the conditional delay denominator.
            self.assertEqual(page.count("<polyline"), 3)  # One curve per method.
            for ms in range(0, 451, 10):  # Retain the underlying measurements alongside the plotted lines.
                self.assertIn(f'<th scope="row">{ms} ms</th>', page)
            self.assertIn("Closure pulses beginning between polls", page)  # Distinguish the two grids.
            self.assertIn("500 ms", output.getvalue())  # Include stress beyond the original 450 ms boundary.
            self.assertNotIn("<script", page)  # No external chart library or scripting runtime.
            self.assertNotIn("https:", page)  # The complete document must work offline.
        _, page = render_comparison(self.report, "unknown")  # Legacy measurements lack time evidence.
        self.assertIn("Recheck full eye calibration", page)  # Avoid implying that the saved fit is sufficient.

    def test_reproducible_settings_and_aggregate_only_export(self) -> None:
        data = json.dumps(self.report, allow_nan=False)  # Reject nonfinite latency values.
        self.assertEqual(json.loads(data), self.report)  # Lists and keys must survive JSON round trips.
        # Preserve the fixed seed and distinguish generated cases from live observations.
        self.assertEqual((self.report["source"], self.report["seed"], self.report["cases"]), ("synthetic", 0, 18))
        self.assertEqual(self.report["rates_hz"], [10, 12, 15, 20, 30, 60, 90, 120])  # Retain sparse timings.
        self.assertEqual(set(self.methods), {"baseline", "guarded", "verified"})  # Exactly three alternatives.
        # Search nested grid and timing dictionaries as well as the top level.
        for private in ("weights", "threshold", "EyesClosed", "LidTightener", "profile", "sequence", "frames"):
            self.assertNotIn(private, data)  # Neither sampled measurements nor calibration internals belong here.

    def test_standard_cases_include_lost_samples_and_indistinguishable_winks(self) -> None:
        totals = {"baseline": 90, "guarded": 82, "verified": 81}  # The 12 Hz tight wink is one extra miss.
        for method, summary in self.methods.items():  # The same cues and failures reach every alternative.
            self.assertEqual((summary["trials"], summary["invalid"], summary["unarmed"]), (144, 8, 8))  # All cues.
            self.assertEqual((summary["blink_false_starts"], summary["rest_false_starts"]), (0, 0))  # Quiet controls.
            self.assertEqual((summary["squints"], summary["squint_correct"]), (72, 26))  # Silence earns no Forward.
            original = method == "baseline"  # Only the original preview accepts one-sample closure peaks.
            self.assertEqual(summary["squint_turns"], 24 if original else 0)  # All three spike cases.
            self.assertEqual(summary["matched_wink_trials"], 8)  # Every rate includes the alternative wink label.
            self.assertEqual(summary["matched_wink_correct"], 8 if original else 0)  # Lost intentional turns.
            self.assertEqual(summary["correct"], totals[method])  # No credit for a veto on either label.

    def test_delay_is_paired_on_successful_clean_and_tight_winks(self) -> None:
        for name, method in self.methods.items():  # Include both sides at every rate.
            for key in ("clean_winks", "tight_winks"):  # Delay is meaningful only alongside recognition counts.
                group = method[key]  # Verify all successful attempts are represented in this fixture.
                delayed = key == "tight_winks" and name == "verified"  # Only the overlapping gestures should wait.
                hits = 15 if delayed else 16  # The short right-eye dip leaves too little strong time at 12 Hz.
                self.assertEqual((group["trials"], group["correct"], group["paired"]), (16, hits, hits))
                self.assertEqual(group["added_median_ms"], 150 if delayed else 0)  # Median of paired deltas.
        tight = self.methods["verified"]["tight_winks"]  # A difference of two medians gives another answer.
        self.assertEqual(tight["latency_median_ms"], 500)  # Cue latency includes reaction and confirmation.

    def test_pulses_show_matching_wink_cost_and_long_pulse_limit(self) -> None:
        expected = {"baseline": 240, "guarded": 125, "verified": 0}  # Reproduce the original 10–300 ms sweep.
        for name, method in self.methods.items():  # Apply the identical squint and wink labels to each grid.
            rows = method["pulses"]  # Include zero and all widths beyond the 350 ms confirmation.
            self.assertEqual([row["duration_ms"] for row in rows], list(range(0, 451, 10)))  # Ordered widths.
            for row in rows:  # Either a turn, a genuine Forward or silence can occur.
                self.assertEqual(row["trials"], 8)  # Exactly one replay per rate and interpretation.
                self.assertEqual(row["squint_turns"], row["matched_wink_correct"])  # Same action, opposite cost.
                self.assertEqual(row["squint_correct"], 0 if row["duration_ms"] else 8)  # No replacement Forward.
            short = method["short_pulses"]  # Include positive pulse widths through 300 ms only.
            self.assertEqual(short["squint_turns"], expected[name])  # Compare against independent known totals.
            for key, total in short.items():  # Derive every total from the displayed widths.
                self.assertEqual(total, sum(row[key] for row in rows[1:31]))  # Exclude the no-pulse controls.
        verified = self.methods["verified"]["pulses"]  # Sparse polling shifts the deadline to a later sample.
        # The first sampled crossing varies with the observation interval.
        for width, count in ((350, 0), (360, 4), (370, 5), (400, 5), (410, 7), (420, 8), (450, 8)):
            self.assertEqual(verified[width // 10]["squint_turns"], count, width)  # Late strong pulses still pass.

    def test_two_isolated_peaks_at_start_and_confirmation(self) -> None:
        for name, method in self.methods.items():  # An endpoint check alone accepts a weak sustained closure.
            expected = 8 if name == "baseline" else 0  # Only the original preview should turn on this pattern.
            spikes = method["deadline_spikes"]  # Keep these trials independent of the contiguous pulses.
            self.assertEqual((spikes["trials"], spikes["squint_correct"]), (8, 0))  # No substitute Forward.
            self.assertEqual(spikes["squint_turns"], expected, name)  # Detect an isolated strong late sample.
            self.assertEqual(spikes["matched_wink_correct"], expected, name)  # Charge the equivalent wink cost.

    def test_correct_first_command_cannot_hide_a_release_turn(self) -> None:
        case, cue, frames = next(t for t in synthetic_trials(0, 1, 20) if t[0] == "clean_squint")  # Real Forward.
        for frame in frames:  # Append a strong opposite command during the release window.
            if frame["phase"] == "release" and frame["t"] < 1.60:  # Allow time to confirm and return to rest.
                # Issue an unmistakable unilateral wink only after the squint ends.
                frame["weights"].update(EyesClosedL=0.07, EyesClosedR=0.63, LidTightenerL=0.11, LidTightenerR=0.50)
        (trial,) = turns._score_views(case, frames, STARTER, replace(STARTER, verify_turns=True), cue)  # One cue.
        for name in self.methods:  # The later action should fail all three interpretations.
            self.assertEqual(trial[name]["observed"], "forward")  # An onset-only metric would falsely pass.
            result = turns._summary([trial], {}, [], name)  # Use the same aggregation as the full experiment.
            self.assertEqual((result["correct"], result["squint_turns"]), (0, 1))  # Count the release error.
            self.assertIsNone(result["clean_winks"]["added_median_ms"])  # No matched winks means no delay estimate.

    def test_jittered_clock_and_fractional_pulse_onset(self) -> None:
        timing = self.timing  # Reuse the input exercised by the terminal and HTML renderer.
        self.assertEqual((timing["cases"], timing["repeats"], timing["jitter_fraction"]), (18, 1, 0.2))
        data = json.dumps(timing, allow_nan=False)  # No raw samples or per-poll timings belong in the export.
        self.assertNotRegex(data, "weights|EyesClosed|LidTightener|frames|sequence|offsets")  # Derived values only.
        totals = {"baseline": 89, "guarded": 81, "verified": 79}  # Three runs on identical observation clocks.
        for method, result in timing["methods"].items():  # Keep tracking failure separate from a deliberate veto.
            self.assertEqual((result["trials"], result["invalid"], result["correct"]), (144, 9, totals[method]))
            self.assertEqual(result["clean_winks"]["added_max_ms"], 0)  # No penalty on isolated gestures.
            rows = result["pulses"]  # Check the effects of onset falling between two adjacent samples.
            self.assertEqual([r["sampled"] for r in rows], [4, 5] + [8] * 10)  # Some short peaks go unseen.
            for row in rows:  # Never credit a missed peak to the verification rule.
                self.assertEqual(row["squint_correct"], 8 - row["sampled"])  # Only unseen peaks yield Forward.
                self.assertEqual(row["matched_wink_correct"], row["squint_turns"])  # The same wink tradeoff.
        verified = timing["methods"]["verified"]  # Jitter changes both sustained support and paired response time.
        tight = verified["tight_winks"]  # Omit failed responses from both timing measures.
        self.assertEqual((tight["paired"], tight["added_median_ms"], tight["added_max_ms"]), (14, 151.952, 219.496))
        # Later confirmation exposes more of the long closure pulses than of the short ones.
        self.assertEqual([r["squint_turns"] for r in verified["pulses"]], [0] * 6 + [1, 3, 5, 5, 5, 8])

    def test_two_intentions_share_the_same_two_controller_passes(self) -> None:
        checked = replace(STARTER, verify_turns=True)  # Compare the time check alone.
        cases = synthetic_trials(0, 1, 20)  # Use the original noisy signals and full release tail.
        case, _, frames = next(t for t in cases if t[0] == "squint_closure_spike")  # Ambiguous right closure.
        with patch.object(turns, "collect_responses", wraps=turns.collect_responses) as collect:
            results = turns._score_views(case, frames, STARTER, checked, "squint", "right_wink")  # One input.
            self.assertEqual(collect.call_count, 2)  # Changing the cue must never trigger a second replay.
            self.assertEqual([c.kwargs["include_guard"] for c in collect.call_args_list], [True, False])
        for label, result in zip(("squint", "right_wink"), results, strict=True):  # Compare both verdicts.
            separate = compare_trial(case, label, frames)  # Independent single-label reference.
            self.assertEqual(result["baseline"], separate["baseline"])  # Includes coverage and release errors.
            self.assertEqual(result["guarded"], separate["guarded"])  # Include the old veto's full score.
            self.assertEqual(result["verified"], compare_trial(case, label, frames, checked)["baseline"])

    def test_timing_requires_a_positive_clock_count(self) -> None:
        for repeats in (0, -1, True, 0.5):  # Avoid silently running an empty or fractional set of clocks.
            with self.assertRaisesRegex(ValueError, "positive integer"):  # Fail before controller creation.
                turns.compare_timing(repeats=repeats)  # No input acquisition or file access is required.

    def test_configuration_isolation_and_replay(self) -> None:
        with patch.object(turns, "_RATES", (12,)):  # Repeat a sparse-rate grid without duplicating the full suite.
            default = turns.compare_turns()  # Start from the ordinary preview.
            self.assertEqual(turns.compare_turns(replace(STARTER, verify_turns=True)), default)  # Reset baseline.
        # The comparison is meaningful only with the motionless squint hold settings.
        for change in ({"preview": False}, {"control_mode": "step"}, {"forward_gesture": "jaw"}):
            with self.assertRaisesRegex(ValueError, "preview"):  # Reject unsafe modes before the first replay.
                turns.compare_turns(replace(STARTER, **change))  # Leave the shared starter untouched.
        self.assertFalse(STARTER.verify_turns)  # The experiment cannot opt in the normal launcher.


if __name__ == "__main__":  # Allow direct execution outside discovery.
    unittest.main()  # Propagate any regression to the calling shell.
