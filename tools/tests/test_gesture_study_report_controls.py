# SPDX-License-Identifier: Apache-2.0

"""Check matched replay, profile reuse, privacy and the local report entry points."""

from __future__ import annotations

import io  # Capture terminal messages without saving console logs.
import json  # Build temporary local summary files from the actual replay.
import sys  # Allow both standard discovery and the bundled Isaac test wrapper.
import unittest  # Avoid additional test dependencies.
from contextlib import redirect_stderr, redirect_stdout  # Verify reports and actionable failure messages.
from copy import deepcopy  # Check mutations without sharing state across tests.
from dataclasses import replace  # Replay the same trial with turn verification enabled.
from functools import partial  # Exercise the real CLI with one representative clock.
from pathlib import Path  # Locate the project tools from the checkout.
from tempfile import TemporaryDirectory  # Isolate all write tests from a wearer's results.
from unittest.mock import patch  # Replace the live Kit connection at the project helper.

_TOOLS = Path(__file__).resolve().parents[1]  # Resolve all imports locally.
with patch.object(sys, "path", [str(_TOOLS), *sys.path]):  # Release this path after loading the tools.
    import kit_exec  # Stub only the boundary to Isaac, never execute live code.
    import run_eye_study as cli  # Exercise the same entry point an operator runs.
    from gesture_lab.engine import STARTER, load_config  # Compare stored and effective settings.
    from gesture_lab.runtime.eye_calibration import fit_eye_calibration  # Fit a valid synthetic profile.
    from gesture_lab.study_replay import experiment, replay  # Use the production preview and scoring.
    from gesture_lab.study_report import render  # Test both terminal and local HTML.
    from test_eye_calibration_controls import captures  # Reuse well-separated synthetic calibration phases.


class TestStudyReport(unittest.TestCase):
    """Require honest synthetic labels, no secret fields and a clear response to malformed input."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.demo = experiment(None, rates=(12, 60))  # Cover two clocks, including the exact 250 ms boundary.
        cls.summary = cls.demo["study"]  # The detailed 60 Hz run contains one deliberate wrong action.
        verified = replace(STARTER, verify_turns=True)  # Request both real previews on the same clock.
        cls.paired = replay(verified, 60, spike=True, hide_ray=True)  # Only the displayed decision is graded.

    def test_factorial_comparison_and_repeated_order(self) -> None:
        for hz, counts in self.demo["matrix"]:  # Both clean and pulsed pairs must agree on the verdict.
            self.assertEqual(counts, [(10, 0), (10, 0), (9, 1), (9, 1)], hz)  # Separate misses from errors.
        self.assertEqual(self.demo["hz"], 60)  # Label timing values with their actual rate.
        squints = [row for row in self.summary["results"] if row["prompt"] == "squint"]
        self.assertEqual([row["first"] for row in squints], ["turn_right", "forward"])  # Pulse only the first.
        self.assertTrue(all(row["ray_delta_pp"] == 100 for row in squints))  # Both lose only the gaze ray.
        clean = replay(STARTER, 60, spike=False, hide_ray=False)  # Use the same instruction seed.
        for a, b in zip(clean["results"], self.summary["results"], strict=True):  # Confirm cue pairing.
            self.assertEqual(a["prompt"], b["prompt"])  # Keep the randomized order identical.
            if a["prompt"] != "squint":
                self.assertEqual(a, b)  # The rest of the study is unchanged.

    def test_legacy_carrying_profile_is_adjusted_in_memory_only(self) -> None:
        profile = {"schema_version": 1, **fit_eye_calibration(captures())}  # Use synthetic aggregates only.
        profile["overrides"]["right_wink_threshold"] = 0.32  # Older 60% right-turn activation.
        raw = profile["summary"]["phases"]  # Include a carrying trial missing from the fitted block.
        raw["squint_box"] = deepcopy(raw["squint"])  # Keep all other fields valid.
        raw["squint_box"]["channels"]["EyesClosedR"] = dict.fromkeys(("p05", "p20", "p50", "p95"), 0.28)
        with TemporaryDirectory() as root:  # Never touch a user's actual profile.
            path = Path(root) / "private.json"  # This name must not appear in the output.
            path.write_text(json.dumps(profile), encoding="utf-8")  # Recreate the historical schema.
            original = path.read_bytes()  # Detect any attempted on-disk migration.
            stored, _ = load_config(path)  # Original comparisons deliberately preserve stored settings.
            launched, _ = load_config(path, as_launched=True)  # New study mirrors the VR launcher.
            self.assertAlmostEqual(stored.right_wink_threshold, 0.32)  # Old reports remain reproducible.
            self.assertAlmostEqual(launched.right_wink_threshold, 0.30)  # Require the carrying clearance.
            result = experiment(path, rates=(20,))  # Exercise the explicit read-only option.
            self.assertNotIn("private.json", json.dumps(result))  # No filename or path in the score.
            self.assertEqual(path.read_bytes(), original)  # The file was never rewritten.

    def test_report_filters_extra_data_and_keeps_late_errors_visible(self) -> None:
        study = deepcopy(self.summary)  # Add data that must never leave a local status response.
        study["weights"] = {"EyesClosedR": "sensitive"}  # Simulate extra fields on a future version.
        bad = next(row for row in study["results"] if row["unexpected"])  # A later error follows a correct action.
        bad.update(first="forward", gate="<script>sensitive</script>", owner="sensitive")  # Untrusted metadata.
        console, page = render(study, "Test & example")  # Render the selected summary alone.
        for display in (console, page):
            self.assertNotIn("sensitive", display)  # Exclude unknown keys and unrecognized gate labels.
            self.assertIn("Turn right", display)  # The later incorrect command remains visible.
            self.assertIn("+100.0", display)  # Show missing-ray change in percentage points.
        self.assertIn("Test &amp; example", page)  # Headings must be literal text.
        self.assertIn("Unexpected · Turn right", page)  # Do not rely on table color alone.
        self.assertNotIn("<script", page)  # Works without a script engine.
        self.assertNotIn("https:", page)  # No external resources.

    def test_verified_miss_is_distinct_from_an_actual_wrong_turn(self) -> None:
        """Trace a withheld response through the native JSON reader and the final report."""
        study = deepcopy(self.summary)  # Change only the first disputed squint.
        row = next(item for item in study["results"] if item["unexpected"])  # Retain its paired gaze data.
        row.update(first=None, unexpected=None, withheld="turn_right", verdict="missed", gate="turn_withheld")
        report = dict(passed=True, study_preview_passed=True, verify_turns=True, study_results=study["results"])
        with TemporaryDirectory() as root:  # Create a disposable summary from the validator.
            path = Path(root) / "verified.json"  # This is a scripted fixture, never a wearable trace.
            path.write_text(json.dumps(report), encoding="utf-8")  # Preserve the chosen comparison.
            with redirect_stdout(io.StringIO()) as stream:  # Use the same formatting as a live export.
                self.assertEqual(cli.main(["--validation", str(path)]), 0)  # Render only to the terminal.
            self.assertIn("Turn verification enabled", stream.getvalue())  # Distinguish both settings.
            self.assertIn("9/10 matched - 0 unexpected", stream.getvalue())  # A miss never earns Forward.
            self.assertIn("No response - Turn right blocked", stream.getvalue())  # Identify the withheld side.
            self.assertNotIn("Same signals, two previews", stream.getvalue())  # Older files lack the reference.

    def test_paired_validation_displays_actual_actions_and_misses_without_private_values(self) -> None:
        study = deepcopy(self.paired)  # A brief right closure causes one original turn and one displayed miss.
        for row in study["results"]:  # Unrelated new fields must never be reflected into either export.
            row.update(original_weights="<script>private</script>", original_owner="private")
        payload = dict(passed=True, study_preview_passed=True, verify_turns=True, study_results=study["results"])
        with TemporaryDirectory() as root:  # Preserve the real native input and any previous reports.
            path = Path(root) / "private.json"  # The renderer must omit this filename.
            target = path.with_suffix(".html")  # A fresh, local report.
            path.write_text(json.dumps(payload), encoding="utf-8")  # Use the actual native reader.
            with redirect_stdout(io.StringIO()) as stream:  # Compare the terminal with the HTML report.
                self.assertEqual(cli.main(["--validation", str(path), "--html", str(target)]), 0)
            console = stream.getvalue()  # Read the same text that Windows pipes receive.
            page = target.read_text(encoding="utf-8")  # Inspect the standalone export.
        for display in (console, page):  # Both formats must disclose the ordinary controller's wrong turn.
            self.assertIn("Original preview reached 5/6 targets and had unexpected actions on 1/10 trials.", display)
            self.assertIn("Displayed preview reached 5/6 targets and had unexpected actions on 0/10 trials.", display)
            self.assertIn("Turn right / None", display)  # Withheld never enters the actual command list.
            self.assertNotIn("private", display)  # Drop extra source metadata and biometric fields.
        self.assertTrue(console.isascii())  # No special minus or delta character in a Windows pipe.
        self.assertIn("Squint | Turn right / None | Turn right / None | 0 / 0 | -", console)  # No onset pair.
        self.assertIn("Squint | Forward / Forward | None / None | 1750 / 1750 | +0", console)  # A real zero.
        self.assertEqual(page.count('scope="row"'), 10)  # Keep both instances of every cue, including controls.
        self.assertEqual(page.count("<table>"), 2)  # The displayed preview alone receives a graded table.
        self.assertNotIn("<script", page)  # The paired section must remain usable offline.

    def test_verified_demo_compares_same_packets_without_a_live_connection(self) -> None:
        run = partial(experiment, rates=(20,))  # Keep all four conditions and ten trials at one real replay rate.
        with patch("gesture_lab.study_replay.experiment", side_effect=run), patch.object(cli, "_live_study") as live:
            with redirect_stdout(io.StringIO()) as stream:  # Compare both previews with a missing gaze ray.
                self.assertEqual(cli.main(["--demo", "--verify-turns"]), 0)
            self.assertIn("Turn verification enabled", stream.getvalue())  # Preserve the experiment setting.
            self.assertIn("Squint | Turn right / None", stream.getvalue())  # Original turn versus withheld turn.
            self.assertIn("20 Hz  10 / 0   10 / 0   9 / 0   9 / 0", stream.getvalue())  # Grade displayed only.
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):  # Reject before any live read.
                cli.main(["--live", "--verify-turns"])  # An exporter cannot change a running study.
            live.assert_not_called()  # Neither invocation may send a request to Kit.

    def test_paired_errors_survive_correction_and_delay_uses_both_onsets(self) -> None:
        study = deepcopy(self.paired)  # Model an original turn followed by a successful correction.
        wrong, good = [row for row in study["results"] if row["prompt"] == "squint"]  # Two cue instances.
        wrong.update(original_onset_ms=950, original_longest_ms=1550)  # An eventual Forward was possible.
        good.update(original_onset_ms=600, original_longest_ms=1900)  # Original responded 150 ms earlier.
        good.update(unexpected="turn_left", verdict="unexpected", matched=False)  # Late displayed error.
        early = next(row for row in study["results"] if row["prompt"] == "wink_left")  # Also test negative delay.
        early.update(original_onset_ms=early["onset_ms"] + 100, original_longest_ms=400)
        console, _ = render(study, "Test")  # Exercise signs, missing pairs and both directions of error.
        self.assertIn("Original preview reached 6/6 targets and had unexpected actions on 1/10 trials.", console)
        self.assertIn("Displayed preview reached 5/6 targets and had unexpected actions on 1/10 trials.", console)
        self.assertIn("Squint | Turn right / None | Turn right / None | 1550 / 0 | -", console)
        self.assertIn("Squint | Forward / Forward | None / Turn left | 1900 / 1750 | +150", console)
        self.assertIn("400 / 1917 | -100", console)  # Preserve an earlier displayed onset.

    def test_paired_export_rejects_broken_timing_and_action_claims(self) -> None:
        for cue, edits in (  # The first squint is a wrong action with no requested onset.
            ("squint", {"original_longest_ms": 120}),  # No hold without a corresponding response.
            ("squint", {"original_unexpected": None}),  # A wrong first action must be counted.
            ("squint", {"original_first": "<script>private</script>"}),  # Reject arbitrary action strings.
            ("blink", {"original_onset_ms": 0, "original_first": "forward"}),  # No onset for quiet controls.
            ("rest", {"original_unexpected": "turn_right"}),  # A reported error requires a first action.
            ("wink_left", {"original_first": None}),  # No timing without an action.
            ("wink_left", {"original_first": "back"}),  # First command conflicts with the reported intent.
            ("wink_left", {"original_onset_ms": False}),  # Disallow numeric-looking flags.
            ("wink_left", {"original_onset_ms": -1}),  # An onset cannot precede the cue.
            ("wink_left", {"original_longest_ms": 0.4}),  # Durations are integer milliseconds.
            ("wink_left", {"original_longest_ms": 2600}),  # An onset plus hold must fit in the prompt.
            ("wink_right", {"original_unexpected": ["back"]}),  # Refuse structured values.
            ("wink_right", {"onset_ms": None}),  # Validate the displayed half of the comparison too.
        ):
            with self.subTest(cue=cue, edits=edits):
                study = deepcopy(self.paired)  # Apply a single mutation to an otherwise valid run.
                next(row for row in study["results"] if row["prompt"] == cue).update(edits)
                with self.assertRaises(ValueError):  # Fail before rendering misleading comparisons.
                    render(study, "Test")

    def test_paired_validation_needs_both_complete_streams_and_explicit_opt_in(self) -> None:
        rows = self.paired["results"]  # All ten cues have both streams.
        with TemporaryDirectory() as root:  # Never use a saved session.
            path = Path(root) / "input.json"  # Reuse a local fixture across rejection tests.
            target = path.with_suffix(".html")  # No failed input may create a partial report.
            fields = tuple(key for key in rows[0] if key.startswith("original_"))  # All reference fields.
            for enabled, missing in ((False, ()), (1, ()), (True, ("original_first",)), (True, fields)):
                broken = deepcopy(rows)  # Remove either one required field or all four fields from one row.
                for key in missing:  # Leave the original scored trial intact.
                    del broken[-1][key]  # Check the final row too.
                data = dict(passed=True, study_preview_passed=True, verify_turns=enabled, study_results=broken)
                path.write_text(json.dumps(data), encoding="utf-8")  # Use a realistic archived run envelope.
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()) as err:
                    cli.main(["--validation", str(path), "--html", str(target)])  # No fallback to the demo.
                self.assertIn("both previews", err.getvalue())  # Expose an actionable message.
                self.assertFalse(target.exists())  # Rendering must finish before output creation.

    def test_incomplete_or_invalid_rows_do_not_produce_scores(self) -> None:
        for update in (  # Exercise independent forms of misleading evidence.
            {"samples": 0},
            {"baseline_ray_missing": -1},
            {"baseline_samples": True},  # Bad coverage.
            {"ray_missing": 9999},
            {"matched": False},
            {"onset_ms": 0.2},  # Invalid rate, score or time.
        ):
            with self.subTest(update=update):
                broken = deepcopy(self.summary)  # Corrupt a previously matched row.
                broken["results"][0].update(update)  # Preserve every other valid observation.
                with self.assertRaises(ValueError):
                    render(broken, "Test")  # Never present a score with an impossible denominator.
        with self.assertRaises(ValueError):
            render({**self.summary, "phase": "interrupted"}, "Test")  # Even ten rows cannot certify a stopped run.
        broken = deepcopy(self.summary)  # Duplicating a prompt breaks balance.
        broken["results"][0] = broken["results"][1]  # Hide one of the five checks.
        with self.assertRaises(ValueError):
            render(broken, "Test")  # Reject a misleading completed block.

    def test_live_export_calls_only_fixed_loopback_summary_and_refuses_overwrite(self) -> None:
        def respond(code: str, host: str, port: int, timeout: float) -> int:
            self.assertIn(".get('practice_study')", code)  # Select only the approved nested result inside Kit.
            self.assertEqual((host, port, timeout), ("127.0.0.1", 8226, 5.0))  # No arbitrary network destination.
            print(json.dumps(self.summary))  # Match the Kit helper's stdout contract.
            return 0  # A successful, mocked loopback read.

        with TemporaryDirectory() as root, patch.object(kit_exec, "execute", side_effect=respond) as call:
            target = Path(root) / "check.html"  # Use a fresh path.
            args = ["--live", "--html", str(target)]  # Explicitly request one export.
            with redirect_stdout(io.StringIO()) as stream:  # Verify the terminal version too.
                self.assertEqual(cli.main(args), 0)  # Use the mocked helper only.
            self.assertIn("9/10 matched", stream.getvalue())  # Disclose the deliberate error.
            before = target.read_bytes()  # Verify the file survives a second invocation.
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                cli.main(args)  # Existing output must be rejected before calling Kit again.
            call.assert_called_once()  # Exactly one application read.
            self.assertEqual(target.read_bytes(), before)  # No truncation or replacement.

    def test_validation_source_and_failures_never_fall_back_to_demo(self) -> None:
        with TemporaryDirectory() as root, patch.object(kit_exec, "execute", return_value=2) as call:
            path = Path(root) / "native.json"  # Model a small subset of the headless validator's output.
            target = Path(root) / "out.html"  # A failure must leave no file.
            args = ["--validation", str(path), "--html", str(target)]
            payload = {"passed": False, "study_preview_passed": True, "study_results": self.summary["results"]}
            path.write_text(json.dumps(payload), encoding="utf-8")  # Incomplete native run.
            for flags in (args, ["--live", "--profile", str(path)], ["--live", "--html", str(target)]):
                with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                    cli.main(flags)  # Reject failed replay, mixed sources and simulated connection failure.
                self.assertFalse(target.exists())  # Never write a placeholder success.
            call.assert_called_once()  # Only the explicit valid live invocation contacted the stub.
            path.write_text(json.dumps({**payload, "passed": True}), encoding="utf-8")  # Complete native run.
            with redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(args), 0)  # Report the ten synthetic observations.
            self.assertIn("Scripted Isaac Sim validation", target.read_text(encoding="utf-8"))  # Label provenance.
