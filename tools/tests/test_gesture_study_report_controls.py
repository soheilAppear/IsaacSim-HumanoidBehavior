# SPDX-License-Identifier: Apache-2.0

"""Check matched replay, profile reuse, privacy and the local report entry points."""

from __future__ import annotations

import io  # Capture terminal messages without saving console logs.
import json  # Build temporary local summary files from the actual replay.
import sys  # Allow both standard discovery and the bundled Isaac test wrapper.
import unittest  # Avoid additional test dependencies.
from contextlib import redirect_stderr, redirect_stdout  # Verify reports and actionable failure messages.
from copy import deepcopy  # Check mutations without sharing state across tests.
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
