# SPDX-License-Identifier: Apache-2.0

"""Check the matched dropout demonstration without Kit, devices or saved calibration."""

import json  # Confirm that the bounded result can round-trip without custom encoders.
import socket  # Prohibit any receiver startup during the offline replay.
import sys  # Temporarily add the checkout's tools directory for isolated discovery.
import unittest  # Use the existing standalone gesture test runner.
from dataclasses import replace  # Modify a confirmation delay only for the independence check.
from pathlib import Path  # Resolve the tools directory relative to this file.
from unittest.mock import patch  # Restore import paths and temporary test restrictions.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from gesture_lab import carry_replay  # Exercise the real replay and its production dependencies.
    from gesture_lab.carry_report import render_carry  # Verify the result through the actual comparison renderer.


class TestCarryReplay(unittest.TestCase):
    """Separate an existing gaze problem from an identical loss appearing during tightening."""

    def test_replay_is_local_repeatable_and_counts_fresh_pairs(self) -> None:
        no_socket = patch.object(socket, "socket", side_effect=AssertionError("Unexpected receiver"))
        no_profile = patch.object(Path, "open", side_effect=AssertionError("Unexpected profile access"))
        with no_socket, no_profile:
            result = carry_replay.carry_demo()  # Run the normal fixture with no device or profile access.
            self.assertEqual(result, carry_replay.carry_demo())  # A new invocation has no retained history.
        self.assertEqual(json.loads(json.dumps(result, allow_nan=False)), result)  # Use portable summary values.
        self.assertEqual(result["mode"], "preview")  # No movement or user calibration is required.
        self.assertTrue(result["complete"] and not result["limited"])  # The entire scripted round fits.
        self.assertEqual(sum(result["excluded"].values()), 0)  # Every scheduled pair must qualify.
        expected = [("free", 0, 0), ("free", 7, 7), ("supported", 0, 0), ("supported", 0, 7)]
        for row, counts in zip(result["rows"], expected, strict=True):  # Detect extra or missing rows as well.
            self.assertEqual((row["support"], row["baseline_missing"], row["tight_missing"]), counts)
            self.assertEqual((row["baseline_samples"], row["tight_samples"]), (14, 14))  # Ignore cached polls.
            self.assertTrue(row["forward"] and not row["turn"] and not row["other"])  # Actual starter responses.

    def test_equal_tight_loss_has_different_relaxed_references(self) -> None:
        terminal, page = render_carry(carry_replay.carry_demo(), "demo")  # Require the normal report format.
        for report in (terminal, page):
            self.assertIn("No grasp was measured", report)  # Isolate scripted labels from the live shelf task.
            self.assertNotIn("Delivery complete", report)  # The standalone replay never simulates a transfer.
        self.assertIn("Relaxed 25.0% | Tight 25.0% | Change 0.0 pp", terminal)  # Preexisting loss cancels out.
        self.assertIn("Relaxed 0.0% | Tight 25.0% | Change +25.0 pp", terminal)  # New loss after tightening.
        self.assertIn("Supported minus free was +25.0 pp", page)  # The HTML must show the same comparison.

    def test_commands_are_measured_during_the_scoring_window(self) -> None:
        delayed = replace(carry_replay.STARTER, squint_confirm_s=0.70)  # Longer than the measured 520 ms.
        with patch.object(carry_replay, "STARTER", delayed):
            rows = carry_replay.carry_demo()["rows"]  # Keep the same gestures, timing and ray availability.
        self.assertEqual(len(rows), 4)  # Lid effort does not depend on a command reaching confirmation.
        self.assertFalse(any(row["forward"] for row in rows))  # Later Forward cannot rewrite the earlier window.
