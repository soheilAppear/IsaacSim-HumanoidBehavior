# SPDX-License-Identifier: Apache-2.0

"""Check paired packet timelines and calibration agreement without a running simulator."""

from __future__ import annotations  # Match the standalone report's Python support.

import sys  # Resolve the checkout's local tools for test discovery.
import unittest  # Run on the ordinary and bundled Python interpreters.
from pathlib import Path  # Avoid relying on a specific working directory.
from unittest.mock import patch  # Isolate the temporary search path.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):  # Import once from tools.
    from gesture_lab.hold_report import render_audit  # Exercise the same rendering function as the CLI.


def _pair(phase: str = "before_right", hz: int = 20) -> dict:
    """Put eight interfering packets together and then space them one packet apart."""
    return {
        "phase": phase,  # A direction change must remain visible in the command column.
        "hz": hz,  # Derive elapsed milliseconds from the provided observation rate.
        "grouped": {
            "timeline": (True,) * 8 + (False,) * 8,  # Eight consecutive packets cover seven intervals.
            "longest_ms": round(7000 / hz),  # The first packet starts the clock.
            "actions": ("forward", "turn_right"),  # Keep the first error despite a correct final direction.
            "accepted": False,  # The proposed fit rejected this action sequence.
        },
        "scattered": {
            "timeline": (True, False) * 8,  # Preserve the marked packet count.
            "longest_ms": 0,  # Every mark stands alone.
            "actions": ("turn_right",),  # The isolated packets did not produce an extra action.
            "accepted": True,  # The expected direction qualified alone.
        },
    }


class TestHoldReport(unittest.TestCase):
    """Require explicit errors, observed denominators and a self-contained page."""

    def test_counts_timelines_and_disagreements(self) -> None:
        blink = _pair("blink", 10)  # The ten-hertz run belongs only in the rate table.
        blink["grouped"].update(actions=("forward",), accepted=True)  # Simulate a fit that missed an error.
        blink["scattered"]["actions"] = ()  # Silence on a blink is expected.
        text, page = render_audit([_pair(), blink])  # Include an independent 20 Hz before-wink pair.
        for report in (text, page):
            self.assertIn("Calibration accepted 3/4", report)  # Include accepted bad fits in this total.
            self.assertIn("Fit and preview agreed on 3/4", report)  # The rejected wrong pair also agrees.
            self.assertIn("At 20 Hz, preview actions differed in 1/1 pairs.", report)
            self.assertIn("No action", report)  # Distinguish the silent blink from an untested comparison.
        self.assertIn("Forward -> Turn right", text)  # Preserve first appearance order in the terminal.
        self.assertIn("Forward → Turn right", page)  # Both commands are visible without opening a tooltip.
        self.assertIn("350 / 0", text)  # The first observation does not span a full interval.
        self.assertEqual(page.count('role="img"'), 2)  # Both arrangements at 20 Hz only.
        self.assertEqual(page.count("8 of 16 marked."), 2)  # Expose the fixed denominator without relying on color.
        self.assertIn("Accepted · Disagree", page)  # An accepted extra command must be conspicuous.
        self.assertIn("default-src 'none'", page)  # The page can open offline.
        self.assertNotIn("<script", page)  # No scripted plotting library.

    def test_private_fields_and_absent_rate(self) -> None:
        row = _pair("squint", 12)  # A rate subset may omit the illustration.
        row["grouped"].update(accepted=True, actions=("forward",), owner="<script>secret</script>")
        row["scattered"].update(accepted=False, actions=(), path="private.json")  # A missing Forward is incorrect.
        for report in render_audit([row]):
            self.assertIn("Fit and preview agreed on 2/2", report)  # A correctly rejected miss agrees.
            self.assertNotIn("20 Hz", report)  # Never relabel a different sample rate.
            self.assertNotIn("secret", report)  # Additional keys cannot become HTML or terminal text.
            self.assertNotIn("private.json", report)  # Avoid disclosing local metadata.

    def test_rejects_untrusted_or_unpaired_data(self) -> None:
        for field, value in (  # Keep every dynamic display field in its closed vocabulary.
            ("phase", "<script>secret</script>"),
            ("hz", True),
            ("accepted", "yes"),
            ("actions", ("<b>secret</b>",)),
            ("actions", ("forward", "forward")),
            ("timeline", (1, 0) * 8),
            ("timeline", (False,) * 16),
            ("longest_ms", "secret"),
        ):
            with self.subTest(field=field):
                row = _pair()  # Isolate the field under test.
                target = row if field in row else row["grouped"]  # Cover the row and its nested measurement.
                target[field] = value  # No input text may reach a generated report or error message.
                with self.assertRaises(ValueError) as error:
                    render_audit([row])
                self.assertNotIn("secret", str(error.exception))  # Return a generic validation failure.
        for rows in ([], [_pair(), _pair()]):  # An empty result or a duplicate pair distorts the denominator.
            with self.assertRaises(ValueError):
                render_audit(rows)
