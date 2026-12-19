# SPDX-License-Identifier: Apache-2.0

"""Test temporal separation of prompts with matching four-channel histograms."""

from __future__ import annotations

import io  # Suppress expected CLI errors during misuse checks.
import sys  # Locate the operator entry point without changing the permanent search path.
import unittest  # Standard library only.
from collections import Counter  # Compare whole bilateral eye pairs, including repeat counts.
from contextlib import redirect_stderr  # Do not print fake profile paths.
from pathlib import Path  # Locate the tools directory during discovery.
from unittest.mock import patch  # Test fail-closed checks with a single deliberate perturbation.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import run_eye_study as cli  # Check the same command operators use.
    from gesture_lab import hold_audit as audit  # Use the real production fitter and preview.
    from gesture_lab.hold_report import render_audit  # Verify counts after rendering as well as before.


class TestHoldAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.rows = audit.audit_holds()  # Pay for the complete 96-replay comparison only once.

    def test_expected_actions_and_calibration_agree_across_all_rates(self) -> None:
        """Derive expected behavior independently from elapsed times, including the low-rate exceptions."""
        self.assertEqual(len(self.rows), 48)  # Six cases at eight sample rates.
        targets = {"left_wink": "turn_left", "right_wink": "turn_right", "squint": "forward"}
        for row in self.rows:
            case, hz = row["phase"], row["hz"]  # Each pair uses exactly one sampling clock.
            for order in ("grouped", "scattered"):
                with self.subTest(case=case, hz=hz, order=order):
                    result = row[order]  # The method receives no labels during replay.
                    if case in targets:
                        duration = (4 * hz * 4 // 5 - 2) / hz if order == "grouped" else 3 / hz
                        threshold = {"left_wink": 0.18, "right_wink": 0.25, "squint": 0.35}[case]
                        accepted = duration >= threshold  # The same four samples span less time at higher rates.
                        expected = (targets[case],) if accepted else ()  # A flicker below confirmation stays quiet.
                    else:
                        accepted = order == "scattered"  # Both short rest packets interrupt the early Forward.
                        expected = () if accepted else ("forward",)  # Silence is correct only on a blink.
                        if case != "blink":  # The scripted wink should still follow the unintended command.
                            expected += ("turn_left" if case == "before_left" else "turn_right",)
                    self.assertIs(result["accepted"], accepted)  # Calibrate independently of the replay.
                    self.assertEqual(result["actions"], expected)  # Never erase an early erroneous Forward.
        summary, page = render_audit(self.rows)  # Verify the actual operator report.
        self.assertIn("51/96", summary)  # Number accepted across all conditions.
        self.assertIn("96/96", page)  # All accept and reject decisions agree with expected command presence.
        self.assertIn("45/48", page)  # Three low-rate pairs produced the same response in both orders.
        self.assertNotIn("LidTightener", page)  # Charts describe the stimulus without exporting raw samples.

    def test_matching_whole_packets_and_elapsed_notches_at_twenty_hz(self) -> None:
        """The paired display counts include all original samples, even the final qualifying packet."""
        reference = audit._reference(20)  # Supply exactly one sampling rate to the fixture.
        for pair in (row for row in self.rows if row["hz"] == 20):
            cue = pair["phase"]  # Read only the cue identifier from the results table.
            phase = {"before_left": "left_wink", "before_right": "right_wink"}.get(cue, cue)
            orders = [audit._stimulus(cue, 20, reference[phase], grouped) for grouped in (True, False)]
            signatures = [Counter(tuple(sorted(row.items())) for row in data) for data, _ in orders]
            self.assertEqual(*signatures)  # Per-eye equality alone would allow a changed closure difference.
            self.assertNotEqual(orders[0], orders[1])  # Confirm an actual ordering intervention.
            self.assertEqual(pair["scattered"]["longest_ms"], 150)  # Four fresh samples cover three intervals.
            self.assertEqual(pair["grouped"]["longest_ms"], 3100 if cue in audit._HOLDS else 450)

    def test_changed_bilateral_samples_or_missing_reference_are_rejected(self) -> None:
        baseline = audit._stimulus  # Corrupt just one group while preserving all the other observations.

        def corrupt(case: str, hz: int, base: list[dict], grouped: bool) -> tuple[list[dict], tuple[bool, ...]]:
            rows, marks = baseline(case, hz, base, grouped)  # Begin with the standard paired fixture.
            if grouped:
                rows[0] = dict(rows[0], EyesClosedR=0.99)  # A single closure change invalidates the experiment.
            return rows, marks

        with patch.object(audit, "_stimulus", corrupt), self.assertRaisesRegex(RuntimeError, "bilateral"):
            audit.audit_holds(rates=(20,))  # Never report unmatched pairs.
        with patch.object(audit, "_fit", return_value={"summary": {"fit_phases": {}}}):
            with self.assertRaisesRegex(RuntimeError, "qualified reference"):
                audit.audit_holds(rates=(20,))  # A rejected profile cannot drive a preview.

    def test_audit_cannot_read_or_relabel_a_personal_profile(self) -> None:
        for args in (["--profile", "absent.json"], ["--follow-up"], ["--verify-turns"], ["--live"]):
            with self.subTest(args=args), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
                cli.main(["--audit-holds", *args])  # Reject before opening a profile or contacting a running scene.
            self.assertEqual(error.exception.code, 2)  # Return a normal usage error.
