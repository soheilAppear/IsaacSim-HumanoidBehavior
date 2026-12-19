# SPDX-License-Identifier: Apache-2.0

"""Check within-pair deltas, bounded observations and the privacy of offline delivery reports."""

from __future__ import annotations  # Use the same standalone interpreter as the other report tests.

import sys  # Import tools from this checkout instead of a machine-specific installation.
import unittest  # Run independently of USD and Kit.
from pathlib import Path  # Resolve imports relative to this test file.
from unittest.mock import patch  # Restore the prior module path after loading the report.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from gesture_lab.carry_report import render_carry  # Exercise both public report formats together.


def _pair(support: str, relaxed: tuple[int, int], tight: tuple[int, int]) -> dict:
    """Supply independent missing and total counts for each half of a matched pair."""
    return {
        "support": support,  # The hand condition must be constant throughout this pair.
        "baseline_missing": relaxed[0],  # Count missing gaze rays before tightening.
        "baseline_samples": relaxed[1],  # Different windows may contain different numbers of fresh packets.
        "tight_missing": tight[0],  # Count missing rays during the observed effort.
        "tight_samples": tight[1],  # Never infer this denominator from the reference.
        "forward": False,  # A valid effort may produce no action.
        "turn": False,  # Any confirmed turn is counted independently.
        "other": False,  # Retain unexpected commands without naming an inferred intent.
    }


def _study() -> dict:
    """The free pairs have opposite signs and tenfold differences in the reference sample counts."""
    first = _pair("free", (2, 10), (14, 20))  # 20% to 70% gives a 50 point increase.
    first.update(forward=True, turn=True)  # A turn in the same window must remain visible.
    second = _pair("free", (70, 100), (5, 50))  # 70% to 10% gives a 60 point decrease.
    last = _pair("supported", (3, 10), (17, 20))  # A separate 55 point increase.
    last.update(other=True)  # Distinguish an observed other action from silence.
    return {
        "mode": "move",  # The shared preview footer must never mislabel this trial.
        "complete": True,  # Delivery completion does not imply a gaze observation in either cohort.
        "limited": False,  # Report the supplied cap separately from the number of observations.
        "rows": [first, second, last],  # Preserve the supplied order without pooling packets.
        "excluded": {"short": 4, "coverage": 3, "support": 2, "baseline": 1},  # Separate interruption counts.
    }


class TestCarryReport(unittest.TestCase):
    """Verify each denominator, the contrast direction and the limits of what is reported."""

    def test_equal_weight_means_actions_and_observation_counts(self) -> None:
        text, page = render_carry(_study(), "validation")  # Compare two hand conditions in one delivery.
        for output in (text, page):
            self.assertIn("Scripted Isaac Sim validation", output)  # No claim of a real headset.
            self.assertIn("Two-hand support", output)  # The physical classifier also accepts finger contacts.
            self.assertNotIn("Two-palm support", output)  # The live monitor cannot establish exclusive palm use.
            self.assertIn("Moving simulation", output)  # Preserve the actual motion mode.
            self.assertNotIn("Anchored preview", output)  # Replace the default page footer too.
            self.assertIn("-5.0 pp", output)  # Mean of the two free changes, independent of their sample counts.
            self.assertIn("+55.0 pp", output)  # The single supported pair remains a single observation.
            self.assertIn("Supported minus free was +60.0 pp", output)  # Difference between the unrounded means.
            self.assertIn("Forward + Turn", output)  # Keep both flags even in the same interval.
            self.assertIn("70/100", output)  # A denominator must remain visible for each reference.
            self.assertIn("5/50", output)  # The tight denominator differs from its own reference.
            self.assertIn("Short effort 4", output)  # Excluded counts stay out of the observed rates.
            self.assertIn("Coverage interrupted 3", output)  # A lost interval is distinct from a short effort.
            self.assertIn("Support changed 2", output)
            self.assertIn("Missing relaxed reference 1", output)
        self.assertIn("Forward 1/2 | Turn 1/2 | Other 0/2 | No action 1/2", text)  # Allow overlapping flags.
        self.assertIn("Other 1/1 | No action 0/1", text)  # Explicit other action.
        self.assertEqual(page.count("<svg"), 7)  # Two mean bars per condition and one change per pair.
        self.assertIn("default-src 'none'", page)  # No script or network dependency.
        self.assertNotIn("<script", page)

    def test_opposite_conditions_preserve_sign_and_full_range(self) -> None:
        study = _study()  # Check the extremes of the difference between two signed changes.
        free = _pair("free", (0, 10), (10, 10))  # Complete loss during tightening.
        supported = _pair("supported", (10, 10), (0, 10))  # Complete recovery during tightening.
        for early, late, expected in ((free, supported, "-200.0"), (supported, free, "+200.0")):
            study["rows"] = [dict(early, support="free"), dict(late, support="supported")]  # Reverse both changes.
            text, page = render_carry(study, "validation")
            for report in (text, page):
                self.assertIn(f"Supported minus free was {expected} pp", report)  # Never clamp to a single window.

    def test_empty_and_one_sided_interrupted_delivery_remain_unknown(self) -> None:
        study = _study()  # Keep interruption counts even when no pair qualifies.
        study.update(mode=None, rows=[], complete=False)  # No eligible sample and no known movement mode.
        for output in render_carry(study, "live"):
            self.assertEqual(output.count("Unobserved"), 2)  # Absence is explicit for each hand condition.
            self.assertIn("Delivery incomplete", output)  # Retain the unfinished status.
            self.assertNotIn("0.0 pp", output)  # No invented effect size.
            self.assertNotIn("0/0", output)  # No fabricated command rate.
        study.update(mode="preview", rows=[_pair("free", (1, 10), (1, 10))] * 64, limited=True)
        for output in render_carry(study, "live"):
            self.assertIn("64-pair limit reached", output)  # The upper bound is not necessarily the full run.
            self.assertIn("Supported minus free is unavailable", output)  # A missing group has no contrast.
            self.assertEqual(output.count("Unobserved"), 1)  # Only the free condition was observed.
            self.assertIn("0.0 pp", output)  # The measured zero change remains distinct from missing data.

    def test_no_untrusted_fields_or_malformed_observations(self) -> None:
        private = "<script>private</script>"  # Model unexpected source metadata without a real profile.
        study = _study()
        study["device"] = study["rows"][0]["owner"] = study["excluded"]["note"] = private
        for output in render_carry(study, private):  # No extra field or source label may reach either surface.
            self.assertNotIn("private", output)
        for field, value in (  # Mutate one field at a time to exercise independent rejection paths.
            ("mode", private),
            ("mode", None),
            ("complete", 1),
            ("limited", None),
            ("rows", study["rows"] * 22),
            ("support", private),
            ("baseline_samples", 0),
            ("baseline_missing", True),
            ("tight_samples", 0.25),
            ("tight_missing", 99),
            ("turn", 1),
            ("forward", private),
            ("other", None),
            ("short", -1),
        ):
            with self.subTest(field=field):
                bad = _study()  # Avoid cross-contamination between independent invalid conditions.
                target = bad if field in bad else bad["excluded"] if field == "short" else bad["rows"][0]
                target[field] = value  # All changes must fail before a report is returned.
                with self.assertRaises(ValueError) as error:
                    render_carry(bad, "live")
                self.assertNotIn("private", str(error.exception))  # Avoid echo through CLI failures too.
