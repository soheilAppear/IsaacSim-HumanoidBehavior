# SPDX-License-Identifier: Apache-2.0

"""Verify repeat G1 experiments with explicit trial membership and known release motion."""

from __future__ import annotations

import io  # Keep expected parser errors out of test discovery output.
import json  # Exercise the same on-disk path as real native trials.
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

_TESTS = Path(__file__).resolve().parent
with patch.object(sys, "path", [str(_TESTS.parent), str(_TESTS), *sys.path]):
    import summarize_gaze_trials as summary  # Import neither Kit nor graphics libraries.
    from test_compare_gaze_motion_controls import _run  # Reuse the native report geometry fixture.


def _trial(index: int, peak_cm: int) -> dict:
    """Vary measured backward excursion while preserving the held and final poses."""
    data = _run()
    data["run_id"] = f"gaze-move-20261219T010203Z-{index:08x}"
    data["captures"] = [{"path": "personal-directory/ready.png"}]  # Normal preflight captures are allowed.
    if index >= 3:
        data["early_stop_damping"] = data["effective_profile"]["early_stop_damping"] = True
    # The fixture starts at 90 degrees. Negative world Y displacement represents backward travel.
    data["motion_samples"][12]["position_m"][1] = -(0.50 + peak_cm / 100)
    return data


class TestSummarizeGazeTrials(unittest.TestCase):
    """Compare unequal group sizes and reject trials that would bias the summary."""

    def setUp(self) -> None:
        """Write five distinct reports with a skewed baseline and an even candidate group."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.output = self.root / "results" / "comparison.md"
        self.logs = [self.root / f"private-{i}.json" for i in range(5)]
        self.data = [_trial(i, peak) for i, peak in enumerate((8, 10, 18, 6, 7))]
        self._write_logs()

    def _write_logs(self) -> None:
        """Persist only the disposable inputs after a fixture update."""
        for file, data in zip(self.logs, self.data):
            file.write_text(json.dumps(data), encoding="utf-8")

    def test_summary_medians_ranges_and_units(self) -> None:
        """Keep degrees and centimeters separate and compute differences from the group medians."""
        report = summary.summarize_trials(self.logs)
        self.assertIn("Off (n = 3) | On (n = 2)", report)
        self.assertIn("| Backward | Peak after (cm) | 10.00 [8.00, 18.00] | 6.50 [6.00, 7.00] | -3.50 |", report)
        self.assertIn("| Backward | Net after (cm) | -5.00 [-5.00, -5.00]", report)
        self.assertIn("| Turn left | Held (deg) | 28.65 [28.65, 28.65]", report)
        self.assertIn("| Forward | Speed (%) | 50.00 [50.00, 50.00] | 50.00 [50.00, 50.00] | 0.00 pp |", report)
        self.assertNotIn("private-", report)
        self.assertNotIn("personal-directory", report)
        self.assertNotIn(str(self.root), report)
        self.assertIn("<details>", report)
        for run in self.data:
            self.assertEqual(report.count(run["run_id"]), 4)  # One row per direction under each run ID.
        self.assertEqual(report, summary.summarize_trials(self.logs[::-1]))  # Input order must not change the file.
        for trial in self.data[3:]:  # Simulate two slightly longer held intervals in the damping group.
            action = trial["actions"][1]
            action["motion_origin"]["control_sim_time_s"] -= 0.04
            action["held_duration_s"] += 0.04  # Same measured progress means a lower mean held speed.
        self._write_logs()
        changed = summary.summarize_trials(self.logs)
        self.assertIn("48.08 [48.08, 48.08] | -1.92 pp |", changed)  # Absolute change in percentage points.
        self.assertEqual(changed.count("-1.92 pp"), 1)  # Other directions must retain their own observations.

    def test_distinct_valid_runs_required(self) -> None:
        """A duplicate path, renamed log or repeated ID must never increase the sample size."""
        for paths in (self.logs[:-1], self.logs[2:], []):
            with self.subTest(count=len(paths)), self.assertRaisesRegex(ValueError, "at least two"):
                summary.summarize_trials(paths)
        with self.assertRaisesRegex(ValueError, "distinct validator"):
            summary.summarize_trials([*self.logs, self.logs[0]])
        for invalid_id in (self.data[0]["run_id"], "private-location", ""):
            self.data[-1]["run_id"] = invalid_id
            self._write_logs()
            with self.subTest(run=invalid_id), self.assertRaisesRegex(ValueError, "distinct validator"):
                summary.summarize_trials(self.logs)
        self.data[-1] = _trial(4, 8)  # A different ID with the same complete trace as the first run.
        self._write_logs()
        with self.assertRaisesRegex(ValueError, "Duplicate movement traces"):
            summary.summarize_trials(self.logs)

    def test_incompatible_captures_and_conditions(self) -> None:
        """Check both recorded stimuli and effective controller tuning, including within one group."""
        for parent, key, value in (
            (None, "capture_actions", True),
            (None, "passed", False),
            (None, "dwell_s", 0.05),
            (None, "heading_hold", False),
            ("effective_profile", "command_release_s", 0.08),
            ("effective_profile", "heading_gain", 2.0),
            ("effective_profile", "command_attack_s", 0.6),
        ):
            run = self.data[1] = _trial(1, 10)
            target = run[parent] if parent else run
            target[key] = value
            self._write_logs()
            with self.subTest(field=key), self.assertRaises(ValueError):
                summary.summarize_trials(self.logs)

    def test_duration_tolerances_cover_all_runs_per_action(self) -> None:
        """A first trial near the middle cannot hide more than 50 ms of total spread."""
        for timing in ("held_duration_s", "observed_after_s"):
            for maximum in (0.05, 0.08):
                offsets = (0.04, 0.0, maximum, 0.03, 0.04)
                for index, offset in enumerate(offsets):
                    trial = self.data[index] = _trial(index, (8, 10, 18, 6, 7)[index])
                    action = trial["actions"][1]  # Change only the turn-left window.
                    if timing == "held_duration_s":
                        action["motion_origin"]["control_sim_time_s"] -= offset
                        action["held_duration_s"] += offset
                    else:
                        action["end"]["control_sim_time_s"] += offset
                self._write_logs()
                with self.subTest(timing=timing, maximum=maximum):
                    if maximum == 0.05:
                        self.assertIn("Turn left", summary.summarize_trials(self.logs))
                    else:
                        with self.assertRaisesRegex(ValueError, f"turn_left {timing}"):
                            summary.summarize_trials(self.logs)

    def test_cli_creates_report_and_protects_inputs(self) -> None:
        """Create nested output and leave existing files unchanged if validation fails."""
        files = list(map(str, self.logs))
        args = ["--output", str(self.output), *files]
        self.assertEqual(summary.main(args), 0)
        report = self.output.read_text(encoding="utf-8")
        self.assertEqual(report, summary.summarize_trials(self.logs))
        original = self.logs[0].read_bytes()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            summary.main(["--output", files[0], *files])
        self.assertEqual(self.logs[0].read_bytes(), original)
        self.data[-1]["capture_actions"] = True  # Reject capture timing even with four other valid reports.
        self._write_logs()
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            summary.main(args)
        self.assertEqual(self.output.read_text(encoding="utf-8"), report)
