# SPDX-License-Identifier: Apache-2.0

"""Check G1 release alignment, pose geometry and offline dashboard exports."""

from __future__ import annotations

import io  # Capture parser errors without printing a usage block for every rejection.
import json  # Exercise the same file format the native validator publishes.
import math  # Build turns crossing the +/-pi world heading boundary.
import sys  # Temporarily make the checkout's standalone tool importable.
import unittest  # Keep discovery compatible with the humanoid runner.
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import compare_gaze_motion as motion  # Importing must never require Kit or start XR.


def _snapshot(action: str, start: int, elapsed: float) -> dict:
    """Produce 50 cm or 0.5 rad held progress, followed by an overshoot and slight rebound."""
    # Positive progress peaks 0.2 s after release, then retreats 0.05 units behind the held pose.
    progress = 0.5 * elapsed if elapsed <= 1.2 else 0.45
    signed = -progress if action in ("back", "turn_right") else progress
    if action.startswith("turn"):
        x, y = 0.06 * progress, 0.08 * progress  # Deliberate 5 cm planar drift by the end of fixation.
        initial = math.copysign(3.0, signed)
        yaw = math.remainder(initial + signed, math.tau)  # Sweep across the heading discontinuity.
    else:
        x, y = 0.0, signed  # Motion is along world Y because the initial yaw is 90 degrees.
        yaw = math.pi / 2 + 0.1 * progress  # Deliberate heading error of 0.05 rad at release.
    return {
        "control_sim_time_s": start + elapsed,
        "position_m": [x, y, 0.7],
        "yaw_rad": yaw,
        "status": {"requested_velocity": [0, 0, 0] if elapsed > 1 else [1, 0, 0]},
        "filtered_command": [0.4, 0, 0],  # A decaying command must never be substituted for measured displacement.
    }


def _run() -> dict:
    """Build the validator's four-action hold sequence without recording a wearer."""
    actions, samples = [], []
    for index, action in enumerate(("back", "turn_left", "turn_right", "forward")):
        start = index * 7  # Leave one second between windows to exercise action-local indexing.
        samples.extend(_snapshot(action, start, i / 10) for i in range(61))
        actions.append(
            {
                "action": action,
                "passed": True,
                "requested_speed": 1.0,
                "requested_hold_s": 1.0,
                "held_duration_s": 1.0,
                "release_reason": "eye_tracking_lost" if action == "forward" else "looked_away",
                "motion_origin": _snapshot(action, start, 0.0),
                "held": _snapshot(action, start, 1.0),
                "released": _snapshot(action, start, 1.02),  # Snapshot follows the exact stimulus change.
                "end": _snapshot(action, start, 6.0),
                "signed_held_progress": 0.5,
                "signed_final_progress": 0.45,
            }
        )
    return {
        "run_id": "gaze-move-20261219T010203Z-0ea12f3c",
        "passed": True,
        "phase": "complete",
        "mode": "move",
        "control_mode": "hold",
        "dwell_s": 0.0,
        "hold_s": 1.0,
        "back_hold_s": 1.0,
        "heading_hold": True,
        "speed_scale": 3.0,
        "effective_profile": {
            "forward_m_s": 1.0,
            "backward_m_s": 1.0,
            "yaw_rad_s": 1.0,
            "speed_scale": 3.0,
            "heading_gain": 9.0,
            "heading_filter_s": 0.05,
            "heading_max_yaw_speed": 0.4,
            "command_attack_s": 0.9,
            "command_release_s": 0.06,
        },
        "actions": actions,
        "motion_samples": samples,
    }


class TestCompareGazeMotion(unittest.TestCase):
    """Exercise the command line, malformed inputs and independently known trajectories."""

    def setUp(self) -> None:
        """Keep all logs and generated pages in a disposable test directory."""
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.baseline = root / "original.json"
        self.candidate = root / "second.json"
        self.html = root / "nested" / "comparison.html"
        self.output = root / "summary.json"
        self.baseline.write_text(json.dumps(_run()), encoding="utf-8")

    def _compare(self, data: dict) -> dict:
        """Pair the fixture with one changed input."""
        self.candidate.write_text(json.dumps(data), encoding="utf-8")
        return motion._compare(self.baseline, self.candidate)

    def test_measured_positions_and_rotation(self) -> None:
        """Separate post-release peak from final displacement even after a rebound."""
        result = self._compare(_run())
        for action, metrics in result["baseline"]["actions"].items():
            with self.subTest(action=action):
                turns = action.startswith("turn")
                scale = 180 / math.pi if turns else 100  # Radians to degrees or meters to centimeters.
                self.assertEqual(metrics["unit"], "deg" if turns else "cm")
                self.assertAlmostEqual(metrics["held"], 0.50 * scale)
                self.assertAlmostEqual(metrics["final"], 0.45 * scale)
                self.assertAlmostEqual(metrics["net_after"], -0.05 * scale)  # Net retreat remains signed.
                self.assertAlmostEqual(metrics["peak_after"], 0.10 * scale)  # Early overshoot remains visible.
                self.assertAlmostEqual(metrics["held_speed_fraction"], 0.5)
                self.assertAlmostEqual(metrics["peak_drift_held"], 5.0 if turns else math.degrees(0.05))
                self.assertEqual(sum(t == 0 for t, _ in metrics["trace"]), 1)  # No duplicate release vertex.
                self.assertEqual(metrics["trace"][0][0], -1.0)
                self.assertEqual(metrics["trace"][-1][0], 5.0)

    def test_cli_outputs_are_portable_and_describe_damping(self) -> None:
        """Support old logs alongside a new controller without exporting raw metadata."""
        data = _run()
        data["effective_profile"]["early_stop_damping"] = True
        data["run_id"] = "<script>private</script>"  # Never render untrusted metadata.
        data["captures"] = [{"path": "private-location"}]
        self.candidate.write_text(json.dumps(data), encoding="utf-8")
        args = [self.baseline, self.candidate, "--html", self.html, "--json", self.output]
        self.assertEqual(motion.main(list(map(str, args))), 0)
        html = self.html.read_text(encoding="utf-8")
        summary = self.output.read_text(encoding="utf-8")
        self.assertNotIn("private", html + summary)
        self.assertNotIn("<script", html)
        self.assertEqual(html.count("<svg "), 4)
        self.assertEqual(html.count("<polyline "), 8)
        self.assertEqual(html.count("Tracking loss"), 1)
        self.assertEqual(html.count("Look away"), 3)
        self.assertIn("early damping off", html)
        self.assertIn("early damping on", html)
        self.assertIsNone(json.loads(summary)["candidate"]["run_id"])
        self.assertIn("gaze-move-20261219T010203Z-0ea12f3c", html)

    def test_trial_api_and_signed_change(self) -> None:
        """Calculate a peak change without losing a matching final pose."""
        baseline = motion.read_trial(self.baseline)  # Single-trial entry point for repeat experiments.
        self.assertFalse(baseline["tuning"]["early_stop_damping"])
        data = _run()
        data["early_stop_damping"] = data["effective_profile"]["early_stop_damping"] = True
        data["motion_samples"][12]["position_m"][1] = -0.58  # Smaller backward excursion at 1.2 s.
        result = self._compare(data)
        delta = result["candidate_minus_baseline"]["back"]
        self.assertAlmostEqual(delta["peak_after"], -2.0)  # Two centimeters less peak travel.
        self.assertEqual(delta["net_after"], 0.0)  # Both trajectories finish at the same position.
        self.assertEqual(delta["held_speed_fraction"], 0.0)  # The whole held interval is unchanged.
        data["early_stop_damping"] = False
        with self.assertRaisesRegex(ValueError, "damping"):
            self._compare(data)

    def test_incomplete_failed_or_unmatched_runs_are_rejected(self) -> None:
        """A matching file extension or reported success alone cannot establish comparability."""
        for change in (
            {"passed": False},
            {"phase": "running"},
            {"mode": "preview"},
            {"control_mode": "step"},
            {"capture_actions": True},  # A screenshot run is illustrative and includes extra render updates.
            {"check_switches": "pivot"},  # An additional turning protocol cannot stand in for an ordinary hold.
            {"sim_input_clock": True},  # Elapsed render time changes command ramps when this flag is off.
            {"sim_input_clock": "False"},  # Strings cannot safely stand in for a clock choice.
            {"dwell_s": 0.2},
            {"actions": []},
            {"motion_samples": []},
            {"heading_hold": "false"},
        ):
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self._compare({**_run(), **change})
        data = _run()
        data["effective_profile"]["forward_m_s"] = 0.8
        data["actions"][-1]["requested_speed"] = 0.8  # Even internally consistent but unequal runs must fail.
        with self.assertRaisesRegex(ValueError, "forward_m_s"):
            self._compare(data)
        data = _run()
        data["actions"][0]["end"]["control_sim_time_s"] += 0.07  # Longer observation window.
        with self.assertRaisesRegex(ValueError, "observed_after_s"):
            self._compare(data)

    def test_action_consistency(self) -> None:
        """Require enough samples, a released command and trustworthy pose checkpoints."""
        for change in (
            {"passed": False},
            {"action": "forward"},
            {"release_reason": "eye_tracking_lost"},
            {"signed_held_progress": 0.9},
            {"signed_final_progress": -0.45},
            {"held_duration_s": 1.5},
            {"requested_speed": True},
            {"released": _snapshot("back", 0, 1.0)},
            {"end": _snapshot("back", 0, 3.0)},
        ):
            data = _run()
            data["actions"][0].update(change)
            with self.subTest(field=next(iter(change))), self.assertRaises(ValueError):
                self._compare(data)
        data = _run()
        data["actions"][0]["released"]["status"]["requested_velocity"][0] = 1.0
        with self.assertRaisesRegex(ValueError, "retained"):
            self._compare(data)
        data = _run()
        del data["motion_samples"][11:14]  # Removing the overshoot would improve the apparent outcome.
        with self.assertRaisesRegex(ValueError, "gap"):
            self._compare(data)

    def test_malformed_trace_does_not_publish(self) -> None:
        """Reject malformed timestamps and nonfinite numbers before writing output."""
        for value in (0.0, -1.0, math.inf, math.nan, "0.1", True):
            data = _run()
            data["motion_samples"][1]["control_sim_time_s"] = value
            with self.subTest(value=value), self.assertRaises(ValueError):
                self._compare(data)
        self.candidate.write_text("{}", encoding="utf-8")
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit) as error:
            motion.main([str(self.baseline), str(self.candidate), "--html", str(self.html)])
        self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.html.exists())

    def test_aliases_cannot_overwrite_logs(self) -> None:
        """Preserve native source files and prevent JSON from replacing the HTML."""
        original = self.baseline.read_bytes()
        self.candidate.write_bytes(original)
        for html, numbers in ((self.baseline, self.output), (self.html, self.candidate), (self.html, self.html)):
            with self.subTest(html=html, numbers=numbers), redirect_stderr(io.StringIO()), self.assertRaises(
                SystemExit
            ):
                motion.main(list(map(str, [self.baseline, self.candidate, "--html", html, "--json", numbers])))
            self.assertEqual(self.baseline.read_bytes(), original)
            self.assertEqual(self.candidate.read_bytes(), original)
            self.assertFalse(self.html.exists())
