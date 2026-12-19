# SPDX-License-Identifier: Apache-2.0

"""Check one-channel isolation, real preview boundaries and private offline export."""

from __future__ import annotations  # Keep test discovery independent of the simulator.

import io  # Capture terminal output without printing a local profile path.
import json  # Build a disposable schema 1 profile.
import sys  # Resolve project tools when launched from the checkout.
import unittest  # Run this comparison on ordinary Python.
from contextlib import redirect_stdout  # Keep the terminal representation available for assertions.
from dataclasses import replace  # Change only a single controller option at a time.
from pathlib import Path  # Locate the source tree and disposable results.
from tempfile import TemporaryDirectory  # Never read or overwrite personal calibration data.
from unittest.mock import patch  # Restore the path and detect an unexpected live connection.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):  # Scope tool discovery.
    import run_eye_study as cli  # Check the public command as well as the measurement engine.
    from gesture_lab.closure_map import _PROBES, _frames, _outcome, map_closures  # Probe actual previews.
    from gesture_lab.closure_report import render_map  # Inspect both output formats.
    from gesture_lab.engine import STARTER, PreviewStream  # Recheck the diagram on the actual controller.
    from gesture_lab.runtime.eye_calibration import fit_eye_calibration  # Fit an entirely synthetic profile.
    from test_eye_calibration_controls import captures  # Reuse labeled test measurements.


class TestClosureMap(unittest.TestCase):
    """Require each plotted boundary to be an observed decision at the reported input level."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.data = map_closures()  # Share all 732 starter outcomes across read-only assertions.
        cls.rows = cls.data["rows"]  # Both streams must have an outcome at every level.

    def test_one_changed_field_and_one_common_release(self) -> None:
        for probe in _PROBES:  # Validate the independent variable separately for each scripted gesture.
            low, high = _frames(probe, 0), _frames(probe, 60)  # Opposite ends of the plotted range.
            self.assertEqual(len(low), 120)  # Exactly two seconds at 60 Hz.
            side = ("EyesClosedL", "EyesClosedR")[probe.index]  # No lid tightening may change.
            end = 90 if probe.tail is None else 36  # A 100 ms intervention spans six polls.
            for i, (a, b) in enumerate(zip(low, high, strict=True)):
                self.assertEqual((a["sequence"], a["t"]), (i, i / 60))  # No repeated or delayed readings.
                self.assertEqual(a.keys(), {"sequence", "t", "valid", "weights"})  # No cue or answer fields.
                if 30 <= i < end:  # Check the two edge values before removing the only difference.
                    self.assertEqual((a["weights"][side], b["weights"][side]), (0.0, 0.60))
                    a["weights"][side] = 0.60  # Neither this mutation nor the controller can edit the next frame.
                self.assertEqual(a, b)  # Every other channel, timestamp, baseline and release matches.

    def test_opposite_eye_boundary_and_held_turns(self) -> None:
        left, right, held_left, held_right = self.rows[:4]  # The first two panels vary only the open eye.
        for mode in ("original", "verified"):  # The rule cannot suppress every sustained competing signal.
            self.assertEqual(left[mode], ["turn_left"] * 21 + ["silent"] * 40)  # Includes 0.20.
            self.assertEqual(right[mode], ["turn_right"] * 16 + ["silent"] * 45)  # Includes 0.15.
            self.assertEqual(held_left[mode], ["forward"] * 31 + ["silent"] * 14 + ["turn_left"] * 16)
            self.assertEqual(held_right[mode], ["forward"] * 30 + ["turn_right"] * 31)  # Turn at 0.30.

    def test_short_pulses_separate_silence_from_an_explicit_refusal(self) -> None:
        left, right = self.rows[4:]  # Each column varies the initial six frames, with a fixed tail.
        self.assertEqual(left["original"], ["silent"] * 45 + ["turn_left"] * 16)  # Asymmetric left tail.
        self.assertEqual(left["verified"], ["silent"] * 45 + ["withheld"] * 16)  # Silence stays separate.
        self.assertEqual(right["original"], ["forward"] * 30 + ["turn_right"] * 31)  # Original disputed cue.
        self.assertEqual(right["verified"], ["forward"] * 30 + ["withheld"] * 31)  # No invented Forward.
        self.assertEqual([r["reference"] for r in self.rows], [8, 7, 12, 10, 46, 31])  # Fixed examples only.

    def test_tracking_loss_and_missing_baseline_never_look_like_silence(self) -> None:
        frames = _frames(_PROBES[0], 8)  # This is a valid left wink in the starter profile.
        self.assertEqual(_outcome(replace(STARTER, neutral_s=0.65), frames), "unarmed")  # Need longer rest.
        frames[65]["sequence"] = frames[64]["sequence"]  # A duplicate violates the fixed-grid protocol.
        self.assertEqual(_outcome(STARTER, frames), "conflict")  # Missing evidence cannot remove an error.
        with self.assertRaises(ValueError):  # No measurement can create a movement-enabled controller.
            map_closures(replace(STARTER, preview=False))

    def test_exact_intervals_and_incomplete_grids(self) -> None:
        text, page = render_map(self.data, "starter")  # Same counts in both formats.
        self.assertTrue(text.isascii())  # Preserve key ranges on Windows terminals.
        self.assertIn("0.30-0.60 Withheld", text)  # Verify the last band includes the endpoint.
        self.assertIn("0.30–0.60 Withheld", page)  # Provide intervals as accessible HTML text.
        self.assertEqual(page.count("<svg"), 6)  # One axis per independent variable.
        self.assertEqual(page.count("<details>"), 6)  # Every chart has exact values.
        for update in ({"original": ["silent"] * 60}, {"reference": True}, {"reference": 61}):
            with self.assertRaises(ValueError):  # Refuse impossible markers and shifted columns.
                render_map({"rows": [{**self.rows[0], **update}]}, "starter")

    def test_explicit_local_profile_changes_the_grid_without_a_write_or_live_connection(self) -> None:
        fitted = {"schema_version": 1, **fit_eye_calibration(captures())}  # Entirely synthetic calibration.
        with TemporaryDirectory() as folder, patch.object(cli, "_live_study") as live:  # Disable network access.
            path = Path(folder) / "private-name.json"  # This path cannot appear in a rendered report.
            path.write_text(json.dumps(fitted), encoding="utf-8")  # The profile must remain bit-identical.
            before = path.read_bytes()  # Capture the original before requesting in-memory adjustment.
            report = Path(folder) / "map.html"  # Save only the requested report.
            args = ["--map-closures", "--profile", str(path), "--html", str(report)]  # Explicit source.
            with redirect_stdout(io.StringIO()) as terminal:  # Inspect the summary without printing it.
                self.assertEqual(cli.main(args), 0)  # Drive all six probes under the fitted markers.
            live.assert_not_called()  # Offline means no receiver or Kit query.
            self.assertEqual(path.read_bytes(), before)  # Never persist an adjustment.
            page = report.read_text(encoding="utf-8")  # Inspect the saved document.
            for output in (page, terminal.getvalue()):  # Do not export raw metadata or file names.
                self.assertIn("saved profile", output)
                self.assertNotIn("private-name", output)
                self.assertNotIn("EyesClosedR", output)
                self.assertNotIn("<script", output)
                self.assertNotIn("https:", output)
            self.assertNotIn("0.00-0.20 Left", terminal.getvalue())  # Use the fitted opposite-eye gate.

    def test_readme_timeline_matches_the_scripted_reference(self) -> None:
        frames = _frames(_PROBES[-1], 31)  # The chart uses a 100 ms peak at 0.31, followed by 0.24.
        effort = [row["weights"]["EyesClosedR"] for row in frames[30:90]]  # Inspect only the scripted effort.
        self.assertEqual(effort, [0.31] * 6 + [0.24] * 54)  # Six samples give five strong elapsed intervals.
        for verify in (False, True):  # Use the same packets for the two displayed timelines.
            stream = PreviewStream(replace(STARTER, verify_turns=verify))  # Start disarmed each time.
            events = []  # Retain all changes so a transient wrong direction could not pass.
            for tick, frame in enumerate(frames[:90]):  # Stop at the end of the active gesture.
                command, diagnostic, *_ = stream.step(frame)  # Use the measured state, never just the target.
                if tick < 30:  # The diagram starts at the first effort.
                    continue
                state = command.target if command.state == "preview" else diagnostic["blocker"]  # Actual gate.
                if not events or events[-1][1] != state:  # Retain only transitions at real sample times.
                    events.append((round(1000 * (tick - 30) / 60), state))  # Milliseconds since effort onset.
            decision = (350, "turn_withheld") if verify else (250, "turn_right")  # The README timeline.
            self.assertEqual(events, [(0, "confirming"), decision])  # Neither view ever reports Forward.

    def test_singleton_intervals_and_repeated_outcomes_keep_their_positions(self) -> None:
        edge = {**self.rows[0], "reference": 0, "label": "A & B"}  # A scripted marker on the left edge.
        edge["original"] = ["forward", "silent", "forward"] + ["turn_left"] * 58  # Repeated disjoint Forward.
        text, page = render_map({"rows": [edge]}, "unknown")  # Short labels still need exact accessible text.
        self.assertIn("0.00 Forward | 0.01 Silent | 0.02 Forward | 0.03-0.60 Left", text)
        self.assertIn("A &amp; B", page)  # Escaping must cover chart titles as well as the descriptions.
        self.assertIn("Recheck full eye calibration", text)  # Unknown hold evidence needs a visible warning.
