# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify the synthetic OSC schedule, preview timing, fault diagnostics and offline command line."""

from __future__ import annotations

import io  # Inspect operator-facing output without writing a report.
import sys  # Resolve the checkout's command-line modules.
import unittest  # Support ordinary and bundled Python discovery.
from collections import Counter  # Verify each condition's independent denominator.
from contextlib import redirect_stdout  # Capture the normal operator command.
from dataclasses import replace  # Perturb one output event without changing production recognition.
from pathlib import Path  # Locate the source relative to this test.
from unittest.mock import patch  # Keep injected defects confined to one trial.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import run_eye_study as cli  # Use the ordinary offline operator entry point.
    from gesture_lab import split_audit as lab  # Exercise the real parser and FACE controller.
    from gesture_lab.split_report import render_split  # Test both renderings of the same evidence.


class TestSplitAudit(unittest.TestCase):
    """Require all boundary, longer effort, early release and last-packet checks."""

    @classmethod
    def setUpClass(cls) -> None:
        with patch.object(lab.SteamLinkFaceInput, "start", side_effect=AssertionError("No socket needed")):
            cls.audit = lab.audit_split()  # Run the entire matrix just once without any live receiver.

    def test_regions_advance_only_their_own_osc_evidence(self) -> None:
        """Prove the split encoder leaves cached eye evidence untouched when the lower region arrives."""
        receiver = lab.SteamLinkFaceInput(require_squint=True)  # Require the two independent refresh counters.
        packets = (lab._FULL["neutral"], lab._EYES["squint"], lab._MOUTH)  # One whole frame then two regions.
        counters = []  # Compare both counters after each individual poll.
        for index, packet in enumerate(packets):
            now = 10.0 + 0.025 * index  # Stay well inside the freshness limit.
            self.assertTrue(receiver.ingest_packet(packet, now_s=now))  # Exercise the real OSC decoder.
            face = receiver.snapshot(now_s=now)  # Keep the lower region valid during the gap.
            self.assertTrue(face.valid)  # No eye-only coverage fallback.
            counters.append((face.sequence, face.eye_sequence))  # Full frames and eye pairs respectively.
        self.assertEqual(counters, [(1, 1), (1, 2), (2, 2)])  # Only the first region provided fresh eyes.

    def test_matrix_and_eye_deadlines(self) -> None:
        """Calculate the correct eye tick independently using integer millisecond thresholds."""
        rows = self.audit["rows"]  # Verify the raw result before relying on a headline.
        counts = Counter(row["kind"] for row in rows)  # The last test uses only positive mouth offsets.
        self.assertEqual(counts, {"edge": 216, "long": 216, "short": 216, "late-short": 120})
        self.assertEqual((self.audit["passed"], self.audit["failed"]), (768, 0))  # No hidden anomalies.
        targets = {"squint": ("forward", 350), "left_wink": ("turn_left", 180), "right_wink": ("turn_right", 250)}
        for row in rows:
            cue = row["pose"]  # Do not derive expected actions from any controller output.
            hz, offset = row["hz"], row["offset_pct"]  # Mouth time relative to the eye, in period hundredths.
            if row["kind"] in ("short", "late-short"):
                self.assertEqual((row["actions"], row["observed_ms"]), ((), None))  # No wink arming either.
                continue
            target, threshold = targets[cue]  # One action with the expected direction.
            tick = (threshold * hz + 999) // 1000  # A fractional deadline requires another complete pair.
            confirm = (1000 * tick + 10 * max(0, offset)) / hz  # Require the slower of the two regions.
            self.assertAlmostEqual(row["observed_ms"], confirm, delta=0.00051)  # Three decimal places in ms.
            self.assertEqual(row["actions"], (target,))  # No duplicate activations across the reopening.
            if row["mode"] == "step" and cue != "squint":
                last = hz // 2 if row["kind"] == "long" else tick  # Wait through the entire deliberate wink.
                confirm += 1000 * (last + 1 - tick) / hz  # The first completed reopened pair requests a turn.
            self.assertAlmostEqual(row["action_ms"], confirm, delta=0.00051)  # Measure actual command timing.

    def test_failure_details_preserve_early_and_duplicate_commands(self) -> None:
        """Inject an early wrong command with velocity before the real controller activates."""
        update = lab.FacialLocomotion.update  # Preserve the actual controller and all other events.

        def early(controller: lab.FacialLocomotion, **kwargs: object) -> object:
            command = update(controller, **kwargs)  # Obtain the true state at each packet.
            if kwargs["now_s"] == 10.0:  # Corrupt only the first deliberate eye pair.
                return replace(command, activated_action="turn_right", velocity=(0.1, 0.0, 0.0))
            return command  # Keep the later correct Forward event.

        with patch.object(lab.FacialLocomotion, "update", early):
            bad = lab._trial("edge", "hold", "squint", 20, -90)  # Replace the matrix's first observation.
        self.assertEqual(bad["actions"], ("turn_right", "forward"))  # Never hide an initial wrong direction.
        self.assertEqual(set(bad["issues"]), {"target", "velocity", "count", "duplicate", "early", "activation"})
        result = dict(self.audit, passed=767, failed=1, rows=[bad, *self.audit["rows"][1:]])  # One failed trial.
        for output in render_split(result):
            self.assertIn("767/768", output)  # Multiple issues count once against the denominator.
            self.assertIn("Nonzero preview velocity", output)  # Expose the most important fault.
            self.assertIn("Turn right, Forward", output)  # Name both commands in order.
            self.assertIn("350 / 0", output)  # A zero-time response must remain visible.

    def test_cli_and_standalone_page(self) -> None:
        """Produce the offline report without a profile, input socket, external asset or test-only launcher."""
        text, page = render_split(self.audit)  # Generate the real script-free page from the command evidence.
        self.assertIn("768/768", page)  # Show how many independent cases ran.
        self.assertIn("default-src 'none'", page)  # No external resources.
        self.assertNotIn("<script", page)  # The table requires no JavaScript.
        self.assertNotIn("LidTightenerL", page)  # No expression packet details in the report.
        self.assertIn("275 / 275 | 325 / 325 | Turn right", text)  # 20 Hz, 25 ms delayed mouth.
        with patch.object(lab, "audit_split", return_value=self.audit), redirect_stdout(io.StringIO()) as output:
            self.assertEqual(cli.main(["--audit-split"]), 0)  # Check routing without replaying all cases twice.
        self.assertEqual(output.getvalue().strip(), text)  # The operator sees exactly the checked report.
        with self.assertRaises(ValueError):  # An incomplete matrix cannot inherit the headline.
            render_split(dict(self.audit, rows=self.audit["rows"][1:]))
