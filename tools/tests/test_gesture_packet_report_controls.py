# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check local poll timing summaries without using a headset, a live receiver or saved profiles."""

from __future__ import annotations

import sys  # Resolve the report package during standalone test discovery.
import unittest  # Use the same runner as the other study tests.
from pathlib import Path  # Locate the checkout relative to this test.
from unittest.mock import patch  # Restore the import path after loading the offline fixtures.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from gesture_lab.engine import STARTER  # Use the ordinary anchored preview.
    from gesture_lab.study_replay import replay  # Generate a complete ten-cue summary.
    from gesture_lab.study_report import render  # Exercise both output surfaces.

_ZERO = {"full": 0, "together": 0, "delayed": 0, "unknown": 0, "upper_only": 0, "max_delay_ms": None}
_TIMING = dict(_ZERO, full=17, together=11, delayed=4, unknown=2, upper_only=23, max_delay_ms=38)


class TestPacketTimingReport(unittest.TestCase):
    """Keep full-face timing separate from eye-only coverage and preserve earlier summaries."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.legacy = replay(STARTER, 20, spike=False, hide_ray=False)  # Avoid inventing any cue scores.
        cls.legacy.pop("packet_timing", None)  # Explicitly emulate a study recorded before timing was tracked.

    def test_both_outputs_include_only_validated_counts(self) -> None:
        timing = dict(_TIMING, path="<script>private</script>", weights={"sensitive": 0.7})  # Ignore metadata.
        console, page = render(dict(self.legacy, packet_timing=timing), "Preview")  # Render one mixed session.
        for output in (console, page):
            self.assertIn("17 full-face updates", output)  # Include the two unknown samples.
            self.assertIn("11 appeared on the same poll", output)  # Both counters advanced together.
            self.assertIn("4 appeared on a later poll", output)  # Earlier eyes were observed.
            self.assertIn("2 had unknown timing", output)  # No inference from missing timestamps.
            self.assertIn("counted separately (23)", output)  # Eye-only coverage has its own count.
            self.assertIn("Longest observed gap was 38 ms", output)  # Show the local peak.
            self.assertIn("cannot measure network latency", output)  # Do not imply a network measurement.
            self.assertNotIn("private", output)  # No path or arbitrary HTML.
            self.assertNotIn("sensitive", output)  # No raw channel names.
        self.assertNotIn("<script", page)  # All visible content is static.
        before, original = render(self.legacy, "Preview")  # A missing summary must remain absent.
        self.assertEqual(console.split("\nWhen did the full face update?")[0], before)  # Existing text unchanged.
        start = page.index("<h2>When did the full face update?")  # Remove only the timing section.
        end = page.index("\n<h2>How often was gaze unavailable?", start)  # Preserve the prior line break.
        self.assertEqual(page[:start] + page[end:], original)  # The rest of the page stays byte-identical.

    def test_missing_and_rounded_zero_are_distinct(self) -> None:
        for timing in (_ZERO, dict(_ZERO, upper_only=7), dict(_ZERO, full=3, unknown=3)):
            for output in render(dict(self.legacy, packet_timing=timing), "Preview"):
                self.assertIn("No gap was measured", output)  # No delayed face means no measured maximum.
                self.assertNotIn("Longest observed gap", output)  # Avoid reporting artificial zero latency.
        rounded = dict(_TIMING, max_delay_ms=0)  # A small measured split may round to zero.
        for output in render(dict(self.legacy, packet_timing=rounded), "Preview"):
            self.assertIn("Longest observed gap was 0 ms", output)  # Preserve a valid rounded observation.

    def test_rejects_missing_invalid_and_inconsistent_counts(self) -> None:
        invalid = [None, [], dict(_TIMING, full=18), dict(_ZERO, max_delay_ms=0)]  # Bad shape or totals.
        for key in _TIMING:  # Every advertised field is required, including an explicit absent maximum.
            invalid.append({k: value for k, value in _TIMING.items() if k != key})
            for value in (True, -1, 0.5, 1_000_001, None, "private"):  # Enforce strict bounded integers.
                invalid.append(dict(_TIMING, **{key: value}))
        for timing in invalid:
            with self.subTest(timing=timing), self.assertRaises(ValueError):  # Never silently omit bad input.
                render(dict(self.legacy, packet_timing=timing), "Preview")  # Report through the public API.
