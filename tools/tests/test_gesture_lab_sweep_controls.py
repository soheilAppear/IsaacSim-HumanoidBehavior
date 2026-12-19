# SPDX-License-Identifier: Apache-2.0

"""Exercise pulse quantization and the cost of suppressing ambiguous right turns."""

from __future__ import annotations  # Defer annotations during test discovery.

import sys  # Expose local modules without installing packages.
import unittest  # Exercise both real preview paths using the standard library.
from pathlib import Path  # Resolve the checkout independently of the working directory.
from unittest.mock import patch  # Restore the import path before other tests start.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):  # Prefer this checkout.
    from gesture_lab.sweep import sweep  # Perform the same experiment as the command-line tool.

_RATES = (10, 12, 15, 20, 30, 60, 90, 120)  # Include the sparse-packet edge cases.


class TestGestureLabSweep(unittest.TestCase):
    """Validate measured responses without mocking the preview controller."""

    @classmethod  # Run the full experiment once for the class.
    def setUpClass(cls) -> None:
        cls.rows = sweep()  # Keep only derived outcomes and sample counts.

    def test_grid_and_quantization(self) -> None:
        expected = [(hz, ms) for hz in _RATES for ms in range(0, 301, 10)]  # Every cell exactly once.
        self.assertEqual([(r["hz"], r["duration_ms"]) for r in self.rows], expected)  # Stable ordering.
        for row in self.rows:  # Compare the sampled interval to an independent ceiling calculation.
            count = (row["hz"] * row["duration_ms"] + 999) // 1000  # Exclude samples at the endpoint.
            self.assertEqual(row["strong_samples"], count)  # Detect extra spikes and off-by-one boundaries.

    def test_release_band_alone_is_forward(self) -> None:
        for row in self.rows:  # No pulse must also erase the original trace's first strong sample.
            if row["duration_ms"] == 0:  # Both policies should recognize a symmetric squint.
                self.assertEqual((row["baseline"], row["guarded"]), ("forward", "forward"))
            else:  # Any sampled crossing is enough to seed the original wink hysteresis.
                self.assertEqual(row["baseline"], "turn_right")  # The closure only falls to 0.24.

    def test_guard_has_rate_dependent_residual_turns(self) -> None:
        first_turn_ms = (210, 170, 140, 160, 140, 140, 140, 130)  # First passing 10 ms bins for starter settings.
        for hz, first in zip(_RATES, first_turn_ms):  # Check both sides of every observed transition.
            for row in self.rows:  # The same nominal duration can cover different fractions of confirmation.
                if row["hz"] == hz and row["duration_ms"] > 0:  # Exclude the no-pulse control.
                    expected = "turn_right" if row["duration_ms"] >= first else "none"  # Veto or pass through.
                    self.assertEqual(row["guarded"], expected, row)  # Include the failing cell in diagnostics.

    def test_identical_wink_and_squint_cost(self) -> None:
        positive = [r for r in self.rows if r["strong_samples"]]  # Every case has evidence for either cue.
        removed = [r for r in positive if r["guarded"] == "none"]  # A veto also costs a genuine wink.
        self.assertEqual(len(removed), 115)  # Count the same cells under both intended labels.
        self.assertTrue(all(r["baseline"] == "turn_right" for r in removed))  # Each veto loses one wink.
        self.assertEqual(sum(r["guarded"] == "turn_right" for r in positive), 125)  # Residual squint errors.
