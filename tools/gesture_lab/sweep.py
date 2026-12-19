# SPDX-License-Identifier: Apache-2.0

"""Measure sensitivity to one right-eye closure pulse during sustained bilateral effort.

The pulse starts exactly on the first effort sample and ends before the sample
at its nominal duration. After the pulse the right eye stays in the release
band. A zero-duration pulse therefore never reaches the wink start marker.
The neutral windows and reaction delay come from the standard synthetic case.
The effort is noiseless so only pulse width and polling rate vary within each
grid comparison. This tests one timing alignment and the starter thresholds.

Each observation has two interpretations. A right turn is wrong for an intended
squint and correct for an intended right wink. Silence misses both commands.
The prompt affects scoring only, so both interpretations share one replay.
"""

from __future__ import annotations  # Defer evaluation of annotations during import.

from gesture_lab.engine import compare_trial  # Use the actual preview and its experimental veto.
from gesture_lab.traces import synthetic_trials  # Reuse the standard arming and release windows.

__all__ = ["sweep"]  # Expose the grid without coupling it to a report format.


def sweep() -> list[dict]:
    """Return observed actions and sampled pulse length for every frequency and duration."""
    rows = []  # Keep increasing rate and duration order for reproducible reports.
    for hz in (10, 12, 15, 20, 30, 60, 90, 120):  # Include sparse inputs and common headset rates.
        trials = synthetic_trials(seed=0, repeats=1, hz=hz)  # Fix onset and neutral noise at each rate.
        frames = next(fs for case, _, fs in trials if case == "squint_closure_spike")  # One fresh template.
        effort = [f["weights"] for f in frames if f["weights"]["LidTightenerL"] >= 0.30]  # Skip the cue delay.
        for duration_ms in range(0, 301, 10):  # Include both zero and a pulse longer than confirmation.
            strong_samples = 0  # Count the entire leading pulse, even if it outlasts confirmation.
            for index, weights in enumerate(effort):  # Overwrite every effort sample on every pass.
                strong = index * 1000 < duration_ms * hz  # Exact half-open interval without float rounding.
                strong_samples += int(strong)  # Short pulses can span more than one sample at high rates.
                weights["EyesClosedL"] = 0.13  # Allow a right wink throughout.
                weights["EyesClosedR"] = 0.32 if strong else 0.24  # Start above 0.30 and settle above 0.20.
                weights["LidTightenerL"] = 0.43  # Keep the left lid above the squint gate.
                weights["LidTightenerR"] = 0.41  # Match the standard bilateral effort without jitter.
            trial = compare_trial("squint_closure_spike", "squint", frames)  # Reset both policies per cell.
            rows.append(  # Store derived values only so no row retains the next iteration's mutable frames.
                {
                    "hz": hz,  # Polls per second, all fresh.
                    "duration_ms": duration_ms,  # Requested pulse width before sampling.
                    "strong_samples": strong_samples,  # Number of polls above the right activation threshold.
                    "baseline": trial["baseline"]["observed"],  # First original in-prompt action.
                    "guarded": trial["guarded"]["observed"],  # Same cue after masking unsupported turns.
                }
            )
    return rows  # Each row can be scored against either intended gesture.
