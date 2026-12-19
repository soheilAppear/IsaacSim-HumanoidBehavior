# SPDX-License-Identifier: Apache-2.0

"""Export a sample-aligned pulse experiment as inspectable CSV and an offline decision map."""

from __future__ import annotations

import csv  # Make all tested combinations available for independent analysis.
from itertools import groupby  # Each ordered frequency group becomes one table row.
from pathlib import Path  # Load a template beside this module regardless of the working directory.

from gesture_lab.sweep import sweep  # Replay all cells in Python, never reimplement recognition in JavaScript.

_LABELS = {"forward": "Forward", "turn_right": "Right", "none": "Silent"}  # Expose only known preview outcomes.


def _cell(row: dict) -> str:
    """Render one observation with accessible text, even when scripts are disabled."""
    before = _LABELS[row["baseline"]]  # Map the actual unguarded command to a fixed safe label.
    after = _LABELS[row["guarded"]]  # Colors represent actions independently of the intended gesture.
    duration = int(row["duration_ms"])  # Index columns by physical pulse duration.
    rate = int(row["hz"])  # Distinguish equal pulses sampled on different clocks.
    count = int(row["strong_samples"])  # Include the whole pulse even if it outlasted the decision.
    title = f"{rate} Hz, {duration} ms, {count} high samples. Baseline {before}. Guarded {after}."
    return (  # Store only fixed labels and integers in the local chart.
        f'<td class="{after}" data-hz="{rate}" data-ms="{duration}" data-n="{count}" '
        f'data-base="{before}" data-guard="{after}" title="{title}" aria-label="{title}">{after[0]}</td>'
    )


def write_sensitivity(directory: Path) -> None:
    """Write the complete grid and a local interactive chart from one deterministic replay."""
    rows = sweep()  # Run once so the visual and numeric outputs cannot disagree.
    with (directory / "sensitivity.csv").open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))  # Preserve the documented column order.
        writer.writeheader()  # Include frequency, duration, count and both decisions.
        writer.writerows(rows)  # Keep the zero-duration negative controls.
    grid = []  # Build a static, printable matrix with one row per tested rate.
    for hz, group in groupby(rows, key=lambda row: row["hz"]):  # The sweep already returns numeric order.
        cells = "".join(_cell(row) for row in group)  # Each column represents a 10 ms increment.
        grid.append(f'<tr><th scope="row">{hz}</th>{cells}</tr>')  # Label the sampling rate for each row.
    ticks = "".join(  # Label every fifth bin while giving all bins an accessible column header.
        f'<th scope="col" aria-label="{ms} milliseconds">{ms if ms % 50 == 0 else ""}</th>' for ms in range(0, 301, 10)
    )
    template = Path(__file__).with_name("pulse_chart.html").read_text(encoding="utf-8")  # No external assets.
    chart = template.replace("{{ticks}}", ticks).replace("{{grid}}", "\n".join(grid))  # Use generated cells only.
    with (directory / "sensitivity.html").open("x", encoding="utf-8") as stream:  # Never overwrite prior results.
        stream.write(chart)  # One self-contained document can be opened offline.
