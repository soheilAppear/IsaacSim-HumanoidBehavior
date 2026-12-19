#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Summarize repeated G1 hold-mode validation logs with early stop damping off and on.

Supply at least two independent, passing, non-capture runs per setting. The
standalone Markdown report describes measured simulation outcomes by direction.
"""

from __future__ import annotations

import argparse  # Run the analysis on ordinary Python without starting Kit.
import math  # Check every derived metric before publishing any evidence.
from pathlib import Path  # Use paths only for local input and output.
from statistics import median  # Give each independent run one observation per direction.

if __package__:  # Also support importing this tool from the repository root.
    from tools.compare_gaze_motion import read_trial
else:
    from compare_gaze_motion import read_trial  # Direct script execution places tools on the import path.

__all__ = ["summarize_trials", "main"]

# The validator fixes the inputs and release events. Only the experimental damping toggle may differ.
_ACTIONS = {"forward": "Forward", "back": "Backward", "turn_left": "Turn left", "turn_right": "Turn right"}
_METRICS = {"peak_after": "Peak after", "net_after": "Net after", "held": "Held", "held_speed_fraction": "Speed"}
_MAX_SPREAD_S = 0.05  # Same per-action tolerance as the two-run comparison, applied to all runs at once.


def _group_trials(paths: list[Path]) -> tuple[list[dict], list[dict]]:
    """Require distinct evidence and identical recorded conditions within and across the two groups."""
    runs = [read_trial(path) for path in paths]  # Reject failed, partial, step, preview and capture runs.
    ids, traces = set(), set()
    groups = ([], [])  # Index zero holds the original controller and index one holds early damping.
    for run in runs:
        run_id = run["run_id"]  # The reader retains only native validator IDs, never arbitrary filenames.
        if not run_id or run_id in ids:
            raise ValueError("Each trial must have a distinct validator run ID")
        ids.add(run_id)

        # A renamed copy with a different ID still contains the same complete time and progress records.
        trace = tuple(tuple(map(tuple, run["actions"][name]["trace"])) for name in _ACTIONS)
        if trace in traces:
            raise ValueError("Duplicate movement traces cannot count as separate trials")
        traces.add(trace)
        for section in ("profile", "tuning"):
            for key, value in runs[0][section].items():
                if key != "early_stop_damping" and value != run[section][key]:
                    raise ValueError(f"Trials differ in {key}. Match all settings except early stop damping")
        groups[run["tuning"]["early_stop_damping"]].append(run)  # The shared reader enforces a boolean.

    for group in groups:
        if len(group) < 2:
            raise ValueError("Supply at least two passing trials per damping setting")
        group.sort(key=lambda run: run["run_id"])  # The same logs produce the same report in any input order.

    for action in _ACTIONS:
        # The initial backward hold is longer by design. Compare like actions, never different directions.
        records = [run["actions"][action] for run in runs]
        for field in ("held_duration_s", "observed_after_s"):
            times = [record[field] for record in records]
            if max(times) - min(times) > _MAX_SPREAD_S + 1e-9:  # Account for floating-point timestamps.
                raise ValueError(f"{action} {field} spans more than 50 ms across trials")
        for record in records:
            if not all(math.isfinite(record[key]) for key in _METRICS):
                raise ValueError(f"{action} contains nonfinite measurements")
    return groups


def _values(record: dict) -> dict[str, float]:
    """Keep linear and angular units separate and show the speed fraction as a percentage."""
    return {key: record[key] * (100 if key == "held_speed_fraction" else 1) for key in _METRICS}


def _summary_rows(action: str, groups: tuple[list[dict], list[dict]]) -> list[str]:
    """Compare group medians and observed ranges for one direction only."""
    unit = groups[0][0]["actions"][action]["unit"]
    rows = []
    for key, label in _METRICS.items():
        centers, cells = [], []
        for group in groups:
            values = [_values(run["actions"][action])[key] for run in group]
            center = median(values)  # A single trial contributes once, regardless of the number of samples.
            centers.append(center)
            cells.append(f"{center:.2f} [{min(values):.2f}, {max(values):.2f}]")
        difference = round(centers[1] - centers[0], 2) or 0.0  # Subtract before rounding, suppress negative zero.
        change = f"{difference:+.2f}" if difference else "0.00"
        metric = f"{label} (%)" if key == "held_speed_fraction" else f"{label} ({unit})"
        if key == "held_speed_fraction":
            change += " pp"  # Percentage-point change differs from relative percent change.
        rows.append(f"| {_ACTIONS[action]} | {metric} | {cells[0]} | {cells[1]} | {change} |")
    return rows


def _individual_rows(run: dict) -> list[str]:
    """Show the measurements behind each median without local filenames or hardware metadata."""
    state = "On" if run["tuning"]["early_stop_damping"] else "Off"
    rows = []
    for action, label in _ACTIONS.items():
        record = run["actions"][action]
        values = _values(record)
        rows.append(
            f"| `{run['run_id']}` | {state} | {label} ({record['unit']}) | "
            f"{record['held_duration_s']:.3f} | {record['observed_after_s']:.3f} | "
            f"{values['peak_after']:.2f} | {values['net_after']:.2f} | {values['held']:.2f} | "
            f"{values['held_speed_fraction']:.2f} |"
        )
    return rows


def summarize_trials(paths: list[Path]) -> str:
    """Create a standalone comparison for repeated synthetic gaze trials.

    Args:
        paths: Completed hold-mode validator JSON files from both controller settings.

    Returns:
        Markdown containing the grouped measurements and an expandable per-run table.

    Raises:
        ValueError: The evidence is duplicated, insufficient or incomparable.
    """
    groups = _group_trials(paths)
    off, on = groups
    profile, tuning = off[0]["profile"], off[0]["tuning"]  # Shared settings passed the equality checks.
    rows = [row for action in _ACTIONS for row in _summary_rows(action, groups)]
    details = [row for group in groups for run in group for row in _individual_rows(run)]
    heading = "on" if tuning["heading_hold"] else "off"
    clock = "simulation time" if tuning["sim_input_clock"] else "bounded wall time"  # Separate from dwell.
    return f"""# G1 movement after gaze release

These Isaac Sim trials used synthetic gaze and measured the simulated pelvis. **Forward** ended
with tracking loss. The other actions ended when the gaze moved off the button. Each run contributed
one observation per direction. The differences describe these runs and cannot establish causation
or predict headset performance.

## Early stop damping

Each cell shows the **median [minimum, maximum]**. The last column subtracts the off median
from the on median before rounding. Speed differences use percentage points (pp).

| Action | Measurement | Off (n = {len(off)}) | On (n = {len(on)}) | On − off |
| --- | --- | ---: | ---: | ---: |
{chr(10).join(rows)}

- **Peak after** measures the largest sampled absolute change in progress from the last held pose.
- **Net after** measures the signed change from that pose to the final observation. Negative values indicate retreat.
- **Held** measures progress in the requested direction from activation to the last held pose.
- **Speed** compares mean progress per second during the hold with the requested speed.

Walking uses centimeters along the starting heading. Turns use degrees in the requested direction.
A smaller peak can accompany slower movement during the hold. Compare both within the same action.

## Matched conditions

The requested hold was {profile['hold_s']:g} s and the initial backward hold was {profile['back_hold_s']:g} s.
For **each action separately**, the longest and shortest measured holds across all runs differ by
at most 50 ms. The same rule applies separately to the post-release observation windows.
The analysis excludes runs with in-motion camera captures, repeated IDs or identical full traces.

- The command ramp used {clock}. The gaze selection clock used simulation time.
- The speed scale was {profile['speed_scale']:g}× with {profile['dwell_s']:g} s of dwell.
  Effective requests were {profile['forward_m_s']:g} m/s forward, {profile['backward_m_s']:g} m/s backward
  and {profile['yaw_rad_s']:g} rad/s for turns.
- Heading hold was {heading} with gain {tuning['heading_gain']:g}, a {tuning['heading_filter_s']:g} s filter
  and a {tuning['heading_max_yaw_speed']:g} rad/s correction limit.
- Command attack and release times were {tuning['command_attack_s']:g} s and {tuning['command_release_s']:g} s.
  Logs from before the early damping option count as off.

<details>
<summary>Individual measurements for all {len(off) + len(on)} runs</summary>

Hold and observation times use simulation seconds. The action unit applies to peak, net and held progress.

| Run ID | Damping | Action | Hold (s) | After (s) | Peak after | Net after | Held | Speed (%) |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
{chr(10).join(details)}

</details>
"""


def main(argv: list[str] | None = None) -> int:
    """Validate the inputs and write one Markdown file only after all trials agree."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Standalone Markdown destination")
    parser.add_argument("trials", type=Path, nargs="+", help="Independent JSON reports in any order")
    args = parser.parse_args(argv)
    try:
        report = summarize_trials(args.trials)  # Reject the entire set before writing a partial comparison.
        if args.output.exists() and any(args.output.samefile(path) for path in args.trials):
            raise ValueError("Keep the Markdown report separate from every source log")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(report, encoding="utf-8", newline="\n")
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        parser.error(f"Cannot summarize gaze trials. {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
