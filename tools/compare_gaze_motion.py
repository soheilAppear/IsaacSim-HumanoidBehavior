#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0

"""Compare two completed G1 hold-mode runs from validate_gaze_walking.py.

Use identical scripted inputs and vary a controller setting between runs.
Each chart uses simulator time and native pelvis poses. A zero gaze request
can precede the robot's last step by many frames. No headset is required.
"""

from __future__ import annotations

import argparse  # Keep this tool independent of Kit and its argument parser.
import json  # Read local validation files and optionally export portable numbers.
import math  # Project measured displacement into the starting body frame.
import re  # Only a validator-generated run identifier may reach the document.
from pathlib import Path  # Resolve output aliases before opening any file for writing.
from typing import NamedTuple  # Retain only the clock and pose needed from each snapshot.

__all__ = ["read_trial", "main"]

# The validator needs space before turning, so action order is part of the experiment.
_ACTIONS = ("back", "turn_left", "turn_right", "forward")
_TITLES = {"back": "Backward", "turn_left": "Turn left", "turn_right": "Turn right", "forward": "Forward"}
_SPEEDS = {"forward": "forward_m_s", "back": "backward_m_s", "turn_left": "yaw_rad_s", "turn_right": "yaw_rad_s"}
_TUNING = ("heading_gain", "heading_max_yaw_speed", "heading_filter_s", "command_attack_s", "command_release_s")


class _Pose(NamedTuple):
    """A world-space pelvis pose at a simulation timestamp."""

    time: float  # Monotonic simulation seconds.
    x: float  # World meters.
    y: float  # World meters.
    yaw: float  # World radians.


def _number(value: object) -> float:
    """Reject nonfinite values and booleans before computing a chart scale."""
    if type(value) not in (float, int) or not math.isfinite(value):
        raise ValueError("Expected a finite number in the validation report")
    return float(value)


def _pose(sample: dict) -> _Pose:
    """Read only geometric evidence, discarding status strings and native file paths."""
    x, y, _ = sample["position_m"]  # Vertical bounce is orthogonal to planar progress.
    return _Pose(_number(sample["control_sim_time_s"]), _number(x), _number(y), _number(sample["yaw_rad"]))


def _measure(entry: dict, samples: list[_Pose], profile: dict) -> dict:
    """Measure signed body progress and off-axis motion around one release."""
    action = entry["action"]
    turning = action in ("turn_left", "turn_right")
    sign = -1 if action in ("back", "turn_right") else 1  # Positive always means the requested direction.
    reason = "eye_tracking_lost" if action == "forward" else "looked_away"  # The validator exercises both paths.
    if entry["passed"] is not True or entry["release_reason"] != reason:
        raise ValueError(f"{action} failed or used a different release stimulus")
    speed = profile[_SPEEDS[action]]  # Compare to the actual scaled request, never the top-level starter value.
    if speed <= 0 or not math.isclose(_number(entry["requested_speed"]), speed):
        raise ValueError(f"{action} has an inconsistent requested speed")
    hold_s = profile["back_hold_s" if action == "back" else "hold_s"]
    if hold_s <= 0 or _number(entry["requested_hold_s"]) != hold_s:
        raise ValueError(f"{action} has an inconsistent hold duration")

    # The first active transition excludes setup, preflight and dwell. Input changes immediately after 'held'.
    origin, held, released, end = (_pose(entry[key]) for key in ("motion_origin", "held", "released", "end"))
    duration = held.time - origin.time
    if not origin.time < held.time < released.time < end.time or end.time - held.time < 4.99:
        raise ValueError(f"{action} is missing its hold or five-second observation window")
    if not math.isclose(duration, _number(entry["held_duration_s"]), abs_tol=1e-6):
        raise ValueError(f"{action} hold timing disagrees with the recorded poses")
    request = entry["released"]["status"]["requested_velocity"]  # Filtered commands can still be decaying.
    if len(request) != 3 or any(_number(component) != 0 for component in request):
        raise ValueError(f"{action} retained a gaze request after release")

    # Preserve exact event poses when a periodic sample shares the same simulation instant.
    by_time = {s.time: s for s in samples if origin.time < s.time < end.time}
    by_time.update((p.time, p) for p in (origin, held, released, end))
    points = sorted(by_time.values())
    if any(b.time - a.time > 0.25 for a, b in zip(points, points[1:])):
        raise ValueError(f"{action} trace has a gap over 250 ms")

    # Unwrap yaw incrementally so a turn crossing ±pi does not draw a spurious full revolution.
    previous = origin
    yaw = drift = held_progress = progress = 0.0
    trace = []
    for pose in points:
        yaw += math.remainder(pose.yaw - previous.yaw, math.tau)
        previous = pose
        dx, dy = pose.x - origin.x, pose.y - origin.y
        along = dx * math.cos(origin.yaw) + dy * math.sin(origin.yaw)  # Starting heading stays fixed.
        progress = sign * (yaw if turning else along)  # Radians or meters match the native report.
        if pose.time <= held.time:
            drift = max(drift, math.hypot(dx, dy) * 100 if turning else abs(math.degrees(yaw)))
            held_progress = progress  # The exact held pose replaces earlier samples before release.
        trace.append([pose.time - held.time, math.degrees(progress) if turning else 100 * progress])

    # Verify the independently reconstructed geometry against the two signed validator checkpoints.
    for stage, value in (("held", held_progress), ("final", progress)):
        if value <= 0 or not math.isclose(value, _number(entry[f"signed_{stage}_progress"]), abs_tol=1e-6):
            raise ValueError(f"{action} {stage} progress disagrees with the recorded poses")
    after = [value for time, value in trace if time >= 0]  # Include the release boundary and every later sample.
    return {
        "release_reason": reason,
        "held_duration_s": duration,
        "observed_after_s": end.time - held.time,
        "held_speed_fraction": held_progress / (duration * speed),  # Body speed divided by requested speed.
        "unit": "deg" if turning else "cm",
        "held": after[0],  # Signed progress from the first active pose to the final held pose.
        "final": after[-1],
        "net_after": after[-1] - after[0],  # A negative value means net retreat.
        "peak_after": max(abs(value - after[0]) for value in after),  # Includes overshoot followed by recovery.
        "drift_unit": "cm" if turning else "deg",
        "peak_drift_held": drift,  # Planar offset for turns and absolute heading deviation for translations.
        "trace": trace,  # Each pair is [seconds relative to release, signed progress from activation].
    }


def read_trial(path: Path) -> dict:
    """Extract movement metrics for one successful native hold trial.

    Args:
        path: JSON produced by the gaze walking validator.

    Returns:
        The input profile, controller tuning, run ID and four action records. Each action
        includes a trace of simulation seconds relative to release and signed progress
        from activation. Translations use centimeters and turns use degrees.

    Raises:
        ValueError: The trial is incomplete, failed or inconsistent.
    """
    data = json.loads(path.read_text(encoding="utf-8"))
    if data["passed"] is not True or data["phase"] != "complete":
        raise ValueError("Expected a completed, passing validator run")
    if data["mode"] != "move" or data["control_mode"] != "hold":
        raise ValueError("Only movement runs with sustained gaze are comparable")
    if data.get("capture_actions", False) is not False:  # Camera changes pump frames during a hold.
        raise ValueError("Rerun without --capture-actions for a motion comparison")
    if data.get("check_switches") is not None:  # A different protocol needs its own analysis.
        raise ValueError("Rerun without --check-switches to isolate a release comparison")
    if tuple(a["action"] for a in data["actions"]) != _ACTIONS:
        raise ValueError("Expected each of the four actions once in validator order")

    effective = data["effective_profile"]
    profile = {key: _number(data[key]) for key in ("dwell_s", "hold_s", "back_hold_s", "speed_scale")}
    profile.update({key: _number(effective[key]) for key in sorted(set(_SPEEDS.values()))})  # Stable JSON order.
    if profile["speed_scale"] != _number(effective["speed_scale"]):
        raise ValueError("Requested and effective speed scales disagree")
    tuning = {key: _number(effective[key]) for key in _TUNING}
    tuning["heading_hold"] = data["heading_hold"]
    tuning["sim_input_clock"] = data.get("sim_input_clock", False)  # Older validators only pin gaze timing.
    if type(tuning["sim_input_clock"]) is not bool:
        raise ValueError("Expected a boolean simulation clock flag")
    tuning["early_stop_damping"] = effective.get("early_stop_damping", False)  # Older runs predate the option.
    if any(type(tuning[key]) is not bool for key in ("heading_hold", "early_stop_damping")):
        raise ValueError("Expected boolean controller flags")
    if "early_stop_damping" in data and data["early_stop_damping"] is not tuning["early_stop_damping"]:
        raise ValueError("Requested and effective early damping disagree")

    samples = [_pose(sample) for sample in data["motion_samples"]]
    if any(a.time >= b.time for a, b in zip(samples, samples[1:])):
        raise ValueError("Motion sample times must increase")
    actions = {item["action"]: _measure(item, samples, profile) for item in data["actions"]}
    run_id = data.get("run_id", "")
    return {
        "run_id": run_id if re.fullmatch(r"gaze-move-[0-9]{8}T[0-9]{6}Z-[0-9a-f]{8}", run_id) else None,
        "profile": profile,
        "tuning": tuning,
        "actions": actions,
    }


def _compare(baseline: Path, candidate: Path) -> dict:
    """Require identical scripted inputs while allowing controller tuning to change."""
    before, after = read_trial(baseline), read_trial(candidate)
    if before["tuning"]["sim_input_clock"] != after["tuning"]["sim_input_clock"]:
        raise ValueError("Runs must use the same input clock")
    for key, value in before["profile"].items():
        if not math.isclose(value, after["profile"][key]):
            raise ValueError(f"Runs use different values for {key}")
    changes = {}
    for action in _ACTIONS:
        first, second = before["actions"][action], after["actions"][action]
        for timing in ("held_duration_s", "observed_after_s"):
            # Tolerate frame quantization but reject unequal measurement windows.
            if abs(first[timing] - second[timing]) > 0.05:
                raise ValueError(f"{action} differs by more than 50 ms in {timing}")
        # Use full precision for the change, even when both displayed values round to the same number.
        fields = ("held", "final", "net_after", "peak_after", "peak_drift_held", "held_speed_fraction")
        changes[action] = {key: second[key] - first[key] for key in fields}
    return {"baseline": before, "candidate": after, "candidate_minus_baseline": changes}


def _format(value: float, unit: str, *, signed: bool = False) -> str:
    """Display distances, angles and ratios with one consistent precision per column."""
    suffix = {"cm": " cm", "deg": "°", "%": "%"}[unit]
    value = round(value, 1) or 0.0  # Avoid a negative zero when a trace differs below display precision.
    return f"{value:+.1f}{suffix}" if signed and value else f"{value:.1f}{suffix}"


def _chart(title: str, first: dict, second: dict) -> str:
    """Plot both root trajectories on a shared scale without smoothing or extrapolating."""
    traces = [first["trace"], second["trace"]]
    start = min(row[0][0] for row in traces)
    end = max(row[-1][0] for row in traces)
    values = [v for row in traces for _, v in row]
    step = 20 if max(values) >= 100 else 5  # Leave headroom for either trajectory.
    low = math.floor(min(values) / step) * step
    high = math.ceil(max(values) / step) * step
    unit = "degrees" if first["unit"] == "deg" else "cm"

    def x(t: float) -> float:
        """Reserve a left gutter for tick labels."""
        return 57 + (t - start) / (end - start) * 498

    def y(v: float) -> float:
        """Map signed progress onto the inverted screen axis."""
        return 103 - (v - low) / (high - low) * 89

    zero = x(0)  # Both time axes refer to the instant the script removed gaze.
    svg = [
        f'<svg viewBox="0 0 570 134" role="img" aria-label="{title} progress in {unit} versus simulation seconds">',
        f'<rect x="{zero:.1f}" y="7" width="{555-zero:.1f}" height="97" fill="#edf5f7"/>',
    ]
    for tick in (low, (low + high) / 2, high):
        svg.append(f'<path d="M57 {y(tick):.1f}H555" class="grid"/>')
        label = f"{tick:g}" if tick != high else f"{tick:g}" + ("°" if unit == "degrees" else " cm")
        svg.append(f'<text x="49" y="{y(tick)+4:.1f}" text-anchor="end">{label}</text>')
    svg.append(f'<path d="M{zero:.1f} 7V104" stroke="#9a5800" stroke-width="1.7"/>')
    svg.append(f'<text class="release" x="{zero:.1f}" y="124" text-anchor="middle">Release</text>')
    if zero - x(start) > 57:  # Suppress overlapping tick labels for very short holds.
        svg.append(f'<text x="57" y="124" text-anchor="middle">{start:.1f} s</text>')
    for tick in (1, 3, 5):
        if x(tick) - zero > 52 or tick != 1:  # Keep the release label readable for unusually long holds.
            svg.append(f'<text x="{x(tick):.1f}" y="124" text-anchor="middle">+{tick} s</text>')

    # Overlay the dashed trace last so that both colors remain visible even when poses agree exactly.
    for name, row in (("candidate", second), ("baseline", first)):
        coords = " ".join(f"{x(t):.2f},{y(v):.2f}" for t, v in row["trace"])
        svg.append(f'<polyline class="{name}" points="{coords}"/>')
        svg.append(f'<circle class="{name}" cx="{zero:.2f}" cy="{y(row["held"]):.2f}" r="3.4"/>')
    return "".join(svg) + "</svg>"


def _card(action: str, report: dict) -> str:
    """Pair the plotted progress with exact definitions in the adjacent table."""
    before, after = (report[key]["actions"][action] for key in ("baseline", "candidate"))
    unit = before["unit"]
    title = _TITLES[action]
    release = "Tracking loss" if before["release_reason"] == "eye_tracking_lost" else "Look away"
    delta = _format(report["candidate_minus_baseline"][action]["peak_after"], unit, signed=True)
    drift = "Position drift" if unit == "deg" else "Yaw drift"
    rows = []
    for name, metrics in (("Baseline", before), ("Candidate", after)):
        rows.append(
            f'<tr><th class="{name.lower()}" scope="row">{name}</th>'
            f'<td>{_format(metrics["held"], unit)}</td>'
            f'<td>{_format(100 * metrics["held_speed_fraction"], "%")}</td>'
            f'<td>{_format(metrics["net_after"], unit, signed=True)}</td>'
            f'<td>{_format(metrics["peak_after"], unit)}</td>'
            f'<td>{_format(metrics["peak_drift_held"], metrics["drift_unit"])}</td></tr>'
        )
    return f"""<article><div class="row"><h2>{title}</h2><span class="badge">{release}</span>
        <span class="change">Peak change <b>{delta}</b></span></div>
        {_chart(title, before, after)}
        <div class="scroll"><table aria-label="{title} movement metrics">
        <thead><tr><th scope="col">Run</th><th scope="col">Held</th><th scope="col">Speed</th>
        <th scope="col">Net after</th><th scope="col">Peak after</th><th scope="col">{drift}</th></tr></thead>
        <tbody>{''.join(rows)}</tbody></table></div></article>"""


# Use text labels, dashes and colors together, including in monochrome prints.
_STYLE = """
*{box-sizing:border-box}
body{margin:0;background:#f3f6fa;font:15px/1.45 "Segoe UI",system-ui,sans-serif;color:#192e47}
main{max-width:1300px;margin:auto;padding:26px 30px}
header,.row,.legend{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header{justify-content:space-between;margin-bottom:17px}
h1,h2,p{margin:0}h1{font-size:clamp(25px,3vw,35px);letter-spacing:-1.2px;line-height:1.22}
.eyebrow{color:#08645d;text-transform:uppercase;letter-spacing:1.65px;font-size:12px;font-weight:750;margin-bottom:4px}
.legend{gap:20px;margin:6px 0;font-size:14px;font-weight:650}
.baseline{color:#6740a7}.candidate{color:#006c68}
.legend span:before{content:"";display:inline-block;vertical-align:middle;
width:25px;margin-right:8px;border-top:3px solid}
.legend .baseline:before{border-top-style:dashed}
.lead,footer{color:#425b72;font-size:14px} .lead{margin-top:5px}
section{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}
article{background:white;border:1px solid #d8e2eb;border-radius:16px;padding:15px 19px 13px;
box-shadow:0 3px 9px #20395406;break-inside:avoid}
h2{font-size:21px;letter-spacing:-.4px}
.badge{background:#edf1f8;border-radius:6px;color:#3f5472;font-size:12px;padding:3px 8px;font-weight:650}
.change{margin-left:auto;font-size:13px;color:#4a6075}.change b{font-size:16px;color:#112e4c;padding-left:4px}
svg{display:block;width:100%;margin:8px 0;font-size:12.5px;fill:#465e76;font-variant-numeric:tabular-nums}
.grid{stroke:#d9e4ea;stroke-width:1}.release{fill:#884b00;font-weight:700}
polyline{fill:none;stroke:currentColor;stroke-width:3;stroke-linejoin:round}
polyline.baseline{stroke-width:2.6;stroke-dasharray:7 5}circle{fill:currentColor;stroke:white;stroke-width:1}
.scroll{overflow-x:auto}table{width:100%;border-collapse:collapse;text-align:right;font-variant-numeric:tabular-nums}
th,td{padding:5px 3px;font-size:14px;white-space:nowrap;border-top:1px solid #e5ebf1}
thead th{font-size:12px;color:#445d75;font-weight:600}th:first-child{text-align:left}
footer{margin:17px 2px 0}footer b,summary{color:#193752}summary{cursor:pointer;font-weight:650;margin:8px 0}
@media(max-width:1090px){section{grid-template-columns:1fr}main{max-width:760px;padding:18px}}
@media(max-width:580px){article{padding:12px}.change{margin-left:0}th,td{padding-right:12px}.row{gap:6px}}
@media print{body{background:white}section{grid-template-columns:1fr 1fr}main{max-width:100%;padding:0}}
"""


def _render(report: dict) -> str:
    """Build an offline, script-free report with no links to the source machine."""
    profile = report["baseline"]["profile"]
    labels, settings = [], []
    for key in ("baseline", "candidate"):
        run = report[key]
        mode = "on" if run["tuning"]["early_stop_damping"] else "off"
        labels.append(f'<span class="{key}">{key.title()} · early damping {mode}</span>')
        params = ", ".join(f"{name}={value:g}" for name, value in run["tuning"].items())
        settings.append(f'<p><b>{key.title()}</b> · {run["run_id"] or "Unlabeled run"} · {params}</p>')
    # Group readings by unit, while preserving the validator's actual action order in the JSON.
    cards = "".join(_card(action, report) for action in ("forward", "back", "turn_left", "turn_right"))
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>G1 gaze movement comparison</title><style>{_STYLE}</style></head>
<body><main><header><div><p class="eyebrow">G1 &nbsp; / &nbsp; Isaac Sim &nbsp; / &nbsp; Scripted gaze</p>
<h1>How far does G1 move after release?</h1>
<p class="lead">Measured pelvis motion · {profile['hold_s']:g} s hold
({profile['back_hold_s']:g} s backward) · {profile['speed_scale']:g}× speed scale</p></div>
<div class="legend">{''.join(labels)}</div></header>
<section aria-label="Comparison by action">{cards}</section>
<footer><p><b>One scripted trial per direction per run.</b> Progress starts at activation.
Shading begins at the last held pose. A step can continue after the gaze request reaches zero.
Times use simulation seconds.</p>
<p><b>Held</b> is progress at release. <b>Speed</b> is mean held speed as a percentage of requested speed.
<b>Net after</b> is signed progress since release at the end of the observation.
<b>Peak after</b> is the largest sampled absolute change since release.
<b>Peak change</b> is candidate minus baseline. <b>Drift</b> is the largest yaw error while walking
or planar offset while turning during the hold.</p>
<details><summary>Matched inputs and controller settings</summary>
<p>Requested speeds · Forward {profile['forward_m_s']:g} m/s · Backward {profile['backward_m_s']:g} m/s ·
Turning {profile['yaw_rad_s']:g} rad/s · Dwell {profile['dwell_s']:g} s</p>
{''.join(settings)}<p>Headset accuracy and long-term consistency
require separate tests. Older logs without an early damping flag use the original controller.</p></details>
</footer></main></body></html>"""


def main(argv: list[str] | None = None) -> int:
    """Compare two native reports without launching Isaac Sim.

    Args:
        argv: Argument list for tests, or the process arguments when omitted.

    Returns:
        Zero after all requested outputs are written.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path, help="Original passing move/hold JSON")
    parser.add_argument("candidate", type=Path, help="Second passing JSON with the same gaze stimuli")
    parser.add_argument("--html", required=True, type=Path, help="Self-contained dashboard")
    parser.add_argument("--json", type=Path, help="Optional numeric comparison with release-aligned traces")
    args = parser.parse_args(argv)
    try:
        outputs = [args.html] + ([args.json] if args.json else [])
        protected = [args.baseline, args.candidate]  # Never overwrite evidence via a path alias.
        for path in outputs:
            if any(
                path.resolve() == p.resolve() or (path.exists() and p.exists() and path.samefile(p)) for p in protected
            ):
                raise ValueError("Select distinct report destinations separate from both inputs")
            protected.append(path)

        report = _compare(args.baseline, args.candidate)
        numbers = json.dumps(report, allow_nan=False, indent=2) + "\n"  # Verify finite output before writing.
        html = _render(report)
        for path, content in zip(outputs, (html, numbers)):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
    except (ValueError, TypeError, KeyError, OSError, OverflowError) as error:
        parser.error(f"Cannot compare movement reports. {error}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())  # Forward the CLI result to a terminal or CI runner.
