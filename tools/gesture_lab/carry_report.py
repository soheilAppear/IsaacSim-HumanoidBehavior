# SPDX-License-Identifier: Apache-2.0

"""Compare missing gaze rays around sustained bilateral lid tightening during one delivery."""

from __future__ import annotations  # Keep the report usable outside Isaac Sim.

import math  # Sum unrounded changes before formatting the two group means.
from html import escape  # Treat all report labels and observation summaries as literal text.

from gesture_lab.study_report import report_page  # Share the offline page layout and restrictive content policy.

_SOURCES = {  # Never display an arbitrary source argument, file path or session identifier.
    "demo": "Scripted demonstration",
    "validation": "Scripted Isaac Sim validation",
    "live": "Local Isaac Sim session",
    "validation_1": "Scripted Isaac Sim validation, round 1",
    "validation_2": "Scripted Isaac Sim validation, round 2",
}
_MODES = {"preview": "Anchored preview", "move": "Moving simulation", None: "No eligible mode"}
_GROUPS = {"free": "Hands free", "supported": "Two-hand support"}  # Use this order in both outputs.
_EXCLUDED = {  # These counts never enter a gaze-loss denominator.
    "short": "Short effort",
    "coverage": "Coverage interrupted",
    "support": "Support changed",
    "baseline": "Missing relaxed reference",
}
_ACTIONS = {"forward": "Forward", "turn": "Turn", "other": "Other"}  # Flags may overlap on a single pair.


def _count(value: object) -> int:
    """Keep counters distinct from Boolean outcomes and reject negative or missing counts."""
    if type(value) is not int or value < 0:
        raise ValueError("Expected a nonnegative observation count.")
    return value  # A checked integer is safe in the chart or a text cell.


def validate_carry(study: dict) -> None:
    """Require complete matched observations while allowing unfinished deliveries and absent groups."""
    if not isinstance(study, dict) or "mode" not in study:
        raise ValueError("Expected a delivery eye summary.")
    mode = study["mode"]  # An explicitly empty mode means no eligible observation.
    if mode is not None and (type(mode) is not str or mode not in _MODES):
        raise ValueError("Unknown delivery observation mode.")
    if any(type(study.get(key)) is not bool for key in ("complete", "limited")):
        raise ValueError("Missing delivery status or pair limit indicator.")
    rows, exclusions = study.get("rows"), study.get("excluded")  # Ignore unrelated owner or device metadata.
    if not isinstance(rows, list) or len(rows) > 64 or (mode is None and rows):
        raise ValueError("Expected up to 64 pairs from an eligible delivery mode.")
    if not isinstance(exclusions, dict):
        raise ValueError("Missing excluded attempt counts.")
    for key in _EXCLUDED:  # A missing count cannot be silently reported as zero.
        _count(exclusions.get(key))
    for row in rows:
        if not isinstance(row, dict) or type(row.get("support")) is not str or row["support"] not in _GROUPS:
            raise ValueError("Unknown hand support condition.")
        for name in ("baseline", "tight"):  # Each side has its own denominator of fresh eye packets.
            samples = _count(row.get(name + "_samples"))
            missing = _count(row.get(name + "_missing"))
            if not samples or missing > samples:
                raise ValueError("Invalid gaze coverage in a matched pair.")
        if any(type(row.get(key)) is not bool for key in _ACTIONS):
            raise ValueError("Expected explicit command observations for each pair.")


def verify_scripted_round(study: dict, number: int) -> None:
    """Require the native experiment's exact crossover in both the simulator and the archived reader."""
    validate_carry(study)  # Type-check counts and outcomes before comparing them with the planned intervention.
    if study["mode"] != "preview" or not study["complete"] or study["limited"]:
        raise RuntimeError("Incomplete delivery eye preview.")
    if len(study["rows"]) != 2 or any(study["excluded"].values()):
        raise RuntimeError("Each scripted preview needs two uninterrupted observations.")
    for row, support in zip(study["rows"], ("free", "supported"), strict=True):
        if row["support"] != support:
            raise RuntimeError("Incorrect eye support assignment.")
        if not row["forward"] or row["turn"] or row["other"]:
            raise RuntimeError("Unexpected FACE preview outcome.")
        if row["baseline_missing"] or row["baseline_samples"] != 14 or row["tight_samples"] != 14:
            raise RuntimeError("Expected a clear baseline and two 14-sample windows at 25 Hz.")
        dropped = "supported" if number == 1 else "free"  # Reverse the loss while keeping the effort identical.
        if row["tight_missing"] != (14 if support == dropped else 0):
            raise RuntimeError(f"Wrong ray count in round {number}.")  # Do not echo any private row fields.


def _loss(row: dict, name: str) -> float:
    """Compute a single observation window's missing-ray percentage."""
    return 100 * (row[name + "_missing"] / row[name + "_samples"])  # Never pool different packet counts.


def _change(row: dict) -> float:
    """Measure tightening minus the immediately preceding relaxed interval in percentage points."""
    return _loss(row, "tight") - _loss(row, "baseline")  # Preserve the sign until final display.


def _points(value: float) -> str:
    """Round only for display and avoid signed zero from cancellation across pairs."""
    return f"{value:+.1f} pp" if round(value, 1) else "0.0 pp"  # Zero is distinct from an unobserved group.


def _bars(baseline: float, tight: float) -> str:
    """Use two labeled bars on one fixed zero to one hundred percent scale."""
    bars = []  # Each printed percentage remains available without color.
    for label, value, color in (("Relaxed", baseline, "#445e84"), ("Tight", tight, "#007766")):
        bars.append(
            '<div style="display:grid;grid-template-columns:66px 1fr 56px;gap:8px;align-items:center">'
            f"<span>{label}</span>"
            '<svg aria-hidden="true" viewBox="0 0 100 10" preserveAspectRatio="none" '
            'style="height:12px;width:100%;border-radius:4px">'
            '<rect width="100" height="10" fill="#e1ebef"/>'
            f'<rect width="{value:.4f}" height="10" fill="{color}"/></svg>'
            f'<b style="text-align:right">{value:.1f}%</b></div>'
        )
    return "".join(bars)  # Both bars summarize the same matched pairs.


def _cohort(name: str, rows: list[dict], lines: list[str]) -> tuple[float | None, str]:
    """Show equal-weight window means and overlapping command counts for one hand condition."""
    count = len(rows)  # Count complete pairs only.
    title = _GROUPS[name]  # The caller supplies one of the two validated keys.
    card = (
        '<article style="background:white;padding:18px;border-radius:12px;break-inside:avoid;'
        'font-size:15px;font-variant-numeric:tabular-nums">'
        f'<h3 style="font-size:19px;margin:0 0 8px">{escape(title)}</h3>'
    )
    if not count:
        lines.append(f"{title} | Unobserved")  # An empty cohort has neither an outcome rate nor a ray estimate.
        return None, card + "<b>Unobserved</b><p>No complete matched pair in this condition.</p></article>"
    mean = math.fsum(_change(row) for row in rows) / count  # Every matched pair has exactly one vote.
    relaxed = math.fsum(_loss(row, "baseline") for row in rows) / count  # Averages for the visual comparison.
    tight = math.fsum(_loss(row, "tight") for row in rows) / count  # Keep denominators specific to each window.
    outcomes = {label: sum(row[key] for row in rows) for key, label in _ACTIONS.items()}  # A pair may have many.
    outcomes["No action"] = sum(not any(row[key] for key in _ACTIONS) for row in rows)  # Explicit silence only.
    description = f"{count} {'pair' if count == 1 else 'pairs'}"  # Make small sample counts prominent.
    lines.append(f"{title} | {description} | Relaxed {relaxed:.1f}% | Tight {tight:.1f}% | Change {_points(mean)}")
    lines.append(" | ".join(f"{label} {n}/{count}" for label, n in outcomes.items()))  # Name all outcomes.
    badges = "".join(
        f'<span style="padding:3px 7px;background:#edf4f6;border-radius:5px">{label} <b>{n}/{count}</b></span>'
        for label, n in outcomes.items()  # Report counts even when an action was never observed.
    )
    return mean, (
        f'{card}<p style="margin:0 0 10px"><b style="font-size:24px">{_points(mean)}</b> · {description}</p>'
        f'{_bars(relaxed, tight)}<div style="display:flex;gap:6px;flex-wrap:wrap;margin-top:14px">{badges}</div>'
        "</article>"
    )


def _pair_bar(change: float) -> str:
    """Draw each signed change from a common zero line with the number beside the mark."""
    left = min(0.0, change) + 100  # Negative changes extend to the left on the fixed scale.
    color = "#007766" if change <= 0 else "#b54a1c"  # Direction and numeric label also identify the sign.
    return (
        '<svg viewBox="0 0 200 16" width="140" height="16" aria-hidden="true" style="vertical-align:middle">'
        '<rect y="3" width="200" height="10" rx="3" fill="#e4edf1"/>'
        f'<rect x="{left:.4f}" y="3" width="{abs(change):.4f}" height="10" fill="{color}"/>'
        '<path d="M100 0V16" stroke="#122e3e" stroke-width="2"/></svg>'
    )


def _details(rows: list[dict], lines: list[str]) -> str:
    """Retain every observed denominator and all actions in the supplied pair order."""
    if not rows:
        return ""  # Empty comparisons already have two explicit unobserved cards.
    headings = ("Pair", "Hand condition", "Relaxed lost", "Tight lost", "Change", "Actions")
    lines.append(" | ".join(headings))  # Use the same columns in the terminal and the browser.
    head = "".join(f'<th scope="col">{title}</th>' for title in headings)
    body = []  # Do not include raw samples, timestamps, pose or position.
    for index, row in enumerate(rows, 1):
        change = _change(row)  # Recompute from the original counts before rounding.
        actions = [label for key, label in _ACTIONS.items() if row[key]]  # Flags do not indicate action order.
        label = " + ".join(actions) or "No action"  # Keep simultaneous Forward and turn flags visible.
        counts = [f"{row[k + '_missing']}/{row[k + '_samples']}" for k in ("baseline", "tight")]
        condition = _GROUPS[row["support"]]  # Use a known label instead of arbitrary data.
        lines.append(" | ".join([str(index), condition, *counts, _points(change), label]))
        body.append(
            f'<tr><th scope="row">{index}</th><td>{escape(condition)}</td>'
            f"<td>{counts[0]}</td><td>{counts[1]}</td>"
            f"<td>{_pair_bar(change)} <b>{_points(change)}</b></td><td>{escape(label)}</td></tr>"
        )
    return (
        "<h2>Matched intervals</h2><p>Each fraction shows missing rays / fresh eye samples. "
        "The center line is zero. The scale runs from −100 to +100 percentage points.</p>"
        '<div class="scroll" role="region" aria-label="All observed pairs" tabindex="0">'
        f'<table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def render_carry(study: dict, source: str) -> tuple[str, str]:
    """Render one delivery's matched eye observations as text and a self-contained HTML document.

    Args:
        study: Bounded observation summary from the delivery observer.
        source: Source category supplied by the CLI. Unknown labels remain private.

    Returns:
        An ASCII terminal summary and a local HTML report.

    Raises:
        ValueError: Required observations are missing or malformed.
    """
    validate_carry(study)  # Check every pair before generating any output.
    category = _SOURCES.get(source, "Delivery summary") if type(source) is str else "Delivery summary"
    mode = _MODES[study["mode"]]  # A moving trial must never be labeled as anchored preview.
    delivery = "Delivery complete" if study["complete"] else "Delivery incomplete"  # Retain partial evidence.
    if category == _SOURCES["demo"]:
        delivery = "Scripted hand labels"  # This standard Python example contains no carton or simulated lift.
    limit = "64-pair limit reached" if study["limited"] else "Pair limit not reached"  # Flag a bounded sample.
    state = f"{mode} | {delivery} | {limit}"  # Keep status separate from the sign of the measured change.
    title = "Gaze availability during carton delivery"
    method = (
        "Each pair compares about 500 ms of relaxed eyes with at least 500 ms of bilateral lid tightening. "
        "Positive change means more missing gaze rays during tightening. Each pair has equal weight."
    )
    if category == _SOURCES["demo"]:
        method += " Both hand conditions and missing rays were supplied by the script. No grasp was measured."
    elif category.startswith("Scripted Isaac Sim"):
        method += " The simulator used scripted contacts and gaze losses with a separate motionless FACE preview."
    outcomes = (
        "Action counts include any confirmed command during tightening. They may overlap. "
        "These observations do not establish intent or explain why a ray was lost."
    )
    lines = [title, category, state, method]  # Keep the evidence source visible in both outputs.
    means, cards = {}, []  # Missing conditions stay unknown instead of becoming numerical zero.
    for name in _GROUPS:
        subset = [row for row in study["rows"] if row["support"] == name]  # Do not combine hand conditions.
        means[name], card = _cohort(name, subset, lines)  # Reuse the exact means behind the cards.
        cards.append(card)
    if None in means.values():
        summary = "Supported minus free is unavailable. Both hand conditions need a complete pair."
    else:
        gap = _points(means["supported"] - means["free"])  # Subtract unrounded mean changes.
        summary = f"Supported minus free was {gap} for the mean change in missing gaze rays."
    lines.extend((summary, outcomes))  # No direction or cause is inferred from the group contrast.
    excluded = [f"{label} {study['excluded'][key]}" for key, label in _EXCLUDED.items()]  # Keep reasons separate.
    lines.append("Excluded attempts | " + " | ".join(excluded))  # These are outside the paired comparison.
    body = (
        f'<p style="margin-top:18px"><b>{escape(state)}</b></p>'
        f"<h2>Missing gaze rays by hand condition</h2><p>{escape(method)} "
        "Hands free means before lift with both hands clear. Two-hand support means both hands "
        "supported the lifted carton with palms or fingers. Each bar shows mean ray loss on a 0–100% scale.</p>"
        '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,415px),1fr));gap:14px">'
        f'{"".join(cards)}</div><p style="margin-top:12px">{escape(outcomes)}</p>'
        "<h2>Excluded attempts</h2><p>These attempts did not enter either mean.</p>"
        '<div style="display:flex;gap:10px;flex-wrap:wrap">'
        + "".join(f'<b style="padding:8px 14px;background:white;border-radius:8px">{s}</b>' for s in excluded)
        + "</div>"
        + _details(study["rows"], lines)  # Include every denominator below the compact summary.
    )
    footer = "Repeated pairs from the same run may be related. A single run cannot establish a cause."
    page = report_page(title, category, summary, body, footer=footer)  # Reuse the local-only content policy.
    return "\n".join(lines), page  # The caller controls whether a file is written.
