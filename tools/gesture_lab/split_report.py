# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Summarize the offline split-packet experiment with the same counts in text and HTML."""

from __future__ import annotations

from collections import Counter  # Preserve multiple independent failures on a single trial.
from html import escape  # Keep table contents literal even when labels contain punctuation.

from gesture_lab.split_audit import KINDS, OFFSETS, RATES, conditions  # Require the complete experiment.
from gesture_lab.study_report import _ACTIONS, report_page  # Reuse known actions and the local-only page.

_LABELS = {
    "edge": "First qualifying tick",  # Release after the first eligible pair.
    "long": "Sustained for 500 ms",  # Timing errors remain failures even when the action eventually starts.
    "short": "One tick short",  # Both regions keep their original phase.
    "late-short": "Short, final mouth late",  # Only the last lower-face bundle moves.
}
_ISSUES = {
    "early": "Early confirmation",  # The eye span or the whole-face frame was incomplete.
    "late": "Late confirmation",  # An eligible frame was skipped.
    "activation": "Action timing",  # A direct command has no reopening interval.
    "miss": "Missing action",  # A sustained or boundary effort did not trigger.
    "unexpected": "Short effort confirmed",  # The controller credited extra time.
    "release": "Reopening timing",  # A step wink fired on the wrong packet.
    "target": "Wrong target",  # Direction changed at confirmation or activation.
    "duplicate": "Duplicate action",  # One physical effort should produce one activation.
    "count": "Event count mismatch",  # The emitted actions disagree with the controller count.
    "velocity": "Nonzero preview velocity",  # Any movement request invalidates a preview.
    "unarmed": "Preview failed to arm",  # The initial rest must prepare the controller.
    "unavailable": "Preview interrupted",  # A fault cannot be reported as a successful rejection.
}


def _table(headers: tuple[str, ...], rows: list[tuple[str, ...]], lines: list[str]) -> str:
    """Share a column order across the console and a horizontally scrollable narrow-screen table."""
    head = "".join(f'<th scope="col">{escape(name)}</th>' for name in headers)  # Keep headings accessible.
    lines.append(" | ".join(headers))  # Preserve units in the console.
    body = []  # Build one compact row per comparison.
    for row in rows:
        lines.append(" | ".join(row))  # Include the same denominators as the HTML.
        cells = "".join(f"<td>{escape(value)}</td>" for value in row[1:])  # Values are text only.
        body.append(f'<tr><th scope="row">{escape(row[0])}</th>{cells}</tr>')  # Name each condition.
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def _pair(row: dict, expected: str, observed: str) -> str:
    """Show expected and observed times without treating absence as zero."""
    values = []  # Preserve both the scheduled and measured times.
    for key in (expected, observed):
        stamp = row[key]  # Milliseconds relative to first deliberate eye packet.
        if stamp is not None and (type(stamp) not in (float, int) or not -1000 <= stamp <= 1000):
            raise ValueError("Invalid split timing measurement.")
        values.append("none" if stamp is None else f"{stamp:g}")  # Use decimals only between whole milliseconds.
    return " / ".join(values)


def render_split(audit: dict) -> tuple[str, str]:
    """Compare trial counts by mode and rate, then identify individual timing or command failures."""
    rows = audit["rows"]  # Only named output fields reach the report.
    keys = [(r["kind"], r["mode"], r["pose"], r["hz"], r["offset_pct"]) for r in rows]
    if len(keys) != len(set(keys)) or set(keys) != set(conditions()):  # Never hide a missing condition.
        raise ValueError("Expected one result per split-packet condition.")
    failed = [r for r in rows if r["issues"]]  # Two faults in one trial still give one failed trial.
    total = len(rows)  # Avoid assuming a passing result from the supplied summary.
    counts = (total, total - len(failed), len(failed))  # Verify denominators against the actual outcomes.
    if counts != (audit["total"], audit["passed"], audit["failed"]):
        raise ValueError("Inconsistent split-packet totals.")

    def fraction(group: list[dict]) -> str:
        """Count trials meeting every criterion in this slice."""
        return f"{sum(not r['issues'] for r in group)}/{len(group)}"

    headline = f"{fraction(rows)} timing checks passed in synthetic preview"  # No headset accuracy claim.
    overview = (
        "Squint requests Forward. Each wink turns toward the closed eye. Step turns wait for reopening. "
        "Both short conditions must stay silent. Every packet must request zero velocity."
    )
    offsets = ", ".join(f"{n:+d}" if n else "0" for n in OFFSETS)  # Preserve the signed phase convention.
    method = (
        f"Mouth offsets were {offsets} percent of one eye period. Positive means the eyes arrived first. "
        "The final-mouth test delays only the last mouth packet using the five positive offsets."
    )
    lines = [headline, overview, method, "", "Passed / tested"]  # Expose all matrix dimensions in plain text.
    summary = []  # Group by input duration and relative timing.
    for kind in KINDS:
        group = [r for r in rows if r["kind"] == kind]  # Modes and rates slice the same trials.
        modes = [fraction([r for r in group if r["mode"] == mode]) for mode in ("hold", "step")]
        rates = [fraction([r for r in group if r["hz"] == hz]) for hz in RATES]
        summary.append((_LABELS[kind], fraction(group), *modes, *rates))  # Retain the control denominators.
    body = [
        "<h2>Passed / tested</h2>",  # Name the numerator and denominator above the matrix.
        _table(("Effort", "Total", "Hold", "Step", *(f"{hz} Hz" for hz in RATES)), summary, lines),
        f"<p>{escape(method)}</p>",  # Include the full offset schedule on the printed page.
    ]

    if failed:  # Report all fault totals and the first twelve exact reproductions.
        findings = Counter(issue for row in failed for issue in row["issues"])  # Categories can overlap.
        if findings.keys() - _ISSUES.keys():
            raise ValueError("Unknown split-packet finding.")
        labels = ", ".join(f"{_ISSUES[k]} ({n})" for k, n in findings.most_common())  # Closed vocabulary.
        lines.extend(("", labels))  # Keep the full issue tally even when many examples fail.
        body.append(f"<h2>{len(failed)} failed trials</h2><p>{escape(labels)}</p>")  # Highlight regressions.
        sample = failed[:12]  # Avoid printing hundreds of repeated symptoms.
        title = f"First {len(sample)} failed trials" if len(failed) > len(sample) else "Failed trials"
    else:
        sample = [r for r in rows if r["hz"] == 20 and r["kind"] == "edge" and r["offset_pct"] == 50]
        title = "First qualifying tick at 20 Hz with the mouth 25 ms later"  # One example for each pose and mode.
    note = "Each time shows expected / observed ms from the first deliberate eye pair."  # Include missing events.
    lines.extend(("", title, note))  # Relate both confirmation and activation to the same clock.
    details = []  # These examples explain the difference between a wink and its actual step.
    for row in sample:
        case = f"{_LABELS[row['kind']]} | {row['hz']} Hz | {row['offset_pct']:+d}%"  # Reproduce this offset.
        pose = row["pose"].replace("_", " ").capitalize()  # Each label belongs to the checked matrix.
        actions = ", ".join(_ACTIONS[key] for key in row["actions"]) or "None"  # Keep duplicates visible.
        outcome = ", ".join(_ISSUES[key] for key in row["issues"]) or "Pass"  # Never echo unknown details.
        context = (case,) if failed else ()  # Omit the repeated settings for a single worked example.
        confirm = _pair(row, "expected_ms", "observed_ms")  # First complete eligible eye interval.
        activate = _pair(row, "expected_action_ms", "action_ms")  # A step wink waits for a new frame.
        details.append((*context, pose, row["mode"].title(), confirm, activate, actions, outcome))
    headers = ("Gesture", "Mode", "Confirm (ms)", "Activate (ms)", "Action", "Result")
    body.append(f"<h2>{escape(title)}</h2><p>{note}</p>")  # State the reference time above the comparisons.
    body.append(_table((("Effort | Rate | Offset",) if failed else ()) + headers, details, lines))
    footer = "Preview only. Synthetic packet timing cannot establish wearer accuracy or walking safety."
    page = report_page(headline, "Offline OSC timing", overview, "".join(body), footer=footer)
    return "\n".join((*lines, "", footer)), page  # The text and script-free page share the same caveat.
