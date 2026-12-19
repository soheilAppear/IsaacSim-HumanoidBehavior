# SPDX-License-Identifier: Apache-2.0

"""Compare calibration and ordinary FACE preview for reordered synthetic eye packets."""

from __future__ import annotations  # Keep the report independent of the simulator.

from html import escape  # Encode every rendered label as text.

from gesture_lab.study_report import report_page  # Share the responsive layout and offline content policy.

_PHASES = {  # A later correct action cannot erase an earlier unintended command.
    "left_wink": ("Left wink", ("turn_left",)),  # Deliberate left closure.
    "right_wink": ("Right wink", ("turn_right",)),  # Deliberate right closure.
    "squint": ("Squint", ("forward",)),  # Only Forward is expected.
    "blink": ("Blink", ()),  # A blink should remain silent.
    "before_left": ("Before left wink", ("turn_left",)),  # Tightening precedes a deliberate turn.
    "before_right": ("Before right wink", ("turn_right",)),  # Preserve the opposite direction separately.
}
_ACTIONS = {  # Keep both outputs within the controller's command vocabulary.
    "forward": "Forward",
    "turn_left": "Turn left",
    "turn_right": "Turn right",
    "back": "Backward",
    "strafe_left": "Step left",
    "strafe_right": "Step right",
}
_ORDERS = ("grouped", "scattered")  # Always show the two orders together.


def _index(rows: list[dict]) -> dict[tuple[int, str], dict]:
    """Check the exported categories and the paired mark counts before reporting totals."""
    if not isinstance(rows, list) or not rows:
        raise ValueError("Expected at least one pair of hold replays.")
    pairs = {}  # A second result for one cue and rate would distort the denominator.
    for row in rows:
        if not isinstance(row, dict):
            raise ValueError("Invalid hold replay.")
        phase, hz = row.get("phase"), row.get("hz")  # Ignore any extra metadata or private fields.
        if type(phase) is not str or phase not in _PHASES or type(hz) is not int or hz <= 0:
            raise ValueError("Unknown hold cue or sampling rate.")
        if (hz, phase) in pairs:
            raise ValueError("Duplicate hold comparison.")
        for order in _ORDERS:
            view = row.get(order)  # Each case needs both a fit decision and an observed response.
            if not isinstance(view, dict) or type(view.get("accepted")) is not bool:
                raise ValueError("Missing calibration decision.")
            actions = view.get("actions")  # Only known commands in first-seen order can reach the report.
            if not isinstance(actions, tuple) or any(type(a) is not str or a not in _ACTIONS for a in actions):
                raise ValueError("Unknown preview command.")
            if len(set(actions)) != len(actions):  # Repeated observations of one command must be collapsed.
                raise ValueError("Expected distinct commands in order of first appearance.")
            marks, ms = view.get("timeline"), view.get("longest_ms")  # Validate before generating SVG coordinates.
            if not isinstance(marks, tuple) or not marks or any(type(flag) is not bool for flag in marks):
                raise ValueError("Expected a nonempty sequence of packet markers.")
            if type(ms) is not int or ms < 0:
                raise ValueError("Invalid hold duration.")
        first, second = (row[key]["timeline"] for key in _ORDERS)  # No raw face measurements are required.
        if len(first) != len(second) or sum(first) != sum(second):
            raise ValueError("The paired timelines must have the same packet and mark counts.")
        pairs[hz, phase] = row  # Use a fixed output order independent of input order.
    return pairs


def _agrees(phase: str, view: dict) -> bool:
    """Compare the fit decision with the complete sequence of observed actions."""
    expected = _PHASES[phase][1]  # Silence qualifies only for the blink control.
    return view["accepted"] == (view["actions"] == expected)  # A rejected incorrect response also agrees.


def _response(view: dict) -> str:
    """Label the actual command sequence, including early interference."""
    return " → ".join(_ACTIONS[key] for key in view["actions"]) or "No action"  # Never infer an action from the fit.


def _timeline(view: dict, color: str) -> str:
    """Show one equally spaced notch per packet with a second height cue independent of color."""
    marks = view["timeline"]  # Each pair has already passed the equal-count check.
    paths = ["", ""]  # Group the two kinds of notches into a pair of SVG paths.
    for index, marked in enumerate(marks):  # Place both arrangements on the same packet axis.
        paths[marked] += f"M{5 * index} {1 if marked else 12}h4V19h-4Z"  # Leave a narrow gap between packets.
    label = f"{sum(marks)} of {len(marks)} marked. Longest run {view['longest_ms']} ms."  # Accessible summary.
    return (
        f'<svg role="img" aria-label="{escape(label)}" viewBox="0 0 {5 * len(marks)} 20" '
        'preserveAspectRatio="none" style="display:block;width:100%;height:22px;margin:4px 0 12px">'
        f'<path d="{paths[0]}" fill="#b4c7d1"/><path d="{paths[1]}" fill="{color}"/></svg>'
    )


def _card(phase: str, row: dict) -> str:
    """Keep each pair directly comparable on wide and narrow displays."""
    title, expected = _PHASES[phase]  # Distinguish the requested action from the marked input.
    target = _ACTIONS[expected[0]] if expected else "No action"  # Show the blink control explicitly.
    color = "#087669" if phase in ("left_wink", "right_wink", "squint") else "#a5481d"  # Effort or interference.
    marks = row["grouped"]["timeline"]  # The count is identical for both orders.
    tracks = []  # Label every trace with the measured run length and the actual response.
    for order in _ORDERS:
        view = row[order]  # Never infer a suppressed action from calibration rejection.
        decision = "Accepted" if view["accepted"] else "Rejected"  # Distinguish the two measurement stages.
        tracks.append(
            '<div style="display:flex;flex-wrap:wrap;gap:2px 12px;justify-content:space-between">'
            f'<b>{order.title()} · {view["longest_ms"]} ms</b>'
            f"<span>{decision} · {escape(_response(view))}</span></div>{_timeline(view, color)}"
        )
    return (
        '<article style="padding:14px 18px 6px;border-radius:12px;background:white;break-inside:avoid">'
        f'<h3 style="font-size:18px;margin:0">{escape(title)}</h3>'
        f'<p style="color:#47606f;margin:0 0 12px">Expected {escape(target)} · {sum(marks)}/{len(marks)} marked</p>'
        f'{"".join(tracks)}</article>'
    )


def _matrix(pairs: dict, phases: list[str], rates: list[int], lines: list[str]) -> str:
    """Show both orders for every measured rate in a single scrollable comparison."""
    labels = [_PHASES[p][0] for p in phases]  # Use only tested columns and keep their order stable.
    lines.append("Each action follows its fit decision. A = accepted, R = rejected, ! = disagreement.")
    lines.append("Hz | Order | " + " | ".join(labels))  # Use plain text for the terminal.
    header = "".join(f'<th scope="col">{escape(label)}</th>' for label in ["Hz", "Order", *labels])
    body = []  # Each pair of adjacent rows shares a sampling rate.
    for hz in rates:
        for order in _ORDERS:
            cells, text = [], [str(hz), order.title()]  # Build both outputs from the same observation.
            for phase in phases:
                if (hz, phase) not in pairs:  # A missing test cannot count as a silent blink.
                    cells.append("<td>Untested</td>")
                    text.append("Untested")
                    continue
                view = pairs[hz, phase][order]  # Every cell shows a decision even when there was no response.
                action = _response(view)  # Keep every observed direction, in order.
                fit = "Accepted" if view["accepted"] else "Rejected"  # A rejection still has an independent replay.
                agrees = _agrees(phase, view)  # A mismatch warrants a visible annotation.
                note = "" if agrees else " · Disagree"  # Keep the distinction readable without color.
                color = "#265765" if agrees else "#963708"  # Maintain contrast against light table rows.
                cells.append(
                    '<td style="white-space:normal;min-width:110px">'
                    f'<b>{escape(action)}</b><br><span style="color:{color}">{fit}{note}</span></td>'
                )
                text.append(f"{fit[0]} {action}{'' if agrees else ' !'}")  # Keep terminal rows compact.
            lines.append(" | ".join(text).replace(" → ", " -> "))  # Windows console.
            shade = "#ffffff" if order == "grouped" else "#f3f8fa"  # Alternate arrangements at every rate.
            body.append(
                f'<tr style="background:{shade}"><th scope="row">{hz}</th><th scope="row">{order.title()}</th>'
                f'{"".join(cells)}</tr>'
            )
    return (
        '<div class="scroll" role="region" aria-label="Actions and fit decisions by rate" tabindex="0">'
        f'<table><thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'
    )


def render_audit(rows: list[dict]) -> tuple[str, str]:
    """Return terminal and self-contained HTML comparisons of the same scripted previews.

    Args:
        rows: One grouped and scattered pair per tested cue and rate.

    Returns:
        Plain text followed by an offline page containing 20 Hz timelines when available.

    Raises:
        ValueError: A pair is incomplete, inconsistent or uses an unknown label.
    """
    pairs = _index(rows)  # Check the full dataset before returning either report.
    rates = sorted({hz for hz, _ in pairs})  # No fixed assumption about which clocks ran.
    phases = [p for p in _PHASES if any((hz, p) in pairs for hz in rates)]  # Keep a predictable column order.
    total = 2 * len(pairs)  # Every complete pair has exactly two decisions.
    counts = {key: sum(row[key]["accepted"] for row in rows) for key in _ORDERS}  # Separate the two orders.
    agree = sum(_agrees(row["phase"], row[key]) for row in rows for key in _ORDERS)  # Count both outcomes.
    changed = sum(row["grouped"]["actions"] != row["scattered"]["actions"] for row in rows)
    title = "Same packets, different order"  # Describe the design without assuming a difference in outcome.
    summary = (
        f"Calibration accepted {sum(counts.values())}/{total} replays "
        f"({counts['grouped']} grouped, {counts['scattered']} scattered). "
        f"Fit and preview agreed on {agree}/{total}. Preview actions differed in {changed}/{len(pairs)} pairs."
    )
    method = (
        "Each pair reorders the same four-channel samples. An ordinary FACE preview with fixed settings "
        "replays both orders, including rejected fits. These synthetic trials use no saved profile or headset."
    )
    rule = (
        "Agreement means calibration accepted an expected response or rejected an incorrect one. "
        "A blink should stay silent. A squint should produce Forward. Each wink requires only its own turn, "
        "even when tightening comes first."
    )
    lines = [title, summary, method, rule]  # Print the decision rule alongside every set of counts.
    examples = [p for p in phases if (20, p) in pairs]  # Never substitute a different clock under this heading.
    charts = ""  # A partial rate selection can omit 20 Hz.
    if examples:
        altered = sum(pairs[20, p]["grouped"]["actions"] != pairs[20, p]["scattered"]["actions"] for p in examples)
        focus = f"At 20 Hz, preview actions differed in {altered}/{len(examples)} pairs."
        lines.append(focus)  # The matrix below identifies the specific action changes.
        lines.append("Longest marked runs in ms (grouped / scattered)")  # Name the two arrangements explicitly.
        for phase in examples:
            duration = " / ".join(str(pairs[20, phase][key]["longest_ms"]) for key in _ORDERS)
            lines.append(f"{_PHASES[phase][0]} | {duration}")  # Keep console durations aligned to the cards.
        cards = "".join(_card(p, pairs[20, p]) for p in examples)  # Only this actual rate supplies plotted points.
        charts = (
            "<h2>What changes at 20 Hz?</h2>"
            f"<p>{escape(focus)} Each notch marks one packet every 50 ms. Tall notches show the requested "
            "effort for winks and squint, or competing bilateral tightening during blink and before a wink. "
            "Run length measures elapsed time from the first to last consecutive tall notch.</p>"
            '<div style="display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,420px),1fr));'
            f'gap:14px;font-size:14px;font-variant-numeric:tabular-nums">{cards}</div>'
        )
    table = _matrix(pairs, phases, rates, lines)  # Preserve all rates even where outcomes coincide.
    body = (
        f'<p style="margin-top:20px">{escape(method)}</p>{charts}'
        f"<h2>Observed actions and fit decisions</h2><p>{escape(rule)} "
        "Arrows show the order in which each distinct command first appeared.</p>"
        f"{table}"
    )
    return "\n".join(lines), report_page(title, "Scripted hold audit", summary, body)  # No file or network access.
