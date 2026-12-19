# SPDX-License-Identifier: Apache-2.0

"""Show the competing risks of turning and withholding on the same sampled signals."""

from __future__ import annotations

from html import escape  # Escape all displayed text, including the terminal summary's labels.

from gesture_lab.study_report import report_page  # Reuse the offline stylesheet and no-network policy.

_METHODS = (("baseline", "Original"), ("guarded", "Prior veto"), ("verified", "Time check"))  # Fixed column order.


def _timing(values: dict) -> str:
    """Report delay only where both the original and comparison correctly recognized a wink."""
    delay = values["added_median_ms"]  # None means the compared pair never succeeded together.
    return "No pairs" if delay is None else f"{delay:+.1f} ms ({values['paired']} pairs)"  # Include denominator.


def _column(scores: dict) -> tuple[str, ...]:
    """Keep correctness, wrong directions, abstention costs and support for latency visible together."""
    clean, tight = scores["clean_winks"], scores["tight_winks"]  # Separate the two closure conditions.
    short = scores["short_pulses"]  # The same physical inputs have two possible instructions.
    spikes = scores["deadline_spikes"]  # Two isolated peaks challenge a check of only the final sample.
    return (
        f"{scores['correct']} / {scores['trials']}",  # All synthetic scenarios, including unarmed and invalid.
        f"{scores['squint_turns']} / {scores['squints']}",  # A wrong direction at any time is an error.
        f"{scores['squint_correct']} / {scores['squints']}",  # No credit for simply staying silent.
        f"{scores['matched_wink_correct']} / {scores['matched_wink_trials']}",  # Same input, alternative intent.
        f"{clean['correct']} / {clean['trials']}",  # Report clean recognition separately.
        _timing(clean),  # Added confirmation cost on ordinary holds.
        f"{tight['correct']} / {tight['trials']}",  # A strong wink can accompany bilateral lid tightening.
        _timing(tight),  # Conditional latency requires a successful pair.
        f"{short['squint_turns']} / {short['trials']}",  # First interpretation of every short pulse.
        f"{short['squint_correct']} / {short['trials']}",  # Correct Forward commands in that subset.
        f"{short['matched_wink_correct']} / {short['trials']}",  # Second interpretation of each identical pulse.
        f"{spikes['squint_turns']} / {spikes['trials']}",  # Reject isolated closure spikes at both endpoints.
    )


def _plot(methods: dict) -> str:
    """Plot observed turns at each tested width and expose counts in expandable accessible text."""
    colors = ("#b94224", "#5a53ac", "#007968")  # One color per method, also named in the table.
    marks, details = [], []  # Keep chart geometry and exact observations in the same traversal.
    for n in range(0, 9, 2):  # Label the count of affected rates on the vertical axis.
        y = 249 - 25 * n  # Zero to eight sampled rates.
        marks.append(f'<path d="M52 {y}H952" stroke="#d2dfe4"/><text x="25" y="{y+5}">{n}</text>')
    for ms in range(0, 451, 50):  # Time is represented linearly in milliseconds.
        marks.append(f'<text text-anchor="middle" x="{52 + ms * 2}" y="277">{ms}</text>')
    for index, (key, name) in enumerate(_METHODS):  # All lines are derived from actual replay results.
        points = []  # Adjacent observations connect only for readability.
        for row in methods[key]["pulses"]:  # Integer durations and counts are generated internally.
            x, y = 52 + 2 * int(row["duration_ms"]), 249 - 25 * int(row["squint_turns"])
            points.append(f"{x},{y}")  # Each point represents all eight rates at one width.
        color = colors[index]  # Pair color with an explicit legend and the count table.
        dash = ("none", "10 4", "3 3")[index]  # Distinguish overlapping curves without color.
        marks.append(f'<text x="{55 + index * 180}" y="25" fill="{color}" font-weight="bold">{name}</text>')
        marks.append(
            f'<polyline points="{" ".join(points)}" fill="none" stroke="{color}" '
            f'stroke-width="3" stroke-dasharray="{dash}"/>'
        )
    for group in zip(*(methods[key]["pulses"] for key, _ in _METHODS), strict=True):  # Same width per row.
        cells = "".join(f'<td>{int(row["squint_turns"])}</td>' for row in group)  # Raw counts behind the plot.
        details.append(f'<tr><th scope="row">{int(group[0]["duration_ms"])} ms</th>{cells}</tr>')
    return f"""
    <h2>When do the turns return?</h2>
    <p>Each width was sampled at eight rates. The vertical axis counts rates where a squint
    produced a turn. The horizontal axis is the duration of the right-eye closure pulse in milliseconds.
    The grid uses one onset alignment. Connected points are measurements at 10 ms increments.</p>
    <div class="scroll"><svg viewBox="0 0 1000 297" role="img" style="background:white;width:100%;min-width:640px"
    aria-label="Turns during squint by closure duration. Exact values in the following table.">
    {''.join(marks)}</svg></div>
    <details><summary>Show counts at all 46 widths</summary><div class="scroll"><table>
    <thead><tr><th>Pulse</th><th>Original</th><th>Prior veto</th><th>Time check</th></tr></thead>
    <tbody>{''.join(details)}</tbody></table></div></details>"""


def _uneven_timing(result: dict, console: list[str]) -> str:
    """Show how shifting the poll clock changes the tradeoff and how often short pulses escape sampling."""
    methods = [result["methods"][key] for key, _ in _METHODS]  # Keep the same three columns as the fixed grid.
    tests = (  # Use whole-trial outcomes and paired delays on the same observation clocks.
        ("All correct", "correct", "trials"),  # Includes unarmed and missing responses.
        ("Squints with a turn", "squint_turns", "squints"),  # A turn anywhere in the trial is a failure.
        ("Correct squints (Forward)", "squint_correct", "squints"),  # Require success through release.
        ("Identical wink accepted", "matched_wink_correct", "matched_wink_trials"),  # Alternative intent.
    )
    rows = []  # Store escaped display cells separately from the terminal version.
    console.append("Uneven timing | Original | Prior veto | Time check")  # Introduce the second experiment.

    def row(label: str, cells: list[str]) -> None:
        console.append(" | ".join([label, *cells]))  # Include the same denominators on both surfaces.
        data = "".join(f"<td>{escape(value)}</td>" for value in cells)  # Encode dynamic values as text.
        rows.append(f'<tr><th scope="row">{escape(label)}</th>{data}</tr>')  # Accessible row label.

    for label, metric, total in tests:
        row(label, [f"{m[metric]} / {m[total]}" for m in methods])  # Never discard an unsuccessful trial.
    for key, label in (("clean_winks", "Clean winks"), ("tight_winks", "Both lids tight")):
        row(label, [f"{m[key]['correct']} / {m[key]['trials']}" for m in methods])  # Report paired hit counts.
        row(f"{label}, delay", [_timing(m[key]) for m in methods])  # Use only matched successful comparisons.
    table = "".join(rows)  # Save the first table before starting the pulse series.
    rows.clear()  # Reuse the cell encoder for a different measurement.
    console.append("Pulse | Sampled | Original turns | Prior veto turns | Time check turns")
    for group in zip(*(m["pulses"] for m in methods), strict=True):  # Match each alternative to one real pulse.
        count = group[0]["trials"]  # Same number of clocks per pulse for every method.
        values = [f"{group[0]['sampled']} / {count}"]  # A missed peak is not evidence of successful verification.
        values.extend(f"{item['squint_turns']} / {count}" for item in group)  # Count any turn on each clock.
        row(f"{group[0]['duration_ms']} ms", values)  # Keep the duration units explicit.
    return f"""
    <h2>What changes between polls?</h2>
    <p>Repeat the 18 cases with {int(result['repeats'])} uneven clocks at each rate.
    Each poll moves by up to {100 * result['jitter_fraction']:.0f}% of a sample period.
    These are repeated observations of the same synthetic signals.</p>
    <div class="scroll"><table><thead><tr><th>Measure</th><th>Original</th><th>Prior veto</th><th>Time check</th>
    </tr></thead><tbody>{table}</tbody></table></div>
    <details open><summary>Closure pulses beginning between polls</summary>
    <p>Sampled counts trials in which at least one poll saw the peak. Each remaining column counts trials
    with a turn. A short peak can fall entirely between two polls, even with the original controller.</p>
    <div class="scroll"><table><thead><tr><th>Pulse</th><th>Sampled</th><th>Original turns</th>
    <th>Prior veto turns</th><th>Time check turns</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
    </details>"""


def render_comparison(result: dict, evidence: str, timing: dict | None = None) -> tuple[str, str]:
    """Return a concise terminal comparison and a richer HTML version of the same observations."""
    methods = result["methods"]  # Every method received the same ordered signals.
    profile = "starter" if evidence == "starter" else "saved profile"  # Exclude local filenames and marker values.
    source = f"Scripted turn comparison · {profile}"  # The signal generator supplies all observations.
    title = "What does blocking a turn cost?"  # Report both directions of the error tradeoff.
    note = "The same eye signals can mean a squint or an intentional wink. Silence loses both requests."
    if evidence in ("unknown", "short"):  # Older aggregate-only profiles cannot establish a continuous hold.
        note += " Recheck full eye calibration before comparing these results with a wearer."
    labels = (  # Follow the stable metric order used by _column.
        "All correct",
        "Squints with a turn",
        "Correct squints (Forward)",
        "Identical intended wink accepted",
        "Clean winks accepted",
        "Clean wink delay",
        "Both lids tight, wink accepted",
        "Both lids tight, delay",
        "10-300 ms, squint with a turn",
        "10-300 ms, correct squint (Forward)",
        "10-300 ms, intended wink accepted",
        "Two isolated peaks, squint with a turn",
    )
    columns = [_column(methods[key]) for key, _ in _METHODS]  # Reuse exactly the same formatted values.
    names = [name for _, name in _METHODS]  # Keep the method order explicit on both surfaces.
    lines = [source.replace("·", "-"), note, "Measure | " + " | ".join(names)]  # Windows-friendly output.
    table = []  # Encode every cell as text without any external chart library.
    for label, *cells in zip(labels, *columns, strict=True):  # Catch mismatched metric definitions.
        lines.append(" | ".join([label, *cells]))  # Keep observed counts visible even without a file.
        data = "".join(f"<td>{escape(value)}</td>" for value in cells)  # Literal numerical text.
        table.append(f'<tr><th scope="row">{escape(label)}</th>{data}</tr>')  # Announce each row's purpose.
    headings = "".join(f"<th>{name}</th>" for name in names)  # The first column names the measurement.
    body = f"""<h2>Same observations, three decisions</h2>
    <p>Original uses the ordinary preview. Prior veto counts strong packets before allowing a disputed turn.
    Time check requires sustained closure evidence and a fresh strong reading after the longer confirmation
    interval. Only the optional anchored check uses this last rule.</p>
    <div class="scroll"><table><thead><tr><th>Measure</th>{headings}</tr></thead><tbody>{''.join(table)}</tbody>
    </table></div><p>The first eight rows use 18 test cases at eight rates. Delay is the median extra time
    on attempts that both methods recognized correctly. The short pulse rows reuse each trace with opposite
    instructions. The two-peak check uses isolated readings at onset and the confirmation deadline.</p>
    {_plot(methods)}
    {_uneven_timing(timing, lines) if timing is not None else ""}
    <h2>Using these results</h2><p>Repeated instructions test behavior under fixed conditions.
    User intent cannot be inferred from identical measurements. Check both wrong turns and missed
    intentional winks in the headset before considering changes to movement controls.</p>"""
    return "\n".join(lines), report_page(title, source, note, body)  # Keep saving under the CLI's exclusive policy.
