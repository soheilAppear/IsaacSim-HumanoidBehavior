# SPDX-License-Identifier: Apache-2.0

"""Format one completed gaze and expression study without exporting biometric measurements."""

from __future__ import annotations

from collections import Counter  # Verify the two independently scored blocks.
from html import escape  # Render only literal text in the local report.

_CUES = {  # Use short, unambiguous instructions in both outputs.
    "squint": "Squint",  # Bilateral tightening.
    "wink_left": "Left wink",  # Operator's left eye.
    "wink_right": "Right wink",  # Operator's right eye.
    "blink": "Blink",  # A brief closure should trigger no command.
    "rest": "Rest",  # Negative control for quiet eyes.
}
_ACTIONS = {  # Never display a free-form target received from the running application.
    None: "None",  # Includes the two negative controls.
    "forward": "Forward",  # The intended squint response.
    "turn_left": "Turn left",  # Show direction explicitly.
    "turn_right": "Turn right",  # Distinguish a turn from lateral motion.
    "strafe_left": "Step left",  # An unintended lip action can appear in full-face mode.
    "strafe_right": "Step right",  # Keep the side visible.
    "back": "Backward",  # A pucker may be an unexpected response.
}
_TARGETS = {"squint": "forward", "wink_left": "turn_left", "wink_right": "turn_right"}  # Blink and rest are quiet.
_ORIGINAL = {"original_first", "original_unexpected", "original_onset_ms", "original_longest_ms"}  # One complete view.
_VERDICTS = {  # Translate each score into an operator-readable explanation.
    "matched": "Matched",  # Includes a successful release.
    "unexpected": "Unexpected",  # Include the first incorrect action even after a correct one.
    "missed": "No response",  # No requested action confirmed.
    "brief": "Short hold",  # Confirmed for less than the required interval.
    "release": "Late release",  # The face did not settle.
    "blink_unverified": "Check blink",  # No evidence of a single short blink.
    "rest_disturbed": "Check rest",  # A non-neutral expression occurred.
}
_GATES = {  # Limit gate text to the controller's fixed vocabulary.
    "left_eye": "Open the left eye",  # Opposite-eye interference on a right wink.
    "right_eye": "Open the right eye",  # Opposite-eye interference on a left wink.
    "eye_closure": "Eyes closed",  # Expected for ordinary blinks.
    "release_lids": "Relax both lids",  # A competing candidate blocked a new squint.
    "asymmetry": "Uneven closure",  # Review separate eye closure bars.
    "squint_strength": "Check both lids",  # Neither lid reached its gate.
    "left_squint_strength": "Check left lid",  # The other side crossed its gate.
    "right_squint_strength": "Check right lid",  # Check both markers in preview.
    "confirming": "Confirming",  # A normal pending interval can dominate this column.
    "neutral": "Relax first",  # Observe the neutral requirement before trying again.
    "turn_withheld": "Turn blocked",  # The optional late check requested a new neutral interval.
    None: "—",  # No recorded gate.
}


def _integer(value: object) -> int:
    """Accept bounded nonnegative counts and intervals, excluding booleans."""
    if type(value) is not int or not 0 <= value <= 1_000_000:  # Reject raw floats, NaNs and free text.
        raise ValueError("Invalid study count or interval.")
    return value  # A displayable scalar cannot contain a private field or path.


def rows_for_display(study: dict) -> list[tuple[str, ...]]:
    """Build a fresh allowlisted representation without copying a complete input dictionary."""
    if not isinstance(study, dict) or study.get("phase") != "complete":  # Never invent a partial score.
        raise ValueError("Finish all ten cues in study preview. If interrupted, toggle FACE off and on.")
    rows = study.get("results")  # Ignore any unrelated metadata.
    if not isinstance(rows, list) or len(rows) != 10 or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected ten completed trial summaries.")
    for start in (0, 5):  # A high score is meaningless if one gesture is absent.
        if Counter(row["prompt"] for row in rows[start : start + 5]) != Counter(_CUES.keys()):
            raise ValueError("Each block must cover all five cues once.")
    output = []  # Retain only approved scalar text for rendering.
    for index, row in enumerate(rows, 1):  # Preserve the actual randomized order.
        before, during = _integer(row["baseline_samples"]), _integer(row["samples"])  # Independent denominators.
        base_loss, cue_loss = _integer(row["baseline_ray_missing"]), _integer(row["ray_missing"])
        if not before or not during or base_loss > before or cue_loss > during:  # An empty window cannot qualify.
            raise ValueError("Invalid study coverage.")
        delta = round(100 * (cue_loss / during - base_loss / before), 1)  # Compute from counts, never from text.
        verdict = _VERDICTS[row["verdict"]]  # Unknown categories stop export.
        if row["matched"] is not (row["verdict"] == "matched") or (row["unexpected"] is not None) != (
            row["verdict"] == "unexpected"
        ):
            raise ValueError("Inconsistent trial verdict.")
        if row["unexpected"] is not None:  # A corrected direction can otherwise hide the actual failure.
            verdict += " · " + _ACTIONS[row["unexpected"]]  # Show what went wrong.
        if row.get("withheld") in ("turn_left", "turn_right"):  # Older summaries omitted explicit abstentions.
            verdict += " · " + _ACTIONS[row["withheld"]] + " blocked"  # Keep a miss distinct from a correction.
        onset = row["onset_ms"]  # Silence is not a zero-millisecond response.
        output.append(  # Never copy raw values, sample dictionaries, thresholds or file names.
            (
                str(index),  # Cue number across both blocks.
                _CUES[row["prompt"]],  # Requested expression.
                _ACTIONS[row["first"]],  # First confirmed command, including a premature one.
                verdict,  # Keep a later wrong action visible.
                "—" if onset is None else str(_integer(onset)),  # Time to the correct command.
                str(_integer(row["longest_ms"])),  # Contiguous hold length.
                _GATES.get(row["gate"], "Other"),  # Do not reflect arbitrary input.
                f"{base_loss}/{before}",  # Relaxed reference coverage.
                f"{cue_loss}/{during}",  # Prompt coverage.
                f"{delta:+.1f}",  # Percentage points, signed.
            )
        )
    return output  # Safe for terminal or HTML output.


def guidance(study: dict) -> str:
    """Choose one follow-up based on the actual failure pattern, without changing a threshold."""
    rows = study["results"]  # Use the same completed run as the table.
    if any(row["unexpected"] is not None for row in rows):  # Never hide a wrong direction behind the total.
        return "Stay in preview. Repeat the unexpected cue after relaxing both eyes. Check the direction before moving."
    if any(row.get("withheld") for row in rows):  # Show the tradeoff when a competing turn was refused.
        return (
            "A competing turn was blocked. Relax both eyes before trying again. A blocked turn cannot recover Forward."
        )
    for eye in ("left", "right"):  # A blocked wink calls for the opposite eye to stay open.
        if any(row["gate"] == f"{eye}_eye" and row["verdict"] == "missed" for row in rows):
            return f"Watch the {eye} closure bar during the opposite wink. Repeat full eye calibration in preview."
    if any(not row["matched"] for row in rows):  # Include late releases and inconclusive negative controls.
        return "Repeat the flagged prompts in preview. Relax when asked and check the confirmation and release bars."
    return "Repeat the check after refitting the headset. Ten matches alone cannot establish reliable walking."


def _response(row: dict, prefix: str) -> tuple[str, str, int, int | None]:
    """Check command and timing consistency for either view of the same instruction."""
    first = row[prefix + "first"]  # An initial error and a later correction can coexist.
    unexpected = row[prefix + "unexpected"]  # A correct start can also be followed by an error.
    for action in (first, unexpected):  # Refuse unknown commands without echoing arbitrary source values.
        if action is not None and (type(action) is not str or action not in _ACTIONS):
            raise ValueError("Unknown paired preview action.")
    target = _TARGETS.get(row["prompt"])  # Infer the requested command only from a validated prompt.
    hold = _integer(row[prefix + "longest_ms"])  # Measure only a continuous requested action during the cue.
    onset = row[prefix + "onset_ms"]  # Absent timings must never be treated as zero delay.
    if onset is None:
        if hold or first != unexpected:  # Without a requested response, any first command is unexpected.
            raise ValueError("Inconsistent paired preview without a requested response.")
    else:
        onset = _integer(onset)  # Reject booleans and fractional or negative milliseconds.
        if target is None or first is None or (first != target and first != unexpected):
            raise ValueError("Inconsistent paired preview response.")  # Quiet controls have no target onset.
        if onset + hold > 2751:  # 2.5 s prompt plus at most one 250 ms packet gap and rounding.
            raise ValueError("Paired timing exceeds the prompt window.")
    return _ACTIONS[first], _ACTIONS[unexpected], hold, onset  # Pass only known labels and validated numbers.


def _paired_previews(study: dict, console: list[str]) -> str:
    """Compare simultaneous responses without grading the original controller on another preview's release."""
    rows = study["results"]  # The main table has already required two balanced five-cue blocks.
    if not any(_ORIGINAL.intersection(row) for row in rows):  # Older verified runs have no simultaneous reference.
        return ""  # Never manufacture a baseline from the displayed commands.
    if study.get("verify_turns") is not True or not all(_ORIGINAL.issubset(row) for row in rows):
        raise ValueError("Expected both previews on every cue of a verified study.")  # Reject partial pairings.
    headings = ("#", "Cue", "First actions", "Unexpected actions", "Hold ms", "Onset change ms")  # Shared order.
    pairs = []  # Keep terminal and HTML cells identical.
    for index, row in enumerate(rows, 1):  # Match by cue instance, including each repeated gesture.
        first, wrong, hold, onset = _response(row, "original_")  # Read the independent ordinary controller.
        shown, error, duration, when = _response(row, "")  # Read the verified controller shown to the wearer.
        change = "—" if onset is None or when is None else f"{when - onset:+d}"  # Both must reach the target.
        pairs.append(
            (
                str(index),  # Use the same number as the graded result.
                _CUES[row["prompt"]],  # Only panel labels, never arbitrary strings.
                f"{first} / {shown}",  # Silence is distinct from a withheld command.
                f"{wrong} / {error}",  # Preserve errors even after a correction.
                f"{hold} / {duration}",  # Print both holds even when an onset is absent.
                change,  # Positive means the visible preview was slower.
            )
        )
    counts = []  # Report observations only. The original preview did not control the exercise.
    for prefix, label in (("original_", "Original"), ("", "Displayed")):
        errors = sum(row[prefix + "unexpected"] is not None for row in rows)  # Count affected trials once.
        hits = sum(row[prefix + "onset_ms"] is not None for row in rows)  # Include even brief confirmations.
        counts.append(f"{label} preview reached {hits}/6 targets and had unexpected actions on {errors}/10 trials.")
    title = "Same signals, two previews"  # Keep this separate from the visible preview's verdict.
    note = (
        "Each pair shows original / displayed on the same packets. "
        "Only the displayed preview set the schedule and received a release grade. "
        "Hold measures the longest continuous target action. Onset change is displayed minus original "
        "when both reached the target. Positive values mean a later displayed response."
    )
    totals = " ".join(counts)  # Make both the avoided errors and the missed commands visible together.
    console.extend((title, totals, note, " | ".join(headings)))  # Include the interpretation without HTML.
    console.extend(" | ".join(cells) for cells in pairs)  # The caller converts absent timings for Windows.
    header = "".join(f'<th scope="col">{escape(label)}</th>' for label in headings)  # Name each measure.
    body = []  # The number ties both tables to the same prompt.
    for row, (number, *cells) in zip(rows, pairs, strict=True):  # Emphasize differences in first or unexpected actions.
        differs = row["first"] != row["original_first"] or row["unexpected"] != row["original_unexpected"]
        mark = ' class="flag"' if differs else ""  # The two action columns also name the precise difference.
        values = "".join(f"<td>{escape(cell)}</td>" for cell in cells)  # Escape every visible cell.
        body.append(f'<tr{mark}><th scope="row">{escape(number)}</th>{values}</tr>')  # Accessible row label.
    return f"""<h2>{escape(title)}</h2>
<p><strong>{escape(totals)}</strong></p><p>{escape(note)}</p>
<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table></div>"""


def render(study: dict, source: str, demo: dict | None = None) -> tuple[str, str]:
    """Produce an accessible terminal summary and a self-contained, printable HTML report."""
    rows = rows_for_display(study)  # Isolate all input field handling before rendering.
    matched = sum(row["matched"] for row in study["results"])  # Derive totals from the displayed trials.
    wrong = sum(row["unexpected"] is not None for row in study["results"])  # Count affected trials only once.
    title = f"{matched}/10 matched · {wrong} unexpected"  # Distinguish misses from wrong actions.
    advice = guidance(study)  # Keep recommendations independent of gaze availability.
    headings = (
        "#",
        "Cue",
        "First action",
        "Outcome",
        "Onset ms",
        "Hold ms",
        "Top gate",
        "Rest lost",
        "Cue lost",
        "Δ pp",
    )
    console = [source, title, advice, " | ".join(headings)]  # No connection or raw sensor details.
    console.extend(" | ".join(row) for row in rows)  # Suitable for terminal-only use.
    paired = _paired_previews(study, console)  # Compare actual simultaneous observations only when available.
    header = "".join(f'<th scope="col">{escape(heading)}</th>' for heading in headings)  # Describe each column.
    body = []  # Accessible text and color carry the same status.
    for row in rows:  # Alternate the two blocks with a heavier separator.
        style = "pass" if row[3] == "Matched" else "flag"  # Avoid relying on color for meaning.
        cells = "".join(f"<td>{escape(item)}</td>" for item in row)  # No interpolated scripts or markup.
        body.append(f'<tr class="{style}">{cells}</tr>')  # Keep the table readable without JavaScript.
    experiment = ""  # A live check has no matched synthetic control run.
    if demo is not None:  # Describe only the explicitly requested simulated stimulus comparison.
        grid = []  # The matrix always shows the two gaze conditions side by side.
        console.append("Matched / unexpected    Clean + ray   Clean + loss   Pulse + ray   Pulse + loss")
        for hz, counts in demo["matrix"]:  # Retain actual sample rates in every row.
            cells = [f"{_integer(a)} / {_integer(b)}" for a, b in counts]  # Matched / unexpected.
            console.append(f"{hz} Hz  " + "   ".join(cells))  # Preserve the four-condition order.
            values = "".join(f"<td>{item}</td>" for item in cells)  # Integers only.
            grid.append(f'<tr><th scope="row">{_integer(hz)} Hz</th>{values}</tr>')  # Label each rate.
        experiment = f"""
        <h2>Change one signal at a time</h2>
        <p>Each cell gives <b>matches / unexpected trials</b> out of ten. The pulse changes the first squint.
        In the missing-ray runs, both squints lose gaze while fresh facial input continues.</p>
        <div class="scroll"><table><thead><tr><th>Rate</th><th>Clean · ray</th><th>Clean · missing</th>
        <th>Pulse · ray</th><th>Pulse · missing</th></tr></thead><tbody>{''.join(grid)}</tbody></table></div>"""
    body_html = f"""<h2>Which command appeared?</h2>
<p>Squint for Forward. Wink to turn toward the closed eye. Blink and rest should produce no command.
Onset includes reaction time. Hold is the longest uninterrupted correct preview.</p>
<div class="scroll"><table><thead><tr>{header}</tr></thead><tbody>{''.join(body)}</tbody></table></div>
{paired}
<h2>How often was gaze unavailable?</h2>
<p>Rest lost and Cue lost count absent gaze rays per fresh eye sample.
Δ pp is the change in that fraction in percentage points. A positive value means more missing rays during the cue.
An absent ray can coexist with a correct expression. A frequent gate can be part of normal confirmation.</p>
{experiment}"""
    text = "\n".join(console).replace("Δ", "Delta").replace("·", "-").replace("—", "-")  # Windows pipes.
    return text, report_page(title, source, advice, body_html)  # The caller decides whether to save a local file.


def report_page(title: str, source: str, advice: str, body_html: str) -> str:
    """Wrap markup produced by the study renderers in a shared, self-contained printable document."""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>G1 eye check · {escape(title)}</title>
<style>
*{{box-sizing:border-box}}body{{margin:0;background:#eff4f6;color:#152c39;font:16px/1.55 system-ui,sans-serif}}
main{{max-width:1200px;margin:auto;padding:clamp(16px,4vw,48px)}}header{{background:#122e3e;color:white;
padding:clamp(22px,4vw,40px);border-radius:16px;border-top:5px solid #27c4ad}}
small{{text-transform:uppercase;letter-spacing:.12em;font-weight:650;color:#90ede1}}
h1{{font-size:clamp(25px,4vw,43px);line-height:1.15;margin:.4em 0}}h2{{font-size:22px;margin:1.5em 0 .25em}}
p{{max-width:90ch;margin:.4em 0 1em}}header p{{margin:0;color:#dae8ef}}.scroll{{overflow:auto;border-radius:10px}}
table{{width:100%;border-collapse:collapse;font-size:14px;font-variant-numeric:tabular-nums;background:white}}
th,td{{padding:11px 10px;text-align:left;border-bottom:1px solid #dde7ed;white-space:nowrap}}
thead{{background:#dce7ee}}.pass td:nth-child(4){{color:#046752;font-weight:650}}
.flag{{background:#fff1df}}.flag td:nth-child(4){{color:#903700;font-weight:700}}
tr.pass:nth-child(6),tr.flag:nth-child(6){{border-top:3px solid #718b9b}}footer{{margin-top:20px;color:#475f6a}}
@media print{{main{{padding:0}}body,header{{background:white;color:black}}header p,small{{color:#152c39}}
table{{font-size:9px}}th,td{{padding:5px 3px}}.scroll{{overflow:visible}}tr{{break-inside:avoid}}}}
</style></head><body><main><header><small>G1 eye check · {escape(source)}</small>
<h1>{escape(title)}</h1><p>{escape(advice)}</p></header>
{body_html}<footer>Anchored preview · Scripted conditions measure software behavior.
Wearer reliability and walking safety require separate checks.</footer></main></body></html>"""
