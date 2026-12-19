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
    if not isinstance(study, dict) or not (
        study.get("phase") == "complete" or (study.get("phase") == "interrupted" and "follow_up" in study)
    ):  # A stopped repeat can preserve an already complete ten-cue result.
        raise ValueError("Finish all ten cues in study preview. If interrupted, toggle FACE off and on.")
    rows = study.get("results")  # Ignore any unrelated metadata.
    if not isinstance(rows, list) or len(rows) != 10 or not all(isinstance(row, dict) for row in rows):
        raise ValueError("Expected ten completed trial summaries.")
    for start in (0, 5):  # A high score is meaningless if one gesture is absent.
        if Counter(row["prompt"] for row in rows[start : start + 5]) != Counter(_CUES.keys()):
            raise ValueError("Each block must cover all five cues once.")
    if "follow_up" in study:  # An interrupted run qualifies only if a real repeat plan was interrupted.
        _validate_follow_up(study)  # Reconstruct the plan from the original ten before accepting any counts.
    return _display_rows(rows)  # Keep the ten-cue denominator independent of the number of repeats.


def _display_rows(rows: list[dict]) -> list[tuple[str, ...]]:
    """Apply the same observation and verdict checks to scheduled trials and selected repeats."""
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
    if study["phase"] == "interrupted":  # Only the first ten trials have a final result.
        return "The follow-up stopped early. Stay in preview and restart FACE for a new comparison."
    if study.get("follow_up", {}).get("unexpected"):  # Keep a late directional error visible in the headline.
        return "An unexpected action occurred during the follow-up. Stay in preview and check the flagged direction."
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


def _check_paired_trial(row: dict) -> None:
    """Require complete observations before using an action or verdict to select or score a repeat."""
    if not _ORIGINAL.issubset(row) or type(row.get("released")) is not bool:
        raise ValueError("Follow-up requires both previews and a recorded release.")  # No implicit successful release.
    if row.get("withheld") not in (None, "turn_left", "turn_right"):  # Never accept an arbitrary blocked command.
        raise ValueError("Invalid withheld turn in follow-up.")
    if "expected" in row and row["expected"] != _TARGETS.get(row["prompt"]):  # Labels cannot redefine the task.
        raise ValueError("Inconsistent follow-up target.")
    _response(row, "original_")  # Verify the ordinary controller's commands and times without grading it.
    _, _, hold, onset = _response(row, "")  # Only the displayed preview has a matched verdict.
    verdict = row["verdict"]  # The shared display validator checks the error and matched flags separately.
    if verdict == "unexpected":  # An unexpected action takes precedence over timing and release.
        return
    if row["prompt"] in _TARGETS:  # Misses and brief responses are meaningful only for requested actions.
        if onset is None:  # No onset must also imply a zero hold.
            if verdict != "missed":
                raise ValueError("Missing response in follow-up.")
            return
        if verdict == "brief" and hold <= 250:  # A hold just under the boundary may round to 250 ms.
            return
        if hold < 250:  # A short action cannot count as matched or as an otherwise successful release.
            raise ValueError("Inconsistent follow-up hold.")
    elif (row["prompt"], verdict) in (("blink", "blink_unverified"), ("rest", "rest_disturbed")):
        return  # A failed quiet control has its own label independent of release.
    if verdict != ("matched" if row["released"] else "release"):  # Protect both sources and repeat outcomes.
        raise ValueError("Inconsistent follow-up release.")


def _validate_follow_up(study: dict) -> None:
    """Verify the shuffled selection against the same rule used by the running exercise."""
    from gesture_lab.runtime.eye_follow_up import select_follow_up  # Older reports need no selection logic.

    follow = study["follow_up"]  # Never infer a plan from the presence of unsuccessful cues.
    if study.get("verify_turns") is not True or not isinstance(follow, dict):
        raise ValueError("Follow-up requires a verified study.")  # Exclude other controller settings.
    planned = _integer(follow.get("planned"))  # Reject flags and fractional counts as well as missing fields.
    repeats = follow.get("results")  # Keep the selected trial list separate from the original ten.
    if (
        not isinstance(repeats, list)  # An absent block differs from an intentionally empty selection.
        or not len(repeats) <= planned <= 3  # Only three distinct positive gestures can qualify.
        or not all(isinstance(r, dict) for r in repeats)  # Never interpret a primitive as an observed trial.
    ):
        raise ValueError("Invalid follow-up rows.")  # Bound inspection before reading any trial content.
    if (study["phase"] == "interrupted") != (len(repeats) < planned):  # Require actual unfinished work.
        raise ValueError("Follow-up completion does not match the study phase.")
    first = study["results"]  # The two five-cue blocks were checked before this call.
    try:
        for row in (*first, *repeats):  # A boolean, partial row or invalid command cannot establish a repeat.
            _check_paired_trial(row)  # Validate both action streams and the displayed grade.
        _display_rows(repeats)  # Apply coverage and verdict consistency checks even to a partial run.
        remaining = Counter(select_follow_up(first))  # Compare multisets because order is deliberately shuffled.
    except (KeyError, TypeError):  # Do not expose input keys or malformed values through exception text.
        raise ValueError("Incomplete follow-up trial.") from None
    if planned != sum(remaining.values()):  # A dropped retry cannot improve the apparent result.
        raise ValueError("Follow-up count differs from the selected plan.")
    matches = Counter()  # Recompute matched trials by role, independent of order.
    for row in repeats:
        source = _integer(row.get("source"))  # Match one original trial number, never a cue label alone.
        role = row.get("role")  # Do not use a free-form label in the report.
        if role not in ("retry", "control") or remaining[source, role] < 1:
            raise ValueError("Unexpected or duplicate follow-up selection.")  # Also rejects out-of-range indices.
        if row["prompt"] != first[source - 1]["prompt"]:  # Source numbers are one-based.
            raise ValueError("Follow-up cue differs from its source.")
        remaining[source, role] -= 1  # Only interrupted runs may leave planned entries unobserved.
        matches[role] += row["matched"]  # The shared validator requires a literal boolean.
    wrong = sum(row["unexpected"] is not None for row in repeats)  # Include late errors after a correct start.
    for key, value in (("recovered", matches["retry"]), ("retained", matches["control"]), ("unexpected", wrong)):
        if _integer(follow.get(key)) != value:  # Reconcile all counts even when no cue qualified.
            raise ValueError("Follow-up totals disagree with the observed trials.")


def _follow_up(study: dict, first: list[tuple[str, ...]], console: list[str]) -> str:
    """Show selected repeats and their source outcomes without changing the primary score."""
    if "follow_up" not in study:  # Preserve all legacy exports.
        return ""
    follow = study["follow_up"]  # Already validated against the original selection and observed trial counts.
    planned, rows = follow["planned"], follow["results"]  # The plan can be empty after a clean exercise.
    title = "Selected follow-up"  # Keep the optional result outside the ten-cue score.
    if not planned:  # An empty plan has no denominator or separate score.
        note = "No cue qualified for a retry. The ten-cue score stands on its own."
        console.extend((title, note))  # Avoid displaying an artificial zero percent.
        return f"<h2>{title}</h2><p>{note}</p>"
    if study["phase"] == "interrupted":  # Report only actual observations from the incomplete plan.
        details = [f"Follow-up interrupted after {len(rows)} of {planned} repeats."]  # No final recovery estimate.
    else:
        retries = sum(row["role"] == "retry" for row in rows)  # Conditional denominator of selected failures.
        controls = len(rows) - retries  # A prior success may be unavailable for comparison.
        details = [f"Retries matched {follow['recovered']}/{retries}."]  # Never pool retries and controls.
        details.append(f"Controls matched {follow['retained']}/{controls}." if controls else "No control qualified.")
    if rows:  # Partial studies may have stopped before a single repeat finished.
        details.append(f"Unexpected actions affected {follow['unexpected']} of {len(rows)} completed repeats.")
    summary = " ".join(details)  # Share the same counts with both export surfaces.
    note = (
        "A retry tests a gesture that was missed or held too briefly. A control checks one that matched twice. "
        "These selected results leave the ten-cue score unchanged. Source gives the earlier trial number. "
        "Only the displayed preview receives a grade. Reference errors come from the hidden original preview."
    )
    console.extend((title, summary, note))  # Explain why the two groups differ.
    page = f"<h2>{title}</h2><p><strong>{escape(summary)}</strong></p><p>{note}</p>"
    if not rows:  # The operator may have stopped before the first complete repeat.
        return page
    headings = (
        "Source",  # The original trial number from the first table.
        "Type",  # Retry or previously stable control.
        "Cue",  # The same gesture at both time points.
        "Earlier outcome",  # Make the initial miss or stable match visible.
        "Repeat outcome",  # Preserve both withheld and unexpected turns.
        "First action",  # Distinguish a correct start from a later error.
        "Hold ms",  # Longest continuous requested action during this repeat.
        "Reference error",  # A separate decision from the ordinary, hidden preview.
    )
    console.append(" | ".join(headings))  # Follow the displayed order of the repeat trials.
    header = "".join(f'<th scope="col">{escape(label)}</th>' for label in headings)  # Fixed columns only.
    body = []  # Keep the same rows in both outputs.
    for row, shown in zip(rows, _display_rows(rows), strict=True):  # Reuse validated outcome and action labels.
        source = row["source"]  # An integer already matched against the reconstructed plan.
        role = "Retry" if row["role"] == "retry" else "Control"  # No untrusted role text.
        reference = _ACTIONS[row["original_unexpected"]]  # Keep any hidden error separate from the grade.
        cells = (role, shown[1], first[source - 1][3], shown[3], shown[2], shown[5], reference)  # Include late errors.
        console.append(" | ".join((str(source), *cells)))  # The caller converts non-ASCII label punctuation.
        values = "".join(f"<td>{escape(cell)}</td>" for cell in cells)  # Exclude all other metadata.
        style = "" if row["matched"] else ' class="flag"'  # Also name the failure explicitly in text.
        body.append(f'<tr{style}><th scope="row">{source}</th>{values}</tr>')  # Associate the source and repeat.
    table = f'<table><thead><tr>{header}</tr></thead><tbody>{"".join(body)}</tbody></table>'  # One compact table.
    return page + f'<div class="scroll">{table}</div>'  # Retain horizontal access on narrow screens.


def render(study: dict, source: str, demo: dict | None = None) -> tuple[str, str]:
    """Produce an accessible terminal summary and a self-contained, printable HTML report."""
    rows = rows_for_display(study)  # Isolate all input field handling before rendering.
    matched = sum(row["matched"] for row in study["results"])  # Derive totals from the displayed trials.
    wrong = sum(row["unexpected"] is not None for row in study["results"])  # Count affected trials only once.
    title = f"{matched}/10 matched · {wrong} unexpected"  # Distinguish misses from wrong actions.
    if study["phase"] == "interrupted":  # Never label the entire exercise complete after a stopped repeat.
        title = f"Follow-up interrupted · First ten cues · {title}"  # Preserve the completed original result.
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
    repeat = _follow_up(study, rows, console)  # Keep the conditional result separate from the original ten.
    timing = _packet_timing(study, console)  # Only sessions with regional timing evidence add this section.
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
{paired}{repeat}{timing}
<h2>How often was gaze unavailable?</h2>
<p>Rest lost and Cue lost count absent gaze rays per fresh eye sample.
Δ pp is the change in that fraction in percentage points. A positive value means more missing rays during the cue.
An absent ray can coexist with a correct expression. A frequent gate can be part of normal confirmation.</p>
{experiment}"""
    text = "\n".join(console).replace("Δ", "Delta").replace("·", "-").replace("—", "-")  # Windows pipes.
    return text, report_page(title, source, advice, body_html)  # The caller decides whether to save a local file.


def report_page(title: str, source: str, advice: str, body_html: str, *, footer: str | None = None) -> str:
    """Wrap markup produced by the study renderers in a shared, self-contained printable document."""
    if footer is None:  # The original studies are always anchored. A warehouse report supplies its own context.
        footer = (
            "Anchored preview · Scripted conditions measure software behavior.\n"
            "Wearer reliability and walking safety require separate checks."
        )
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
{body_html}<footer>{escape(footer)}</footer></main></body></html>"""


def _packet_timing(study: dict, console: list[str]) -> str:
    """Show how the local polling loop observed upper-face and whole-face refreshes."""
    if "packet_timing" not in study:  # Earlier summaries do not establish packet ordering.
        return ""  # Preserve their exact terminal and page layout.
    timing = study["packet_timing"]  # Read only the documented aggregate fields.
    if not isinstance(timing, dict) or "max_delay_ms" not in timing:
        raise ValueError("Incomplete packet timing summary.")  # Never echo unexpected input.
    full = _integer(timing.get("full"))  # Count newly observed complete faces.
    together = _integer(timing.get("together"))  # Both counters advanced on one poll.
    delayed = _integer(timing.get("delayed"))  # The eye pair was observed on an earlier poll.
    unknown = _integer(timing.get("unknown"))  # Keep unavailable timing separate from same-poll evidence.
    upper = _integer(timing.get("upper_only"))  # Eye-only coverage never enters the full-face total.
    if full != together + delayed + unknown:  # Require disjoint coverage of all new complete faces.
        raise ValueError("Packet timing counts disagree with the full-face total.")
    maximum = timing["max_delay_ms"]  # A real sub-millisecond interval may round to zero.
    if delayed:
        interval = f"Longest observed gap was {_integer(maximum)} ms."  # Validate the reported peak.
    elif maximum is not None:  # Zero is a measured duration, so it also requires a delayed observation.
        raise ValueError("A packet timing maximum requires a later full-face observation.")
    else:
        interval = "No gap was measured."  # Never turn missing evidence into a zero-duration reading.
    title = "When did the full face update?"  # Keep this separate from cue scores and gaze availability.
    summary = (
        f"The study observed {full} full-face updates. Of these, {together} appeared on the same poll "
        f"as fresh eye data, {delayed} appeared on a later poll and {unknown} had unknown timing. "
        f"Eye-only updates were counted separately ({upper})."
    )
    note = f"{interval} Poll timing describes local observations. It cannot measure network latency."
    console.extend((title, summary, note))  # Terminal and page use identical counts and caveat.
    return f"<h2>{title}</h2><p>{escape(summary)}</p><p>{escape(note)}</p>"  # No raw values or scripts.
