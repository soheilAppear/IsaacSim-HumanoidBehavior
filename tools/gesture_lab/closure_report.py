# SPDX-License-Identifier: Apache-2.0

"""Present first preview responses as exact runs of sampled closure values, without external assets."""

from __future__ import annotations

from html import escape  # Treat all scenario descriptions and displayed intervals as literal text.
from itertools import groupby  # Preserve separate runs when an action disappears and later returns.

from gesture_lab.study_report import report_page  # Share the study's offline, printable document and network policy.

_ACTIONS = {  # Each band carries a letter as well as color so the legend works in grayscale.
    "forward": ("Forward", "#00695c"),  # The only accepted translation in the exercise.
    "turn_left": ("Left", "#21549a"),  # Identify each turning direction independently.
    "turn_right": ("Right", "#6c419b"),  # Keep the opposite direction distinct from Forward.
    "silent": ("Silent", "#526776"),  # No observed command.
    "withheld": ("Withheld", "#9a440c"),  # The verification rule declined a disputed turn.
    "unarmed": ("Unarmed", "#695b13"),  # No ready baseline.
    "conflict": ("Conflict", "#9e2244"),  # An invalid trial cannot be interpreted as one stable command.
}
_METHODS = (("original", "Original"), ("verified", "Verified"))  # Keep the order consistent across formats.


def _band(values: list[str], y: int) -> tuple[str, str]:
    """Derive the geometry and the accessible text from the same inclusive sample intervals."""
    if len(values) != 61:  # Missing cells would silently shift every subsequent boundary.
        raise ValueError("Closure bands require 61 samples from 0.00 through 0.60.")
    marks, intervals = [], []  # Store only chart elements and their text equivalents.
    start = 0  # Index zero is the first sampled closure.
    for key, group in groupby(values):  # Join adjacent identical results only.
        end = start + sum(1 for _ in group) - 1  # Keep the upper sample inclusive.
        name, color = _ACTIONS[key]  # Use only fixed, trusted labels and colors in the SVG.
        span = f"{start / 100:.2f}"  # A singleton is a single measured value.
        if end != start:  # A wider band lists its first and last included sample.
            span += f"–{end / 100:.2f}"  # Indicate discrete bounds without rounding to the nearest tick.
        text = f"{span} {name}"  # The hover title and the fallback show identical evidence.
        intervals.append(text)  # Repeat names for disjoint intervals.
        x, width = 120 + 14 * start, 14 * (end - start + 1)  # Each sampled hundredth occupies one whole cell.
        label = name if width >= 11 * len(name) + 10 else name[0]  # Narrow bands still have a legend key.
        if width >= 11 * len(text) + 10:  # Keep exact endpoints in view whenever there is room.
            label = text  # Use the same interval in the plot, accessible summary and hover title.
        size = 11 if width == 14 else 17  # Fit even the widest initial inside a single sampled cell.
        marks.append(  # Paint each band once and leave the exact range available on hover.
            f'<g><title>{text}</title><rect x="{x}" y="{y}" width="{width}" height="27" fill="{color}"/>'
            f'<text x="{x + width // 2}" y="{y + 19}" text-anchor="middle" fill="white" '
            f'font-size="{size}">{label}</text></g>'
        )
        start = end + 1  # Never skip the sample bordering the next interval.
    return "".join(marks), " · ".join(intervals)  # Preserve left-to-right order in both formats.


def _pair(row: dict, console: list[str]) -> str:
    """Show one varied input on a shared axis with the fixed example aligned to the center of its cell."""
    label, description = row["label"], row["description"]  # Keep the tested gesture and held inputs together.
    reference = row["reference"]  # An integer number of hundredths identifies the scripted example.
    if type(reference) is not int or not 0 <= reference <= 60:  # Refuse a marker outside the tested domain.
        raise ValueError("The reference closure must be an integer from 0 through 60.")
    marker = 127 + 14 * reference  # Center the marker on a tested value, including either endpoint.
    console.append(f"\n{label} | Reference {reference / 100:.2f} | {description}")  # Introduce both ranges once.
    marks, details = [], []  # Use one small comparison per condition to keep print breaks between pairs.
    for i in range(0, 61, 10):  # Label seven sample centers from 0.00 to 0.60.
        x = 127 + 14 * i  # The boundary cells extend seven units past the endpoint tick marks.
        marks.append(f'<text x="{x}" y="21" text-anchor="middle">{i / 100:.2f}</text>')  # Match both bands.
    for index, (key, name) in enumerate(_METHODS):  # Keep Original above Verified.
        y = 37 + 35 * index  # Leave space for a guide between the two bands.
        band, ranges = _band(row[key], y)  # Read the measured sequence without editing it.
        marks.append(f'<text x="14" y="{y + 19}">{name}</text>{band}')  # Tie the method label to its strip.
        details.append(f"<p><strong>{name}</strong> {escape(ranges)}</p>")  # Expose even one-sample intervals.
        console.append(f"  {name:<8} {ranges}")  # Preserve boundaries in terminal-only use.
    # Point to one cell from both ends and through the gap, leaving its response label unobscured.
    guide = f"M{marker} 37l-7 -11h14z M{marker} 99l-7 11h14z M{marker - 1} 64h2v8h-2z"
    return f"""<section style="break-inside:avoid;margin:1.2em 0">
    <h3 style="margin:0">{escape(label)}</h3>
    <p style="margin:0 0 .4em">{escape(description)} <strong>Reference {reference / 100:.2f}</strong></p>
    <div class="scroll" tabindex="0" role="region" aria-label="{escape(label)} closure chart">
    <svg viewBox="0 0 1000 115" role="img" fill="#142f40" font-size="17" font-weight="650"
    style="display:block;width:100%;min-width:640px;background:white"
    aria-label="Original and verified responses. Exact intervals follow this chart.">
    {''.join(marks)}<path d="{guide}"/></svg></div>
    <details><summary style="cursor:pointer">Exact intervals for {escape(label)}</summary>
    {''.join(details)}</details></section>"""


def render_map(result: dict, evidence: str) -> tuple[str, str]:
    """Return ASCII terminal output and a standalone HTML chart without local paths or source recordings."""
    profile = "starter" if evidence == "starter" else "saved profile"  # Restrict profile information to a category.
    source = f"Synthetic closure map · {profile}"  # Distinguish the replay from a headset measurement.
    title = "When does eye closure change the preview?"  # Explain the question above the six comparisons.
    advice = "Keep this report private. Response boundaries can reveal settings. "  # Include both output formats.
    advice += "These synthetic samples give no probabilities or recommended thresholds."
    if evidence in ("unknown", "short"):  # Old or brief holds cannot demonstrate sustained recognition.
        advice += " Recheck full eye calibration before interpreting these results."
    protocol = "60 Hz · 0.5 s relaxed · 1 s effort · 0.5 s relaxed"  # Keep exposure time explicit.
    scale = "Vary one channel from 0.00 to 0.60 in steps of 0.01. Ranges include both endpoints."
    guide = "The reference is a scripted example. Each band shows the first preview response."
    states = (  # Distinguish a deliberate veto from quiet input or an inconclusive trial.
        "Silent means no command. Withheld means the time check blocked a turn. Unarmed means no ready baseline. "
        "Conflict flags multiple directions, early or late onset, an action stuck on release or inadequate coverage."
    )
    console = [source, advice, protocol, scale, guide, states]  # Keep interpretation alongside the terminal ranges.
    pairs = "".join(_pair(row, console) for row in result["rows"])  # Respect the supplied condition order.
    legend = "".join(  # Give every abbreviated band a visible name independent of color.
        f'<span style="white-space:nowrap"><b style="background:{color};color:white;padding:2px 6px;'
        f'border-radius:4px">{name[0]}</b> {name}</span>'
        for name, color in _ACTIONS.values()
    )
    body = f"""<h2>Original and verified responses</h2>
    <p><strong>{protocol}</strong><br>{scale} {guide} Triangles mark that example on each pair.</p>
    <div style="display:flex;flex-wrap:wrap;gap:.45em 1em;margin-bottom:.6em">{legend}</div>
    <p>{states}</p>{pairs}
    <p>Compare the two bands at the same closure. A withheld turn also loses an intentional wink
    with identical signals. Values between samples and other combinations of inputs remain untested.</p>"""
    text = "\n".join(console).replace(" · ", " | ").replace("–", "-")  # Use portable range punctuation.
    return text.encode("ascii", "replace").decode(), report_page(title, source, advice, body)  # Leave saving to CLI.
