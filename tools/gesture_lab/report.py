# SPDX-License-Identifier: Apache-2.0

"""Render an offline comparison of two eye-gesture recognizers using only scored results."""

from __future__ import annotations

from collections import Counter, defaultdict  # Count joint outcomes within each scenario.
from html import escape  # Keep metadata and test labels separate from markup.
from statistics import median  # Compare changes within pairs before aggregating.

from gesture_lab.scoring import EXPECTED_ACTIONS  # Keep the highlighted cells consistent with the actual scoring rules.

# Stable columns make accidental turns easy to compare across the two recognizers.
_ACTIONS = ("forward", "turn_left", "turn_right", "none")

# Keep every style in the document so a local result opens without network access.
_STYLE = """
/* Restrict the reading width and align numeric columns, even in the printout. */
* { box-sizing: border-box }
body { margin: 0; background: #f3f6f8; color: #142d42; font: 1rem/1.5 "Segoe UI", sans-serif;
       font-variant-numeric: tabular-nums; border-top: 5px solid #08796f }
main { margin: auto; max-width: 72rem; padding: clamp(1rem, 4vw, 3rem) }
h1, h2, p, dl, dd { margin: 0 }
h1 { font-size: clamp(1.85rem, 4vw, 2.7rem); letter-spacing: -.035em; line-height: 1.2; margin: .25rem 0 .65rem }
h2 { font-size: 1.12rem; margin-bottom: .55rem }
header > strong { color: #05645c; letter-spacing: .1em; text-transform: uppercase; font-size: .82rem }
p { color: #43596c; max-width: 100ch; margin-top: .5rem; font-size: .92rem }
.note { border-left: .2rem solid #08796f; padding-left: .7rem; margin: .85rem 0 }
.split { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 1rem }
section { min-width: 0; margin-top: 1rem; padding: 1.18rem; background: white; border: 1px solid #d7e0e7;
          border-radius: .7rem }
/* The bars share the same denominator. The counts remain visible without color or graphics. */
.bar { display: grid; grid-template-columns: 4.4rem 1fr auto; gap: .7rem; align-items: center; margin: .7rem 0 }
.track, .track span { display: block; height: .65rem; border-radius: 1rem; background: #e5edf3 }
.track span { background: #43596c }
.guard .track span { background: #08796f }
dl { display: grid; grid-template-columns: repeat(4, 1fr); gap: .65rem }
dt { color: #43596c; font-size: .87rem }
dd { font-size: 1.7rem; font-weight: 700 }
/* Keep explicit row and column names, with keyboard scrolling on narrow screens. */
.scroll { overflow: auto }
table { width: 100%; border-collapse: collapse; text-align: right; font-size: .89rem }
th, td { padding: .52rem .55rem; border-bottom: 1px solid #dee6ec }
tr > :first-child { text-align: left }
thead th { font-weight: 600; color: #43596c; background: #f3f6f8 }
tbody th, td { white-space: nowrap }
tbody tr:last-child > * { border-bottom: 0 }
.target { background: #e3f5ef; color: #065a50; font-weight: 700 }
.sr-only { position: absolute; width: 1px; height: 1px; overflow: hidden; clip-path: inset(50%) }
.loss { color: #a53119; font-weight: 700 }
.gain { color: #05645c; font-weight: 700 }
/* On compact screens stack the tables and retain a visible gap between them. */
@media (max-width: 60rem) {
  .split { grid-template-columns: minmax(0, 1fr); gap: 0 }
  section .split { gap: 1rem }
  section { padding: .85rem }
}
@media (max-width: 32rem) { dl { grid-template-columns: 1fr 1fr } }
/* Print full tables and keep each scenario row together across page boundaries. */
@media print {
  body { background: white; border: 0; font-size: 10pt }
  main { padding: 0 }
  section { margin-top: .5rem; padding: .5rem; border-radius: 0 }
  h1 { font-size: 20pt }
  h2 { font-size: 11pt; break-after: avoid }
  .split { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: .5rem; break-inside: avoid }
  .scroll { overflow: visible }
  table, p, dt { font-size: 8pt }
  th, td { padding: .22rem; overflow-wrap: anywhere }
  tbody th, td { white-space: normal }
  tr { break-inside: avoid }
}
"""


def _label(value: str) -> str:
    """Turn a case or prompt identifier into safe text in an HTML table."""
    # Treat all names as data, even when a local report contains markup.
    return escape(value.replace("_", " ").capitalize())


def _pair_counts(trials: list[dict]) -> Counter:
    """Keep gains and losses separate so equal aggregate scores cannot hide switches."""
    # Each trial supplies a pair of outcomes for exactly the same signal.
    return Counter((trial["baseline"]["correct"], trial["guarded"]["correct"]) for trial in trials)


def _bar(name: str, count: int, total: int) -> str:
    """Compare turn errors against the total number of prompted squints."""
    # Avoid presenting a missing denominator as a perfect zero-error result.
    if total == 0:
        return ""
    # Only a computed numeric value may enter the inline progress width.
    width = 100 * count / total
    # Expose counts as text and hide the redundant visual bar from screen readers.
    return f"""<div class="bar {'guard' if name == 'Guarded' else ''}">{escape(name)}
        <span class="track" aria-hidden="true"><span style="width:{width:.2f}%"></span></span>
        <strong>{count} of {total}</strong></div>"""


def _squint_note(trials: list[dict]) -> str:
    """Distinguish eliminating a turn from recovering the requested Forward command."""
    # Only a turn somewhere in the original trial can change into a missed squint.
    missed = sum(
        trial["prompt"] == "squint"
        and bool({"turn_left", "turn_right"}.intersection(trial["baseline"]["unexpected"]))
        and trial["guarded"]["outcome"] == "miss"
        for trial in trials
    )
    # A trial contributes at most once even if the baseline turned several times.
    units = "trial" if missed == 1 else "trials"  # Keep the wording correct even in a single block.
    return f"Each trial counts once. The guard prevented a turn but missed Forward in {missed} {units}."


def _timing(summary: dict, metric: str) -> str:
    """Show median and tail delay without converting missing measurements to zero."""
    # Read the two statistics in the order shown in the table explanation.
    times = (summary[f"{metric}_median_ms"], summary[f"{metric}_p95_ms"])
    # A genuine immediate release displays as 0 ms. Missing data uses a dash.
    return " / ".join("—" if value is None else f"{value:.1f}" for value in times)


def _paired_timing(trials: list[dict]) -> str:
    """Avoid confounding a timing change with a change in which trials passed."""
    differences = []  # Retain activation and release delays for the same set of pairs.
    for trial in trials:  # A failed gesture or a quiet cue has no comparable movement time.
        baseline, guarded = trial["baseline"], trial["guarded"]
        if not (baseline["correct"] and guarded["correct"] and baseline["expected"] != "none"):
            continue  # Require two successful movement scores before subtracting.
        onset = guarded["latency_ms"] - baseline["latency_ms"]  # Positive means a later activation.
        release = guarded["release_ms"] - baseline["release_ms"]  # Positive means a later release.
        differences.append((onset, release))  # Keep the denominator explicit for both medians.
    if not differences:  # Zero milliseconds and an unavailable estimate have different interpretations.
        return "No movement trial was correct in both modes, so paired timing is unavailable."
    activations, releases = zip(*differences)  # Compute each median after differencing within each pair.
    units = "pair" if len(differences) == 1 else "pairs"  # A single shared hit can still be compared.
    changes = (median(activations), median(releases))  # Report zero without a misleading positive sign.
    onset_text, release_text = (f"{value:+.1f}" if round(value, 1) else "0.0" for value in changes)
    return (
        f"For {len(differences)} correct movement {units}, the median change from baseline was "
        f"<b>{onset_text} ms</b> for activation and <b>{release_text} ms</b> for release. "
        "Positive values mean a longer delay."
    )


def _metrics(name: str, summary: dict) -> str:
    """Build one row of recognition, coverage and timing metrics."""
    # Use all prompted trials, including failures to arm or receive fresh input.
    correct = f'{int(summary["correct"])} ({summary["accuracy"]:.1%})' if summary["trials"] else "—"
    # Do not imply a zero count when only the basic recognition metrics were supplied.
    optional = ("unarmed", "blink_false_starts", "rest_false_starts")
    counts = "".join(f"<td>{int(summary[key]) if key in summary else '—'}</td>" for key in optional)
    # Keep the gap count independent of the score's single outcome category.
    return f"""<tr><th scope="row">{escape(name)}</th><td>{correct}</td>
        <td>{int(summary["outcomes"].get("miss", 0))}</td><td>{int(summary["invalid"])}</td>{counts}
        <td>{_timing(summary, "latency")}</td><td>{_timing(summary, "release")}</td></tr>"""


def _hold_metrics(name: str, summary: dict) -> str:
    """Keep the end-of-cue count separate from duration on successful movement trials."""
    eligible = summary.get("hold_eligible")  # Use armed, covered movement cues, including misses.
    held = summary.get("held_at_release")  # The final prompt tick records the state before release.
    active = f"{int(held)} of {int(eligible)}" if eligible and held is not None else "—"  # Keep a measured zero.
    continuity = summary.get("continuity_median")  # Older runs may omit the entire measurement.
    duration = "—" if continuity is None else f"{float(continuity):.1%}"  # Show the fraction as a percentage.
    return f'<tr><th scope="row">{escape(name)}</th><td>{active}</td><td>{duration}</td></tr>'  # One row per mode.


def _matrix(name: str, summary: dict) -> str:
    """Compare the first command during each prompt with its intended action."""
    # Fill absent categories with zero so matrix columns always line up.
    rows = []
    for cue, expected in EXPECTED_ACTIONS.items():
        # No command is the expected response to both blink and rest.
        counts = summary["confusion"].get(cue, {})
        # Indicate expected responses both visually and in the accessible text.
        cells = []
        for action in _ACTIONS:  # Read the same columns for every cue.
            count = int(counts.get(action, 0))  # Preserve zeros for actions the recognizer never emits.
            if action == expected:  # Screen readers may skip emphasis and color changes.
                cells.append(f'<td class="target">{count}<span class="sr-only"> expected</span></td>')
            else:  # A nonzero count in any other column deserves investigation.
                cells.append(f"<td>{count}</td>")
        # A row header identifies the cue for each observed response.
        rows.append(f'<tr><th scope="row">{_label(cue)}</th>{"".join(cells)}</tr>')
    # The accessible name states both the recognizer and what each cell counts.
    return f"""<div class="scroll" tabindex="0" role="region" aria-label="{escape(name)} responses">
        <table aria-label="{escape(name)} first command during prompt"><thead><tr>
        <th scope="col">{escape(name)} cue</th><th scope="col">Forward</th><th scope="col">Left</th>
        <th scope="col">Right</th><th scope="col">None</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>"""


def _scenarios(trials: list[dict]) -> str:
    """Group paired decisions by case and prompt without revealing any sensor values."""
    # A capture session can use the same case name across multiple cues.
    groups = defaultdict(list)
    for trial in trials:  # Preserve each trial as an intact pair.
        groups[trial["case"], trial["prompt"]].append(trial)  # Group repeats under one row.
    # Sort by label so the table order is independent of the randomized cue order.
    rows = []
    for (case, prompt), group in sorted(groups.items()):
        # Compare correctness on each pair before aggregating the counts.
        pairs = _pair_counts(group)
        # Baseline-only successes are losses for the guarded recognizer.
        gains, losses = pairs[False, True], pairs[True, False]
        # Each recognizer's total also includes trials both handled correctly.
        common = pairs[True, True]
        # A veto can exchange a wrong turn for a miss without changing correctness.
        vetoes = sum(int(t["vetoes"]) for t in group) if all("vetoes" in t for t in group) else "—"
        failures = Counter()  # Include only named observations during failed baseline cues.
        for trial in group:
            if not trial["baseline"]["correct"]:  # A normal confirmation on a hit is uninformative here.
                failures.update(trial.get("cue_blockers", {}))  # Count fresh samples, never duplicate polls.
        label = _label(failures.most_common(1)[0][0]) if failures else "—"  # A label alone cannot explain intent.
        holds = [t["baseline"].get("continuity") for t in group if t["baseline"]["correct"]]  # Successful cues.
        values = [value for value in holds if value is not None]  # Ignore blink and rest cues.
        continuity = f"{median(values):.1%}" if values else "—"  # Show even a brief successful activation.
        # Highlight only nonzero changes to draw attention to tradeoffs.
        rows.append(f"""<tr><th scope="row">{_label(case)}</th><td>{_label(prompt)}</td><td>{len(group)}</td>
            <td>{common + losses}</td><td>{common + gains}</td><td class="{'gain' if gains else ''}">{gains}</td>
            <td class="{'loss' if losses else ''}">{losses}</td><td>{vetoes}</td>
            <td>{continuity}</td><td>{label}</td></tr>""")
    # The caller supplies the shared header, even for an empty set.
    return "".join(rows)


def render_report(report: dict) -> str:
    """Return a self-contained HTML comparison for a scored gesture lab run.

    Args:
        report: Run parameters, paired trial scores and both recognizer summaries.

    Returns:
        HTML text ready to save as UTF-8. No trial samples or profiles are embedded.
    """
    # Label the source before interpreting cues or timing as experimental evidence.
    synthetic = report["source"] == "synthetic"
    # A synthetic fixture tests a hypothesis. A live cue is still an intended label.
    note = (
        "Generated signals test specific failure cases. Wearer accuracy requires separate trials."
        if synthetic
        else "OSC cues label the requested gesture. Actual intent is unverified and latency includes reaction time."
    )
    # Derived performance data can remain personal after discarding raw OSC readings.
    privacy = "" if synthetic else " Treat OSC cue results and derived timings as personal data."
    # Keep the duration check independent of how well the synthetic signals happened to score.
    duration_note = {
        "unknown": "Saved profile has no usable continuous squint duration. Recheck in full preview calibration.",
        "short": "The recorded squint interval falls short of the required hold. Recheck in full preview calibration.",
        "sufficient": "The saved squint interval meets the timer. Verify the headset fit again before use.",
    }.get(
        report.get("squint_hold_evidence"), ""
    )  # No historical claim for the starter profile.
    # Use only named metadata and scored results, never the contents of a saved profile.
    baseline, guarded = report["baseline"], report["guarded"]
    trials = report["trials"]  # Both summaries use these same trials.
    # Warn about the deliberate duplicate input when both scenarios are present.
    cases = {trial["case"] for trial in trials}
    ambiguity = ""  # Live sessions never receive synthetic labels.
    if synthetic and {"squint_closure_spike", "matched_right_wink"} <= cases:
        ambiguity = (
            "<p>Squint closure spike and Matched right wink use identical samples with different cues. "
            "A recognizer using only these signals cannot get both right.</p>"
        )
    # Determine the denominator from prompts, including unrecognized squints.
    squints = sum(t["prompt"] == "squint" for t in trials)
    # Preserve the four possible joint outcomes instead of reporting only net change.
    pairs = _pair_counts(trials)
    # Document the source, comparison and interpretation next to the results.
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>G1 gesture lab · Squint and wink recognition</title><style>{_STYLE}</style></head>
<body><main>
<!-- Run provenance distinguishes a generated stress test from a prompted wearer session. -->
<header><strong>G1 gesture lab &nbsp; / &nbsp; {'Synthetic input' if synthetic else 'Live OSC input'}</strong>
<h1>Squint and wink recognition</h1>
<b>{len(trials)} paired trials</b> · {escape(report["profile"])} profile · {int(report["hz"])} Hz target ·
{int(report["repeats"])} repeats · seed {int(report["seed"])}
<p>{note} Both modes used the same preview. Neither controlled the robot. {duration_note}</p></header>
<!-- Expose wrong turns and both directions of the accuracy tradeoff. -->
<div class="split"><section><h2>Squints that triggered a turn</h2>
{_bar("Baseline", int(baseline["squint_turns"]), squints)}
{_bar("Guarded", int(guarded["squint_turns"]), squints)}
<p>{_squint_note(trials) if squints else 'No squint cues.'}</p>
</section>
<section><h2>How the guard changed the result</h2>
<dl><div><dt>Gained</dt><dd class="gain">{pairs[False, True]}</dd></div>
<div><dt>Lost</dt><dd class="loss">{pairs[True, False]}</dd></div>
<div><dt>Both correct</dt><dd>{pairs[True, True]}</dd></div>
<div><dt>Both failed</dt><dd>{pairs[False, False]}</dd></div></dl>
<p>Gained means only the guard was correct. Lost means only the baseline was correct.</p></section></div>
<!-- Give response times context so fewer activations cannot look like faster releases. -->
<section><h2>Recognition and timing</h2>
<div class="scroll" tabindex="0" role="region" aria-label="Metric comparison"><table><thead><tr>
<th scope="col">Mode</th><th scope="col">Correct</th><th scope="col">Misses</th><th scope="col">Coverage gaps</th>
<th scope="col">Unarmed</th><th scope="col">Blink triggers</th><th scope="col">Rest triggers</th>
<th scope="col">Activation (ms)</th><th scope="col">Release (ms)</th></tr></thead>
<tbody>{_metrics("Baseline", baseline)}{_metrics("Guarded", guarded)}</tbody></table></div>
<p>Accuracy includes every trial. Coverage gaps and failures to arm can overlap other errors.
Blink and rest triggers count trials with any action. Times show the median / 95th percentile for correct movements.
Activation begins at the cue, release at the start of the release window. A dash means no measurement.</p>
<p class="note">{_paired_timing(trials)}</p></section>
<!-- Separate the final command sample from time spent holding the expected command. -->
<section><h2>Hold continuity in preview</h2>
<div class="split"><div>
<div class="scroll" tabindex="0" role="region" aria-label="Hold continuity"><table><thead><tr>
<th scope="col">Mode</th><th scope="col">Active at cue end</th><th scope="col">Median continuity</th></tr></thead>
<tbody>{_hold_metrics("Baseline", baseline)}{_hold_metrics("Guarded", guarded)}</tbody></table></div>
<p>Accuracy can credit a brief correct activation when all other checks pass. These measures describe preview
recognition only. The experiment does not measure physical braking.</p></div>
<div><p><b>Active at cue end</b> counts armed movement trials with tracking coverage where the final cue sample
had the expected command, even after an earlier error.</p>
<p><b>Median continuity</b> uses correct movement trials only. For each trial, it measures the share of time
the expected command was active from its first activation to the first release poll.</p></div></div></section>
<!-- Distinguish the first in-prompt action from correctness over the entire trial. -->
<section><h2>First command during each cue</h2>
<div class="split">{_matrix("Baseline", baseline)}{_matrix("Guarded", guarded)}</div>
<p>Bold cells mark the expected response. A correct first response can still fail the trial if another action
follows, tracking drops or the command persists after release.</p></section>
<!-- Separate scenarios so a drop on one kind of wink cannot hide behind gains on squints. -->
<section><h2>Results by scenario</h2>
<p>When both lids tighten during confirmation, a new turn requires closure at or above the wink start threshold
on at least two fresh samples and more than half of all fresh samples. At least one must qualify in the
second half of the interval. A veto blocks commands until a new neutral interval.
The guard never substitutes Forward.</p>
<p>Vetoes count blocked turn starts. One trial can contain several.</p>{ambiguity}
<p>Continuity is the baseline median on successful movement trials in each row.
The last column shows the most frequent FACE blocker on fresh samples during failed baseline cues.
A label can describe an intermediate state. See trials.csv for all counts.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Scenario results"><table><thead><tr>
<th scope="col">Scenario</th><th scope="col">Cue</th><th scope="col">Trials</th>
<th scope="col">Baseline correct</th><th scope="col">Guarded correct</th>
<th scope="col">Gained</th><th scope="col">Lost</th><th scope="col">Vetoes</th>
<th scope="col">Continuity</th><th scope="col">Blocker on failures</th></tr></thead>
<tbody>{_scenarios(trials)}</tbody></table></div></section>
<!-- Excluding inputs does not anonymize individual performance statistics. -->
<footer><p>This report omits raw eye samples, profile thresholds and file paths.{privacy}</p></footer>
</main></body></html>"""
