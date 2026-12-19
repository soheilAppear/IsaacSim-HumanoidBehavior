# SPDX-License-Identifier: Apache-2.0

"""Render the advisory retry experiment as a standalone, printable HTML report."""

from __future__ import annotations

from collections import Counter, defaultdict  # Group observed outcomes without assuming a trial order.
from html import escape  # Keep run metadata separate from HTML.
from statistics import median  # Estimate typical delay only among successful retries.

from gesture_lab.report import _STYLE, _label  # Share the lab's responsive layout and escaped table labels.


def _counts(trials: list[dict]) -> tuple[int, int, int, int, int]:
    """Count requests, opportunities and outcomes without treating a zero timestamp as missing."""
    requests = [t for t in trials if t["request_ms"] is not None]  # Only explicit requests can lead to recovery.
    ready = sum(t["ready_ms"] is not None for t in requests)  # A fresh neutral interval opened a retry window.
    recovered = sum(t["result"] == "recovered" for t in requests)  # Respect the complete trial verdict.
    unsafe = sum(t["result"] == "unsafe_first" for t in trials)  # These errors can precede any request.
    wrong = sum(t["result"] == "wrong_retry" for t in requests)  # A quick wrong response is still a failure.
    return len(requests), ready, recovered, unsafe, wrong  # Retain separate initial and retry error counts.


def _latency(recovered: list[dict], start: str | None = None) -> str:
    """Measure delays from the first cue or a later event on the same trial clock."""
    delays = []  # Never subtract medians taken across different trials.
    for trial in recovered:  # Exclude wrong retries even when an action time exists.
        origin = 0 if start is None else trial[start]  # All event times are relative to the first cue.
        if origin is not None and trial["retry_ms"] is not None:  # Preserve a real zero delay.
            delays.append(trial["retry_ms"] - origin)  # Compute the elapsed time within each pair of events.
    return f"{median(delays):,.1f} ms" if delays else "—"  # Avoid reporting zero when there is no evidence.


def _breakdown(trials: list[dict], field: str) -> str:
    """List the observed labels and their frequencies, including unusual failure paths."""
    counts = Counter(t[field] for t in trials)  # Include every member of the supplied group once.
    return " · ".join(f"{_label(k)} <b>{v}</b>" for k, v in sorted(counts.items())) or "None"  # Escape labels.


def _control(recovered: list[dict]) -> str:
    """Check how often the guard already passed on the identical full sequence."""
    values = [t.get("same_input_correct") for t in recovered]  # Compare recovered attempts only.
    if not values or None in values:  # Older reports cannot support a comparison for every recovery.
        return "The original guard comparison is unavailable."  # Do not assume success or failure.
    return (  # State the dependence between these two scores.
        f"The original guard also passed <b>{sum(values)} of {len(values)}</b> recovered trials "
        "when it scored both attempts as one long cue. This is required by the recovery rule."
    )


def _hint_comparison(trials: list[dict]) -> str:
    """Summarize each live hint condition separately, without pairing different attempts."""
    conditions = {"hints_on": "Visible hints", "hints_off": "Silent observer"}  # Fixed public labels.
    if not trials or any(t["case"] not in conditions for t in trials):  # Require a labeled live protocol.
        return ""  # Older sessions without assigned conditions cannot support this comparison.
    rows = []  # Show the same columns and units for each condition.
    for case, label in conditions.items():  # Preserve the same display order across seeds.
        group = [t for t in trials if t["case"] == case]  # Count all assigned trials, including blocked attempts.
        requests, _, recovered, unsafe, wrong = _counts(group)  # A silent request still counts.
        hits = [t for t in group if t["request_ms"] is not None and t["result"] == "recovered"]  # Exclude errors.
        rate = f"{recovered} of {requests} ({recovered / requests:.1%})" if requests else "—"  # No estimate at zero.
        rows.append(f"""<tr><th scope="row">{label}</th><td>{len(group)}</td><td>{requests}</td><td>{rate}</td>
            <td>{wrong}</td><td>{unsafe}</td><td>{_latency(hits)}</td></tr>""")  # Time from the first cue.
    # Clarify why observed differences between repeated attempts do not isolate the effect of advice.
    return f"""<section><h2>Visible hints and silent observation</h2>
<p>Each block shuffles five cues per condition. Both conditions use the same coach and deadlines.
The silent observer logs requests without displaying hints.</p>
<div class="scroll" tabindex="0" role="region" aria-label="Results by hint condition"><table><thead><tr>
<th scope="col">Condition</th><th scope="col">Trials</th><th scope="col">Requests</th>
<th scope="col">Recovered per request</th><th scope="col">Wrong retry</th><th scope="col">Wrong first</th>
<th scope="col">Median from first cue</th></tr></thead><tbody>{''.join(rows)}</tbody></table></div>
<p>Medians include recovered trials only. This exploratory comparison cannot prove that hints caused a difference.
Repeated cues, presentation order and learning can bias the results.</p></section>"""


def _scenarios(trials: list[dict]) -> str:
    """Show what the first attempt achieved and what a second attempt could recover."""
    groups = defaultdict(list)  # A live session can use one case name for several requested gestures.
    for trial in trials:  # Keep the two first responses and the retry outcome together.
        groups[trial["case"], trial["prompt"]].append(trial)
    rows = []  # Emit one row per case and cue even after several shuffled repeats.
    for (case, prompt), group in sorted(groups.items()):  # Align repetitions across the shuffled schedule.
        requested, ready, recovered, unsafe, wrong = _counts(group)  # Use the same definitions as the summary.
        baseline = sum(t["baseline"] == t["expected"] for t in group)  # Count first responses only.
        guarded = sum(t["guarded"] == t["expected"] for t in group)  # Include silence for blink and rest.
        rows.append(f"""<tr><th scope="row">{_label(case)}</th><td>{_label(prompt)}</td><td>{len(group)}</td>
            <td>{baseline}</td><td>{guarded}</td><td>{unsafe}</td><td>{requested}</td><td>{ready}</td>
            <td class="{'gain' if recovered else ''}">{recovered}</td>
            <td class="{'loss' if wrong else ''}">{wrong}</td></tr>""")  # Highlight only observed changes.
    return "".join(rows)  # The caller provides a header even for an empty run.


def render_retry_report(report: dict) -> str:
    """Return offline HTML for a retry study using derived outcomes and cue-relative timings."""
    trials = report["trials"]  # Use the entire run to detect errors before a request.
    requested = [t for t in trials if t["request_ms"] is not None]  # Restrict reasons and failures to requests.
    successes = [t for t in requested if t["result"] == "recovered"]  # Timing requires a successful retry.
    failed = [t for t in requested if t["result"] != "recovered"]  # Include missing and interrupted retries.
    count, ready, recovered, unsafe, wrong = _counts(trials)  # Show opportunities separately from successes.
    # Every request belongs in the denominator even if the wearer was never ready to try again.
    fraction = f"{recovered / count:.1%} of requests led to recovery." if count else "No retries were requested."
    repeats = int(report["repeats"])  # Keep run metadata numeric and handle single-block sessions.
    synthetic = report["source"] == "synthetic"  # State the limits of each source next to the main result.
    note = (  # Separate scripted and measured evidence.
        "These hand-crafted cases use scripted second gestures. Identical first attempts can have different "
        "second attempts. The results cannot estimate how often wearers recover."
        if synthetic  # Synthetic attempts have no participant.
        else "OSC results include reaction time. Treat cue outcomes and derived timings as personal data."
    )
    # Serve all styling inline and write only aggregate counts, never samples or profile paths.
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'">
<title>G1 gesture lab · Gesture retries</title><style>{_STYLE}
/* Pair the two delay measures and the two points at which a wrong direction can occur. */
.split dl {{ grid-template-columns: 1fr 1fr }}
.split dd {{ font-size: 1.35rem }}
</style></head><body><main>
<!-- Establish the preview boundary and distinguish cues from intent. -->
<header><strong>G1 gesture lab &nbsp; / &nbsp; {'Synthetic input' if synthetic else 'Live OSC input'}</strong>
<h1>Retrying an ambiguous gesture</h1>
<b>{len(trials)} trials</b> · {escape(report["profile"])} profile · {int(report["hz"])} Hz target ·
{repeats} {'repeat' if repeats == 1 else 'repeats'} · seed {int(report["seed"])}
<p>The coach gives advice in preview only and never moves the robot. A recognized command can match the cue
without proving that the wearer intended that direction.</p><p>{note}</p></header>
<!-- Keep a failed release in the denominator even when the retry window never opened. -->
<section><h2>Retry requests</h2>
<dl><div><dt>Requested</dt><dd>{count}</dd></div><div><dt>Ready to retry</dt><dd>{ready}</dd></div>
<div><dt>Recovered</dt><dd class="gain">{recovered}</dd></div>
<div><dt>Failed requests</dt><dd class="loss">{len(failed)}</dd></div></dl>
<p class="note"><b>{fraction}</b> Ready means fresh samples confirmed a return to neutral.
Recovery requires an ambiguous first attempt with no guarded command, a return to neutral and the expected
command before the deadline, with valid tracking and no wrong direction throughout.</p>
<p><b>Reasons for requests</b> &nbsp; {_breakdown(requested, "reason")}</p>
<p><b>Failed requests</b> &nbsp; {_breakdown(failed, "result")}</p>
<!-- An unchanged input sequence cannot establish what the wearer would do without advice. -->
<p>{_control(successes)} Replaying both attempts cannot establish that coaching caused the recovery.</p>
<p><b>Recovered trials with a wrong original command</b> &nbsp;
{sum(t.get("baseline_wrong", False) for t in successes)} of {recovered}.
Only the experimental guard can withhold a disputed turn in these scores.
The actual FACE preview still displays the original command.</p></section>
<!-- Compare visible and silent coaching only for randomized live sessions. -->
{_hint_comparison(trials) if report["source"] == "osc" else ""}
<!-- A retry can cost time or introduce a new direction error. -->
<div class="split"><section><h2>Time to recovery</h2>
<dl><div><dt>From first cue</dt><dd>{_latency(successes)}</dd></div>
<div><dt>From request</dt><dd>{_latency(successes, "request_ms")}</dd></div></dl>
<p>Medians include successful retries only. Time from request includes the return to neutral.
A dash means no measurement.</p></section>
<section><h2>Wrong direction</h2>
<dl><div><dt>Initial attempt</dt><dd class="loss">{unsafe}</dd></div>
<div><dt>During a retry</dt><dd class="loss">{wrong}</dd></div></dl>
<p>Initial errors count unsafe guarded commands across all trials. A wrong direction at any point in the retry
window fails the request, even if the first retry command matched the cue.</p></section></div>
<!-- Distinguish a late warning from both a veto and a missed first response. -->
<section><h2>What the retry count leaves out</h2>
<p><b>Turn warnings</b> &nbsp; {sum(t.get("check_turn_ms") is not None for t in trials)}.
The preview had already accepted a turn when its eye closure weakened while both lids stayed tight.
A warning can accompany an intended wink. It never stops a turn.</p>
<p><b>Misses without a retry request, by cue</b> &nbsp;
{_breakdown([t for t in trials if t["result"] == "miss"], "prompt")}</p>
<p><b>Most frequent gate on each missed attempt</b> &nbsp;
{_breakdown([t for t in trials if t["result"] == "miss"], "first_blocker")}</p>
<p>Check these gates in the anchored FACE panel. Only fresh samples count. A frequent gate can help
locate the problem but cannot establish why a gesture failed.</p></section>
<!-- Compare the original first responses with the narrower opportunity to retry. -->
<section><h2>First attempts and retries by scenario</h2>
<div class="scroll" tabindex="0" role="region" aria-label="Scenario results"><table><thead><tr>
<th scope="col">Scenario</th><th scope="col">Cue</th><th scope="col">Trials</th>
<th scope="col">Baseline matches</th><th scope="col">Guarded matches</th><th scope="col">Wrong first</th>
<th scope="col">Requested</th><th scope="col">Ready</th><th scope="col">Recovered</th>
<th scope="col">Wrong retry</th></tr></thead><tbody>{_scenarios(trials)}</tbody></table></div>
<p>Matches compare each first command with the cue. Silence matches blink and rest. A first match alone
does not establish a successful trial.</p><p><b>All outcomes</b> &nbsp; {_breakdown(trials, "result")}</p></section>
</main></body></html>"""
