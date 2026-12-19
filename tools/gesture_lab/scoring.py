# SPDX-License-Identifier: Apache-2.0

"""Score prompted eye gestures without saving face weights or requiring Isaac Sim."""

from __future__ import annotations

import math  # Check timestamps and compute the nearest-rank percentile.
from itertools import pairwise  # Measure each poll interval once, even when the clock jitters.
from statistics import median  # Include both middle values for even trial counts.

# Keep blink and rest separate so that spontaneous turns during blinking are visible.
EXPECTED_ACTIONS = {
    "squint": "forward",
    "left_wink": "turn_left",
    "right_wink": "turn_right",
    "blink": "none",
    "rest": "none",
}
_PHASES = ("arm", "prompt", "release")  # Missing phases cannot prove successful inhibition.
_MAX_GAP_S = 0.25  # Match the face receiver's default timeout, including the exact boundary.
_INPUT_ACTIONS = (None, "forward", "turn_left", "turn_right")  # Reserve "none" for reported inactivity.
_OUTCOMES = ("wrong", "premature", "late", "stuck", "invalid", "unarmed", "miss", "correct")


def _has_coverage(frames: list[dict]) -> bool:
    """Check tracking evidence independently of command performance."""
    if not frames or not all(frame["valid"] for frame in frames):  # Silence during loss is inconclusive.
        return False
    fresh = [frame for frame in frames if frame["fresh"]]  # Repeated polls cannot provide new evidence.
    if {frame["phase"] for frame in fresh} != set(_PHASES):  # Require evidence in all three windows.
        return False
    times = [frames[0]["t"], *(frame["t"] for frame in fresh), frames[-1]["t"]]  # Include stale tails.
    return all(end - start <= _MAX_GAP_S + 1e-12 for start, end in zip(times, times[1:]))  # Allow float roundoff.


def score_trial(prompt: str, frames: list[dict]) -> dict:
    """Classify one complete cue and its surrounding neutral windows.

    Args:
        prompt: One of squint, left_wink, right_wink, blink or rest.
        frames: Chronological records with cue-relative seconds in `t`, `phase`,
            eye `valid` and `fresh` flags, neutral `ready` and active `action` or None.

    Returns:
        First in-prompt response, errors from the entire trial and timing in milliseconds.
        A wrong direction takes precedence over a successful first response. Coverage
        and arming are also reported independently of the primary outcome. On covered,
        armed movement trials, hold time sums expected output during the cue. Continuity
        is the fraction of time active from the first hit to the first release poll.

    Raises:
        ValueError: An unknown cue, action, phase or malformed timeline prevents scoring.
    """
    if prompt not in EXPECTED_ACTIONS:  # Unknown labels cannot be interpreted as rest.
        raise ValueError(f"Unknown eye gesture prompt {prompt!r}")
    expected = EXPECTED_ACTIONS[prompt]  # Treat each cue as a single intended command.
    windows = {phase: [] for phase in _PHASES}  # Keep delayed starts separate from in-prompt hits.
    previous = None  # The first observation has no predecessor.
    for frame in frames:  # Reject impossible timelines instead of sorting away input errors.
        phase, now = frame["phase"], frame["t"]  # Validate cue order and elapsed time together.
        if frame["action"] not in _INPUT_ACTIONS:  # Do not let a spurious action enter the confusion table.
            raise ValueError(f"Unknown eye action {frame['action']!r}")
        if phase not in windows or not math.isfinite(now):  # Missing phases are handled as coverage failures.
            raise ValueError("Unknown trial phase or nonfinite time")
        if previous and (now < previous["t"] or _PHASES.index(phase) < _PHASES.index(previous["phase"])):
            raise ValueError("Trial time and phases must be chronological")
        windows[phase].append(frame)  # Preserve the active state on each poll, including releases.
        previous = frame  # Compare against the last poll even across a phase boundary.

    arm, cue, release = (windows[phase] for phase in _PHASES)  # Empty windows cannot earn a pass.
    covered = _has_coverage(frames)  # Detect missing observations even if no command fired.
    armed = bool(arm and arm[-1]["ready"])  # The controller must be ready before the cue.
    active = [frame for frame in cue if frame["action"]]  # Exclude pending candidates and inactivity.
    observed = active[0]["action"] if active else "none"  # Confusion counts use only the first response.
    actions = {frame["action"] for frame in frames if frame["action"]}  # Retain later wrong turns too.
    unexpected = sorted(actions - {expected})  # Stable ordering makes paired reports reproducible.
    premature = any(frame["action"] for frame in arm)  # Even the intended action is too early here.
    held = cue[-1]["action"] if cue else None  # A continuous hold can carry over into release.
    late = False  # Carrying a previous action into release is allowed until it stops.
    for frame in release:  # A new action after the release cue is never a successful response.
        if frame["action"] and frame["action"] != held:
            late = True  # Keep this failure even if the new command releases successfully.
        held = frame["action"]  # Detect a restart after an intervening inactive frame.

    failures = (  # Give observed movement errors priority over incomplete evidence.
        (unexpected, "wrong"),  # Include wrong turns even if Forward came first.
        (premature, "premature"),  # Movement preceded the cue.
        (late, "late"),  # A new command began during release.
        (release and held, "stuck"),  # The last release observation was still active.
        (not covered, "invalid"),  # An incomplete trace cannot establish a hit or miss.
        (not armed, "unarmed"),  # No opportunity to respond from a ready state.
        (observed != expected, "miss"),  # A valid armed trial produced no required action.
    )
    outcome = next((label for failed, label in failures if failed), "correct")  # Require all checks to pass.
    onset = next((frame["t"] for frame in active if frame["action"] == expected), None)  # Time from cue.
    clear = next((frame["t"] for frame in release if not frame["action"]), None)  # First observed release.
    hold_ms = held_at_release = continuity = None  # Ineligible trials cannot demonstrate a sustained command.
    if covered and armed and expected != "none":  # Preserve eligible misses as zero-duration attempts.
        held_at_release = cue[-1]["action"] == expected  # Sample immediately before the release window.
        # Treat output as constant until the next poll. Stop integration at the first release poll.
        active_s = math.fsum(
            end["t"] - start["t"]
            for start, end in pairwise([*cue, release[0]])
            if start["action"] == expected  # Pauses and wrong commands contribute no active time.
        )
        hold_ms = round(active_s * 1000, 3)  # Keep the same precision as the other timing fields.
        if onset is not None and release[0]["t"] > onset:  # A miss has no measurable post-onset interval.
            continuity = min(1.0, active_s / (release[0]["t"] - onset))  # Bound roundoff on continuous holds.
    return {
        "prompt": prompt,
        "expected": expected,
        "observed": observed,
        "correct": outcome == "correct",
        "outcome": outcome,
        "unexpected": unexpected,
        "latency_ms": round(onset * 1000, 3) if onset is not None else None,  # Keep genuine zero-delay hits.
        # A missing onset or inactive release sample leaves no measurable stop delay.
        "release_ms": round((clear - release[0]["t"]) * 1000, 3) if onset is not None and clear is not None else None,
        "hold_ms": hold_ms,  # Total expected command time, including any resumed hold.
        "held_at_release": held_at_release,  # A short pulse can activate without lasting to the cue boundary.
        "continuity": continuity,  # Fraction after first activation, independent of reaction time.
        "coverage_ok": covered,
        "armed": armed,
    }


def summarize(rows: list[dict]) -> dict:
    """Aggregate one recognizer's trials, including failed trials in the accuracy denominator.

    Timing and continuity statistics describe successful movement trials only. The
    final hold count includes all covered, armed movement trials. The 95th percentile
    uses nearest rank. Empty distributions have no estimated value.
    """
    confusion = {cue: dict.fromkeys(EXPECTED_ACTIONS.values(), 0) for cue in EXPECTED_ACTIONS}  # Include zeros.
    outcomes = dict.fromkeys(_OUTCOMES, 0)  # Report zero failures explicitly for each category.
    for row in rows:  # Each trial contributes exactly once to both tables.
        confusion[row["prompt"]][row["observed"]] += 1  # Count the initial response even when the trial failed.
        outcomes[row["outcome"]] += 1  # Only the highest-priority failure enters this tally.
    # Separate sustained control among correct trials from the chance of holding to the end across all attempts.
    continuity = [row["continuity"] for row in rows if row["correct"] and row["continuity"] is not None]
    result = {
        "trials": len(rows),
        "correct": outcomes["correct"],
        "accuracy": outcomes["correct"] / len(rows) if rows else None,  # Empty runs have no accuracy.
        "outcomes": outcomes,
        "invalid": sum(not row["coverage_ok"] for row in rows),  # These counts can overlap wrong commands.
        "unarmed": sum(not row["armed"] for row in rows),
        "hold_eligible": sum(row["held_at_release"] is not None for row in rows),  # Include armed misses.
        "held_at_release": sum(row["held_at_release"] is True for row in rows),  # Count only the expected action.
        "continuity_median": median(continuity) if continuity else None,  # No estimate without a correct activation.
        "squint_turns": sum(  # Count trials with any turn, even when the initial response was correct.
            row["prompt"] == "squint" and bool({"turn_left", "turn_right"}.intersection(row["unexpected"]))
            for row in rows
        ),
        "confusion": confusion,
    }
    for cue in ("blink", "rest"):  # Include unintended motion before and after the prompt window.
        result[f"{cue}_false_starts"] = sum(row["prompt"] == cue and bool(row["unexpected"]) for row in rows)
    for name in ("latency", "release"):  # Exclude misses and silence from both latency distributions.
        key = f"{name}_ms"  # Use one unit for both timing distributions.
        values = sorted(row[key] for row in rows if row["correct"] and row[key] is not None)
        result[f"{name}_median_ms"] = median(values) if values else None  # Never substitute zero for missing data.
        # Nearest rank selects a measured value even on short runs.
        result[f"{name}_p95_ms"] = values[math.ceil(0.95 * len(values)) - 1] if values else None
    return result
