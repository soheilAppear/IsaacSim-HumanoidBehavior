# SPDX-License-Identifier: Apache-2.0

"""Choose a short, separate retest from completed study outcomes without reading any sensor values."""

from __future__ import annotations

_POSITIVE = ("squint", "wink_left", "wink_right")  # Never prompt a second blink or rest to rescue a score.


def select_follow_up(rows: list[dict]) -> list[tuple[int, str]]:
    """Return one-based source indices and roles in canonical order before private shuffling.

    Require two clean matches for a control. A prompt cannot be both a retry and its own control.
    The first eligible miss gets first choice when two requested gestures share a comparison.
    """
    if len(rows) != 10:  # An interrupted primary study has no valid follow-up plan.
        raise ValueError("Complete both five-cue blocks before selecting a follow-up.")
    retries = {}  # Preserve chronological order and select at most one miss per distinct instruction.
    controls = {}  # Index both original observations so a lone success cannot qualify as a stable comparison.
    for index, row in enumerate(rows, 1):  # Match the numbering displayed in the study report.
        cue = row["prompt"]  # Positive prompts are the only candidates for a second hold.
        if cue not in _POSITIVE or row["released"] is not True or row["unexpected"] is not None:
            continue  # A wrong action or failure to relax must never earn a retry or a control.
        if row["verdict"] in ("missed", "brief"):  # Include deliberate abstentions and unsustained flickers.
            retries.setdefault(cue, index)  # The second miss cannot displace the first.
        elif row["verdict"] == "matched":  # Keep the first source number as the comparison reference.
            controls.setdefault(cue, []).append(index)  # A control needs both observations in the primary run.
    stable = {cue: ids[0] for cue, ids in controls.items() if len(ids) == 2}  # No one-off successes.
    plan = []  # No missed requests means no extra work, even if both winks were successful.
    for cue, source in retries.items():  # The result is bounded by the three distinct positive gestures.
        plan.append((source, "retry"))  # A missing control must never erase the retest opportunity.
        if not stable:  # Do not fill the schedule with a gesture that was unreliable in the first place.
            continue
        side = rows[source - 1].get("withheld")  # Use only an actual blocked turn, never an inferred gaze side.
        preferred = {"turn_left": "wink_left", "turn_right": "wink_right"}.get(side) if cue == "squint" else "squint"
        control = preferred if preferred in stable else next(iter(stable))  # Otherwise use earliest success.
        plan.append((stable.pop(control), "control"))  # Never reuse a control or reveal the role during the cue.
    return plan  # The live study shuffles this list only after locking all ten original results.
