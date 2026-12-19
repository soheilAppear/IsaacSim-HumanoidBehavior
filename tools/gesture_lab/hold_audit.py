# SPDX-License-Identifier: Apache-2.0

"""Measure how the order of otherwise identical calibration samples changes actual FACE decisions."""

from __future__ import annotations

from collections import Counter  # Prove equality of paired four-channel observations including multiplicity.
from dataclasses import replace  # Apply only a successfully fitted peer's markers to both previews.
from itertools import groupby  # Measure runs of consecutive marked packets on a uniform clock.

from gesture_lab.engine import STARTER, PreviewStream  # Run the unmodified ordinary preview with no extra veto.
from gesture_lab.runtime.eye_calibration import EYE_FIELDS, PHASES, EyeCalibrationError, fit_eye_calibration

RATES = (10, 15, 20, 25, 30, 60, 90, 120)  # Multiples of five preserve exactly four qualifying packets in five.
_HOLDS = ("left_wink", "right_wink", "squint")  # Each deliberate action requires a continuous interval.
_CASES = (*_HOLDS, "blink", "before_left", "before_right")  # The last three test unwanted Forward.
_POSES = {
    "neutral": (0.05, 0.05, 0.05, 0.05),  # The same open pair arms every independent preview.
    "blink": (0.80, 0.75, 0.80, 0.80),  # Bilateral closure repeated through the six-second blink prompt.
    "left_wink": (0.75, 0.08, 0.80, 0.30),  # Unilateral closure with incidental lid tension.
    "right_wink": (0.08, 0.50, 0.30, 0.70),  # Lower deliberate closure on the other side.
    "squint": (0.25, 0.22, 0.70, 0.55),  # Both lids active with only mild closure.
    "pulse": (0.12, 0.11, 0.30, 0.30),  # A potential Forward before either a blink or a deliberate wink.
}
_WEIGHTS = {name: dict(zip(EYE_FIELDS, pose, strict=True)) for name, pose in _POSES.items()}  # Synthetic pairs.


def _reference(hz: int) -> dict[str, list[dict]]:
    """Use a complete independent five-prompt fit at each rate without any local calibration profile."""
    phases = {}  # Timings and channel order are shared with the production fitter.
    for phase, _, duration in PHASES:  # No fitting samples come from the preparation intervals.
        rows = []  # Distinct time slots can reuse an immutable synthetic pose.
        for index in range(int(hz * duration)):
            ordinary = phase != "blink" or index % hz < round(0.2 * hz)  # Reopen between bilateral blinks.
            rows.append(_WEIGHTS[phase if ordinary else "neutral"])  # Never insert deliberate turns into rest.
        phases[phase] = rows  # The two members of a pair share all unperturbed prompts.
    return phases


def _stimulus(case: str, hz: int, base: list[dict], grouped: bool) -> tuple[list[dict], tuple[bool, ...]]:
    """Reorder intact bilateral samples only, keeping count, cue duration and channel pairing fixed."""
    if case in _HOLDS:  # Hold for 80% of the four-second prompt in both orderings.
        count = len(base)  # Keep both endpoints high so relaxed-edge trimming is identical.
        if grouped:
            marks = tuple(i < count * 4 // 5 - 1 or i == count - 1 for i in range(count))  # One long run.
        else:
            marks = tuple(i % 5 != 2 for i in range(count))  # One release every five packets.
        return [_WEIGHTS[case if mark else "neutral"] for mark in marks], marks  # Keep complete pairs intact.
    count = (hz + 1) // 2  # About half a second of unintended tightening in each negative example.
    quiet = (count, count + 1) if grouped else (count // 3, 2 * count // 3 + 1)  # Move two rest packets.
    marks = tuple(i < count + 2 and i not in quiet for i in range(len(base)))  # Preserve the entire cue tail.
    rows = base.copy()  # Both arrangements begin the intended wink or remaining blinks at the same tick.
    for index in range(count + 2):  # Only this prefix differs from the reference fixture.
        rows[index] = _WEIGHTS["pulse" if marks[index] else "neutral"]  # Rest interrupts Forward confirmation.
    return rows, marks


def _fit(captures: dict, phase: str) -> dict:
    """Keep aggregate evidence after a rejected fit and refuse failures outside the intended intervention."""
    try:
        return fit_eye_calibration(captures, squint_confirm_s=STARTER.squint_confirm_s)  # Ordinary launcher.
    except EyeCalibrationError as error:
        if error.phase != phase or not error.summary or "fit_phases" not in error.summary:
            raise RuntimeError("A reference prompt failed before the planned hold check.") from error
        return {"summary": error.summary}  # Discard any proposed fallback from an unqualified fit.


def _view(hz: int, stream: PreviewStream, rows: list[dict], marks: tuple[bool, ...], accepted: bool) -> dict:
    """Use fresh packets and an ordinary preview for each order, including the rejected order."""
    actions = {}  # Keep distinct commands in first-appearance order even after an early error.
    for tick in range(-hz, len(rows) + hz):  # One second of pre-cue neutral and one full second of release.
        weights = rows[tick] if 0 <= tick < len(rows) else _WEIGHTS["neutral"]  # No labels in recognition.
        frame = {"t": tick / hz, "valid": True, "sequence": tick + hz + 1, "weights": weights}
        command, _, _, valid, fresh = stream.step(frame)  # PreviewStream also verifies zero velocity.
        if not valid or not fresh or (tick == -1 and not command.neutral_ready):
            raise RuntimeError("The hold comparison requires a fresh, armed preview.")
        if command.state == "preview":  # Include any activation through the final neutral interval.
            actions[command.target] = None  # Later corrections cannot erase the earlier action.
    longest = max(sum(1 for _ in run) for high, run in groupby(marks) if high)  # Count marked packets.
    return {
        "accepted": accepted,  # The fit result belongs to this order only.
        "actions": tuple(actions),  # No raw weights or timestamps are exported.
        "timeline": marks,  # Synthetic on/off marks for plotting identical packet counts.
        "longest_ms": round(1000 * (longest - 1) / hz),  # A single packet covers zero elapsed time.
    }


def audit_holds(*, rates: tuple[int, ...] = RATES) -> list[dict]:
    """Fit both arrangements and replay the pair independently using the same qualified settings."""
    if not rates or any(type(hz) is not int or hz not in RATES for hz in rates) or len(rates) != len(set(rates)):
        raise ValueError("Select distinct rates supported by the paired hold audit.")
    output = []  # Keep one aggregate row per rate and intervention.
    for hz in rates:
        reference = _reference(hz)  # Keep the ordinary poses and sampling clock fixed within this rate.
        for case in _CASES:
            phase = {"before_left": "left_wink", "before_right": "right_wink"}.get(case, case)
            pairs = [_stimulus(case, hz, reference[phase], grouped) for grouped in (True, False)]
            counts = [Counter(tuple(row[field] for field in EYE_FIELDS) for row in rows) for rows, _ in pairs]
            if counts[0] != counts[1]:  # Matching histograms for individual eyes would be too weak.
                raise RuntimeError("The two capture orders contain different bilateral samples.")
            fits = [_fit({**reference, phase: rows}, phase) for rows, _ in pairs]  # Two independent fits.
            if fits[0]["summary"]["fit_phases"] != fits[1]["summary"]["fit_phases"]:
                raise RuntimeError("Blink filtering or trimming changed the paired amplitude statistics.")
            accepted = [fit["overrides"] for fit in fits if "overrides" in fit]  # Never install rejected settings.
            if not accepted or accepted[0] != accepted[-1]:  # Require a unique common reference for both orders.
                raise RuntimeError("The paired captures have no common qualified reference.")
            config = replace(STARTER, **accepted[0])  # Keep ordinary confirmation and motionless hold mode.
            result = {"phase": case, "hz": hz}  # Supply labels only to the report.
            for key, (rows, marks), fit in zip(("grouped", "scattered"), pairs, fits, strict=True):
                result[key] = _view(hz, PreviewStream(config), rows, marks, "overrides" in fit)  # Fresh history.
            output.append(result)  # Do not retain any fitted settings or measurements in the report.
    return output
