# SPDX-License-Identifier: Apache-2.0

"""Measure how changing just one closure channel alters a scripted FACE request."""

from __future__ import annotations  # Import the offline lab without a device or Kit.

from dataclasses import replace  # Change only the competing-turn rule for the second preview.
from typing import NamedTuple  # Describe fixed inputs and the one variable channel together.

from gesture_lab.engine import STARTER, PreviewStream  # Exercise the runtime's actual candidate and release logic.
from gesture_lab.runtime import FacialLocomotionConfig  # Reject configurations that could move the body.
from gesture_lab.study_replay import _FIELDS, _POSES, _REST  # Match the ten-cue demo at each reference marker.


class _Probe(NamedTuple):
    """Vary one synthetic field for all 60 effort samples or just the first six."""

    label: str  # A short question about a specific side.
    pose: tuple[float, ...]  # The reference includes both closures and both independent lid tighteners.
    index: int  # Zero varies left closure and one varies right closure.
    tail: float | None = None  # A fixed tail isolates the amplitude of the initial 100 ms.


_PROBES = (  # Compare the two directions without assuming symmetric signals or thresholds.
    _Probe("Left wink, vary right closure", _POSES["wink_left"], 1),  # Opposite-eye interference.
    _Probe("Right wink, vary left closure", _POSES["wink_right"], 0),  # The two open-eye limits can differ.
    _Probe("Squint, hold left closure", _POSES["squint"], 0),  # Preserve the right eye and both tighteners.
    _Probe("Squint, hold right closure", _POSES["squint"], 1),  # Preserve the left eye and both tighteners.
    _Probe("Squint, first 100 ms on left", (0.46, 0.15, 0.43, 0.41), 0, 0.38),  # Left release band.
    _Probe("Squint, first 100 ms on right", (0.13, 0.31, 0.43, 0.41), 1, 0.24),  # Original demo pulse.
)


def _description(probe: _Probe) -> str:
    """Keep constants and duration visible so a test input cannot be mistaken for a fitted marker."""
    other = "left" if probe.index else "right"  # Name the constant side explicitly.
    duration = "Vary for 1 s" if probe.tail is None else f"Vary for 100 ms, then hold {probe.tail:.2f} for 900 ms"
    return (  # Print only public synthetic inputs, never settings from a saved profile.
        f"{duration}. Fixed {other} closure {probe.pose[1 - probe.index]:.2f}. "
        f"Left and right lid tightening {probe.pose[2]:.2f} and {probe.pose[3]:.2f}."
    )


def _frames(probe: _Probe, level: int) -> list[dict]:
    """Construct one two-second rehearsal without passing a prompt to either controller."""
    first = list(probe.pose)  # Each trial gets a fresh pose so adjacent columns cannot influence each other.
    first[probe.index] = level / 100  # Generate exact hundredth inputs directly, with no repeated additions.
    later = first.copy()  # Keep the other three channels identical throughout the effort.
    if probe.tail is not None:  # The sixth sample is the last one in the initial 100 ms.
        later[probe.index] = probe.tail  # Even a low initial value gets the same fixed tail.
    poses = [_REST] * 30 + [first] * 6 + [later] * 54 + [_REST] * 30  # 0.5 s of rest on each side.
    return [
        dict(t=tick / 60, sequence=tick, valid=True, weights=dict(zip(_FIELDS, pose, strict=True)))
        for tick, pose in enumerate(poses)  # Each poll supplies a complete, distinct eye pair.
    ]


def _outcome(config: FacialLocomotionConfig, frames: list[dict]) -> str:
    """Classify the entire response, including the initial baseline and the final release."""
    stream = PreviewStream(config)  # Never inherit a previous column's arming or confirmation state.
    actions = set()  # Retain a later change in direction even after a correct initial response.
    withheld = False  # Ordinary silence and an explicit turn refusal mean different things.
    previous = None  # A continued hold at release differs from a new activation.
    for tick, frame in enumerate(frames):  # No expected direction is passed to this function.
        command, diagnostic, _, valid, fresh = stream.step(frame)  # The stream also rejects actual velocity.
        if not valid or not fresh:  # An interrupted probe cannot establish a marker.
            return "conflict"
        action = command.target if command.state == "preview" else None  # Ignore pending and paused targets.
        if tick < 30:  # A real command before the effort is always an error.
            if action:
                return "conflict"
            if tick == 29 and not (command.neutral_ready and diagnostic["gesture"] == "neutral"):
                return "unarmed"  # Never count a failed neutral reference as a silent gesture.
        elif tick < 90:  # Measure only responses in the one-second effort.
            if action:
                actions.add(action)  # Preserve all confirmed directions, including turns during a squint.
            withheld |= diagnostic["blocker"] == "turn_withheld"  # Do not infer suppression from silence.
        elif action and action != previous:  # New command after release, including a restart.
            return "conflict"
        previous = action  # A still-active final sample indicates a failed release.
    if previous or len(actions) > 1:  # A single direction cannot explain this trial.
        return "conflict"
    return next(iter(actions), "withheld" if withheld else "silent")  # Report only the confirmed action or cause.


def map_closures(config: FacialLocomotionConfig = STARTER) -> dict:
    """Probe 61 levels per gesture on both preview configurations, without saving any measurements."""
    ordinary = replace(config, verify_turns=False)  # Preserve the same effective profile throughout the map.
    verified = replace(config, verify_turns=True)  # The runtime requires anchored squint hold preview.
    rows = []  # Six comparisons, each covering the same input grid.
    for probe in _PROBES:  # Keep both the requested gesture and changed channel visible.
        row = {
            "label": probe.label,  # Human-readable input description.
            "description": _description(probe),  # Include the three constants and any tail.
            "reference": round(100 * probe.pose[probe.index]),  # The scripted example, never a fitted value.
            "original": [],  # Retain categorical observations only.
            "verified": [],  # Compare the same exact packets under the extra confirmation rule.
        }
        for level in range(61):  # Include both endpoints from 0.00 through 0.60.
            frames = _frames(probe, level)  # Neither recognizer receives a cue label or a gaze ray.
            row["original"].append(_outcome(ordinary, frames))  # The ordinary method runs independently.
            row["verified"].append(_outcome(verified, frames))  # The second method cannot affect the first.
        rows.append(row)  # Do not retain any per-frame history.
    return {"rows": rows}  # No profile name, settings or device fields leave the experiment.
