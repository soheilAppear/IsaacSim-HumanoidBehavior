# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Replay independently timed eye and mouth OSC bundles through the ordinary FACE preview."""

from __future__ import annotations

import math  # Round a duration up to the first qualifying eye tick.
from collections.abc import Iterator  # Yield a single ordered trial without storing any raw traces.
from dataclasses import replace  # Keep all starter thresholds identical across modes.
from itertools import product  # Exercise the complete matrix without random sampling.

from gesture_lab.engine import STARTER  # Use the same recognition settings as the launcher.
from gesture_lab.hold_audit import _WEIGHTS  # Reuse the deliberate four-channel poses from the hold comparison.
from gesture_lab.osc_packets import bundle, eye_packet, mouth_packet  # Same wire format in both validators.
from gesture_lab.runtime import FacialLocomotion  # Exercise the actual confirmation and motion logic.
from gesture_lab.runtime.face_tracking_input import EXPRESSION_NAMES, SteamLinkFaceInput  # No socket is started.

RATES = (20, 30, 60, 90)  # Include deadlines both on and between eye samples.
OFFSETS = (-90, -50, -10, 0, 10, 25, 50, 75, 90)  # Mouth time minus eye time in hundredths of one period.
KINDS = ("edge", "long", "short", "late-short")  # Two deliberate efforts and two negative controls.
GESTURES = {  # Define the expected commands and timing independently of controller decisions.
    "squint": ("forward", STARTER.squint_confirm_s),  # Bilateral tightening.
    "left_wink": ("turn_left", STARTER.confirm_s),  # The left side uses the common confirmation time.
    "right_wink": ("turn_right", STARTER.right_wink_confirm_s),  # The right side has its own delay.
}

# Pack each region once. Repeated trials share only immutable bytes, never a receiver or controller.
_MOUTH = mouth_packet(EXPRESSION_NAMES)  # All mouth fields remain relaxed with valid confidence.
_EYES = {pose: eye_packet(weights) for pose, weights in _WEIGHTS.items()}  # One upper observation per tick.
_FULL = {pose: bundle(eyes, _MOUTH) for pose, eyes in _EYES.items()}  # Both regions in one receiver poll.


def _packets(kind: str, pose: str, hz: int, offset: int, last: int) -> Iterator[tuple[int, bytes]]:
    """Use integer hundredths of a period to keep the expected packet order exact."""
    start = -math.ceil(0.45 * hz)  # Observe more than the 250 ms of rest required for arming.
    yield (start - 1) * 100, _FULL["neutral"]  # Prime both caches before the first split packet.
    for tick in range(start, last + 3):  # Include two reopened samples after the last qualifying pair.
        label = pose if 0 <= tick <= last else "neutral"  # The first deliberate pair starts at time zero.
        gap = offset if kind != "late-short" or tick == last else 0  # Isolate a last-packet delay.
        eye = tick * 100  # The eye clock never changes when the mouth moves.
        if gap < 0:  # The upper region completes the whole face.
            yield eye + gap, _MOUTH
            yield eye, _EYES[label]
        elif gap > 0:  # The mouth completes a face using an already observed eye pair.
            yield eye, _EYES[label]
            yield eye + gap, _MOUTH
        else:  # No regional delay.
            yield eye, _FULL[label]


def _trial(kind: str, mode: str, pose: str, hz: int, offset: int) -> dict:
    """Score one trial by the eye deadline, the selected frame's completion and any required reopening."""
    target, seconds = GESTURES[pose]  # No access to the controller's candidate or internal timestamps.
    need = math.ceil(seconds * hz - 1e-12)  # The first sample spans zero time.
    positive = kind in ("edge", "long")  # Short controls must neither confirm nor fire.
    last = math.ceil(0.5 * hz) if kind == "long" else need - int(not positive)  # Inclusive final eye tick.
    expected = 100 * need + max(0, offset) if positive else None  # Both regions must have completed.
    wait = mode == "step" and pose != "squint"  # A confirmed step wink turns only on reopening.
    release = 100 * (last + 1) + max(0, offset)  # First fully observed neutral sample after the effort.
    due = release if positive and wait else expected  # Hold and Forward can activate on confirmation.
    receiver = SteamLinkFaceInput(require_squint=True)  # Independent face and eye counters per trial.
    control = FacialLocomotion(replace(STARTER, control_mode=mode, preview=True))  # Never request movement.
    issues = set()  # Count a fault once even if several later packets repeat it.
    confirmed = fired = None  # Keep the first timing error visible after a later correction.
    actions = []  # A second activation cannot erase a first one.
    armed = False  # Verify that short controls are genuinely capable of firing.
    for stamp, packet in _packets(kind, pose, hz, offset, last):
        now = 10.0 + stamp / (100 * hz)  # Keep receipt times positive even during the initial rest.
        if not receiver.ingest_packet(packet, now_s=now):  # Decode real OSC bytes, without a transport.
            raise RuntimeError("A synthetic OSC bundle could not be decoded.")
        full = receiver.snapshot(now_s=now)  # A missing region would test a different control path.
        if not full.valid:
            raise RuntimeError("The timing audit requires continuous full-face coverage.")
        command = control.update(
            sample=receiver.movement_snapshot(full, now_s=now),  # Match the simulator's coverage selection.
            now_s=now,  # Use packet receipt time for confirmation.
            dt=0.005,  # Keep the policy step independent of OSC timing.
            pose=None,  # A stationary preview has no measured travel.
            linear_speed_m_s=0.0,  # No base translation.
            yaw_speed_rad_s=0.0,  # No unintended heading change.
            ready=True,  # All conditions have valid coverage.
            enabled=True,  # Explicitly arm FACE.
        )
        if stamp < 0:  # Keep the last pre-effort decision, including an early lower-face packet.
            armed = command.neutral_ready
        if command.state in ("fault", "unavailable"):  # A disabled recognizer could pass a short effort.
            issues.add("unavailable")
        if any(command.velocity):  # Check every packet, including release and intermediate regions.
            issues.add("velocity")
        if command.state == "wink_release" or command.activated_action is not None:
            if confirmed is None:  # Step winks may remain in this state until the lids reopen.
                confirmed = stamp
            if command.target != target:  # Check the waiting direction as well as the activation.
                issues.add("target")
        if command.activated_action is not None:  # Count events, never repeated held-state publications.
            if fired is None:
                fired = stamp  # A step turn must wait for the correct release packet.
            actions.append(command.activated_action)  # Retain any wrong as well as duplicate commands.
            if actions[-1] != target:
                issues.add("target")
        if command.activation_count != len(actions):  # A silent counter increment is also a discrepancy.
            issues.add("count")
    if not armed:
        issues.add("unarmed")  # An inhibited negative control cannot count as a pass.
    if len(actions) > 1:
        issues.add("duplicate")  # Exactly one event is permitted for a positive effort.
    if not positive and confirmed is not None:
        issues.add("unexpected")  # Even arming a turn on too little eye evidence is a failure.
    if positive:
        if confirmed is None or fired is None:
            issues.add("miss")  # A confirmed step wink still needs its eventual turn.
        if confirmed is not None and confirmed != expected:
            issues.add("early" if confirmed < expected else "late")  # Include a single extra tick.
        if fired is not None and fired != due:
            issues.add("release" if wait else "activation")  # Report the action separately from confirmation.

    def ms(stamp: int | None) -> float | None:
        """Convert after comparing exact packet slots, preserving a missing observation."""
        return None if stamp is None else round(10 * stamp / hz, 3)

    return {
        "kind": kind,  # Effort duration and packet arrangement.
        "mode": mode,  # Continuous hold or discrete step.
        "pose": pose,  # Intended expression, independent of the actual target.
        "hz": hz,  # Number of eye observations per second.
        "offset_pct": offset,  # Signed delay as a percentage of the sample period.
        "expected_ms": ms(expected),  # First complete frame covering the eye deadline.
        "observed_ms": ms(confirmed),  # Confirmation relative to first effort.
        "expected_action_ms": ms(due),  # Include the step wink's release.
        "action_ms": ms(fired),  # First command even if it was incorrect.
        "actions": tuple(actions),  # Preserve the actual order.
        "issues": tuple(sorted(issues)),  # No raw face data or paths.
    }


def conditions() -> Iterator[tuple[str, str, str, int, int]]:
    """Enumerate the 648 fixed-phase and 120 final-mouth-only conditions exactly once."""
    for case in product(KINDS, ("hold", "step"), GESTURES, RATES, OFFSETS):
        if case[0] != "late-short" or case[-1] > 0:  # Only positive offsets delay the final mouth.
            yield case


def audit_split() -> dict:
    """Run all conditions and retain compact diagnostics for the console and offline page."""
    rows = [_trial(*case) for case in conditions()]  # Each condition starts with empty receiver history.
    failed = sum(bool(row["issues"]) for row in rows)  # Multiple findings on one trial count once.
    return {"total": len(rows), "passed": len(rows) - failed, "failed": failed, "rows": rows}
