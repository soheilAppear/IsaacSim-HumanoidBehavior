# SPDX-License-Identifier: Apache-2.0

"""Generate continuous first attempts, recovery intervals and fresh attempts.

Every trial uses one clock and packet sequence. The middle relaxation belongs
to the original prompt. The retry label marks a scoring window only. Even the
attempts after a timeout are present so an observer can measure late commands.
The second responses are scripted assumptions, not evidence of human learning.
"""

from __future__ import annotations  # Defer evaluation of the public iterator annotation.

import random  # Draw independent, reproducible schedules without touching the caller's random stream.
from collections.abc import Iterator  # Keep the complete trial as the unit of replay.

from gesture_lab.traces import _BLINK, _CHANNELS, _REST, _SQUINT  # Share the original neutral and cue geometry.

__all__ = ["retry_trials"]  # Expose one continuous stream per trial.

# Each case specifies the intended prompt, first response and second response.
_CASES = {  # A scenario key is used only for scripting and final scoring.
    "retry_squint": ("squint", "ambiguous", "squint"),  # Reveal Forward only on the second attempt.
    "retry_right_wink": ("right_wink", "ambiguous", "right"),  # Identical first evidence, different intent.
    "wrong_direction": ("squint", "ambiguous", "left"),  # A confident retry can still be wrong.
    "late_wrong_turn": ("squint", "ambiguous", "mixed"),  # The correct second response can drift into a turn.
    "repeated_ambiguity": ("squint", "ambiguous", "ambiguous"),  # A second dispute should remain visible.
    "no_retry": ("squint", "ambiguous", "rest"),  # Let the response deadline pass in silence.
    "weak_retry": ("squint", "ambiguous", "weak"),  # One lid never reaches the start marker.
    "short_neutral": ("squint", "ambiguous", "squint"),  # Try again too soon to rearm.
    "no_neutral": ("squint", "ambiguous", "squint"),  # Hold through the entire recovery deadline.
    "lost_neutral": ("squint", "ambiguous", "squint"),  # Lose tracking while relaxing.
    "duplicate_neutral": ("squint", "ambiguous", "squint"),  # Cached packets precede a fresh neutral run.
    "late_retry": ("squint", "ambiguous", "squint"),  # A genuine new attempt arrives after expiry.
    "left_spike_squint": ("squint", "left_spike", "squint"),  # Repeat the dispute on the other side.
    "dropped_wink_squint": ("squint", "dropped", "squint"),  # The aborted wink leaves tight lids.
    "blocked_left_wink": ("left_wink", "blocked_left", "left"),  # Reopen the right eye on retry.
    "blocked_right_wink": ("right_wink", "blocked_right", "right"),  # Reopen the left eye on retry.
    "sustained_spike_squint": ("squint", "sustained", "rest"),  # The guard can still accept a wrong turn.
    "sustained_spike_wink": ("right_wink", "sustained", "rest"),  # The exact same turn can be intentional.
    "clean_squint": ("squint", "squint", "rest"),  # No coaching needed.
    "clean_right_wink": ("right_wink", "right", "rest"),  # A sustained unilateral closure is intentional.
    "blink": ("blink", "blink", "rest"),  # Check that a natural blink does not request a retry.
    "rest": ("rest", "rest", "rest"),  # Negative control for spontaneous coaching.
}

_MATCHED = {  # Share the noise stream across differently labeled signals.
    "retry_right_wink": "retry_squint",  # Match onset and jitter until the distinct second efforts.
    "sustained_spike_wink": "sustained_spike_squint",  # Match every observation through final release.
}

_POSES = {  # Order closures first and lid tighteners second, left then right.
    "rest": _REST,  # All channels below release.
    "squint": _SQUINT,  # Strong bilateral effort with open eyes.
    "left": (0.68, 0.08, 0.57, 0.12),  # Clearly left.
    "right": (0.07, 0.58, 0.12, 0.55),  # Clearly right.
    "weak": (0.12, 0.10, 0.43, 0.19),  # Insufficient right lid without a wink.
    "blocked_left": (0.68, 0.23, 0.50, 0.10),  # Opposite closure exceeds 0.20.
    "blocked_right": (0.23, 0.58, 0.10, 0.50),  # Opposite closure exceeds 0.15.
}


def _pose(kind: str, index: int, hz: int) -> tuple[float, ...]:
    """Build transient responses relative to the onset of each attempt."""
    if kind == "mixed":  # Confirm Forward first and then allow enough time to confirm a left turn.
        return _SQUINT if index < round(0.55 * hz) else _POSES["left"]  # Switch within the same retry.
    if kind == "blink":  # Only the initial part of the first attempt is active.
        return _BLINK if index * 100 < 14 * hz else _REST  # About 140 ms of bilateral closure.
    if kind == "left_spike":  # A single strong closure followed by a hold above left release.
        return 0.46 if index == 0 else 0.38, 0.15, 0.43, 0.41  # Maintain the weaker left closure.
    if kind == "sustained":  # Extend over half the confirmation interval, including sparse rates.
        return 0.13, 0.32 if index * 100 < 23 * hz else 0.24, 0.43, 0.41  # Start strong and weaken during the hold.
    if kind in ("ambiguous", "dropped"):  # Match the first peak but vary the remaining closure.
        tail = 0.18 if kind == "dropped" else 0.24  # Only the dropped case crosses below 0.20.
        return 0.13, 0.31 if index == 0 else tail, 0.43, 0.41  # Both lids stay high.
    return _POSES[kind]  # Constant effort for the remaining clean and blocked gestures.


def _frames(case: str, block_seed: int, hz: int) -> list[dict]:
    """Build one timeline without resetting the recognizer or packet counter between efforts."""
    _, first, second = _CASES[case]  # Keep the intended label out of the signal calculation.
    key = _MATCHED.get(case, case)  # A matched pair shares the same reaction time and channel noise.
    rng = random.Random(f"{block_seed}/{key}")  # Keep trial content independent of presentation order.
    onset = round(hz * rng.uniform(0.08, 0.12))  # Sample-align the response to the first cue.
    relax = onset + round(hz * (3.30 if case == "no_neutral" else 1.0))  # Include one withheld release.
    gaps = {"short_neutral": 0.12, "no_neutral": 0.0, "late_retry": 2.80}  # Exercise both deadlines.
    retry = relax + round(hz * gaps.get(case, 0.55))  # Normally allow ample time to rearm.
    duration = 2.20 if case in ("no_retry", "weak_retry") else 1.10  # Let silent and weak attempts time out.
    release = retry + round(hz * duration)  # End the entire attempt before the final release phase.
    frames = []  # Materialize only this continuous trial.
    sequence = 0  # Preserve acquisition history through release and retry.
    for tick in range(-round(0.65 * hz), release + round(0.55 * hz)):  # Use one nonoverlapping clock.
        # Locate the scripted retry independently of the observer's decision.
        phase = "arm" if tick < 0 else "prompt" if tick < retry else "retry" if tick < release else "release"
        offset = tick - relax  # Locate interruptions relative to the start of the middle neutral window.
        valid = not (case == "lost_neutral" and 0.12 <= offset / hz < 0.42)  # Reset readiness during loss.
        cached = case == "duplicate_neutral" and 0 < offset <= int(0.14 * hz)  # Repeat the first neutral packet.
        if cached or not valid:  # Never generate new evidence during a stall.
            weights = frames[-1]["weights"].copy()  # Independent dictionaries preserve replay isolation.
        else:
            sequence += 1  # Only fresh packets advance the counter.
            pose = _REST  # Also relax throughout the inter-attempt interval.
            if onset <= tick < relax:  # Start the first response after the cue delay.
                pose = _pose(first, tick - onset, hz)  # Align its initial closure spike to a single poll.
            elif phase == "retry":  # Start a genuinely separate effort, if the case specifies one.
                pose = _pose(second, tick - retry, hz)  # Repeated ambiguity gets its own fresh peak.
            # Small independent jitter keeps each pose on the intended side of the starter thresholds.
            # Vary all four channels separately within the intended ranges.
            weights = {name: value + rng.uniform(-0.006, 0.006) for name, value in zip(_CHANNELS, pose)}
        # Poll time advances even when the last observed sequence number is unchanged.
        # Keep each scripted sample on the same timeline through both attempts.
        frames.append({"t": tick / hz, "phase": phase, "valid": valid, "sequence": sequence, "weights": weights})
    return frames  # A single trial must be replayed against one uninterrupted controller state.


def retry_trials(seed: int, repeats: int, hz: int) -> Iterator[tuple[str, str, list[dict]]]:
    """Yield shuffled blocks of scripted first responses and second attempts at 10–240 Hz."""
    if type(seed) is not int or type(repeats) is not int or repeats < 1:  # Reject implicit random seeds.
        raise ValueError("Use an integer seed and a positive integer number of repeats.")  # Forbid empty sessions.
    if type(hz) is not int or not 10 <= hz <= 240:  # Match the original synthetic sampling contract.
        raise ValueError("Use an integer sampling rate from 10 to 240 Hz.")  # Use the CLI limits.
    rng = random.Random(seed)  # Keep the caller's random state independent.
    for _ in range(repeats):  # Balance every block across all conditions.
        block_seed = rng.getrandbits(64)  # Vary noise and response onset between repetitions.
        for case in rng.sample(list(_CASES), len(_CASES)):  # Shuffle without replacement.
            yield case, _CASES[case][0], _frames(case, block_seed, hz)  # Supply the label separately.
