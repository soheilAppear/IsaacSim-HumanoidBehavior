# SPDX-License-Identifier: Apache-2.0

"""Generate paired eye-control trials without a headset, recordings or a simulator.

The five clean cases check basic recognition. The other cases stress closure
spikes, wink cross-talk, uneven effort, interruptions, repeated or missing
samples, blink recovery and one lid offset at rest. Two differently prompted
trials deliberately have identical observations. They expose the limit of what
a classifier can infer from these four channels alone.

The mix of cases is designed to exercise failure paths. It does not estimate
how often a wearer will produce any of these signals.
"""

from __future__ import annotations  # Keep type hints independent of runtime evaluation.

import math  # Round a simulated stall up to a whole polling interval.
import random  # Use an isolated stream for each trial.
from collections.abc import Iterator  # Expose the one-trial-at-a-time interface.

__all__ = ["synthetic_trials"]  # Keep pose construction private to the generator.

# Keep closure and lid tension separate in every synthetic pose.
_CHANNELS = ("EyesClosedL", "EyesClosedR", "LidTightenerL", "LidTightenerR")
_REST = (0.06, 0.05, 0.08, 0.07)  # All four values sit below the release gates.
_BLINK = (0.87, 0.82, 0.68, 0.66)  # High tension alone cannot distinguish blinking.
_SQUINT = (0.12, 0.10, 0.43, 0.41)  # Both lids tighten with the eyes partly open.
_CASES = {  # Map the stress condition to the user's intended gesture.
    "clean_squint": "squint",  # Reference for both forms of asymmetric effort.
    "clean_left_wink": "left_wink",  # Check the more demanding left closure gate.
    "clean_right_wink": "right_wink",  # Check the independent right gate.
    "blink": "blink",  # A normal bilateral blink should issue no command.
    "rest": "rest",  # Quiet baseline for false activations.
    "squint_closure_spike": "squint",  # A brief right closure can seed a sustained turn.
    "matched_right_wink": "right_wink",  # The very same trace can represent an intended wink.
    "tight_left_wink": "left_wink",  # Both lids tighten during a clearly unilateral closure.
    "tight_right_wink_dip": "right_wink",  # A deliberate turn can weaken just as confirmation is due.
    "left_closure_spike": "squint",  # A left-biased effort exceeds the squint symmetry limit.
    "double_spike_squint": "squint",  # A second spike can fool a check for renewed closure.
    "asymmetric_squint": "squint",  # One lid may only just clear its marker.
    "interrupted_squint": "squint",  # Strong average effort hides interruptions.
    "repeated_squint": "squint",  # Polling can return the same packet multiple times.
    "lost_squint": "squint",  # Losing tracking must interrupt an active request.
    "blink_during_squint": "squint",  # A confirmed gesture can pause and resume.
    "shifted_rest": "rest",  # One elevated resting lid can prevent arming.
    "uneven_blink": "blink",  # One eye stays closed slightly longer on reopening.
}


def _pose(case: str, sample: int, hz: int, weak_lid: float) -> tuple[float, ...]:
    """Return a noiseless pose relative to the first response sample."""
    elapsed = sample / hz  # Use seconds for pulse durations and sample indices for single-tick spikes.
    if case == "shifted_rest":  # Carry the offset through arming, prompt and release.
        return 0.06, 0.05, 0.08, 0.19  # The right lid never falls below 0.15.
    if elapsed < 0 or case == "rest":  # Include a response delay after each cue.
        return _REST  # Neutral samples also surround the cue.
    if case in ("blink", "uneven_blink"):  # Keep most of the prompt relaxed.
        if elapsed < 0.14:  # Close both eyes for the same initial pulse.
            return _BLINK  # Both closures exceed the squint ceiling.
        if case == "uneven_blink" and elapsed < 0.45:  # Shorter than the post-blink wink delay.
            return 0.08, 0.42, 0.11, 0.28  # Only the right eye still resembles a wink.
        return _REST  # Reopen before the end of the cue.
    if case == "clean_left_wink":  # Isolate a left closure from opposite-lid tension.
        return 0.68, 0.08, 0.57, 0.12  # Leave the right lid below release.
    if case == "clean_right_wink":  # Keep the opposite eye below its stricter limit.
        return 0.07, 0.58, 0.12, 0.55  # Leave the left lid below release.
    if case == "tight_left_wink":  # Strong asymmetry must still identify this deliberate wink.
        return 0.69, 0.08, 0.64, 0.40  # Both lids support squint but closure strongly favors left.
    if case == "tight_right_wink_dip":  # Strong samples after 0.125 s precede the confirmation dip.
        dip = math.ceil(0.25 * hz) <= sample <= round(0.30 * hz)  # Include the first tick at or after 0.25 s.
        return 0.13, 0.24 if dip else 0.36, 0.43, 0.41  # Keep the wink above its release marker.
    if case == "left_closure_spike":  # Cross the 0.45 left marker, then stay above its 0.35 release.
        return 0.46 if sample == 0 else 0.38, 0.15, 0.43, 0.41  # Even the weaker closure breaks symmetry.
    if case in ("squint_closure_spike", "matched_right_wink", "double_spike_squint"):  # Shared first peak.
        second = case == "double_spike_squint" and sample == round(0.20 * hz)  # Late in a 0.25 s hold.
        return 0.13, 0.31 if sample == 0 or second else 0.24, 0.43, 0.41  # Stay above 0.20 between peaks.
    if case == "asymmetric_squint":  # Vary the weaker lid's effort across repetitions.
        return 0.10, 0.14, 0.46, weak_lid  # Keep eye closure symmetric while effort differs.
    if case == "blink_during_squint" and 0.46 <= elapsed < 0.60:  # Match the isolated blink duration.
        return _BLINK  # Interrupt the hold after the launcher's 0.35 s confirmation.
    return _SQUINT  # Remaining cases alter observation timing or availability.


def _frames(case: str, block_seed: int, hz: int) -> list[dict]:
    """Build one independent trial, including its baseline and release tail."""
    # Share the entire random stream for the two deliberately indistinguishable prompts.
    key = "squint_closure_spike" if case == "matched_right_wink" else case
    rng = random.Random(f"{block_seed}/{key}")  # Changing trial order cannot change the samples.
    onset = round(hz * rng.uniform(0.08, 0.18))  # Align reaction time to a real sample.
    weak_lid = rng.uniform(0.27, 0.36)  # Sweep across the starter threshold over repeated blocks.
    release = round(1.20 * hz)  # Mark the first sample after the displayed prompt.
    gap = max(2, round(0.24 * hz))  # Interrupt effort before a 0.35 s hold can complete.
    last_repeat = onset + math.ceil(0.40 * hz)  # Stall across the first possible confirmation.
    repeat_count = min(round(0.20 * hz), hz // 4 - 1)  # Allow a fresh sample within 0.25 s even at 10 Hz.
    frames = []  # A new list keeps paired runs independent under caller mutation.
    sequence = 0  # Count distinct packets separately from polling ticks.
    for tick in range(-round(0.65 * hz), release + round(0.60 * hz)):  # Allow time to arm and recover.
        # Use indices to avoid clock drift and an off-by-one at the cue or release.
        phase = "arm" if tick < 0 else "prompt" if tick < release else "release"
        sample = tick - onset if phase == "prompt" else -1  # Relax before responding and after release.
        elapsed = sample / hz  # Apply the same response-relative timing at every sample rate.
        valid = not (case == "lost_squint" and 0.50 <= elapsed < 0.85)  # Exceed the 0.25 s stale limit.
        # Keep polling the same sequence until the simulated stall ends.
        duplicate = case == "repeated_squint" and last_repeat - repeat_count < tick <= last_repeat
        if duplicate or not valid:  # Reuse cached readings without inventing a packet.
            weights = frames[-1]["weights"].copy()  # Mutating one replay frame must leave the others intact.
        else:
            sequence += 1  # Every new packet advances the counter exactly once.
            values = _pose(case, sample, hz, weak_lid)  # Compute the signal before adding sensor noise.
            if case == "interrupted_squint" and sample >= 0 and sample % gap == gap - 1:  # End of each burst.
                values = (*values[:3], 0.10)  # Drop just the right lid on a single sample.
            # Jitter each channel independently while keeping the spike inside the symmetry envelope.
            weights = {name: value + rng.uniform(-0.008, 0.008) for name, value in zip(_CHANNELS, values)}
        # Preserve the cue-relative clock even when sample acquisition stalls.
        frames.append({"t": tick / hz, "phase": phase, "valid": valid, "sequence": sequence, "weights": weights})
    return frames  # Each trial is small enough to replay against both decoders.


def synthetic_trials(seed: int, repeats: int, hz: int) -> Iterator[tuple[str, str, list[dict]]]:
    """Yield each case once per independently shuffled block.

    Args:
        seed: Integer controlling order, onset and per-channel jitter.
        repeats: Positive number of complete blocks.
        hz: Integer polling rate between 10 and 240 Hz.

    Yields:
        Case name, intended prompt and the ordered frames for a trial.

    Raises:
        ValueError: The seed, repeat count or sampling rate is invalid.
    """
    if type(seed) is not int:  # A reproducible run must never auto-seed from the system clock.
        raise ValueError("The synthetic seed must be an integer")
    if type(repeats) is not int or repeats < 1:  # Avoid an empty experiment.
        raise ValueError("The number of repeats must be a positive integer")
    if type(hz) is not int or not 10 <= hz <= 240:  # Keep the short blink visible and allocations bounded.
        raise ValueError("The synthetic sampling rate must be an integer from 10 to 240 Hz")
    rng = random.Random(seed)  # Leave the host application's random stream untouched.
    for _ in range(repeats):  # Each block covers the same distribution of prompts.
        block_seed = rng.getrandbits(64)  # Separate frame noise from the ordering stream.
        for case in rng.sample(list(_CASES), len(_CASES)):  # Shuffle without replacement.
            yield case, _CASES[case], _frames(case, block_seed, hz)  # Materialize one trial at a time.
