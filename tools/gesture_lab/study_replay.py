# SPDX-License-Identifier: Apache-2.0

"""Cross one disputed squint with gaze availability in the real ten-prompt exercise."""

from __future__ import annotations

from dataclasses import replace  # Change just the verification flag for the simultaneous reference.
from pathlib import Path  # Accept a saved profile only when the operator selects one.

from gesture_lab.engine import PreviewStream, load_config  # Run the production hold classifier without Kit.
from gesture_lab.runtime import FacialLocomotionConfig  # Keep every replay in anchored preview.
from gesture_lab.runtime.eye_study import EyeStudy  # Exercise the same instructions and scoring as the HUD.

RATES = (10, 12, 15, 20, 30, 60, 90, 120)  # Include exact and fractional confirmation boundaries.
_FIELDS = ("EyesClosedL", "EyesClosedR", "LidTightenerL", "LidTightenerR")  # Closures precede tightening.
_REST = (0.06, 0.05, 0.08, 0.07)  # Maintain a quiet baseline and a deliberate release.
_POSES = {
    "squint": (0.12, 0.10, 0.43, 0.41),  # Strong bilateral lid tightening, modest closure.
    "wink_left": (0.68, 0.08, 0.57, 0.12),  # Close one side while relaxing the other.
    "wink_right": (0.07, 0.58, 0.12, 0.55),  # Account for the separate right-eye activation.
    "blink": (0.87, 0.82, 0.68, 0.66),  # Both eyes close briefly, with no movement requested.
}


def _pose(cue: str, elapsed: float, spike: bool) -> tuple[float, ...]:
    """Apply a fixed reaction delay and a constant-duration perturbation independent of the poll rate."""
    if elapsed < 0.40 or (cue == "blink" and elapsed >= 0.55):  # One brief blink after the 400 ms reaction.
        return _REST  # Use both relaxed intervals as real controller input.
    if cue == "squint" and spike:  # Only the first squint in the perturbed run changes.
        return 0.13, 0.31 if elapsed < 0.50 else 0.24, 0.43, 0.41  # A 100 ms peak followed by the release band.
    return _POSES.get(cue, _REST)  # All other signals remain identical across conditions.


def replay(
    config: FacialLocomotionConfig,
    hz: int,
    *,
    spike: bool,
    hide_ray: bool,
    seed: int = 42,
    follow_up: bool = False,
) -> dict:
    """Respond to each visible instruction with independently controlled facial and gaze inputs."""
    stream = PreviewStream(config)  # One controller timeline across all ten responses.
    baseline = PreviewStream(replace(config, verify_turns=False)) if config.verify_turns else None  # Preview only.
    study = EyeStudy(  # Match the visible schedule across conditions and any comparison stream.
        config.neutral_s, config.max_sample_age_s, seed=seed, compare_original=config.verify_turns, follow_up=follow_up
    )
    previous = None  # Detect label transitions after the controller has published its command.
    squints = 0  # The second squint is always an unmodified within-run reference.
    for tick in range(1, (165 if follow_up else 130) * hz + 1):  # Allow up to three extra independent prompts.
        cue = study.cue  # Only this external stimulus generator receives the current instruction.
        if cue != previous:  # Start the response clock when an instruction first becomes visible.
            previous, entered = cue, tick - 1  # The previous poll displayed the new label.
            squints += int(cue == "squint")  # Count trials, never repeated packets.
        pose = _pose(cue, (tick - entered) / hz, spike and squints == 1)  # All conditions use the same clock.
        frame = {  # Deliberately exclude prompt, ray and scoring data from the recognizer.
            "weights": dict(zip(_FIELDS, pose, strict=True)),  # Report only the four required eye channels.
            "valid": True,  # Dropping a gaze ray does not imply stale face packets.
            "sequence": tick,  # Every observation represents a new complete eye packet.
            "t": tick / hz,  # Use elapsed seconds instead of a frame counter for confirmation.
        }
        command, diagnostic, now, _, _ = stream.step(frame)  # Run the production state machine exactly once.
        ray = not (hide_ray and cue == "squint")  # Include every squint, even a separately graded retest.
        original = baseline.step(frame)[0] if baseline else None  # Compare the same samples on the same cue clock.
        study.observe(command, diagnostic, now, tick, ray, original=original)  # Only one command drives the score.
        if study.phase == "interrupted":  # An unarmed baseline cannot count as a successful negative control.
            raise ValueError(f"Exercise stopped ({study.status()['reason']}). Check the profile in anchored preview.")
        if study.phase == "complete":  # Return only the same bounded summary visible from Isaac.
            return {**study.status(), "verify_turns": config.verify_turns}  # Label the choice as the host does.
    raise RuntimeError("The rehearsal did not finish within its time limit.")


def experiment(
    profile: Path | None, *, rates: tuple[int, ...] = RATES, verify_turns: bool = False, follow_up: bool = False
) -> dict:
    """Run matched 2 × 2 comparisons and retain one detailed example and a table of paired differences."""
    config, evidence = load_config(profile, as_launched=True)  # Use the launcher's migration rules without writes.
    config = replace(config, verify_turns=verify_turns)  # Mirror the explicit study choice on both gaze conditions.
    matrix = []  # One summary per polling rate.
    example = None  # Keep the disputed run at 60 Hz for a readable trial-by-trial explanation.
    for hz in rates:  # Use a common seed within and across all comparisons.
        counts = []  # Store matched and unexpected trial counts in the displayed condition order.
        for spike in (False, True):  # Change the first squint only, then repeat the same gaze intervention.
            visible = replay(config, hz, spike=spike, hide_ray=False, follow_up=follow_up)  # Continuous gaze.
            missing = replay(config, hz, spike=spike, hide_ray=True, follow_up=follow_up)  # Identical face samples.
            pairs = zip(visible["results"], missing["results"], strict=True)  # Pair the fixed ten by cue order.
            extras = ()  # A standard ten-prompt run has no follow-up evidence.
            if follow_up:  # Check identical selection, ordering, scoring and timing on the new trial rows too.
                extras = zip(visible["follow_up"]["results"], missing["follow_up"]["results"], strict=True)
            for left, right in (*pairs, *extras):  # At most thirteen rows, always using the same seed.
                differences = {key for key in left if left[key] != right[key]}  # Compare every derived field.
                expected = {"ray_missing", "ray_delta_pp"} if left["prompt"] == "squint" else set()
                if differences != expected:  # Detect both recognition changes and failure to capture the intervention.
                    raise RuntimeError("The paired gaze replay diverged from its planned intervention.")
            for run in (visible, missing):  # Keep the four experimental conditions side by side.
                counts.append((run["matched"], run["unexpected"]))  # Avoid labeling misses as wrong actions.
            if spike and (hz == 60 or example is None):  # Use the first available rate in a shortened test.
                example = missing  # Show both the intentional disturbance and its within-run reference.
                example_hz = hz  # Associate timing values with their actual sampling rate.
        matrix.append((hz, counts))  # Keep counts separate from the detailed run.
    if example is None:  # Do not emit a report with a fabricated empty study.
        raise ValueError("Select at least one polling rate.")
    return {
        "study": example,  # Provide the same bounded data as a completed live study.
        "matrix": matrix,  # No raw signals or disk paths enter the report.
        "hz": example_hz,  # Identify the representative run unambiguously.
        "evidence": evidence,  # State whether a saved hold duration is available.
    }
