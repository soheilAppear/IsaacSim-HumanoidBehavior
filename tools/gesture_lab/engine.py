# SPDX-License-Identifier: Apache-2.0

"""Play each labeled trial through the original preview once and score two views of its commands."""

from __future__ import annotations

import json  # Read an explicitly selected local profile without persisting changes.
import math  # Treat missing and invalid duration evidence as unknown.
from collections import Counter  # Summarize the actual preview's gate labels without storing raw readings.
from collections.abc import Iterable  # Consume one trial at a time, including real-time capture.
from dataclasses import replace  # Apply validated numeric eye overrides to a frozen configuration.
from pathlib import Path  # Let the caller choose the local calibration file.

from gesture_lab.guard import WinkGuard  # Experimental output mask, independent of the prompt.
from gesture_lab.runtime import FacialLocomotion, FacialLocomotionConfig  # Use the real hold state machine.
from gesture_lab.runtime.eye_calibration import (
    _validated_retained_overrides,  # Require all stored markers and their release bands.
    calibration_profile_mismatch,  # Reject a known overlap with the saved relaxed state.
    resolve_legacy_profile,  # Share the simulator's read-only calculation of effective settings.
)
from gesture_lab.runtime.face_tracking_input import FaceTrackingSample  # Match the receiver's sample format.
from gesture_lab.scoring import score_trial, summarize  # Apply the same scoring rules to both branches.

# Pin the eye settings from launch_facial_walking.bat for reproducible comparisons.
STARTER = FacialLocomotionConfig(
    preview=True,  # Every output must carry zero velocity.
    control_mode="hold",  # Score only sustained commands that stop on release.
    forward_gesture="squint",  # Do not interpret mouth motion as Forward.
    squint_threshold=0.30,  # Both lid tighteners must reach their activation thresholds.
    squint_release_threshold=0.15,  # Either relaxed lid ends a confirmed hold.
    squint_confirm_s=0.35,  # Isolated qualifying pairs cannot start Forward.
    squint_max_eye_closure=0.55,  # Ignore deep closure during a squint.
    squint_max_eye_difference=0.20,  # Keep large asymmetries out of Forward.
    wink_threshold=0.45,  # The left wink uses the shared closure marker.
    right_wink_threshold=0.30,  # Allow a weaker deliberate right wink.
    right_wink_release_threshold=0.20,  # The right candidate can persist below its start threshold.
    right_wink_confirm_s=0.25,  # Require a longer confirmation on the more sensitive side.
    release_threshold=0.35,  # Default release applies to the left wink.
    eye_open_threshold=0.15,  # Require a clearly open opposite eye for the lowered right marker.
    post_blink_wink_confirm_s=0.50,  # Suppress asymmetric blink tails.
)


def load_config(path: Path | None, *, as_launched: bool = False) -> tuple[FacialLocomotionConfig, str]:
    """Read stored markers, optionally applying the launcher's adjustments to an in-memory copy."""
    if path is None:  # Never search for a wearer's calibration automatically.
        return STARTER, "starter"  # No wearer evidence is expected for the launcher defaults.
    profile = json.loads(path.read_text(encoding="utf-8"))  # Keep all measurements local to this call.
    version = profile.get("schema_version") if isinstance(profile, dict) else None  # Exclude malformed roots.
    if type(version) is not int or version != 1:  # JSON true must not stand in for schema version one.
        raise ValueError("Expected a schema 1 eye calibration profile.")
    summary = profile.get("summary", {})  # A wink-only fit cannot validate a squint experiment.
    if not isinstance(summary, dict) or summary.get("mode") == "winks":
        raise ValueError("Use a completed eye profile that includes squint calibration.")
    overrides = _validated_retained_overrides(profile.get("overrides"))  # Reject missing or extra keys.
    if profile.get("requires_recalibration", False) is not False or calibration_profile_mismatch(profile, overrides):
        raise ValueError("The eye profile requires recalibration before this comparison.")
    config = replace(STARTER, **overrides)  # The allowlist excludes mode, preview and velocity settings.
    if as_launched:  # Keep historical lab comparisons reproducible with their exact stored markers.
        proposed, saved, _ = resolve_legacy_profile(config, profile)  # Keep any legacy adjustment in memory.
        if not calibration_profile_mismatch(saved, saved["overrides"]):  # Match the launcher's final safety check.
            config = proposed  # Never persist a migration from an experiment.
    hold = summary.get("squint_hold_s")  # Older aggregate fits omit temporal evidence.
    if type(hold) not in (int, float) or not math.isfinite(hold) or hold < 0:
        return config, "unknown"  # Missing data cannot prove or disprove a continuous hold.
    return config, "sufficient" if hold + 1e-12 >= config.squint_confirm_s else "short"  # Export only the comparison.


class PreviewStream:
    """Advance one real preview on an unbroken sequence, including any second effort."""

    def __init__(self, config: FacialLocomotionConfig) -> None:
        if not config.preview or config.control_mode != "hold" or config.forward_gesture != "squint":
            raise ValueError("The gesture lab requires squint hold preview.")
        self.controller = FacialLocomotion(config)  # No previous trial may arm or prime this one.
        self.previous = None  # Use a positive nominal timestep on the first tick.
        self.sequence = None  # The first distinct eye packet can begin neutral arming.
        self.received = 0.0  # Track packet time independently of the polling clock.

    def step(self, frame: dict) -> tuple:
        """Return the validated preview command, diagnostics, clock and sampling flags."""
        now = 10.0 + frame["t"]  # Keep pre-cue timestamps positive for the runtime.
        dt = now - self.previous if self.previous is not None else 1 / 60  # Respect jitter and acquisition stalls.
        if dt <= 0:  # Reject time reversal or a second tick with no elapsed time.
            raise ValueError("Gesture samples need strictly increasing timestamps.")
        self.previous = now  # Compute the next delta from this poll.
        number = frame["sequence"]  # Use the receiver's eye clock, independent of mouth updates.
        restarted = self.sequence is not None and number < self.sequence  # A counter regression interrupts coverage.
        changed = number != self.sequence  # Repeated polls may have identical readings and sequence numbers.
        if changed:  # Synthetic traces need the original receive time for duplicate samples.
            self.received = now
        self.sequence = number  # Remember the counter even on an invalid poll.
        age = frame.get("age_s", now - self.received)  # OSC reports the age of the oldest required channel.
        sample = FaceTrackingSample(
            weights=frame["weights"],  # The runtime checks all four values and their bounds.
            valid=frame["valid"],  # Preserve loss of confidence and missing-channel failures.
            reason="eye trial",  # Never export a device name or an external message.
            received_at=now - age,  # Align receive time with our shifted trial clock.
            age_s=age,  # Polling alone cannot refresh a cached sample.
            confidence_upper=frame.get("confidence_upper", 1.0),  # Synthetic signals have known coverage.
            confidence_lower=0.0,  # No mouth channels enter the comparison.
            sequence=number,  # The sample carries only eye data.
            eye_only=True,  # Keep the runtime on its validated upper-face path.
            eye_sequence=number,  # Replaying a duplicate cannot extend confirmation.
        )
        command = self.controller.update(
            sample=sample,  # Exactly one preview update per frame for both views.
            now_s=now,  # Confirmation advances in elapsed seconds.
            dt=dt,  # Match the recorded interval.
            pose=None,  # No robot is attached.
            linear_speed_m_s=0.0,  # Leave simulated translation stationary.
            yaw_speed_rad_s=0.0,  # Leave simulated rotation stationary.
        )
        if command.velocity != (0.0, 0.0, 0.0) or command.state == "fault":  # Fail closed on a preview regression.
            raise RuntimeError("Unexpected motion or controller fault during gesture preview.")
        diagnostic = self.controller.recognition_diagnostics(sample, now_s=now)  # Read the actual calibrated bars.
        valid = diagnostic["valid"] and not restarted  # A reset cannot masquerade as new evidence.
        fresh = valid and changed  # Keep tracking validity independent of the experimental veto.
        return command, diagnostic, now, valid, fresh  # Leave scoring and cue labels outside the recognizer.


def collect_responses(
    frames: list[dict], config: FacialLocomotionConfig, *, include_guard: bool
) -> tuple[list[dict], list[dict], int, dict]:
    """Run one preview before scoring. The optional guard can only remove commands from its own copy."""
    stream = PreviewStream(config)  # Both experiments use the same sample validation and clocks.
    guard = WinkGuard(config.neutral_s) if include_guard else None  # Never stack a veto on the time check.
    baseline, guarded = [], []  # Store only states and timing needed to score this trial.
    blockers = Counter()  # Count each fresh in-cue blocker once, independent of the instructed gesture.
    for frame in frames:  # Never use cue labels to influence recognition.
        command, diagnostic, now, valid, fresh = stream.step(frame)  # Advance the controller once.
        if frame["phase"] == "prompt" and fresh and diagnostic["blocker"] != "none":
            blockers[diagnostic["blocker"]] += 1  # Reuse the exact reason shown by FACE, including release_lids.
        row = {
            "t": frame["t"],  # Keep cue-relative time for latency reporting.
            "phase": frame["phase"],  # Use prompt boundaries only for scoring.
            "valid": valid and not frame.get("tail_gap", False),  # Withhold credit after a truncated release.
            "fresh": fresh,  # Score distinct eye samples separately from poll frequency.
            "ready": command.neutral_ready and diagnostic["gesture"] == "neutral",  # Reject pre-cue effort.
            "action": command.target if command.state == "preview" else None,  # Ignore pending and paused targets.
        }
        baseline.append(row)  # Preserve every original preview action.
        if guard is not None:  # Only the ordinary comparison needs the second view.
            suppressed = guard.observe(command, diagnostic, now, fresh)  # No cue or phase reaches the guard.
            guarded.append({**row, "action": None, "ready": False} if suppressed else row)  # Mask only this view.
    return baseline, guarded, guard.vetoes if guard else 0, dict(blockers)  # Exclude raw eye measurements.


def compare_trial(case: str, prompt: str, frames: list[dict], config: FacialLocomotionConfig = STARTER) -> dict:
    """Compare baseline and guarded actions from identical eye observations on the same clock."""
    baseline, guarded, vetoes, blockers = collect_responses(frames, config, include_guard=True)  # One replay.
    return {
        "case": case,  # Distinguish stress conditions that share the same cue.
        "prompt": prompt,  # The label is introduced after the preview completes.
        "baseline": score_trial(prompt, baseline),  # Measure normal behavior.
        "guarded": score_trial(prompt, guarded),  # Measure the cost of abstaining on ambiguous inputs.
        "vetoes": vetoes,  # Count rejected turn starts separately from misses.
        "cue_blockers": blockers,  # Exclude invalid input and repeated polls from gate counts.
        "fresh": sum(row["fresh"] for row in baseline),  # Report sample quality without raw weights.
        "polls": len(baseline),  # Expose the denominator for duplicate and lost readings.
    }


def run_trials(
    trials: Iterable[tuple[str, str, list[dict]]],
    *,
    source: str,
    seed: int,
    hz: int,
    repeats: int,
    profile: Path | None,
) -> dict:
    """Report scores without raw eye readings, thresholds or profile paths."""
    config, evidence = load_config(profile)  # Validate before opening an optional OSC receiver.
    rows = [compare_trial(case, prompt, frames, config) for case, prompt, frames in trials]  # Keep only scores.
    return {
        "source": source,  # Distinguish constructed traces from guided OSC trials.
        "guard_rule": "strict_majority_v2",  # Distinguish a rejected tie from the earlier inclusive experiment.
        "seed": seed,  # Recreate case order and synthetic noise.
        "hz": hz,  # Requested polling rate, independent of the sender's actual packet rate.
        "repeats": repeats,  # Number of shuffled blocks.
        "profile": "saved" if profile else "starter",  # Exclude wearer-specific values and filenames.
        "squint_hold_evidence": evidence,  # Distinguish amplitude-only profiles from recorded hold durations.
        "baseline": summarize([row["baseline"] for row in rows]),  # Aggregate the unmodified controller.
        "guarded": summarize([row["guarded"] for row in rows]),  # Apply the identical denominator.
        "trials": rows,  # Support paired analysis from derived outcomes alone.
    }
