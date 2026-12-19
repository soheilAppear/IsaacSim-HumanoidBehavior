# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Connect local Steam Link expressions to the humanoid's existing body command path.

Face and gaze are explicitly selected modes. This avoids interpreting a wink's
temporary gaze shift as another walking command. Arm and finger input ownership
is unchanged. The host retains its native balance, stopping, and motion guards.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
import time
from collections import deque  # Retain a bounded set of state transitions only in opt-in practice.
from dataclasses import replace
from pathlib import Path

import carb
from isaacsim.robot.policy.examples.interactive.humanoid.face_tracking_input import (
    SteamLinkFaceInput,
)
from isaacsim.robot.policy.examples.interactive.humanoid.calibration_audio import (
    CalibrationAudio,
)
from isaacsim.robot.policy.examples.interactive.humanoid.eye_calibration import (
    EyeCalibration,
    MIN_SAMPLES,
    PROFILE_FIELDS,
    SQUINT_PROFILE_FIELDS,
    collect_carrying_poses,  # Require the same negative examples as legacy wink easing.
    resolve_legacy_profile,  # Keep preview and offline profile replay on the same migration rules.
    calibration_profile_mismatch,
)
from isaacsim.robot.policy.examples.interactive.humanoid.eye_retry import EyeRetryCoach  # Advisory preview only.
from isaacsim.robot.policy.examples.interactive.humanoid.eye_packet_timing import EyePacketTiming
from isaacsim.robot.policy.examples.interactive.humanoid.eye_study import EyeStudy  # Scores published previews.
from isaacsim.robot.policy.examples.interactive.humanoid.facial_locomotion import (
    FacialLocomotion,
    FacialLocomotionConfig,
)
from isaacsim.robot.policy.examples.interactive.humanoid.gaze_locomotion import (
    GazeLocomotion,
    GazeLocomotionConfig,
)


class FacialLocomotionIntegration:
    """Own the optional face transport, mode switch, and locomotion state machine.

    Args:
        host: Loaded humanoid example providing pose, body buffers, and headset HUD.
    """

    def __init__(self, host) -> None:
        self.host = host
        preview = os.environ.get("G1_FACE_PREVIEW", "1").strip().lower()
        if preview not in ("0", "1", "false", "true", "no", "yes", "off", "on"):
            raise ValueError("G1_FACE_PREVIEW must be a boolean")
        try:
            self.command_attack_s = float(
                os.environ.get("G1_FACE_COMMAND_ATTACK_S", "0.30")
            )
        except ValueError as error:
            raise ValueError(
                "G1_FACE_COMMAND_ATTACK_S must be a finite number from 0.10 to 1.0 seconds"
            ) from error
        if (
            not math.isfinite(self.command_attack_s)
            or not 0.10 <= self.command_attack_s <= 1.0
        ):
            raise ValueError(
                "G1_FACE_COMMAND_ATTACK_S must be a finite number from 0.10 to 1.0 seconds"
            )
        speed_scale = host._teleop_speed_scale
        heading = host._gaze_locomotion.config
        self._study_requested = os.environ.get("G1_FACE_STUDY_PREVIEW", "").strip() == "1"  # Explicit study.
        verify = os.environ.get("G1_FACE_VERIFY_TURNS", "").strip() == "1"  # Separate comparison opt-in.
        self._follow_up = os.environ.get("G1_FACE_FOLLOW_UP", "").strip() == "1"  # Only paired studies use it.
        config = FacialLocomotionConfig(
            verify_turns=self._study_requested and heading.preview and heading.control_mode == "hold" and verify,
            preview=host._gaze_locomotion.config.preview
            or preview in ("1", "true", "yes", "on"),
            control_mode=os.environ.get("G1_FACE_MODE", "hold").strip().lower(),
            forward_gesture=os.environ.get("G1_FACE_FORWARD_GESTURE", "jaw")
            .strip()
            .lower(),
            squint_threshold=float(os.environ.get("G1_FACE_SQUINT_THRESHOLD", "0.30")),
            squint_release_threshold=float(
                os.environ.get("G1_FACE_SQUINT_RELEASE_THRESHOLD", "0.15")
            ),
            squint_confirm_s=float(os.environ.get("G1_FACE_SQUINT_CONFIRM_S", "0.50")),
            squint_max_eye_closure=float(
                os.environ.get("G1_FACE_SQUINT_MAX_EYE_CLOSURE", "0.55")
            ),
            squint_max_eye_difference=float(
                os.environ.get("G1_FACE_SQUINT_MAX_EYE_DIFFERENCE", "0.20")
            ),
            distance_m=float(os.environ.get("G1_FACE_DISTANCE_M", "0.15")),
            turn_degrees=float(os.environ.get("G1_FACE_TURN_DEG", "10")),
            forward_speed=float(os.environ.get("G1_FACE_FORWARD_SPEED", "0.20"))
            * speed_scale,
            backward_speed=float(os.environ.get("G1_FACE_BACKWARD_SPEED", "0.15"))
            * speed_scale,
            lateral_speed=float(os.environ.get("G1_FACE_LATERAL_SPEED", "0.15"))
            * speed_scale,
            yaw_speed=float(os.environ.get("G1_FACE_YAW_SPEED", "0.25")) * speed_scale,
            # Reuse the already validated/scaled heading profile. Each facial
            # activation recreates its motion engine, so configure the source
            # controller rather than patching one transient movement instance.
            heading_hold=heading.heading_hold,
            heading_gain=heading.heading_gain,
            heading_max_yaw_speed=heading.heading_max_yaw_speed,
            heading_filter_s=heading.heading_filter_s,
            activation_threshold=float(
                os.environ.get("G1_FACE_ACTIVATION_THRESHOLD", "0.65")
            ),
            wink_threshold=(
                float(os.environ["G1_FACE_WINK_THRESHOLD"])
                if "G1_FACE_WINK_THRESHOLD" in os.environ
                else None
            ),
            right_wink_threshold=(
                float(os.environ["G1_FACE_RIGHT_WINK_THRESHOLD"])
                if "G1_FACE_RIGHT_WINK_THRESHOLD" in os.environ
                else None
            ),
            right_wink_release_threshold=(
                float(os.environ["G1_FACE_RIGHT_WINK_RELEASE_THRESHOLD"])
                if "G1_FACE_RIGHT_WINK_RELEASE_THRESHOLD" in os.environ
                else None
            ),
            right_wink_confirm_s=(
                float(os.environ["G1_FACE_RIGHT_WINK_CONFIRM_S"])
                if "G1_FACE_RIGHT_WINK_CONFIRM_S" in os.environ
                else None
            ),
            right_mouth_threshold=(
                float(os.environ["G1_FACE_RIGHT_MOUTH_THRESHOLD"])
                if "G1_FACE_RIGHT_MOUTH_THRESHOLD" in os.environ
                else None
            ),
            jaw_threshold=(
                float(os.environ["G1_FACE_JAW_THRESHOLD"])
                if "G1_FACE_JAW_THRESHOLD" in os.environ
                else None
            ),
            pucker_threshold=(
                float(os.environ["G1_FACE_PUCKER_THRESHOLD"])
                if "G1_FACE_PUCKER_THRESHOLD" in os.environ
                else None
            ),
            mouth_side_threshold=(
                float(os.environ["G1_FACE_MOUTH_SIDE_THRESHOLD"])
                if "G1_FACE_MOUTH_SIDE_THRESHOLD" in os.environ
                else None
            ),
            release_threshold=float(
                os.environ.get("G1_FACE_RELEASE_THRESHOLD", "0.25")
            ),
            eye_open_threshold=float(
                os.environ.get("G1_FACE_EYE_OPEN_THRESHOLD", "0.15")
            ),
            confirm_s=float(os.environ.get("G1_FACE_CONFIRM_S", "0.18")),
            post_blink_wink_confirm_s=float(
                os.environ.get("G1_FACE_POST_BLINK_WINK_CONFIRM_S", "0.50")
            ),
            neutral_s=float(os.environ.get("G1_FACE_NEUTRAL_S", "0.25")),
        )
        self.calibration = EyeCalibration(  # Measure sustained holds using the actual active controller delays.
            squint_confirm_s=config.squint_confirm_s,  # Preserve the existing bilateral requirement.
            neutral_s=config.neutral_s,  # Use the launcher's actual post-blink recovery interval.
            wink_delays=(  # Do not assume both eyes use the same confirmation time.
                config.confirm_s,  # Left wink delay.
                config.right_wink_confirm_s or config.confirm_s,  # Follow the controller's right-eye fallback.
                config.post_blink_wink_confirm_s,  # A freshly closed pair requires a longer unilateral hold.
            ),
        )
        self.calibration_audio = CalibrationAudio(
            device_name=os.environ.get(
                "G1_FACE_CALIBRATION_AUDIO_DEVICE",
                "Speakers (Steam Streaming Speakers)",
            )
        )
        profile_path = os.environ.get("G1_FACE_CALIBRATION_FILE", "").strip()
        self.calibration_path = (
            Path(profile_path).expanduser() if profile_path else None
        )
        self.calibrated = False
        self.calibration_required = False
        self.calibration_issue = ""
        self._eye_profile = None
        self._winks_updated = False
        self.controller = FacialLocomotion(self._load_calibration_profile(config))
        self._study_timing: EyePacketTiming | None = None  # Count packet alignment only in an opt-in exercise.
        self._study: EyeStudy | None = None  # No schedule or observations until FACE owns an anchored tick.
        self._study_config = None  # A changed profile cannot inherit a partial score.
        self._study_original = None  # Only an explicitly verified, anchored study needs another recognizer.
        retry = os.environ.get("G1_FACE_RETRY_PREVIEW", "").strip() == "1"  # Preserve the existing practice option.
        self._retry_requested = retry and not self._study_requested  # A retry hint would contradict a scored cue.
        self._retry_coach: EyeRetryCoach | None = None  # Wait until the host has selected the anchored topology.
        self._retry_config = None  # Never carry evidence across calibration or controller changes.
        self._practice_events = deque(maxlen=24)  # No files, face weights, ray coordinates or device names.
        self._practice_start = 0.0  # Elapsed time uses the first event of the current exercise.
        self._practice_tracking = (False, False)  # Gaze ray present and control session ready, independently.
        self.receiver = SteamLinkFaceInput(
            port=int(os.environ.get("G1_FACE_OSC_PORT", "9015")),
            require_squint=config.forward_gesture == "squint",
        )
        self.toggle = GazeLocomotion(GazeLocomotionConfig(preview=True, dwell_s=0.7))
        self.calibration_toggle = GazeLocomotion(
            GazeLocomotionConfig(preview=True, dwell_s=0.7)
        )
        self._cancel_armed = False
        self._cancel_fixation_start = None
        self._cancel_last_update = None
        self.enabled = False
        self.error = None
        self.sample = None
        self.eye_sample = None

    def _validated_profile(
        self, config: FacialLocomotionConfig, profile: dict
    ) -> FacialLocomotionConfig:
        """Apply only measured eye settings after validating the complete configuration."""
        if (
            not isinstance(profile, dict)
            or type(profile.get("schema_version")) is not int
            or profile["schema_version"] != 1
        ):
            raise ValueError("Unsupported eye calibration profile")
        overrides = profile.get("overrides")
        if not isinstance(overrides, dict) or set(overrides) != set(PROFILE_FIELDS):
            raise ValueError(
                "Eye calibration profile has incomplete or unsupported settings"
            )
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            for value in overrides.values()
        ):
            raise ValueError("Eye calibration thresholds must be finite numbers")
        return replace(config, **overrides)

    def _load_calibration_profile(
        self, config: FacialLocomotionConfig
    ) -> FacialLocomotionConfig:
        """Restore a valid profile and reuse measured ranges from older fits.

        The existing squint migration persists its update. A supported adjustment
        to an older right-wink activation is applied in memory so the original
        fitted measurements remain available until the next explicit calibration.
        """
        if self.calibration_path is None:
            return config
        try:
            if not self.calibration_path.exists():
                return config
            profile = json.loads(self.calibration_path.read_text(encoding="utf-8"))
            calibrated = self._validated_profile(config, profile)
        except (OSError, ValueError, TypeError) as error:
            self.calibration_issue = "invalid_range"
            carb.log_warn(f"Eye calibration could not be loaded: {error}")
            return config
        self.calibrated = True
        summary = profile.get("summary")  # A historical fit may predate the explicit invalidation flag.
        needs_fit = (  # Never let an unqualified squint inherit an older claim of successful calibration.
            profile.get("requires_recalibration", False) is not False  # Preserve even a malformed stop flag.
            or (isinstance(summary, dict) and summary.get("mode") == "winks")  # Turns alone cannot fit Forward.
            or calibration_profile_mismatch(profile, profile["overrides"])  # Check carrying rest as well.
        )
        if config.forward_gesture == "squint" and needs_fit:  # Keep unrelated wink and mouth settings usable.
            self._eye_profile = profile  # Retain the original evidence without rewriting it during startup.
            self.calibration_required = True  # Display CALIBRATE FWD until a full explicit fit succeeds.
            return replace(calibrated, squint_enabled=False)  # Older contradictory markers must never arm Forward.
        calibrated, saved, warnings = resolve_legacy_profile(calibrated, profile)  # Validate adjustments in memory.
        for warning in warnings:  # Keep the launcher's existing visibility into rejected migrations.
            carb.log_warn(warning)
        if saved is not profile and calibration_profile_mismatch(saved, saved["overrides"]):
            self._eye_profile = profile  # Preserve the previously validated settings and original measurements.
            carb.log_warn("Keeping previous eye settings. The proposed squint overlaps a saved neutral capture.")
            return self._validated_profile(config, profile)  # Discard the proposal before any profile write.
        if saved is not profile:  # Only a successful aggregate squint refit yields a new persistable profile.
            self._save_calibration_profile(saved)  # The separate right-wink adjustment remains in memory.
        self._eye_profile = saved  # Preserve the original evidence for future explicit calibration.
        return replace(calibrated, squint_enabled=not self.calibration_required)

    @staticmethod
    def _winks_clear_saved_squint(summary: dict, winks: dict) -> bool:
        """Keep both turn activations above the saved squint's closure range.

        Historical summaries omit paired samples. Use the same 0.02 margin over
        the 95th percentile as the legacy wink adjustment, including any earlier
        box-carrying measurements. Missing evidence cannot justify a mixed fit.
        """
        if not isinstance(summary, dict):
            return False
        raw = summary.get("phases", {})
        phases = summary.get("fit_phases", raw)
        if not isinstance(raw, dict) or not isinstance(phases, dict):
            return False
        captures = [phases.get("squint")]
        carrying = collect_carrying_poses(raw, phases)  # Carrying at rest can also mimic an intentional wink.
        if carrying is None:  # A carrying neutral alone cannot qualify an easier wink.
            return False
        captures.extend(source[phase] for phase, source in carrying)  # Validate both closures in each recorded pose.
        for stats in captures:
            if not isinstance(stats, dict) or type(stats.get("count")) is not int or stats["count"] < MIN_SAMPLES:
                return False
            channels = stats.get("channels")
            for eye, key in (("EyesClosedL", "wink_threshold"), ("EyesClosedR", "right_wink_threshold")):
                channel = channels.get(eye) if isinstance(channels, dict) else None
                if not isinstance(channel, dict):
                    return False
                values = [channel.get(name) for name in ("p05", "p20", "p50", "p95")]
                if any(type(value) not in (int, float) or not 0 <= value <= 1 for value in values):
                    return False
                if values != sorted(values) or winks[key] < values[-1] + 0.02:
                    return False
        return True

    def _apply_separate_wink_fit(self, status: dict) -> None:
        """Keep independently qualified turns when the final squint fit fails."""
        summary = status.get("summary") or {}
        winks = summary.get("validated_wink_overrides")
        if not isinstance(winks, dict) or set(winks) != PROFILE_FIELDS - SQUINT_PROFILE_FIELDS:
            return
        config = self.controller.config
        # Keep the prior measured squint and its provenance. With no prior fit,
        # keep the starter bars for feedback and require a fit before Forward.
        if self._eye_profile is None:
            overrides = {name: getattr(config, name) for name in SQUINT_PROFILE_FIELDS}
            overrides.update(
                right_squint_threshold=self.controller._squint_threshold_for("LidTightenerR"),
                right_squint_release_threshold=self.controller._release_for("LidTightenerR"),
            )
            profile = {"schema_version": 1, "summary": {"mode": "winks"}, "overrides": overrides}
        else:
            profile = self._eye_profile
        needs_forward = self.calibration_required or self._eye_profile is None
        if not needs_forward and not self._winks_clear_saved_squint(profile.get("summary"), winks):
            carb.log_warn("Keeping the previous eye profile. New turns could conflict with the saved squint.")
            return
        profile = {
            **profile,
            "overrides": {**profile["overrides"], **winks},
            "requires_recalibration": needs_forward,
            "wink_fit": {  # Keep the source of the new turn evidence distinct from the retained squint summary.
                "source": "labeled_samples",  # These markers come from the latest full capture.
                "squint_issue": status["issue"],  # Explain why the corresponding Forward fit was rejected.
                "wink_hold_s": summary.get("wink_hold_s"),  # Keep only the two measured durations.
            },
        }
        updated = self._validated_profile(config, profile)
        self.controller = FacialLocomotion(replace(updated, squint_enabled=not needs_forward))
        self.calibrated, self.calibration_required = True, needs_forward
        self._winks_updated = True
        self._save_calibration_profile(profile)

    def _apply_calibration_result(self) -> None:
        """Install a successful fit and atomically persist its threshold summary."""
        result = self.calibration.status()["result"]
        try:
            profile = {"schema_version": 1, **result}
            config = self._validated_profile(self.controller.config, profile)
        except (ValueError, TypeError) as error:
            self.calibration_issue = "invalid_range"
            carb.log_warn(f"Eye calibration settings were rejected: {error}")
            return
        self.calibration_issue = ""
        self._save_calibration_profile(profile)
        self.controller = FacialLocomotion(replace(config, squint_enabled=True))
        self.calibrated = True
        self.calibration_required = False
        self.set_enabled(False)

    def _check_calibration_baseline(self) -> None:
        """Suspend squint Forward if a completed neutral phase contradicts its thresholds.

        A failed or interrupted fit can establish that lid tightening is
        unreliable. The last validated wink and lip settings remain usable
        once the operator re-enables FACE after calibration.
        """
        if self.calibration_required or self.controller.config.forward_gesture != "squint":
            return
        status = self.calibration.status()
        # The starter normally shares one pair of thresholds between both eyes.
        # Use the effective values used to start and stop Forward during a hold.
        overrides = {
            "squint_threshold": self.controller._squint_threshold_for("LidTightenerL"),
            "right_squint_threshold": self.controller._squint_threshold_for(
                "LidTightenerR"
            ),
            "squint_release_threshold": self.controller._release_for("LidTightenerL"),
            "right_squint_release_threshold": self.controller._release_for(
                "LidTightenerR"
            ),
        }
        if not calibration_profile_mismatch(status, overrides):
            return
        self.calibration_required = True
        self.controller = FacialLocomotion(replace(self.controller.config, squint_enabled=False))
        self.set_enabled(False)
        carb.log_warn(
            "Squint Forward disabled because it overlaps relaxed eyes. Re-enable FACE to use the other gestures."
        )
        if self.calibrated and self.calibration_path is not None:
            try:
                profile = json.loads(self.calibration_path.read_text(encoding="utf-8"))
                self._validated_profile(self.controller.config, profile)
                profile["requires_recalibration"] = True
                profile["invalidation"] = {
                    "reason": "neutral_overlap",
                    "summary": status.get("summary"),
                }
                self._save_calibration_profile(profile)
            except (OSError, ValueError, TypeError) as error:
                carb.log_warn(f"Could not persist eye-profile invalidation: {error}")

    def _save_calibration_profile(self, profile: dict) -> None:
        """Atomically save an already validated fit or aggregate-based threshold update."""
        self._eye_profile = profile
        temporary = None
        if self.calibration_path is not None:
            try:
                self.calibration_path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    mode="w",
                    encoding="utf-8",
                    dir=self.calibration_path.parent,
                    suffix=".tmp",
                    delete=False,
                ) as stream:
                    temporary = Path(stream.name)
                    json.dump(profile, stream, indent=2, allow_nan=False)
                    stream.write("\n")
                os.replace(temporary, self.calibration_path)
                temporary = None
            except (OSError, ValueError, TypeError) as error:
                self.calibration_issue = "save_failed"
                carb.log_warn(
                    f"Eye calibration is active for this session but could not be saved: {error}"
                )
            finally:
                if temporary is not None:
                    try:
                        temporary.unlink(missing_ok=True)
                    except OSError as error:
                        carb.log_warn(
                            f"Eye calibration temporary file cleanup failed: {error}"
                        )

    def start_calibration(self) -> dict:
        """Explicitly measure relaxed eyes, blinks, both winks, and gentle squint.

        A fresh run measures all five phases even when a saved profile exists.
        Repeating the request during capture returns the current status and keeps
        the original cue timing. If only squint fails, independently qualified
        winks may replace the prior pair when they clear any retained squint.

        Returns:
            Current phase, timing, and calibration state.

        Raises:
            RuntimeError: If XR or the squint Forward configuration is unavailable,
                or if the calibration session cannot start.
        """
        if self.calibration.active:
            return self.calibration.status()
        self._winks_updated = False
        self.set_enabled(False)
        if not self._session_ready():
            self.calibration_issue = "tracking"
            raise RuntimeError("Connect XR and play the scene before eye calibration")
        if self.controller.config.forward_gesture != "squint":
            self.calibration_issue = "profile"
            raise RuntimeError(
                "Start the facial launcher with the squint Forward profile before eye calibration"
            )
        self.calibration_issue = ""
        self.calibration_audio.reset()
        try:
            retained = self._eye_profile if not self.calibration_required else None  # Only an eligible prior fit.
            self.calibration.start(  # Check any candidate fallback winks against the actual retained Forward.
                now_s=time.monotonic(), fallback_overrides=retained["overrides"] if retained is not None else None
            )
        except ValueError as error:
            self.calibration_issue = "profile"
            raise RuntimeError(
                f"Eye calibration could not start: {error}. Retry calibration."
            ) from error
        # CALIBRATE and CANCEL occupy the same rectangle. Neither a desktop
        # start nor an already dwelling gaze may carry its fixation across it.
        self.calibration_toggle.reset()
        self._cancel_armed = False
        self._cancel_fixation_start = self._cancel_last_update = None
        self.calibration_audio.update(self.calibration.status())
        return self.calibration.status()

    def cancel_calibration(self, *, reason: str = "operator_cancelled") -> dict:
        """End collection immediately and leave facial locomotion disarmed."""
        self.calibration.cancel(reason=reason)
        self._check_calibration_baseline()
        self.calibration_audio.update(self.calibration.status())
        self.set_enabled(False)
        return self.calibration.status()

    def _practice_enabled(self) -> bool:
        """Require an opt-in, fixed-base squint exercise for both the hints and the recent event history."""
        config = self.controller.config  # Apply the current profile after any completed calibration.
        return (  # All conditions must hold before observing any exercise.
            (self._retry_requested or self._study_requested)  # Leave ordinary FACE and gaze sessions unchanged.
            and self.host._gaze_locomotion.config.preview  # Face preview alone permits a moving gaze mode.
            and config.preview and self.host._g1_locomotion == "stationary"  # Require a fixed base.
            and config.control_mode == "hold" and config.forward_gesture == "squint" and config.squint_enabled
            and not self.calibration.active and not self.calibration_required and not self.calibration_issue
        )

    def _record_practice(self, now_s: float, event: str, diagnostics: dict) -> None:
        """Keep the last 24 changes to the eye, session and ownership state without retaining measurements."""
        command = self.controller.command  # Capture what actually happened, even for a disputed turn.
        ray_present, session_ready = self._practice_tracking  # Reuse the values from the original dispatch tick.
        entry = {  # Copy categorical decisions only, using a fixed list of allowed fields.
            "event": event,  # Distinguish facial input from a gaze toggle or a controller takeover.
            "ray_present": ray_present,  # A missing gaze ray alone need not interrupt an expression.
            "session_ready": session_ready,  # The XR session is a separate requirement.
            "sample_valid": diagnostics["valid"],  # Do not confuse an invalid face with a missing gaze ray.
            "gesture": diagnostics["gesture"],  # Observed expression before any hint is displayed.
            "gate": diagnostics["blocker"],  # Keep the recognition gate even when a hint replaces its text.
            "state": command.state,  # Distinguish a confirming candidate from a preview.
            "target": command.target,  # A pending target does not imply an activation.
            "hint": self._retry_coach.status()["hint"] if self._retry_coach else None,  # Never repoll the receiver.
        }
        if not self._practice_events:  # Establish a relative clock for this exercise.
            self._practice_start = now_s  # Expose only relative timing for this exercise.
        elif entry == self._practice_events[-1][1]:  # Ignore unchanged states.
            return  # A long hold should not overwrite the transition that explains it.
        elapsed_ms = round((now_s - self._practice_start) * 1000)  # Align the ray, gesture and handoff.
        self._practice_events.append((elapsed_ms, entry))  # Oldest event drops out at the fixed limit.

    def _eye_sequence(self) -> int:
        """Count a complete eye packet once, even if the mouth updates later."""
        sequence = getattr(self.sample, "eye_sequence", None)  # Prefer the receiver's independent eye clock.
        if type(sequence) is int and sequence >= 0:  # Zero is a legitimate initial counter.
            return sequence  # A mouth-only refresh cannot advance an eye timer.
        return self.sample.sequence  # Older inputs expose only a complete-face counter.

    def _update_study(self, diagnostics: dict, now_s: float, eligible: bool, dt: float | None) -> None:
        """Score the already dispatched command without requesting new input or writing control state."""
        config = self.controller.config  # Keep thresholds fixed across both blocks.
        gaze = self.host._gaze_locomotion.config  # A gaze profile change also ends the comparison.
        if not eligible or gaze.control_mode != "hold":  # Cues must yield to brakes, XR loss and calibration.
            if self._study is not None:  # Do not start a study while the input is unavailable.
                self._study.interrupt(diagnostics["blocker"] if not eligible else "gaze_mode")
                self._study_timing.finish()  # Remove pending times immediately when the study is interrupted.
            self._study_original = None  # No background comparison after an interruption.
            return
        if self._study is None:  # Create a schedule only on a valid FACE tick.
            self._study = EyeStudy(  # One clock and one set of visible instructions for the entire comparison.
                config.neutral_s,  # Keep the same neutral hold even during a repeat.
                config.max_sample_age_s,  # Use the actual face stream's expiration limit.
                compare_original=config.verify_turns,  # Compare on exactly the same receiver packets.
                follow_up=config.verify_turns and self._follow_up,  # Never alter ordinary preview or walking.
            )
            self._study_timing = EyePacketTiming()  # Start on the first eligible FACE observation.
            self._study_config = (config, gaze)  # The immutable pair identifies these preview settings.
            if config.verify_turns:  # The reference differs only in how it confirms disputed turns.
                self._study_original = FacialLocomotion(replace(config, verify_turns=False))  # Preview only.
        if self._study_config != (config, gaze):  # Do not compare gestures across different settings.
            self._study.interrupt("profile_changed")  # A fresh FACE activation will discard this schedule.
        original = None  # Missing reference evidence interrupts a verified study instead of counting as silence.
        if self._study_original is not None and self._study.phase not in ("complete", "interrupted"):
            if dt is not None:  # Never approximate the physics step or poll the receiver a second time.
                original = self._study_original.update(
                    sample=self.sample,  # Reuse the identical full-face or upper-face snapshot.
                    now_s=now_s,  # Keep split-packet timing identical between controllers.
                    dt=dt,  # Preserve the simulation step independently of the observation clock.
                    pose=None,  # The comparison has no body or measured state.
                    linear_speed_m_s=0.0,  # Only the displayed preview was dispatched.
                    yaw_speed_rad_s=0.0,  # There is no motion sink for the comparison.
                )
        if self._study.phase not in ("complete", "interrupted"):  # Never poll or record after the results page.
            self._study_timing.observe(self.sample, now_s)  # Count once, even when two controllers see this input.
        self._study.observe(  # The prompt is never an input to facial recognition.
            self.controller.command, diagnostics, now_s, self._eye_sequence(), self._practice_tracking[0],
            original=original,  # The second decision goes exclusively to the scorer.
        )
        if self._study.phase in ("complete", "interrupted"):  # Retain aggregates alone after the exercise.
            self._study_timing.finish()  # Preserve counts only, including any optional repeat trials.
            self._study_original = None  # A completed run must not keep processing a wearer's gestures.
        diagnostics["study_cue"] = self._study.cue  # Change only the phase label after scoring.

    def _update_retry_hint(self, diagnostics: dict, now_s: float) -> str | None:
        """Read the existing display packet after the controller has published its command."""
        config = self.controller.config  # Read the active profile, including any completed calibration.
        gaze = self.host._gaze_locomotion.config  # Face preview alone can coexist with physical gaze controls.
        if self.controller.command.state == "unavailable":  # A receiver interruption cancels any pending retry.
            self._retry_coach = None  # An ineligible mode cannot retain a previous hint.
            return None  # Do not mask an existing availability warning.
        if self._retry_coach is None or self._retry_config != (config, gaze):  # New thresholds require new evidence.
            self._retry_coach = EyeRetryCoach(config.neutral_s, config.max_sample_age_s)  # Match controller timing.
            self._retry_config = (config, gaze)  # Both immutable configs describe this preview session.
        # The observer consumes this exact command once, after the host has applied its preview velocity.
        # Consult the observer once on this tick and return just the display key.
        return self._retry_coach.observe(self.controller.command, diagnostics, now_s, self._eye_sequence())["hint"]

    def _show_eye_diagnostics(
        self,
        now_s: float,
        button_progress: float = 0.0,
        *,
        practice_event: str | None = None,
        dt: float | None = None,
        ray_present: bool = False,  # Existing receiver observation only. Never read gaze a second time.
    ) -> None:
        """Display current validated signals and the guided phase using existing samples."""
        diagnostics = self.controller.recognition_diagnostics(self.sample, now_s=now_s)
        diagnostics["calibrated"] = self.calibrated
        diagnostics["calibration_required"] = self.calibration_required
        diagnostics["eye_only"] = self.sample is not None and self.sample.eye_only
        if self.calibration.active and self.eye_sample is not None:
            # Calibration has its own eye sequence and never requests movement.
            diagnostics["valid"] = self.eye_sample.valid
            diagnostics["gesture"] = "calibration"
            for name, bar in diagnostics.get("bars", {}).items():
                bar["value"] = (
                    self.eye_sample.weights.get(name, 0.0)
                    if self.eye_sample.valid
                    else 0.0
                )
        can_observe = False  # Give every existing safety and session warning priority over optional guidance.
        if (
            self.host._articulation_health_fault is not None
            or self.controller.command.state == "fault"
        ):
            diagnostics["blocker"] = "fault"
        elif not self._session_ready():
            diagnostics["blocker"] = "session"
        elif not diagnostics["valid"]:
            # Use the sample that supplied the bars. A missing eye stream cannot
            # be corrected by squinting harder or changing the calibration.
            displayed_sample = self.eye_sample if self.calibration.active else self.sample
            diagnostics["blocker"] = {
                "Eye tracking is stale": "eye_feed",
                "Waiting for Steam Link face OSC": "eye_feed",
                "Discarding face data after callback interruption": "eye_feed",
                "Upper-face tracking confidence is low": "eye_confidence",
            }.get(getattr(displayed_sample, "reason", ""), "tracking")
        elif self.host._keyboard_brake:
            diagnostics["blocker"] = "brake"
        elif not self.enabled:
            diagnostics["blocker"] = "disabled"
        else:
            can_observe = practice_event == "face"  # Skip toggles and other display-only ticks.
        delivery = getattr(self.host, "_delivery_challenge", None)  # Available only in the opt-in shelf task.
        if can_observe and getattr(delivery, "eye_study", None) is not None:
            config = self.controller.config  # Keep the actual configured markers and mode.
            if config.forward_gesture == "squint" and config.control_mode == "hold" and config.squint_enabled:
                try:
                    delivery.eye_study.offer(  # The hand observer joins this single result later in the same tick.
                        self.controller.command,  # Preserve the production action, including a competing turn.
                        diagnostics,  # Read already validated bars before adding any guidance text.
                        now_s,  # Use FACE's clock, independent of physics simulation speed.
                        self.sample.eye_sequence,  # Mouth-only completions cannot inflate eye coverage.
                        ray_present,  # A missing ray is an observation, never a movement instruction.
                        preview=config.preview,  # Keep preview and walking measurements distinct.
                        profile_token=id(self.controller),  # Never pool two fits or expose the identifier.
                    )
                except Exception as error:  # Optional analysis cannot block or override a published command.
                    delivery.eye_study = None  # Keep the ordinary delivery active after a measurement failure.
                    carb.log_warn(f"Delivery eye comparison stopped ({type(error).__name__})")  # No sensor data.
        practice = practice_event is not None and self._practice_enabled()  # Include interrupted practice ticks.
        if self._study_requested and practice_event == "face":  # Never collect while another input owns the body.
            self._update_study(diagnostics, now_s, practice and can_observe, dt)  # Read-only, after dispatch.
        hint = None  # Existing tracking, brake and session warnings always have priority.
        if self._retry_requested and practice and can_observe:  # Keep scheduled exercises free of coaching.
            hint = self._update_retry_hint(diagnostics, now_s)  # Only a controller update can contribute evidence.
        else:
            self._retry_coach = None  # Do not resume an interrupted exercise on the next good packet.
        if self._retry_requested and practice:  # Guided checks retain only the ten result rows.
            self._record_practice(now_s, practice_event, diagnostics)  # Read the original blocker before replacement.
        if hint:  # Use the original gate for every ordinary preview.
            diagnostics["blocker"] = hint  # Leave the actual action label and every motion buffer unchanged.
        calibration = self.calibration.status()
        calibration["winks_updated"] = self._winks_updated
        calibration["button_progress"] = button_progress
        if self.calibration_issue:
            calibration["issue"] = self.calibration_issue
            calibration["state"] = "failed"
        self.calibration_audio.update(calibration)
        calibration["audio_error"] = self.calibration_audio.status().get("error")
        self.host._gaze_controls.update_eye_diagnostics(
            diagnostics, calibration=calibration, now_s=now_s
        )

    def start(self) -> None:
        """Open the exclusive loopback receiver without preventing normal gaze use on failure."""
        self.close()
        self.calibration_audio.reset()
        self.error = None
        try:
            self.receiver.start()
        except OSError as error:
            self.error = str(error)
            carb.log_warn(
                f"Face tracking unavailable: {error}. Close any other receiver on the OSC port and reload."
            )

    def close(self) -> None:
        """Release the socket and require explicit facial rearming after scene reload."""
        self.receiver.close()
        self.reset(reason="scene_closed")
        self.calibration_audio.close()
        self.sample = None

    def reset(self, *, reason: str = "control_reset") -> None:
        """Disarm on timeline/reset/recenter events and discard incomplete gestures."""
        self.enabled = False
        self.controller.reset()
        self._retry_coach = None  # Clear any previous hint on timeline changes and recentering.
        self._study_timing = None  # Discard timing on the same boundary as the exercise.
        self._study = None  # A reset discards all trial history, including a finished score.
        self._study_config = None  # Do not retain a previous session's settings.
        self._study_original = None  # Drop comparison history on scene resets too.
        self._practice_events.clear()  # Reset and scene closure end the local practice history.
        self.toggle.reset()
        self.calibration_toggle.reset()
        if self.calibration.status()["state"] == "running":
            self.calibration.cancel(reason=reason)
            self._check_calibration_baseline()
            self.calibration_audio.update(self.calibration.status())
        else:
            self.calibration_audio.reset()
        self.host._gaze_controls.update_face_toggle(False, 0.0)

    def set_enabled(self, enabled: bool) -> dict:
        """Switch body ownership and zero old intent before requiring a neutral face."""
        if type(enabled) is not bool:
            raise TypeError("Facial control enabled must be a boolean")
        if enabled and self.error is not None:
            raise RuntimeError(f"Facial tracking receiver unavailable: {self.error}")
        if enabled and self.calibration.status()["state"] == "running":
            raise RuntimeError(
                "Finish or cancel eye calibration before enabling facial movement"
            )
        self.enabled = enabled
        self.controller.reset()
        self._retry_coach = None  # Disarming, stick overrides and calibration all end a retry.
        self._study_original = None  # Start the comparison from the same disarmed state as the visible preview.
        if enabled:  # A deliberate restart creates a separate run with a new order.
            self._study_timing = None  # New FACE activation, new observation window.
            self._study = None  # Never mix two activations.
            self._study_config = None  # Capture settings only after the next valid packet.
        elif self._study is not None:  # Leave completed results readable after FACE OFF until reset.
            self._study_timing.finish()  # Never carry a pending pair through a handoff.
            self._study.interrupt("disarmed")  # Incomplete checks cannot resume across an ownership change.
        if enabled or self.calibration.active:  # Retain a handoff until the next exercise begins.
            self._practice_events.clear()  # A new session cannot inherit the last session's diagnosis.
        # Changing body ownership ends any fixation on the calibration button.
        # When it reappears, a valid look away must precede a fresh dwell.
        self.calibration_toggle.reset()
        self.host._gaze_locomotion.reset()
        self.host._hybrid_locomotion.reset()
        self.host._controller_locomotion.reset()
        self.host._hybrid_controller_velocity = (0.0, 0.0, 0.0)
        self.host._hybrid_display_status = None
        # Keep measured stop/runaway supervision across mode changes. A new input
        # owner must not erase evidence that the physical body is still moving.
        for name in ("_base_command", "_keyboard_command", "_controller_command"):
            command = getattr(self.host, name, None)
            if command is not None:
                command[:] = 0.0
        self.host._gaze_controls.update_face_toggle(enabled, 0.0)
        return self.status()

    def _cancel_gaze_progress(self, *, hit: bool, valid: bool, now: float) -> float:
        """Time a fresh CANCEL fixation after a tracked look away from the shared button.

        Args:
            hit: Whether the gaze ray intersects the calibration button.
            valid: Whether the ray is usable for this button in the current XR session.
            now: Monotonic time of this gaze update, in seconds.

        Returns:
            Zero while waiting for the look away, then the fraction of the cancel
            dwell completed. A value of one tells the caller to end the run.
        """
        previous = self._cancel_last_update
        self._cancel_last_update = now
        if (
            previous is None
            or not 0 <= now - previous <= self.calibration_toggle.config.max_gaze_gap_s
        ):
            self._cancel_fixation_start = None
        # Before arming, time only valid samples outside the button. Once armed,
        # time only samples on it. Blinks/occlusions clear any unfinished hold.
        if not valid or hit != self._cancel_armed:
            self._cancel_fixation_start = None
            return 0.0
        if self._cancel_fixation_start is None:
            self._cancel_fixation_start = now
        elapsed = now - self._cancel_fixation_start
        if not self._cancel_armed:
            if elapsed >= 0.3:
                self._cancel_armed = True
                self._cancel_fixation_start = None
            return 0.0
        return min(1.0, elapsed / 1.5)

    def _session_ready(self) -> bool:
        """Check XR display/session state without requiring an open-eye gaze ray."""
        tracker = self.host._eye_gaze_tracker
        return bool(
            self.host._physics_ready
            and not self.host._timeline_stopped
            and self.host._articulation_health_fault is None
            and tracker is not None
            and tracker.control_session_ready()
        )

    def update(self, dt: float, ray: tuple | None) -> bool:
        """Poll and optionally own this body's input tick, leaving hands untouched.

        The host supplies this tick's tracked eye ray for the headset buttons.
        A missing ray leaves facial commands such as a wink available.

        Returns:
            True when facial control or a mode handoff supplied the body command.
        """
        now = time.monotonic()
        host = self.host
        self.sample = self.receiver.poll(now_s=now)
        if (
            not self.sample.valid
            and not self.calibration.active
            and self.controller.config.forward_gesture == "squint"
        ):
            # The default profile can still turn or walk forward with healthy eyes
            # when Steam Link loses the mouth. Only the receiver validates that view.
            self.sample = self.receiver.movement_snapshot(self.sample, now_s=now)
        ready = self._session_ready()
        if self._retry_requested or self._study_requested:  # No extra tracking context for the normal launch path.
            self._practice_tracking = (ray is not None, ready)  # Observe the existing dispatch with no new XR read.
        tracker = host._eye_gaze_tracker
        calibrate_hit = False
        calibrate_valid = ray is not None and not self.enabled
        if calibrate_valid:
            calibrate_hit = host._gaze_controls.hit_test_calibration(*ray)
            if calibrate_hit and not host._gaze_controls.hit_test_calibration(
                *ray, max_distance=tracker.control_occlusion_distance(*ray)
            ):
                calibrate_valid = False
        if self.calibration.active:
            button_progress = self._cancel_gaze_progress(
                hit=calibrate_hit, valid=calibrate_valid and ready, now=now
            )
            if button_progress >= 1.0:
                self.cancel_calibration(reason="gaze_cancelled")
                self._show_eye_diagnostics(now)
                return True
            self.eye_sample = self.receiver.eye_snapshot(now_s=now)
            self.calibration.update(self.eye_sample, now_s=now, ready=ready)
            self._check_calibration_baseline()
            for name in ("_base_command", "_keyboard_command", "_controller_command"):
                command = getattr(host, name, None)
                if command is not None:
                    command[:] = 0.0
            host._locomotion_brake = True
            self.toggle.reset()
            host._gaze_controls.update_face_toggle(False, 0.0)
            status = self.calibration.status()
            if status["state"] == "complete":
                self._apply_calibration_result()
            elif status["state"] == "failed" and status["failure_phase"] == "squint":
                self._apply_separate_wink_fit(status)
            self._show_eye_diagnostics(
                now, button_progress if self.calibration.active else 0.0
            )
            return True
        calibration_toggle = self.calibration_toggle.update(
            target="forward" if calibrate_hit else None,
            eye_valid=calibrate_valid,
            ready=ready and not self.enabled,
            now_s=now,
            dt=dt,
            pose=None,
            linear_speed_m_s=0.0,
            yaw_speed_rad_s=0.0,
        )
        button_progress = calibration_toggle.progress if calibrate_hit else 0.0
        if calibration_toggle.activated_action is not None:
            try:
                self.start_calibration()
            except RuntimeError as error:
                carb.log_warn(f"Eye calibration could not start: {error}")
            self._show_eye_diagnostics(now)
            return True
        toggle_hit = False
        toggle_valid = ray is not None
        if ray is not None:
            toggle_hit = host._gaze_controls.hit_test_face_toggle(*ray)
            if toggle_hit and not host._gaze_controls.hit_test_face_toggle(
                *ray, max_distance=tracker.control_occlusion_distance(*ray)
            ):
                toggle_valid = False
        toggle = self.toggle.update(
            target="forward" if toggle_hit else None,
            eye_valid=toggle_valid,
            ready=ready,
            now_s=now,
            dt=dt,
            pose=None,
            linear_speed_m_s=0.0,
            yaw_speed_rad_s=0.0,
        )
        if toggle.activated_action is not None:
            if not self.enabled and self.error is not None:
                carb.log_warn(f"Cannot enable face controls: {self.error}")
            else:
                self.set_enabled(not self.enabled)
                # Do not let a different mode publish in the same switch tick.
                event = "toggle_on" if self.enabled else "toggle_off"  # Distinguish the two gaze handoffs.
                self._show_eye_diagnostics(now, button_progress, practice_event=event)  # Preserve the handoff event.
                return True
        host._gaze_controls.update_face_toggle(
            self.enabled, toggle.progress if toggle_hit else 0.0
        )
        if not self.enabled:
            self._show_eye_diagnostics(now, button_progress)
            return False

        if host._gaze_controller_override_enabled:
            devices = tuple(
                host._get_xr_input_device(f"/user/hand/{side}")
                for side in ("left", "right")
            )
            left, right = (
                host._read_tracked_controller_stick(device) for device in devices
            )
            deadzone = host._controller_locomotion.deadzone
            if (left[0] and max(abs(left[1]), abs(left[2])) > deadzone) or (
                right[0] and abs(right[1]) > deadzone
            ):
                self.set_enabled(False)
                self._show_eye_diagnostics(now, button_progress, practice_event="stick_override")  # Record takeover.
                return True

        pose = None
        linear_speed = yaw_speed = 0.0
        if not self.controller.config.preview and ready:
            base = host._get_g1_base_pose_for_arms()
            if base is not None:
                pose = (float(base[0][0]), float(base[0][1]), float(base[1]))
            linear, angular = host.g1.robot.get_velocities()
            linear = tuple(float(value) for value in host._first_pose_value(linear))
            angular = tuple(float(value) for value in host._first_pose_value(angular))
            if len(linear) != 3 or len(angular) != 3:
                raise ValueError("Invalid facial walking velocity dimensions")
            linear_speed, yaw_speed = math.hypot(linear[0], linear[1]), abs(angular[2])
        command = self.controller.update(
            sample=self.sample,
            now_s=now,
            dt=dt,
            pose=pose,
            linear_speed_m_s=linear_speed,
            yaw_speed_rad_s=yaw_speed,
            ready=ready and not host._keyboard_brake,
            enabled=True,
        )
        host._keyboard_command[:] = 0.0
        host._locomotion_brake = host._keyboard_brake
        for axis, value in enumerate(command.velocity):
            host._controller_command[axis] = value
        if command.stop_immediately or self.controller.config.preview:
            host._base_command[:] = 0.0
        host._navigation_scene.hide()
        host._gaze_controls.update_facial(
            command, forward_gesture=self.controller.config.forward_gesture
        )
        self._show_eye_diagnostics(
            now, button_progress, practice_event="face", dt=dt, ray_present=ray is not None
        )  # Both optional observers receive the existing dispatch without another receiver or tracker read.
        if command.activated_action is not None:
            carb.log_info(
                f"Facial walking: {command.detail} (selection {command.activation_count})"
            )
        if command.state == "fault":
            host._articulation_health_fault = f"facial walking: {command.detail}"
            host._pause_faulted_articulation()
        return True

    def status(self) -> dict:
        """Report input validity and control state without consuming another packet."""
        command = self.controller.command
        return {
            "available": True,
            "enabled": self.enabled,
            "retry_coach": self._retry_coach.status() if self._retry_coach else None,  # Never advance on status reads.
            "verify_turns": self.controller.config.verify_turns,  # Distinguish optional and ordinary preview.
            "practice_study": (  # Include the original run's method even if a later fit changed the controller.
                {
                    **self._study.status(),  # Keep the ten trial scores independent of timing diagnostics.
                    "verify_turns": self._study_config[0].verify_turns,  # Preserve the original method.
                    "packet_timing": self._study_timing.status(),  # Expose only counts and the largest delay.
                }
                if self._study
                else None
            ),
            "practice_events": [  # Copy entries so callers cannot corrupt the retained in-memory explanation.
                {"elapsed_ms": elapsed, **entry} for elapsed, entry in self._practice_events
            ],
            "preview": self.controller.config.preview,
            "control_mode": self.controller.config.control_mode,
            "forward_gesture": self.controller.config.forward_gesture,
            "squint_forward_available": (
                self.controller.config.forward_gesture == "squint" and self.controller.config.squint_enabled
            ),
            "calibrated": self.calibrated,
            "calibration": {**self.calibration.status(), "winks_updated": self._winks_updated},
            "calibration_file": (
                str(self.calibration_path)
                if self.calibration_path is not None
                else None
            ),
            "calibration_issue": self.calibration_issue,
            "calibration_required": self.calibration_required,
            "calibration_audio": self.calibration_audio.status(),
            "state": command.state,
            "detail": command.detail,
            "target": command.target,
            "last_action": command.last_action,
            "activation_count": command.activation_count,
            "velocity": command.velocity,
            "heading": self.controller.heading_status,
            "sample_valid": bool(self.sample is not None and self.sample.valid),
            "eye_only": self.sample is not None and self.sample.eye_only,
            "sample_reason": (
                self.sample.reason if self.sample is not None else "No sample polled"
            ),
            "confidence_upper": (
                self.sample.confidence_upper if self.sample is not None else 0.0
            ),
            "confidence_lower": (
                self.sample.confidence_lower if self.sample is not None else 0.0
            ),
            "weights": dict(self.sample.weights) if self.sample is not None else {},
            "thresholds": {
                "wink": self.controller._threshold_for("turn_left"),
                "left_wink_release": self.controller._release_for("EyesClosedL"),
                "right_wink": self.controller._threshold_for("turn_right"),
                "left_wink_opposite": self.controller._opposite_eye_limit("turn_left"),
                "right_wink_opposite": self.controller._opposite_eye_limit(
                    "turn_right"
                ),
                "wink_eye_difference": self.controller.config.wink_eye_difference,
                "right_wink_release": (
                    self.controller.config.right_wink_release_threshold
                    if self.controller.config.right_wink_release_threshold is not None
                    else self.controller.config.release_threshold
                ),
                "right_wink_confirm_s": (
                    self.controller.config.right_wink_confirm_s
                    if self.controller.config.right_wink_confirm_s is not None
                    else self.controller.config.confirm_s
                ),
                "jaw": (
                    self.controller.config.jaw_threshold
                    if self.controller.config.jaw_threshold is not None
                    else self.controller.config.activation_threshold
                ),
                "squint": self.controller.config.squint_threshold,
                "squint_release": self.controller.config.squint_release_threshold,
                "right_squint": self.controller._squint_threshold_for("LidTightenerR"),
                "right_squint_release": self.controller._release_for("LidTightenerR"),
                "squint_confirm_s": self.controller.config.squint_confirm_s,
                "squint_max_eye_closure": self.controller.config.squint_max_eye_closure,
                "squint_max_eye_difference": self.controller.config.squint_max_eye_difference,
                "pucker": self.controller._threshold_for("back"),
                "mouth_side": self.controller._threshold_for("strafe_left"),
                "right_mouth": self.controller._threshold_for("strafe_right"),
                "release": self.controller.config.release_threshold,
                "eye_open": self.controller.config.eye_open_threshold,
                "confirm_s": self.controller.config.confirm_s,
                "post_blink_wink_confirm_s": self.controller.config.post_blink_wink_confirm_s,
                "neutral_s": self.controller.config.neutral_s,
            },
            "speed_scale": self.host._teleop_speed_scale,
            "command_attack_s": self.command_attack_s,
            "speeds": {
                "forward_m_s": self.controller.config.forward_speed,
                "backward_m_s": self.controller.config.backward_speed,
                "lateral_m_s": self.controller.config.lateral_speed,
                "yaw_rad_s": self.controller.config.yaw_speed,
            },
            "transport": self.receiver.diagnostics(),
            "error": self.error,
        }
