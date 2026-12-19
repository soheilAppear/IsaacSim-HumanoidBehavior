# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recognize deliberate face gestures and request supervised walking intent.

Face expressions provide intent only. The existing bounded gaze movement engine
measures travel, heading and settling, while the caller retains the physical gait,
balance guards and all hand controls. No expression updates a robot root pose.
Hold mode moves only while an expression remains held and stops upon relaxation.
Optional step mode commits winks on reopening and mouth gestures on confirmation,
then finishes one short movement independently of expression. Hold mode handles
eye and mouth intent separately: winks take priority over incidental mouth motion,
and a blink pauses a held mouth request until the eyes reopen and it is reconfirmed.
Forward can instead use a sustained bilateral lid-tightener signal, with closure
and asymmetry gates and a fresh eyelid release required after wink turns.
Stale input or lost readiness cancels all
intent. This module owns no sockets, XR devices, scene prims or simulator callbacks.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import TYPE_CHECKING

from isaacsim.robot.policy.examples.interactive.humanoid.gaze_locomotion import GazeLocomotion, GazeLocomotionConfig

if TYPE_CHECKING:
    from isaacsim.robot.policy.examples.interactive.humanoid.face_tracking_input import FaceTrackingSample

__all__ = ["FacialLocomotion", "FacialLocomotionCommand", "FacialLocomotionConfig"]

REQUIRED_WEIGHTS = ("EyesClosedL", "EyesClosedR", "JawDrop", "MouthLeft", "MouthRight", "LipPuckerL", "LipPuckerR")
SQUINT_WEIGHTS = ("LidTightenerL", "LidTightenerR")
EYE_WEIGHTS = ("EyesClosedL", "EyesClosedR") + SQUINT_WEIGHTS
ZERO_VELOCITY = (0.0, 0.0, 0.0)


def _finite(value: object) -> bool:
    """Accept finite real measurements while excluding boolean flags."""
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


@dataclass(frozen=True)
class FacialLocomotionConfig:
    """Configure expression thresholds and short physical movements.

    Speed bounds accept experimental requests, not a claimed trained gait
    envelope. The host separately validates the physical profile and supervises
    measured balance, speed and stopping. Default requests remain conservative.

    Args:
        preview: Publish recognition events with zero physical velocity.
        control_mode: ``hold`` moves while expressive; ``step`` completes a short movement.
        distance_m: Requested projected distance for a forward, back or side step.
        turn_degrees: Requested signed yaw change for a completed wink.
        forward_speed: Body-forward request, at most 0.65 meters per second.
        backward_speed: Reverse request magnitude, at most 0.45 meters per second.
        lateral_speed: Sidestep request magnitude, at most 0.45 meters per second.
        yaw_speed: Turning request magnitude, at most 0.75 radians per second.
        heading_hold: Correct measured heading drift during forward, reverse and sideways requests.
        heading_gain: Proportional heading-error gain, from 0 to 9 inverse seconds.
        heading_max_yaw_speed: Heading-correction cap, from 0 to 0.4 radians per second.
        heading_filter_s: Heading-error filter time constant, from 0.02 to 1 simulation second.
        activation_threshold: Minimum expression weight to begin confirmation.
        wink_threshold: Optional eye-closure activation threshold; None uses the shared threshold.
        left_wink_release_threshold: Optional left-eye release override; None uses release_threshold.
        right_wink_threshold: Optional right-eye activation override; a lower calibration requires the left eye clearly open to start.
        right_wink_release_threshold: Optional right-eye release override; None uses release_threshold.
        right_wink_confirm_s: Optional right-wink confirmation duration; None uses confirm_s.
        left_wink_opposite_threshold: Optional calibrated right-eye limit when starting a left wink.
        right_wink_opposite_threshold: Optional calibrated left-eye limit when starting a right wink.
        wink_eye_difference: Minimum closure difference between the winked and opposite eye.
        jaw_threshold: Optional jaw-opening activation threshold; None uses the shared threshold.
        forward_gesture: ``jaw`` uses mouth opening; ``squint`` uses both lid-tightener signals.
        squint_enabled: Allow the configured squint to request Forward. A contradicted
            calibration disables that gesture while eyelid closure still controls winks.
        squint_threshold: Minimum tightening in both eyelids to begin Forward confirmation.
        squint_release_threshold: Relaxing either eyelid to this value stops held Forward.
        right_squint_threshold: Optional right-lid activation override; None uses squint_threshold.
        right_squint_release_threshold: Optional right-lid release override; None uses squint_release_threshold.
        squint_confirm_s: Sustained bilateral squint confirmation, excluding short blink transients.
        squint_max_eye_closure: Maximum eye-closure weight permitted during a squint.
        squint_max_eye_difference: Maximum left/right eye-closure difference during a squint.
        pucker_threshold: Optional bilateral-pucker activation threshold; None uses the shared threshold.
        mouth_side_threshold: Optional left/right mouth activation threshold; None uses the shared threshold.
        right_mouth_threshold: Optional right-mouth activation override; None uses mouth_side_threshold.
        release_threshold: Maximum weight permitted in neutral and unused channels.
        eye_open_threshold: Maximum eye closure to start/resume mouth motion; active holds tolerate release-band noise.
        confirm_s: Sustained wall-time confirmation on distinct input samples.
        post_blink_wink_confirm_s: Longer hold confirmation for a unilateral wink following a bilateral blink.
        neutral_s: Sustained neutral interval for initial arming and recovery after tracking loss.
            Step mode rearms between commands. Armed hold mode supports direct confirmed gesture changes.
        max_sample_age_s: Maximum accepted receive age and update interruption.
        max_gesture_s: Maximum duration for completing a unilateral wink.
        verify_turns: In preview, recheck competing turns after the longer of the two confirmation windows.

    Raises:
        ValueError: A value is nonfinite, has the wrong type or is outside its range.
    """

    preview: bool = True
    control_mode: str = "hold"
    distance_m: float = 0.15
    turn_degrees: float = 10.0
    forward_speed: float = 0.20
    backward_speed: float = 0.15
    lateral_speed: float = 0.15
    yaw_speed: float = 0.25
    heading_hold: bool = True
    heading_gain: float = 3.0
    heading_max_yaw_speed: float = 0.15
    heading_filter_s: float = 0.15
    activation_threshold: float = 0.65
    wink_threshold: float | None = None
    left_wink_release_threshold: float | None = None
    right_wink_threshold: float | None = None
    right_wink_release_threshold: float | None = None
    right_wink_confirm_s: float | None = None
    left_wink_opposite_threshold: float | None = None
    right_wink_opposite_threshold: float | None = None
    wink_eye_difference: float = 0.0
    jaw_threshold: float | None = None
    forward_gesture: str = "jaw"
    squint_threshold: float = 0.55
    squint_release_threshold: float = 0.30
    right_squint_threshold: float | None = None
    right_squint_release_threshold: float | None = None
    squint_confirm_s: float = 0.50
    squint_max_eye_closure: float = 0.55
    squint_max_eye_difference: float = 0.20
    pucker_threshold: float | None = None
    mouth_side_threshold: float | None = None
    right_mouth_threshold: float | None = None
    release_threshold: float = 0.25
    eye_open_threshold: float = 0.15
    confirm_s: float = 0.18
    post_blink_wink_confirm_s: float = 0.5
    neutral_s: float = 0.25
    max_sample_age_s: float = 0.25
    max_gesture_s: float = 2.0
    squint_enabled: bool = True
    verify_turns: bool = False  # Optional anchored experiment for competing bilateral tightening and wink signals.

    def __post_init__(self) -> None:
        """Validate settings before any gesture can request movement."""
        if type(self.preview) is not bool:
            raise ValueError("preview must be a boolean")
        if type(self.heading_hold) is not bool:
            raise ValueError("heading_hold must be a boolean")
        if type(self.squint_enabled) is not bool:
            raise ValueError("squint_enabled must be a boolean")
        if type(self.verify_turns) is not bool:  # A nonempty string must never silently change recognition.
            raise ValueError("verify_turns must be a boolean")
        if self.verify_turns and (not self.preview or self.control_mode != "hold" or self.forward_gesture != "squint"):
            raise ValueError("verify_turns requires a squint hold preview")  # Exclude every walking configuration.
        if self.control_mode not in ("hold", "step"):
            raise ValueError("control_mode must be hold or step")
        if self.forward_gesture not in ("jaw", "squint"):
            raise ValueError("forward_gesture must be jaw or squint")
        for name, lower, upper in (
            ("distance_m", 0.01, 1.0),
            ("turn_degrees", 1.0, 45.0),
            ("forward_speed", 0.01, 0.65),
            ("backward_speed", 0.01, 0.45),
            ("lateral_speed", 0.01, 0.45),
            ("yaw_speed", 0.01, 0.75),
            ("heading_gain", 0.0, 9.0),
            ("heading_max_yaw_speed", 0.0, 0.4),
            ("heading_filter_s", 0.02, 1.0),
            ("activation_threshold", 0.40, 1.0),
            ("release_threshold", 0.0, 0.50),
            ("eye_open_threshold", 0.0, 0.35),
            ("squint_threshold", 0.05, 1.0),
            ("squint_release_threshold", 0.0, 0.50),
            ("squint_confirm_s", 0.30, 1.0),
            ("squint_max_eye_closure", 0.10, 0.80),
            ("squint_max_eye_difference", 0.0, 0.50),
            ("wink_eye_difference", 0.0, 1.0),
            ("confirm_s", 0.08, 1.0),
            ("post_blink_wink_confirm_s", 0.08, 5.0),
            ("neutral_s", 0.10, 1.0),
            ("max_sample_age_s", 0.05, 1.0),
            ("max_gesture_s", 0.40, 5.0),
        ):
            value = getattr(self, name)
            if not _finite(value) or not lower <= value <= upper:
                raise ValueError(f"{name} must be finite and in [{lower}, {upper}]")
        if self.release_threshold >= self.activation_threshold:
            raise ValueError("release_threshold must be smaller than activation_threshold")
        if self.squint_release_threshold >= self.squint_threshold:
            raise ValueError("squint_release_threshold must be smaller than squint_threshold")
        for name in ("jaw_threshold", "pucker_threshold", "mouth_side_threshold"):
            value = getattr(self, name)
            if value is None:
                continue
            if not _finite(value) or not 0.40 <= value <= 1.0:
                raise ValueError(f"{name} must be None or finite and in [0.4, 1.0]")
            if self.release_threshold >= value:
                raise ValueError(f"release_threshold must be smaller than {name}")
        for name, lower, upper in (
            ("wink_threshold", 0.05, 1.0),
            ("left_wink_release_threshold", 0.0, 0.50),
            ("right_wink_threshold", 0.05, 1.0),
            ("right_wink_release_threshold", 0.0, 0.50),
            ("right_wink_confirm_s", 0.08, 1.0),
            ("left_wink_opposite_threshold", 0.0, 0.98),
            ("right_wink_opposite_threshold", 0.0, 0.98),
            ("right_squint_threshold", 0.05, 1.0),
            ("right_squint_release_threshold", 0.0, 0.50),
            ("right_mouth_threshold", 0.40, 1.0),
        ):
            value = getattr(self, name)
            if value is not None and (not _finite(value) or not lower <= value <= upper):
                raise ValueError(f"{name} must be None or finite and in [{lower}, {upper}]")
        left_activation = self.wink_threshold if self.wink_threshold is not None else self.activation_threshold
        left_release = (
            self.left_wink_release_threshold if self.left_wink_release_threshold is not None else self.release_threshold
        )
        if left_release >= left_activation:
            raise ValueError("Effective left-eye release must be smaller than its activation threshold")
        right_activation = self.right_wink_threshold
        if right_activation is None:
            right_activation = self.wink_threshold if self.wink_threshold is not None else self.activation_threshold
        right_release = (
            self.right_wink_release_threshold
            if self.right_wink_release_threshold is not None
            else self.release_threshold
        )
        if right_release >= right_activation:
            raise ValueError("Effective right-eye release must be smaller than its activation threshold")
        for name, opposite_activation in (
            ("left_wink_opposite_threshold", right_activation),
            ("right_wink_opposite_threshold", left_activation),
        ):
            value = getattr(self, name)
            if value is not None and value > opposite_activation - 0.02 + 1e-12:
                raise ValueError(f"{name} must stay at least 0.02 below opposite-eye activation")
        right_squint_activation = (
            self.right_squint_threshold if self.right_squint_threshold is not None else self.squint_threshold
        )
        right_squint_release = (
            self.right_squint_release_threshold
            if self.right_squint_release_threshold is not None
            else self.squint_release_threshold
        )
        if right_squint_release >= right_squint_activation:
            raise ValueError("Effective right-squint release must be smaller than its activation threshold")
        if self.right_mouth_threshold is not None and self.release_threshold >= self.right_mouth_threshold:
            raise ValueError("release_threshold must be smaller than right_mouth_threshold")
        if self.max_gesture_s <= self.confirm_s:
            raise ValueError("max_gesture_s must exceed confirm_s")
        if self.right_wink_confirm_s is not None and self.max_gesture_s <= self.right_wink_confirm_s:
            raise ValueError("max_gesture_s must exceed right_wink_confirm_s")
        if self.post_blink_wink_confirm_s < self.confirm_s:
            raise ValueError("post_blink_wink_confirm_s must be at least confirm_s")


@dataclass(frozen=True)
class FacialLocomotionCommand:
    """Publish recognition and body-forward/body-left/yaw-left intent.

    ``activated_action`` is an event on one update only. ``busy`` covers physical
    travel and measured settling. Step mode ignores new expressions during that
    period; hold mode can stop and reconfirm a different direction.
    ``neutral_ready`` permits a new expression after a valid neutral interval.
    ``stop_immediately`` asks the caller to clear the velocity smoothing filter.
    """

    state: str = "awaiting_neutral"
    target: str | None = None
    progress: float = 0.0
    last_action: str | None = None
    activation_count: int = 0
    velocity: tuple[float, float, float] = ZERO_VELOCITY
    detail: str = "Relax your face with both eyes open to enable gestures"
    activated_action: str | None = None
    stop_immediately: bool = False
    busy: bool = False
    neutral_ready: bool = False


class FacialLocomotion:
    """Convert deliberate expressions into supervised base movement.

    Startup and tracking recovery require a neutral face. In hold mode, a qualified
    unilateral wink owns the request even when the mouth moves with it. Short
    asymmetric blink tails do not become turns. A clearly unilateral closure
    held beyond the longer post-blink interval can deliberately start a turn. A held
    mouth command pauses during eye closure and resumes after open-eye confirmation.
    Clean direction changes reconfirm without requiring the entire face to relax.
    With the squint profile, a validated upper-face sample supports Forward and
    both turns. In hold mode their confirmations continue across mouth dropouts
    when the transport can verify eye continuity. Mouth controls resume after
    a fresh full-face neutral interval.
    The caller must explicitly enable this controller before expressions create intent.

    Args:
        config: Validated gesture and movement configuration, or preview defaults.

    Example:

        .. code-block:: python

            controller = FacialLocomotion()
            print(controller.command.velocity)  # (0.0, 0.0, 0.0)
    """

    def __init__(self, config: FacialLocomotionConfig | None = None) -> None:
        if config is not None and not isinstance(config, FacialLocomotionConfig):
            raise TypeError("config must be a FacialLocomotionConfig")
        self.config = config if config is not None else FacialLocomotionConfig()
        self.reset()

    @property
    def stop_diagnostics(self) -> dict:
        """Return the bounded motion engine's most recent stop evidence."""
        return self._motion.stop_diagnostics

    @property
    def heading_status(self) -> dict:
        """Return heading correction evidence in the selected movement frame."""
        return self._motion.heading_status

    def reset(self) -> None:
        """Cancel intent and require a new neutral interval, including after faults."""
        self._motion = self._make_motion(lateral=False)
        self._action: str | None = None
        self._last_action: str | None = None
        self._activation_count = 0
        self._last_time_s: float | None = None
        self._last_sequence: int | None = None
        self._last_eye_sequence: int | None = None
        self._eye_only = False
        self._fault: str | None = None
        self._clear_recognition()
        self.command = FacialLocomotionCommand()

    def _make_motion(self, *, lateral: bool) -> GazeLocomotion:
        """Reuse the measured step engine with the configured directional requests."""
        config = self.config
        return GazeLocomotion(
            GazeLocomotionConfig(
                dwell_s=0.0,
                distance_m=config.distance_m,
                turn_degrees=config.turn_degrees,
                forward_speed=config.lateral_speed if lateral else config.forward_speed,
                backward_speed=config.lateral_speed if lateral else config.backward_speed,
                yaw_speed=config.yaw_speed,
                heading_hold=config.heading_hold,
                heading_gain=config.heading_gain,
                heading_max_yaw_speed=config.heading_max_yaw_speed,
                heading_filter_s=config.heading_filter_s,
                preview=config.preview,
                max_gaze_gap_s=config.max_sample_age_s,
                control_mode=config.control_mode,
            )
        )

    def _clear_recognition(self) -> None:
        """Discard pending gestures without allowing held expressions to rearm."""
        self._neutral_ready = False
        self._neutral_since_s: float | None = None
        self._candidate: str | None = None
        self._candidate_since_s: float | None = None
        self._eye_evidence: tuple[str | None, float] | None = None  # Last complete eye decision and its clock.
        self._turn_overlap = None  # Retain only the side with competing evidence from a complete eye update.
        self._withheld_turn = None  # Report an explicit abstention until the next full neutral interval.
        self._turn_evidence: tuple[str, float, bool] | None = None  # Latest complete side, time and activation.
        self._turn_support_s = 0.0  # Measure supported time independently of polling frequency.
        self._wink_confirmed = False
        self._blink_blocked = False
        self._blink_relaxed_since_s: float | None = None
        self._hold_paused_action: str | None = None
        self._hold_paused_heading_yaw: float | None = None
        self._mouth_armed = False
        self._squint_armed = False
        self._full_neutral_start: tuple[float, int] | None = None

    def _clear_hold_candidate(self, *, keep_eye_history: bool = False) -> None:
        """Restart confirmation without discarding the preceding neutral arming."""
        self._candidate = self._candidate_since_s = None
        self._eye_evidence = None  # A new candidate needs a pair from its own uninterrupted effort.
        self._turn_support_s = 0.0  # No support can carry across a restarted confirmation clock.
        if not keep_eye_history:  # A partial field can stop confirmation without proving a complete eye release.
            self._turn_overlap = None  # A fresh release ends the disputed turn.
            self._turn_evidence = None  # Fresh evidence is needed for the next candidate.
        self._wink_confirmed = False

    def _publish(
        self,
        state: str,
        detail: str,
        *,
        target: str | None = None,
        progress: float = 0.0,
        velocity: tuple[float, float, float] = ZERO_VELOCITY,
        activated_action: str | None = None,
        stop_immediately: bool = False,
    ) -> FacialLocomotionCommand:
        """Publish a fresh immutable command and enforce zero intent in preview."""
        self.command = FacialLocomotionCommand(
            state=state,
            detail=detail,
            target=target,
            progress=max(0.0, min(1.0, progress)),
            velocity=ZERO_VELOCITY if self.config.preview else velocity,
            last_action=self._last_action,
            activation_count=self._activation_count,
            activated_action=activated_action,
            stop_immediately=stop_immediately,
            busy=self._action is not None,
            neutral_ready=self._neutral_ready,
        )
        return self.command

    def _inhibit(self, detail: str, *, fault: bool = False) -> FacialLocomotionCommand:
        """Cancel all intent immediately while preserving the recognition count."""
        self._action = None
        self._motion.reset()
        self._clear_recognition()
        if fault:
            self._fault = detail
        return self._publish("fault" if fault else "unavailable", detail, stop_immediately=True)

    def _read_sample(self, sample: FaceTrackingSample, now_s: float) -> dict[str, float] | None:
        """Check every required scalar instead of trusting a sender's validity flag."""
        if getattr(sample, "valid", False) is not True:
            return None
        age = getattr(sample, "age_s", None)
        received = getattr(sample, "received_at", None)
        sequence = getattr(sample, "sequence", None)
        if (
            not _finite(age)
            or not 0 <= age <= self.config.max_sample_age_s
            or not _finite(received)
            or not 0 <= now_s - received <= self.config.max_sample_age_s
            or type(sequence) is not int
            or sequence < 0
        ):
            return None
        values = getattr(sample, "weights", None)
        if not isinstance(values, dict):
            return None
        eye_only = getattr(sample, "eye_only", False)
        if type(eye_only) is not bool:
            return None
        if eye_only:
            confidence = getattr(sample, "confidence_upper", None)
            if self.config.forward_gesture != "squint" or not _finite(confidence) or not 0 < confidence <= 1:
                return None
            required = EYE_WEIGHTS
        else:
            required = REQUIRED_WEIGHTS + (SQUINT_WEIGHTS if self.config.forward_gesture == "squint" else ())
        if any(not _finite(values.get(name)) or not 0 <= values[name] <= 1 for name in required):
            return None
        # Only the named region passed freshness and confidence checks. Ignore
        # any extra fields so stale lower-face values cannot enter recognition.
        return {name: values[name] for name in required} if eye_only else values

    @property
    def _mouth_weights(self) -> tuple[str, ...]:
        """Use only mapped mouth channels when Forward has moved to the eyelids."""
        return REQUIRED_WEIGHTS[3:] if self.config.forward_gesture == "squint" else REQUIRED_WEIGHTS[2:]

    def _threshold_for(self, action: str) -> float:
        """Resolve one expression's optional wearer calibration with shared fallback."""
        if action == "forward" and self.config.forward_gesture == "squint":
            return self.config.squint_threshold
        override = {"turn_right": "right_wink_threshold", "strafe_right": "right_mouth_threshold"}.get(action)
        if override is not None and getattr(self.config, override) is not None:
            return getattr(self.config, override)
        name = {
            "turn_left": "wink_threshold",
            "turn_right": "wink_threshold",
            "forward": "jaw_threshold",
            "back": "pucker_threshold",
            "strafe_left": "mouth_side_threshold",
            "strafe_right": "mouth_side_threshold",
        }[action]
        value = getattr(self.config, name)
        return self.config.activation_threshold if value is None else value

    def _release_for(self, name: str) -> float:
        """Apply right-eye hysteresis consistently to holding, neutral and conflicts."""
        if name in SQUINT_WEIGHTS:
            if name == "LidTightenerR" and self.config.right_squint_release_threshold is not None:
                return self.config.right_squint_release_threshold
            return self.config.squint_release_threshold
        if name == "EyesClosedL" and self.config.left_wink_release_threshold is not None:
            return self.config.left_wink_release_threshold
        if name == "EyesClosedR" and self.config.right_wink_release_threshold is not None:
            return self.config.right_wink_release_threshold
        return self.config.release_threshold

    def _confirmation_for(self, action: str) -> float:
        """Resolve the shared, right-wink, or bilateral-squint confirmation duration."""
        if action == "forward" and self.config.forward_gesture == "squint":
            return self.config.squint_confirm_s
        if action == "turn_right" and self.config.right_wink_confirm_s is not None:
            return self.config.right_wink_confirm_s
        return self.config.confirm_s

    def _opposite_eye_limit(self, action: str, *, continuing: bool = False) -> float:
        """Keep a lowered right-wink activation distinct from partial bilateral closure.

        Shared/default thresholds already separate activation from the opposite
        eye's release band. A lower independent right threshold can overlap that
        band, so its opposite left eye must instead pass the clear-eye gate to
        start. An already confirmed hold permits small fluctuations up to the
        calibrated release band; that hysteresis never authorizes a new wink.
        """
        opposite = "EyesClosedR" if action == "turn_left" else "EyesClosedL"
        override = (
            self.config.left_wink_opposite_threshold
            if action == "turn_left"
            else self.config.right_wink_opposite_threshold
        )
        if override is not None:
            if continuing:
                opposite_action = "turn_right" if action == "turn_left" else "turn_left"
                return min(override + 0.05, self._threshold_for(opposite_action) - 0.02)
            return override
        limit = self._release_for(opposite)
        if (
            action == "turn_right"
            and self.config.right_wink_threshold is not None
            and self.config.right_wink_threshold < self._threshold_for("turn_left")
        ):
            # Retain a nonoverlapping band even if the configurable eye-open
            # threshold is later raised above the calibrated activation.
            limit = min(limit, self._release_for("EyesClosedR"))
            if not continuing:
                limit = min(limit, self.config.eye_open_threshold)
        return limit

    def _eyes_clearly_open(self, values: dict[str, float]) -> bool:
        """Require both the eye-open gate and each eye's release threshold."""
        return all(
            values[name] <= min(self.config.eye_open_threshold, self._release_for(name))
            for name in ("EyesClosedL", "EyesClosedR")
        )

    def _eyes_allow_held_mouth(self, values: dict[str, float]) -> bool:
        """Tolerate small eyelid noise only during the same already-active mouth hold.

        Use the more conservative eye release band for both eyes, capped by each
        eye's own release. Never tighten the configured start gate. Starting a
        different command or resuming after a pause still requires clear eyes.
        """
        names = ("EyesClosedL", "EyesClosedR")
        common_limit = max(self.config.eye_open_threshold, min(self._release_for(name) for name in names))
        return all(values[name] <= min(common_limit, self._release_for(name)) for name in names)

    @property
    def _squint_can_move(self) -> bool:
        """Return whether the selected Forward mapping has usable squint thresholds."""
        return self.config.forward_gesture == "squint" and self.config.squint_enabled

    def _squint_relaxed(self, values: dict[str, float]) -> bool:
        """Check the lid-tightener release gate only when squint can request motion."""
        return not self._squint_can_move or all(
            values[name] <= self._release_for(name) for name in SQUINT_WEIGHTS
        )

    def _squint_threshold_for(self, name: str) -> float:
        """Read the activation threshold for the named eyelid's calibrated range."""
        if name == "LidTightenerR" and self.config.right_squint_threshold is not None:
            return self.config.right_squint_threshold
        return self.config.squint_threshold

    def _eyes_open_for_squint(self, values: dict[str, float]) -> bool:
        """Allow small eye-closure offsets inside the wearer's released wink ranges."""
        if self._eyes_clearly_open(values):
            return True
        config = self.config
        if (
            config.forward_gesture != "squint"
            or config.left_wink_release_threshold is None
            or config.right_wink_release_threshold is None
        ):
            return False
        left, right = values["EyesClosedL"], values["EyesClosedR"]
        # The mouth's clear-eye gate can be as low as 0.02. Each wink has a
        # separate calibrated release level. Use those levels to arm eye
        # gestures even when Forward was disabled by a failed squint fit.
        # While both eyes are released, allow natural asymmetry but keep a
        # quarter of the fitted wink contrast clear for a developing wink.
        return (
            left <= config.left_wink_release_threshold
            and right <= config.right_wink_release_threshold
            and max(left, right) <= config.squint_max_eye_closure
            and abs(left - right) <= 0.75 * config.wink_eye_difference
        )

    def _squint_eyes_allowed(self, values: dict[str, float]) -> bool:
        """Reject excessive or wink-like closure while allowing a squint with open eyes."""
        left, right = values["EyesClosedL"], values["EyesClosedR"]
        # Tightening the lids does not require closing them. Two distinctly open
        # eyes may have different sensor offsets, even with a narrow fitted
        # squint symmetry range. Once either starts closing, enforce that range.
        return (
            max(left, right) <= self.config.squint_max_eye_closure
            and (self._eyes_open_for_squint(values) or abs(left - right) <= self.config.squint_max_eye_difference)
        )

    def _hold_squint(self, values: dict[str, float], *, established: bool = False) -> bool:
        """Check both lid tighteners against the thresholds for this stage of Forward.

        Args:
            values: Current validated expression weights.
            established: True for a confirmed hold, including one paused by a blink.
                A new gesture must meet both activation thresholds throughout confirmation.

        Returns:
            Whether this sample qualifies. A confirmed hold ends when either lid
            reaches its release threshold.
        """
        if not self._squint_can_move or not self._squint_eyes_allowed(values):
            return False
        if established:
            return all(values[name] > self._release_for(name) for name in SQUINT_WEIGHTS)
        return all(values[name] >= self._squint_threshold_for(name) for name in SQUINT_WEIGHTS)

    def recognition_diagnostics(self, sample: FaceTrackingSample, *, now_s: float | None = None) -> dict:
        """Describe the same recognition gates used for movement without advancing them.

        The gesture describes this sample. The action and state come from the
        most recent controller update, so the HUD can distinguish a momentary
        squint reading from a confirmed Forward command. Each closure bar also
        shows the maximum closure permitted during a wink with the opposite eye.

        Args:
            sample: Most recently polled facial sample.
            now_s: Current monotonic time for the freshness check. Pass the poll
                time while FACE is off. None uses the time reported by the sample.

        Returns:
            Normalized bar values, per-eye thresholds, gesture, and controller status.
        """
        if now_s is None:
            received = getattr(sample, "received_at", None)
            age = getattr(sample, "age_s", None)
            now_s = received + age if _finite(received) and _finite(age) else math.nan
        values = self._read_sample(sample, now_s) if _finite(now_s) else None
        valid = values is not None
        weights = dict(values) if valid else {}
        opposite_limits = {
            action: self._opposite_eye_limit(action, continuing=self._action == action)
            for action in ("turn_left", "turn_right")
        }
        bars = {}
        for name, action in (("EyesClosedL", "turn_left"), ("EyesClosedR", "turn_right")):
            other_action = "turn_right" if action == "turn_left" else "turn_left"
            bars[name] = {
                "value": weights.get(name, 0.0),
                "activation": self._threshold_for(action),
                "release": self._release_for(name),
                "opposite_limit": opposite_limits[other_action],
            }
        for name in SQUINT_WEIGHTS:
            bars[name] = {
                "value": weights.get(name, 0.0),
                "activation": self._squint_threshold_for(name),
                "release": self._release_for(name),
            }
        diagnostic = {
            "valid": valid,
            "weights": weights,
            "bars": bars,
            "gesture": "ambiguous",
            "blocker": "tracking" if not valid else "none",
            "progress": self.command.progress,
            "state": self.command.state,
            "action": self.command.target,
            "opposite_limits": opposite_limits,
            "wink_eye_difference": self.config.wink_eye_difference,
        }
        if not valid:
            return diagnostic
        current = self._action or self._hold_paused_action
        wink = self._hold_wink(values, continuing=self._action, resuming=self._hold_paused_action)
        squint = self._hold_squint(values, established=self.config.control_mode == "hold" and current == "forward")
        left, right = values["EyesClosedL"], values["EyesClosedR"]
        neutral = (
            self._eyes_open_for_squint(values)
            and self._squint_relaxed(values)
            and (
                getattr(sample, "eye_only", False)
                or all(values[name] <= self.config.release_threshold for name in self._mouth_weights)
            )
        )
        if wink is not None:
            diagnostic["gesture"] = "left_wink" if wink == "turn_left" else "right_wink"
        elif squint:
            diagnostic["gesture"] = "squint"
        elif left >= self._threshold_for("turn_left") and right >= self._threshold_for("turn_right"):
            diagnostic["gesture"] = "blink"
        elif neutral:
            diagnostic["gesture"] = "neutral"
        elif not self._squint_relaxed(values) and self._squint_eyes_allowed(values):
            diagnostic["gesture"] = "partial_squint"

        if not self._neutral_ready:
            diagnostic["blocker"] = "turn_withheld" if self._withheld_turn else "neutral"  # Explain a veto.
            if self._withheld_turn:  # A rejected candidate never becomes a real command.
                diagnostic["withheld_turn"] = self._withheld_turn  # Retain the side for the optional report.
        elif squint and wink is None and self.config.control_mode == "hold" and not self._squint_armed:
            diagnostic["blocker"] = "release_lids"
        elif wink is not None or squint:
            diagnostic["blocker"] = "confirming" if self.command.state == "confirming" else "none"
        elif diagnostic["gesture"] == "blink":
            diagnostic["blocker"] = "eye_closure"
        elif left > right and left >= self._threshold_for("turn_left"):
            diagnostic["blocker"] = "right_eye" if right > opposite_limits["turn_left"] else "asymmetry"
        elif right > left and right >= self._threshold_for("turn_right"):
            diagnostic["blocker"] = "left_eye" if left > opposite_limits["turn_right"] else "asymmetry"
        elif max(left, right) > self.config.squint_max_eye_closure:
            diagnostic["blocker"] = "eye_closure"
        elif self.config.forward_gesture == "squint" and not self._squint_relaxed(values):
            if not self._squint_eyes_allowed(values):
                diagnostic["blocker"] = "asymmetry"
            elif self.config.control_mode == "hold" and not self._squint_armed:
                diagnostic["blocker"] = "release_lids"
            else:
                left_low = values["LidTightenerL"] < self._squint_threshold_for("LidTightenerL")
                right_low = values["LidTightenerR"] < self._squint_threshold_for("LidTightenerR")
                if left_low == right_low:
                    diagnostic["blocker"] = "squint_strength"
                else:
                    diagnostic["blocker"] = "left_squint_strength" if left_low else "right_squint_strength"
        return diagnostic

    def _classify(self, values: dict[str, float]) -> tuple[str | None, bool]:
        """Return one unambiguous gesture or neutral, blocking all partial conflicts."""
        low = self.config.release_threshold
        left_low, right_low = self._release_for("EyesClosedL"), self._release_for("EyesClosedR")
        left, right = values["EyesClosedL"], values["EyesClosedR"]
        mouth_clear = self._eye_only or all(values[name] <= low for name in self._mouth_weights)
        squint_relaxed = self._squint_relaxed(values)
        if left <= left_low and right <= right_low and mouth_clear and squint_relaxed:
            return None, True
        if mouth_clear or self.config.forward_gesture == "squint":
            if (
                left >= self._threshold_for("turn_left")
                and right <= self._opposite_eye_limit("turn_left")
                and left - right >= self.config.wink_eye_difference
            ):
                return "turn_left", False
            if (
                right >= self._threshold_for("turn_right")
                and left <= self._opposite_eye_limit("turn_right")
                and right - left >= self.config.wink_eye_difference
            ):
                return "turn_right", False
        if self._hold_squint(values):
            return "forward", False
        if self._eye_only or not squint_relaxed:
            return None, False
        if left <= left_low and right <= right_low:
            for name, action in (("JawDrop", "forward"), ("MouthLeft", "strafe_left"), ("MouthRight", "strafe_right")):
                if name not in self._mouth_weights:
                    continue
                if values[name] >= self._threshold_for(action) and all(
                    values[other] <= low for other in self._mouth_weights if other != name
                ):
                    return action, False
            if min(values["LipPuckerL"], values["LipPuckerR"]) >= self._threshold_for("back") and all(
                values[name] <= low for name in self._mouth_weights if name not in ("LipPuckerL", "LipPuckerR")
            ):
                return "back", False
        return None, False

    def _confirmation_time(self, action: str, now_s: float) -> float | None:
        """Use the same evidence clock at both ends of confirmation, even when the mouth arrives later."""
        if self._last_eye_sequence is None or self.config.forward_gesture != "squint":
            return now_s  # A legacy source supplies a single full-frame counter.
        if action not in ("forward", "turn_left", "turn_right"):
            return now_s  # Mouth commands still depend on the whole-face clock.
        if self._eye_evidence is None or self._eye_evidence[0] != action:
            return None  # A partial field or another direction cannot prove a sustained gesture.
        observed = self._eye_evidence[1]  # Only the latest complete pair in this face can start the timer.
        return observed if 0.0 <= now_s - observed <= self.config.max_sample_age_s else None

    def _confirmation_elapsed(self, action: str, now_s: float) -> float:
        """Count time through the last qualifying pair, excluding any wait for mouth data."""
        end = self._confirmation_time(action, now_s)  # Reuse a qualified pair until the face completes.
        return 0.0 if end is None else max(0.0, end - self._candidate_since_s)  # No matching evidence yet.

    def _recognize(self, values: dict[str, float], now_s: float) -> str | None:
        """Accumulate a step-mode gesture only across distinct fresh samples."""
        action, neutral = self._classify(values)
        if self._candidate in ("turn_left", "turn_right"):
            candidate = self._candidate
            confirmation_s = self._confirmation_for(candidate)
            elapsed = self._confirmation_elapsed(candidate, now_s)  # A wink needs fresh closure through its deadline.
            if now_s - self._candidate_since_s > self.config.max_gesture_s:  # Timeout still uses wall time.
                self._clear_recognition()
                self._publish("awaiting_neutral", "Wink took too long; relax both eyes before retrying")
                return None
            # Check the opposite eye even in the closing/opening threshold band.
            # A staggered bilateral blink must not become a wink on reopening.
            opposite = "EyesClosedR" if candidate == "turn_left" else "EyesClosedL"
            conflicts = values[opposite] > self._opposite_eye_limit(candidate) or (
                self.config.forward_gesture != "squint"
                and any(values[name] > self.config.release_threshold for name in self._mouth_weights)
            )
            if conflicts:
                self._clear_recognition()
                self._publish("awaiting_neutral", "Blink or conflicting expression ignored; return to neutral")
                return None
            if neutral:
                confirmed = self._wink_confirmed
                self._clear_recognition()
                if confirmed:
                    return candidate
                self._publish("awaiting_neutral", "Brief eye closure ignored; return to neutral")
                return None
            if action == candidate:
                if elapsed + 1e-12 >= confirmation_s:
                    self._wink_confirmed = True
                self._publish(
                    "wink_release" if self._wink_confirmed else "confirming",
                    "Reopen the winked eye to turn" if self._wink_confirmed else "Confirming deliberate wink",
                    target=candidate,
                    progress=elapsed / confirmation_s,
                )
                return None
            # Do not accumulate confirmation through a partial closure.
            if not self._wink_confirmed:
                self._candidate_since_s = now_s
            self._publish("confirming", "Complete the deliberate wink", target=candidate)
            return None
        if neutral:
            self._candidate = self._candidate_since_s = None
            if self._neutral_since_s is None:
                self._neutral_since_s = now_s
            if now_s - self._neutral_since_s + 1e-12 >= self.config.neutral_s:
                self._neutral_ready = True
            self._publish(
                "idle" if self._neutral_ready else "awaiting_neutral",
                "Ready for one deliberate expression" if self._neutral_ready else "Relax your face with both eyes open",
                progress=(now_s - self._neutral_since_s) / self.config.neutral_s,
            )
            return None
        self._neutral_since_s = None
        if not self._neutral_ready:
            self._publish("awaiting_neutral", "Relax your face before another expression")
            return None
        if action is None or (self._candidate is not None and action != self._candidate):
            partial = self._partial_action(values) if action is None else None
            if partial is not None and self._candidate in (None, partial):
                # Facial weights rise gradually. A single expression crossing
                # the threshold band must not invalidate its preceding neutral.
                self._candidate = self._candidate_since_s = None
                self._publish("confirming", "Make one deliberate expression", target=partial)
                return None
            self._clear_recognition()
            self._publish("awaiting_neutral", "Ambiguous expression ignored; return to neutral")
            return None
        if self._candidate is None:
            onset = self._confirmation_time(action, now_s)  # Equal eye spans must give equal outcomes.
            if onset is None:
                self._publish("confirming", "Waiting for a fresh eye pair", target=action)
                return None  # No partial packet can seed an eye step.
            self._candidate, self._candidate_since_s = action, onset
        elapsed = self._confirmation_elapsed(action, now_s)  # Delayed mouth data cannot confirm an early squint.
        confirmation_s = self._confirmation_for(action)
        if action not in ("turn_left", "turn_right") and elapsed + 1e-12 >= confirmation_s:
            self._clear_recognition()
            return action
        self._publish(
            "confirming",
            "Hold one deliberate expression briefly",
            target=action,
            progress=elapsed / confirmation_s,
        )
        return None

    def _partial_action(self, values: dict[str, float]) -> str | None:
        """Identify an isolated rising expression without counting confirmation."""
        if (
            self.config.forward_gesture == "squint"
            and not self._squint_relaxed(values)
            and self._squint_eyes_allowed(values)
        ):
            return "forward"
        for action, names in (
            ("turn_left", ("EyesClosedL",)),
            ("turn_right", ("EyesClosedR",)),
            ("forward", ("JawDrop",)),
            ("back", ("LipPuckerL", "LipPuckerR")),
            ("strafe_left", ("MouthLeft",)),
            ("strafe_right", ("MouthRight",)),
        ):
            if names[0] not in values:
                continue
            if action == "forward" and self.config.forward_gesture == "squint":
                continue
            if action in ("turn_left", "turn_right"):
                opposite = "EyesClosedR" if action == "turn_left" else "EyesClosedL"
                if values[opposite] > self._opposite_eye_limit(action):
                    continue
            relevant = REQUIRED_WEIGHTS[:2] + self._mouth_weights
            if action.startswith("turn") and self.config.forward_gesture == "squint":
                relevant = REQUIRED_WEIGHTS[:2]
            elif self._squint_can_move:
                relevant += SQUINT_WEIGHTS
            if any(values[name] > self._release_for(name) for name in names) and all(
                values[name] <= self._release_for(name) for name in relevant if name not in names
            ):
                return action
        return None

    def _update_blink_latch(self, values: dict[str, float], now_s: float) -> None:
        """Require longer wink confirmation after a bilateral closure.

        A clearly open sample restores normal confirmation. Some calibrated
        resting closures sit above the strict mouth-control open-eye gate.
        Allow those eyes to recover after a sustained relaxed interval, while
        retaining the longer confirmation through an uneven blink tail.
        """
        left, right = values["EyesClosedL"], values["EyesClosedR"]
        if left >= self._threshold_for("turn_left") and right >= self._threshold_for("turn_right"):
            self._blink_blocked = True
        elif self._blink_blocked and self._eyes_clearly_open(values):
            self._blink_blocked = False
        elif self._blink_blocked and self._eyes_open_for_squint(values) and self._squint_relaxed(values):
            if self._blink_relaxed_since_s is None:
                self._blink_relaxed_since_s = now_s
            elif now_s - self._blink_relaxed_since_s >= self.config.neutral_s:
                self._blink_blocked = False
            return
        self._blink_relaxed_since_s = None

    def _hold_wink(
        self,
        values: dict[str, float],
        *,
        continuing: str | None = None,
        resuming: str | None = None,
    ) -> str | None:
        """Apply wink hysteresis after a fresh activation sample starts confirmation."""
        for action, closed, opened in (
            ("turn_left", "EyesClosedL", "EyesClosedR"),
            ("turn_right", "EyesClosedR", "EyesClosedL"),
        ):
            # A fresh activation crossing seeds `_candidate`. Keep confirming
            # while that eye stays above release, using the strict opposite-eye
            # start gate until activation. Release/conflict clears the candidate.
            established = action in (continuing, resuming, self._candidate)
            threshold = self._release_for(closed) if established else self._threshold_for(action)
            closed_enough = values[closed] > threshold if established else values[closed] >= threshold
            if (
                closed_enough
                and values[opened] <= self._opposite_eye_limit(action, continuing=continuing == action)
                and values[closed] - values[opened] >= self.config.wink_eye_difference
            ):
                return action
        return None

    def _expression_still_held(self, values: dict[str, float], action: str | None) -> bool:
        """Retain established intent through conflicts, never through its actual release.

        Other channels can temporarily make output ambiguous. They must stop
        movement, but cannot erase a still-held command and force an unrelated
        expression to recover it. This predicate alone never permits movement;
        normal classification and fresh-sample confirmation remain required.
        """
        names = {
            "turn_left": ("EyesClosedL",),
            "turn_right": ("EyesClosedR",),
            "forward": ("JawDrop",),
            "back": ("LipPuckerL", "LipPuckerR"),
            "strafe_left": ("MouthLeft",),
            "strafe_right": ("MouthRight",),
        }.get(action)
        if action == "forward" and self.config.forward_gesture == "squint":
            names = SQUINT_WEIGHTS
        return names is not None and all(values[name] > self._release_for(name) for name in names)

    def _hold_mouth(self, values: dict[str, float], *, continuing: str | None = None) -> str | None:
        """Require one mouth command while ignoring eye channels for blink-paused intent."""
        if self._eye_only or not self._squint_relaxed(values):
            return None
        low = self.config.release_threshold
        for action, names in (
            ("forward", ("JawDrop",)),
            ("back", ("LipPuckerL", "LipPuckerR")),
            ("strafe_left", ("MouthLeft",)),
            ("strafe_right", ("MouthRight",)),
        ):
            if action == "forward" and self.config.forward_gesture == "squint":
                continue
            threshold = low if continuing == action else self._threshold_for(action)
            weight = min(values[name] for name in names)
            expressive = weight > threshold if continuing == action else weight >= threshold
            if expressive and all(values[name] <= low for name in self._mouth_weights if name not in names):
                return action
        return None

    def _remember_mouth_pause(self, action: str) -> None:
        """Keep the original world heading while a held translation is paused."""
        if self._hold_paused_action != action or self._hold_paused_heading_yaw is None:
            status = self._motion.heading_status
            heading = status.get("target_yaw_rad")
            if status.get("active") and _finite(heading):
                # Sideways commands reuse a forward/backward engine whose frame
                # is rotated +pi/2. Store world yaw and reapply that offset only
                # when restoring the same sideways command.
                self._hold_paused_heading_yaw = heading - (
                    math.pi / 2 if action in ("strafe_left", "strafe_right") else 0.0
                )
            else:
                self._hold_paused_heading_yaw = None
        self._hold_paused_action = action

    def _observe_turn(self, desired: str, values: dict[str, float], now_s: float) -> None:
        """Accumulate elapsed time between adjacent strong readings, never counting isolated peaks."""
        if self._turn_overlap != desired:  # A change of direction cannot transfer a conflict to the other eye.
            self._turn_overlap = None
        if not desired.startswith("turn"):  # Other requests supply no evidence about a future wink.
            self._turn_evidence = None
            self._turn_support_s = 0.0
            return
        if all(values[name] >= self._squint_threshold_for(name) for name in SQUINT_WEIGHTS):
            self._turn_overlap = desired  # A complete competing pair may arrive before the mouth refresh.
        eye = "EyesClosedL" if desired == "turn_left" else "EyesClosedR"  # Check the actual turning side.
        strong = values[eye] >= self._threshold_for(desired)  # Use activation, not release, to support a start.
        previous = self._turn_evidence  # Retain one timestamp and two categorical decisions.
        if previous and previous[0] == desired and self._candidate == desired:
            if strong and previous[2] and now_s - previous[1] <= self.config.max_sample_age_s + 1e-12:
                start = max(previous[1], self._candidate_since_s)  # Exclude time before the full candidate began.
                self._turn_support_s += now_s - start  # Both ends of this interval support activation.
        else:
            self._turn_support_s = 0.0  # An interrupted or reversed eye sequence cannot extend earlier support.
        self._turn_evidence = (desired, now_s, strong)  # Retain no raw channel values.

    def _update_hold(
        self, values: dict[str, float], *, fresh: bool, fresh_eyes: bool, **motion: object
    ) -> FacialLocomotionCommand:
        """Resolve held gestures without allowing a transient to permanently lock them out."""
        now_s = motion["now_s"]
        low = self.config.release_threshold
        # A relaxed mouth can tolerate more weight than a clearly open eye. Using
        # its release threshold here misreads a weak wink plus cheek motion as a
        # sidestep, even though the wink never reaches its activation threshold.
        eyes_open = self._eyes_clearly_open(values)
        mouth_neutral = not self._eye_only and all(values[name] <= low for name in self._mouth_weights)
        # Eyes-only arming uses observable eyes. The mouth stays disarmed
        # until full coverage returns and a new facial neutral interval passes.
        no_mouth_conflict = self._eye_only or mouth_neutral
        neutral = self._eyes_open_for_squint(values) and no_mouth_conflict and self._squint_relaxed(values)
        if fresh:  # Keep arming on the selected coverage clock, including full-face mouth evidence.
            if mouth_neutral:
                self._mouth_armed = True
            if self._squint_relaxed(values):
                self._squint_armed = True
        if not self._neutral_ready:
            if fresh and neutral:
                if self._neutral_since_s is None:
                    self._neutral_since_s = now_s
                if now_s - self._neutral_since_s + 1e-12 >= self.config.neutral_s:
                    self._neutral_ready = True
                    self._withheld_turn = None  # A new effort cannot inherit an earlier refusal.
            elif fresh or (fresh_eyes and not neutral):  # New eyes can break a rest before the mouth refreshes.
                self._neutral_since_s = None  # Only full coverage in the selected mode can complete arming.
            return self._publish(
                "idle" if self._neutral_ready else "awaiting_neutral",
                (
                    "Ready for one deliberate expression"
                    if self._neutral_ready
                    else "Relax your face with both eyes open"
                ),
            )

        current = self._action or self._hold_paused_action
        still_held = self._expression_still_held(values, current)
        wink = self._hold_wink(values, continuing=self._action, resuming=self._hold_paused_action)
        # Only a confirmed hold (including one paused by a blink) can use the
        # lower release thresholds. A spike must not seed confirmation at rest.
        squint = self._hold_squint(values, established=current == "forward")
        mouth = self._hold_mouth(values, continuing=current)
        preserve_mouth = still_held and not current.startswith("turn")
        if not eyes_open and not mouth_neutral and not preserve_mouth:
            # A newly arriving mouth signal during eye closure may be wink
            # cross-talk. Do not let it turn into translation on reopening. An
            # established mouth hold is exempt so ordinary blinks can resume it.
            self._mouth_armed = False
        # A clear wink has explicit priority. Natural cheek/lip movement during a
        # right wink must not turn it into a sidestep, including after release.
        if wink is not None:
            desired = wink
            # Eyelid tightening may accompany a wink. Require its release before
            # it can request a new Forward command after the turning gesture.
            self._squint_armed = False
            if self._action in ("turn_left", "turn_right"):
                self._mouth_armed = mouth_neutral
        elif squint and self._squint_armed:
            desired = "forward"
        elif self._action is not None and mouth == self._action and self._eyes_allow_held_mouth(values):
            desired = mouth
        elif eyes_open and (self._mouth_armed or (preserve_mouth and mouth == current)):
            desired = mouth
        else:
            desired = None

        if self._action is not None and desired == self._action:
            return self._advance_motion(**motion)
        if still_held:
            # Preserve identity before stopping the engine, which clears its
            # heading reference. A temporary conflicting mouth channel during
            # a blink must not convert an existing hold into a new-mouth lockout.
            if preserve_mouth:
                self._remember_mouth_pause(current)
            else:
                self._hold_paused_action = current
                self._hold_paused_heading_yaw = None
        else:
            self._hold_paused_action = None
            self._hold_paused_heading_yaw = None
        old_action = self._action
        if old_action is not None:
            # Clear the previous velocity before confirming a different direction.
            self._advance_motion(
                held=False,
                release_immediately=desired is not None or not eyes_open,
                **motion,
            )
            if self.command.state == "fault":
                return self.command
        resuming = desired is not None and desired == self._hold_paused_action
        if desired is None:
            self._clear_hold_candidate(keep_eye_history=self.config.verify_turns and not fresh_eyes)
            ready_for_expression = neutral or (eyes_open and no_mouth_conflict)
            state = "idle" if ready_for_expression else "confirming"
            detail = "Ready for another expression" if ready_for_expression else "Waiting for one clear expression"
            if self._blink_blocked:
                state = "blink_pause"
                detail = "Open both eyes once after a blink before another wink"
            elif not eyes_open and not neutral and self._hold_paused_action is None:
                state = "blink_pause"
                detail = (
                    "Open both eyes or make one clear wink"
                    if self._eye_only
                    else "Open both eyes before a new mouth command, or make one clear wink"
                )
            elif eyes_open and not self._eye_only and not self._mouth_armed:
                detail = "Relax your mouth after eye closure before a new mouth command"
            if self._hold_paused_action is not None:
                if not eyes_open:
                    state = "blink_pause"
                detail = "Paused by a conflicting expression; make the held command clear to resume"
            return self._publish(
                state,
                detail,
                target=self._hold_paused_action,
                stop_immediately=self._hold_paused_action is not None
                or (old_action is not None and not (eyes_open and no_mouth_conflict)),
            )
        if fresh_eyes and not fresh and self._candidate is not None and self._candidate != desired:
            # A complete eye reversal ends the old timer and its lower release gate even if the mouth lags.
            self._clear_hold_candidate()  # The new direction must earn its own complete confirmation.
        if fresh_eyes:  # Use the actual hold rule, including hysteresis and any competing expression.
            self._eye_evidence = (desired, now_s)  # A complete pair can precede the rest of the face.
        if fresh and self._candidate != desired:  # Full coverage in the selected mode still gates commitment.
            onset = self._confirmation_time(desired, now_s)  # Use the paired eye time, not an older unpaired peak.
            if onset is None:
                self._clear_hold_candidate(keep_eye_history=True)  # No partial field can seed a weaker hold.
                return self._publish(
                    "confirming",
                    "Waiting for a fresh eye pair",
                    target=desired,
                    stop_immediately=old_action is not None,  # A pending reversal must still stop the old action.
                )
            self._candidate = desired
            self._candidate_since_s = onset
            self._turn_support_s = 0.0  # Reset elapsed support, keeping any earlier overlapping eye-only observation.
        verify = self.config.verify_turns and self._squint_can_move  # The extra rule is confined to the study.
        if verify and fresh_eyes:  # Neither partial fields nor repeated reads can prove or erase an overlap.
            self._observe_turn(desired, values, now_s)  # Keep the independent eye and whole-face clocks separate.
        if not fresh:  # As before, the selected full-face or eye-only clock must also advance.
            # A conflicting eye pair can end an active hold before the mouth completes the new face sample.
            return self._publish(
                "confirming",
                "Waiting for a fresh expression sample",
                target=desired,  # A pending direction has no velocity.
                stop_immediately=old_action is not None,  # Clear the old filter without starting the new timer.
            )
        elapsed = self._confirmation_elapsed(desired, now_s)  # Keep progress and activation on the same clock.
        post_blink_wink = self._blink_blocked and desired.startswith("turn")
        confirmation_s = self._confirmation_for(desired)
        if post_blink_wink:
            confirmation_s = max(confirmation_s, self.config.post_blink_wink_confirm_s)
        if verify and self._turn_overlap == desired:  # Compare both gestures on the longer confirmation interval.
            confirmation_s = max(confirmation_s, self.config.squint_confirm_s)  # Never shorten a blink guard.
            if elapsed + 1e-12 >= confirmation_s:  # A strong early peak alone cannot establish a turn.
                deadline = self._candidate_since_s + confirmation_s  # Require evidence at or after this time.
                evidence = self._turn_evidence  # Late full-face packets may reuse previously observed eyes.
                if evidence is None or evidence[0] != desired or evidence[1] + 1e-12 < deadline:
                    return self._publish("confirming", "Waiting for a fresh eye pair", target=desired)
                eye = "EyesClosedL" if desired == "turn_left" else "EyesClosedR"  # Check the current packet too.
                span = evidence[1] - self._candidate_since_s  # Never charge a mouth-only delay to eye coverage.
                supported = self._turn_support_s + 1e-12 >= 0.5 * span  # Reject two isolated endpoint spikes.
                if not supported or not evidence[2] or values[eye] < self._threshold_for(desired):
                    self._clear_recognition()  # Neither a turn nor a substitute Forward may start from this effort.
                    self._withheld_turn = desired  # Expose the blocked side only as a diagnosis.
                    return self._publish(  # Recovery requires a completely new neutral interval.
                        "awaiting_neutral", "Wink weakened during squint. Relax both eyes", stop_immediately=True
                    )
        if elapsed + 1e-12 < confirmation_s:
            return self._publish(
                "confirming",
                (
                    "Hold this unilateral wink longer after the blink"
                    if post_blink_wink
                    else ("Reconfirming the held expression" if resuming else "Hold one deliberate expression briefly")
                ),
                target=desired,
                progress=elapsed / confirmation_s,
                stop_immediately=old_action is not None,
            )
        self._action = desired
        resume_heading = self._hold_paused_heading_yaw if resuming else None
        self._hold_paused_action = None
        self._hold_paused_heading_yaw = None
        self._clear_hold_candidate()
        if desired.startswith("turn"):
            self._blink_blocked = False
            self._mouth_armed = mouth_neutral
        return self._advance_motion(
            activating=True,
            count_activation=not resuming,
            restore_heading_yaw=resume_heading,
            **motion,
        )

    @staticmethod
    def _movement_pose(
        pose: tuple[float, float, float] | None, action: str | None
    ) -> tuple[float, float, float] | None:
        """Rotate the virtual movement frame for measured left/right sidesteps."""
        measured = GazeLocomotion._pose(pose)
        if measured is not None and action in ("strafe_left", "strafe_right"):
            return measured[0], measured[1], measured[2] + math.pi / 2
        return measured

    def _advance_motion(
        self,
        *,
        now_s: float,
        dt: float,
        pose: tuple[float, float, float] | None,
        linear_speed_m_s: float,
        yaw_speed_rad_s: float,
        activating: bool = False,
        count_activation: bool = True,
        restore_heading_yaw: float | None = None,
        held: bool = True,
        release_immediately: bool = False,
    ) -> FacialLocomotionCommand:
        """Apply the existing bounded-distance, turn and measured-stop logic."""
        action = self._action
        target = {"strafe_left": "forward", "strafe_right": "back"}.get(action, action)
        arguments = dict(
            eye_valid=not release_immediately,
            now_s=now_s,
            dt=dt,
            pose=self._movement_pose(pose, action),
            linear_speed_m_s=linear_speed_m_s,
            yaw_speed_rad_s=yaw_speed_rad_s,
            ready=True,
        )
        if activating:
            self._motion = self._make_motion(lateral=action in ("strafe_left", "strafe_right"))
            self._motion.update(target=None, **arguments)
        keep_target = activating or (self.config.control_mode == "hold" and held)
        result = self._motion.update(target=target if keep_target else None, **arguments)
        if result.state == "fault":
            return self._inhibit(result.detail, fault=True)
        if activating and result.activated_action is None:
            return self._inhibit("Valid measured robot pose and speeds are required")
        if activating and restore_heading_yaw is not None:
            movement_heading = restore_heading_yaw + (math.pi / 2 if action in ("strafe_left", "strafe_right") else 0.0)
            if not self._motion.restore_hold_heading(movement_heading):
                return self._inhibit("Could not restore the paused movement heading; return to neutral")
            # Recompute against the retained reference on this resume update.
            # This only requests actor velocity; it does not change measured pose.
            result = self._motion.update(target=target, **arguments)
            if result.state == "fault":
                return self._inhibit(result.detail, fault=True)
        if activating and count_activation:
            self._last_action = action
            self._activation_count += 1
        velocity = result.velocity
        if action in ("strafe_left", "strafe_right"):
            velocity = (0.0, velocity[0], velocity[2])
        preview_held = self.config.preview and self.config.control_mode == "hold" and held
        if result.state not in ("active", "stopping") and not preview_held:
            self._action = None
            if self.config.control_mode == "hold":
                self._clear_hold_candidate()
            else:
                self._clear_recognition()
        state = "awaiting_neutral" if result.state == "awaiting_release" else result.state
        if state == "preview":
            detail = (
                f"Would {action.replace('_', ' ')}; relax to stop"
                if self.config.control_mode == "hold"
                else (f"Would {action.replace('_', ' ')}; relax before another expression")
            )
        elif state == "active":
            detail = (
                f"Moving {action.replace('_', ' ')}; relax to stop"
                if self.config.control_mode == "hold"
                else (f"Completing {action.replace('_', ' ')}; relax while the movement finishes")
            )
        elif self.config.control_mode == "hold" and not held:
            state = "awaiting_neutral"
            detail = "Relax your face before another expression"
        elif state == "awaiting_neutral":
            detail = "Movement stopped; relax your face before another expression"
        else:
            detail = result.detail
        return self._publish(
            state,
            detail,
            target=action,
            progress=result.progress,
            velocity=velocity,
            activated_action=action if activating and count_activation else None,
            stop_immediately=result.stop_immediately,
        )

    def _hold_uses_eyes_only(self, sample: FaceTrackingSample, values: dict[str, float], now_s: float) -> bool:
        """Restore mouth input only after a neutral interval with fresh full-face samples."""
        eye_only = getattr(sample, "eye_only", False)
        if eye_only or not self._eye_only:
            self._full_neutral_start = None
            return eye_only
        if not (
            self._eyes_clearly_open(values)
            and self._squint_relaxed(values)
            and all(values[name] <= self.config.release_threshold for name in self._mouth_weights)
        ):
            self._full_neutral_start = None
            return True
        if self._full_neutral_start is None or sample.sequence < self._full_neutral_start[1]:
            self._full_neutral_start = now_s, sample.sequence
        start, sequence = self._full_neutral_start
        return sample.sequence == sequence or now_s - start + 1e-12 < self.config.neutral_s

    def update(
        self,
        *,
        sample: FaceTrackingSample,
        now_s: float,
        dt: float,
        pose: tuple[float, float, float] | None,
        linear_speed_m_s: float,
        yaw_speed_rad_s: float,
        ready: bool = True,
        enabled: bool = True,
    ) -> FacialLocomotionCommand:
        """Consume a fresh face sample and measured motion without reading hands.

        Args:
            sample: Transport-validated face weights with receipt age and sequence.
            now_s: Monotonic wall time shared with the receiver.
            dt: Positive physics timestep in seconds.
            pose: Measured world X, Y and heading, or None in preview.
            linear_speed_m_s: Measured planar speed magnitude.
            yaw_speed_rad_s: Measured yaw-speed magnitude.
            ready: Valid simulation and XR session with no articulation fault.
            enabled: Explicit facial-control arm state owned by the caller.

        Returns:
            Current recognition state and supported body-frame velocity intent.
        """
        if self._fault is not None:
            return self._publish("fault", self._fault, stop_immediately=True)
        if not _finite(now_s) or now_s < 0 or not _finite(dt) or dt <= 0:
            self._last_time_s = None
            return self._inhibit("Invalid input clock or simulation timestep", fault=self._action is not None)
        previous = self._last_time_s
        self._last_time_s = now_s
        if enabled is not True or ready is not True:
            return self._inhibit(
                "Facial controls disabled" if enabled is not True else "Facial locomotion is not ready"
            )
        if previous is not None and (now_s < previous or now_s - previous > self.config.max_sample_age_s):
            return self._inhibit("Face update interrupted; return to neutral")
        values = self._read_sample(sample, now_s)
        if values is None:
            return self._inhibit("Fresh valid face tracking is required; return to neutral after recovery")
        sequence = sample.sequence
        eye_only = getattr(sample, "eye_only", False)
        # Full snapshots and upper-only snapshots have different sequence clocks.
        # Only the receiver's shared eye counter can prove upper-face continuity
        # across a coverage change. Older callers retain the conservative handoff.
        eye_sequence = getattr(sample, "eye_sequence", None)
        previous_eye_sequence = self._last_eye_sequence
        if type(eye_sequence) is not int or eye_sequence < 0:
            eye_sequence = None
        self._last_eye_sequence = eye_sequence
        regional = self.config.forward_gesture == "squint" and eye_sequence is not None  # Step and hold share OSC.
        if regional and previous_eye_sequence is not None and eye_sequence < previous_eye_sequence:
            self._last_sequence = None  # The receiver restarted. A prior hold cannot survive a new input clock.
            return self._inhibit("Eye stream sequence restarted; return to neutral")
        shared_eyes = self.config.control_mode == "hold" and regional  # Only hold supports a seamless region handoff.
        if shared_eyes:
            eye_only = self._hold_uses_eyes_only(sample, values, now_s)
            if eye_only:
                sequence = eye_sequence
        fresh = sequence != self._last_sequence
        if eye_only != self._eye_only:
            self._eye_only = eye_only
            if self._last_sequence is not None:
                mouth_in_progress = any(
                    action in ("strafe_left", "strafe_right", "back")
                    for action in (self._action, self._candidate, self._hold_paused_action)
                )
                if not shared_eyes or previous_eye_sequence is None or mouth_in_progress:
                    self._last_sequence = sequence
                    return self._inhibit("Face tracking coverage changed; return to neutral")
                self._mouth_armed = False
                fresh = eye_sequence != previous_eye_sequence
        elif self._last_sequence is not None and sequence < self._last_sequence:
            self._last_sequence = sequence
            return self._inhibit("Face stream sequence restarted; return to neutral")
        self._last_sequence = sequence
        arguments = dict(
            now_s=now_s,
            dt=dt,
            pose=pose,
            linear_speed_m_s=linear_speed_m_s,
            yaw_speed_rad_s=yaw_speed_rad_s,
        )
        if self.config.control_mode == "hold":
            # A complete eye packet can precede the mouth while the cached full face is still valid.
            # Observe that blink or reopening once. A later mouth packet cannot refresh the same eyes.
            fresh_eyes = eye_sequence != previous_eye_sequence if shared_eyes else fresh
            if fresh_eyes:  # Legacy inputs without a separate eye counter retain their original timing.
                self._update_blink_latch(values, now_s)
            return self._update_hold(values, fresh=fresh, fresh_eyes=fresh_eyes, **arguments)  # Two input clocks.
        if self._action is not None:
            return self._advance_motion(**arguments)
        if regional and eye_sequence != previous_eye_sequence:  # Observe split eye packets before the step gate.
            eye_action, neutral = self._classify(values)  # Keep the mode's existing priority and marker rules.
            self._eye_evidence = (eye_action, now_s)  # Wait for a fresh full frame to actually request the step.
            if not fresh and not neutral and not self._neutral_ready:
                self._neutral_since_s = None  # An observed blink interrupts rest before the mouth catches up.
            if not fresh and self._candidate in ("forward", "turn_left", "turn_right"):
                opposite = "EyesClosedR" if self._candidate == "turn_left" else "EyesClosedL"
                reopening = self._wink_confirmed and values[opposite] <= self._opposite_eye_limit(self._candidate)
                if eye_action != self._candidate and not reopening:  # A confirmed wink may legitimately open.
                    self._clear_recognition()  # A new complete face cannot erase an intervening blink or reversal.
                    return self._publish("awaiting_neutral", "Eye gesture interrupted. Relax before retrying.")
        if not fresh:
            return self._publish(
                self.command.state,
                self.command.detail,
                target=self.command.target,
                progress=self.command.progress,
            )
        action = self._recognize(values, now_s)
        if action is not None:
            self._action = action
            return self._advance_motion(activating=True, **arguments)
        return self.command
