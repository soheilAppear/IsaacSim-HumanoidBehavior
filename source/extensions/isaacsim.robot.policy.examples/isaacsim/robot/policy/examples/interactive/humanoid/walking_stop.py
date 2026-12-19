# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Bounded foot-support feedback after the operator requests zero walking velocity.

This experimental regulator returns actor commands only. It owns no simulation,
root pose, motor, hand, or grasp state. The caller must supervise actual motion
against the original operator request; corrections must never reset that guard.
A delayed stance anchor and signed support-motion window avoid treating normal
pelvis sway as continuing walking. Physical validation under load is required.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Mapping
from numbers import Real

__all__ = ["WalkingStopRegulator"]
ZERO_COMMAND = (0.0, 0.0, 0.0)


def _number(value: object, name: str) -> float:
    """Require a finite real scalar, excluding booleans."""
    if not isinstance(value, Real) or isinstance(value, bool) or not math.isfinite(value):
        raise ValueError(f"{name} must be a finite real number")
    return float(value)


def _vector(value: object, size: int, name: str) -> tuple[float, ...]:
    """Require a finite vector of the documented dimension."""
    try:
        if len(value) != size:
            raise ValueError(f"{name} must contain {size} values")
        return tuple(_number(component, name) for component in value)
    except TypeError as error:
        raise ValueError(f"{name} must contain {size} values") from error


class WalkingStopRegulator:
    """Regulate foot-centroid position and mean sole heading through actor input.

    Nonzero operator intent passes its ordinary filtered command unchanged.
    At zero intent, allow normal braking before capturing a fixed support anchor.
    Estimate signed support velocity over an exact interpolated pose window,
    then combine position error and velocity damping with continuous deadbands.
    Low-pass the capped correction in world coordinates before rotating XY into
    body-forward/body-left axes. No pelvis velocity or root-state write is used.

    Args:
        linear_gain: Foot-position error gain in inverse seconds.
        yaw_gain: Mean sole-heading error gain in inverse seconds.
        linear_damping: Signed foot-centroid velocity damping gain.
        yaw_damping: Signed mean sole-heading rate damping gain.
        braking_s: Zero-intent interval before anchor capture.
        early_stop_damping: During that interval, oppose measured forward/back gaze coast only.
        window_s: Positive support-velocity measurement window in seconds.
        filter_s: Positive correction-filter time constant in simulation seconds.
        max_linear_speed: Maximum planar correction magnitude in meters/second.
        max_yaw_speed: Maximum yaw correction magnitude in radians/second.
        position_deadband: Foot-centroid displacement deadband in meters.
        heading_deadband: Mean sole-heading displacement deadband in radians.
        linear_deadband: Support-speed deadband in meters/second.
        yaw_deadband: Support yaw-rate deadband in radians/second.
        tail_threshold: Ordinary command-tail threshold per planar/yaw channel.
    """

    INTENT_EPSILON = 1e-6

    def __init__(
        self,
        *,
        linear_gain: float = 1.5,
        yaw_gain: float = 1.5,
        linear_damping: float = 0.7,
        yaw_damping: float = 0.7,
        braking_s: float = 1.0,
        window_s: float = 0.4,
        filter_s: float = 0.15,
        max_linear_speed: float = 0.20,
        max_yaw_speed: float = 0.30,
        position_deadband: float = 0.02,
        heading_deadband: float = 0.05,
        linear_deadband: float = 0.02,
        yaw_deadband: float = 0.05,
        tail_threshold: float = 0.02,
        early_stop_damping: bool = False,
    ) -> None:
        if type(early_stop_damping) is not bool:  # A string like "0" must never enable actor corrections.
            raise ValueError("early_stop_damping must be a boolean")
        self.early_stop_damping = early_stop_damping  # The established settling controller remains the default.
        parameters = dict(
            linear_gain=linear_gain,
            yaw_gain=yaw_gain,
            linear_damping=linear_damping,
            yaw_damping=yaw_damping,
            braking_s=braking_s,
            window_s=window_s,
            filter_s=filter_s,
            max_linear_speed=max_linear_speed,
            max_yaw_speed=max_yaw_speed,
            position_deadband=position_deadband,
            heading_deadband=heading_deadband,
            linear_deadband=linear_deadband,
            yaw_deadband=yaw_deadband,
            tail_threshold=tail_threshold,
        )
        for name, value in parameters.items():
            value = _number(value, name)
            positive = name in ("filter_s", "window_s")
            if value < 0.0 or (positive and value == 0.0):
                raise ValueError(f"{name} must be {'positive' if positive else 'nonnegative'}")
            setattr(self, name, value)
        self.reset()

    @classmethod
    def from_settings(cls, settings: Mapping[str, str]) -> WalkingStopRegulator:
        """Read the optional experiment once when constructing the scene."""
        flag = settings.get("G1_GAZE_EARLY_STOP", "0").strip().lower()  # Same switch grammar as stop feedback.
        if flag not in ("0", "1", "true", "false", "yes", "no", "on", "off"):
            raise ValueError("G1_GAZE_EARLY_STOP must be a boolean")
        return cls(early_stop_damping=flag in ("1", "true", "yes", "on"))

    @property
    def status(self) -> dict:
        """Return commands and support evidence as a defensive snapshot."""
        return dict(self._status)

    def reset(self) -> None:
        """Discard the anchor, history and correction on lifecycle/input changes."""
        self._elapsed_s = self._filter_time_s = 0.0
        self._velocity = (0.0, 0.0)
        self._yaw_rate = 0.0
        self._support_pose = self._anchor = None
        self._samples = deque()
        self._correction_world = ZERO_COMMAND
        self._released_forward = 0.0  # Signed longitudinal speed that reached the actor before release.
        self._coast_brake = 0.0  # Separate scalar so no pre-anchor force leaks into position feedback.
        self._position_error = (0.0, 0.0)
        self._heading_error = 0.0
        self._publish("reset")

    def _publish(
        self,
        phase: str,
        requested: tuple = ZERO_COMMAND,
        filtered: tuple = ZERO_COMMAND,
        correction: tuple = ZERO_COMMAND,
        effective: tuple = ZERO_COMMAND,
        coast_world: tuple | None = None,
    ) -> tuple[float, float, float]:
        self._status = {
            "phase": phase,
            "active": phase in ("regulating", "damping_coast"),
            "early_stop_damping": self.early_stop_damping,
            "released_forward": self._released_forward,
            "requested": requested,
            "filtered": filtered,
            "correction": correction,
            "effective": effective,
            "elapsed_s": self._elapsed_s,
            "filter_time_s": self._filter_time_s,
            "velocity_source": "foot_support_window",
            "filtered_world_velocity": self._velocity,
            "filtered_yaw_rate": self._yaw_rate,
            "support_pose": self._support_pose,
            "support_anchor": self._anchor,
            "position_error_world": self._position_error,
            "heading_error_rad": self._heading_error,
            # Report the temporary brake in both frames without seeding the later stance controller.
            "correction_world": self._correction_world if coast_world is None else coast_world,
            "linear_gain": self.linear_gain,
            "yaw_gain": self.yaw_gain,
            "linear_damping": self.linear_damping,
            "yaw_damping": self.yaw_damping,
            "braking_s": self.braking_s,
            "window_s": self.window_s,
            "filter_s": self.filter_s,
            "max_linear_speed": self.max_linear_speed,
            "max_yaw_speed": self.max_yaw_speed,
            "position_deadband": self.position_deadband,
            "heading_deadband": self.heading_deadband,
            "linear_deadband": self.linear_deadband,
            "yaw_deadband": self.yaw_deadband,
            "tail_threshold": self.tail_threshold,
        }
        return effective

    @staticmethod
    def _radial_deadband(vector: tuple, deadband: float) -> tuple[float, float]:
        length = math.hypot(*vector)
        scale = max(0.0, length - deadband) / length if length > 0.0 else 0.0
        return tuple(value * scale for value in vector)

    @staticmethod
    def _signed_deadband(value: float, deadband: float) -> float:
        return math.copysign(max(0.0, abs(value) - deadband), value)

    def _sample_support(self, pose: tuple) -> bool:
        """Measure signed motion over an exact window, unwrapping sole yaw."""
        heading = pose[2]
        if self._samples:
            previous = self._samples[-1][3]
            heading = previous + (heading - previous + math.pi) % (2.0 * math.pi) - math.pi
        self._support_pose = (pose[0], pose[1], heading)
        self._samples.append((self._elapsed_s, *self._support_pose))
        cutoff = self._elapsed_s - self.window_s
        while len(self._samples) > 1 and self._samples[1][0] <= cutoff:
            self._samples.popleft()
        if len(self._samples) < 2 or self._samples[0][0] > cutoff + 1e-9:
            return False
        first, second = self._samples[0], self._samples[1]
        fraction = max(0.0, (cutoff - first[0]) / (second[0] - first[0]))
        boundary = (cutoff, *(first[i] + fraction * (second[i] - first[i]) for i in (1, 2, 3)))
        self._samples[0] = boundary
        current = self._samples[-1]
        self._velocity = tuple((current[i] - boundary[i]) / self.window_s for i in (1, 2))
        self._yaw_rate = (current[3] - boundary[3]) / self.window_s
        return True

    def _damp_coast(self, dt: float, yaw: float) -> tuple[float, float, float]:
        """Oppose continuing travel along the last gaze request without targeting an old foot position."""
        direction = math.copysign(1.0, self._released_forward)  # Back and Forward use the same signed test.
        cosine, sine = math.cos(yaw), math.sin(yaw)  # The foot window is measured in world coordinates.
        along = direction * (cosine * self._velocity[0] + sine * self._velocity[1])
        if not math.isfinite(along):  # A bad pose difference must reach the existing fault latch.
            raise ValueError("Nonfinite support velocity during gaze braking")
        excess = along - max(0.10, self.linear_deadband)  # Ignore small residual steps and lateral sway.
        if excess <= 0.0:
            self._released_forward = 0.0  # Latch out once settled or reversing, even if the next foot swings.
            self._coast_brake = 0.0
            return ZERO_COMMAND
        limit = min(self.max_linear_speed, abs(self._released_forward))  # Never amplify a brief or slow request.
        target = min(limit, self.linear_damping * excess)  # Oppose only measured excess longitudinal speed.
        alpha = -math.expm1(-dt / self.filter_s)  # Match the ordinary feedback attack across simulation rates.
        self._coast_brake += alpha * (target - self._coast_brake)
        self._coast_brake = min(self._coast_brake, target)  # Release immediately when the measured speed falls.
        fade = min(1.0, (self.braking_s - self._elapsed_s) / self.filter_s)  # Hand off at zero to the anchor.
        return (-direction * self._coast_brake * fade, 0.0, 0.0)  # No yaw or lateral request in this phase.

    def update(
        self,
        *,
        dt: float,
        operator_command: object,
        filtered_command: object,
        support_pose: object,
        yaw: float,
        ready: bool = True,
        gaze_owner: bool = False,
        guard_anchor: tuple[float, float, float] | None = None,
    ) -> tuple[float, float, float]:
        """Return actor input while leaving operator buffers and motion guards intact.

        Support pose is world foot-centroid x/y plus mean sole yaw in radians;
        yaw is the measured root heading used only to rotate the correction.
        When supplied, `guard_anchor` is the fixed foot pose measured by the
        motion guard at the end of braking. Use that same pose for correction
        so that the actor returns toward the stance the guard is supervising.
        Not-ready input returns zero. Invalid required input resets and raises
        ValueError for the caller's fault latch. A new operator movement does not
        depend on support measurements. The filtered command must be ordinary
        operator-filter output, never this method's previous effective output.
        Only a continuous gaze owner can authorize early longitudinal damping.
        """
        try:
            if type(ready) is not bool:
                raise ValueError("ready must be a boolean")
            if not ready:
                self.reset()
                return self._publish("unavailable")
            if type(gaze_owner) is not bool:  # Never arm from a truthy owner name or stale selector object.
                raise ValueError("gaze_owner must be a boolean")
            dt = _number(dt, "dt")
            if dt <= 0.0:
                raise ValueError("dt must be positive")
            requested = _vector(operator_command, 3, "operator_command")
            filtered = _vector(filtered_command, 3, "filtered_command")
            if any(abs(value) > self.INTENT_EPSILON for value in requested):
                self.reset()
                if self.early_stop_damping and gaze_owner and requested[0] * filtered[0] > 0.0:
                    # A turn, a reversal still braking, or a lateral request must not arm the next stop.
                    if abs(requested[1]) <= self.INTENT_EPSILON:
                        self._released_forward = filtered[0]
                return self._publish("operator", requested, filtered, effective=filtered)
            if not gaze_owner:  # An intervening handover cancels eligibility without resetting the watchdog.
                self._released_forward = self._coast_brake = 0.0
            self._elapsed_s += dt
            if not math.isfinite(self._elapsed_s):
                raise ValueError("Walking stop feedback clock became nonfinite")
            pose = _vector(support_pose, 3, "support_pose")
            yaw = _number(yaw, "yaw")
            window_ready = self._sample_support(pose)
            if math.hypot(*filtered[:2]) > self.tail_threshold or abs(filtered[2]) > self.tail_threshold:
                self._correction_world = ZERO_COMMAND
                self._filter_time_s = 0.0
                return self._publish("command_tail", requested, filtered, effective=filtered)
            if self._elapsed_s + 1e-9 < self.braking_s:
                if window_ready and self._released_forward:  # Wait for a complete post-release foot window.
                    correction = self._damp_coast(dt, yaw)
                    if correction[0]:
                        world = (math.cos(yaw) * correction[0], math.sin(yaw) * correction[0], 0.0)
                        return self._publish("damping_coast", requested, filtered, correction, correction, world)
                return self._publish("braking", requested, filtered, effective=filtered)
            self._released_forward = self._coast_brake = 0.0  # Leave the supervised stance loop unchanged.
            if guard_anchor is not None:
                self._anchor = _vector(guard_anchor, 3, "guard_anchor")
            elif self._anchor is None:
                self._anchor = self._support_pose
            if not window_ready:
                return self._publish("measuring_support", requested, filtered, effective=filtered)
            self._position_error = tuple(self._anchor[i] - self._support_pose[i] for i in (0, 1))
            self._heading_error = (self._anchor[2] - self._support_pose[2] + math.pi) % (2.0 * math.pi) - math.pi
            position = self._radial_deadband(self._position_error, self.position_deadband)
            velocity = self._radial_deadband(self._velocity, self.linear_deadband)
            target = tuple(self.linear_gain * p - self.linear_damping * v for p, v in zip(position, velocity))
            length = math.hypot(*target)
            if length > self.max_linear_speed:
                target = tuple(value * self.max_linear_speed / length for value in target)
            angular = self.yaw_gain * self._signed_deadband(self._heading_error, self.heading_deadband)
            angular -= self.yaw_damping * self._signed_deadband(self._yaw_rate, self.yaw_deadband)
            target = (*target, max(-self.max_yaw_speed, min(self.max_yaw_speed, angular)))
            alpha = -math.expm1(-dt / self.filter_s)
            self._correction_world = tuple(
                old + alpha * (new - old) for old, new in zip(self._correction_world, target)
            )
            self._filter_time_s += dt
            if not all(math.isfinite(v) for v in (*self._velocity, self._yaw_rate, *self._correction_world)):
                raise ValueError("Walking stop feedback state became nonfinite")
            world_x, world_y, angular = self._correction_world
            cosine, sine = math.cos(yaw), math.sin(yaw)
            correction = (cosine * world_x + sine * world_y, -sine * world_x + cosine * world_y, angular)
            return self._publish("regulating", requested, filtered, correction, correction)
        except ValueError:
            self.reset()
            self._publish("invalid")
            raise
