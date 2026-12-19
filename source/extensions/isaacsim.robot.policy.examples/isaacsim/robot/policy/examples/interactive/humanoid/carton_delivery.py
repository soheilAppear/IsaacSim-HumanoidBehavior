# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Score a shelf-to-shelf carton delivery from physics and hand-support observations."""

from __future__ import annotations

import math
from collections.abc import Sequence


def _components(values: Sequence[float] | None, count: int) -> tuple[float, ...] | None:
    """Copy finite simulator vector components without retaining a mutable pose."""
    if values is None:
        return None
    try:
        result = tuple(float(value) for value in values)
    except (ValueError, TypeError, OverflowError):
        return None
    return result if len(result) == count and all(math.isfinite(value) for value in result) else None


class CartonDelivery:
    """Track one identified carton from supported lift to a stable, released placement.

    All positions are world-space carton centers in meters. The destination height
    is the deck height plus half the upright carton height. Half extents bound
    the center. For a rotating carton, check edge clearance with ``fits_on_pad``.
    Supply simulation step durations, so pausing Isaac also pauses the task clock.
    """

    LIFT_M = 0.05
    SETTLE_S = 0.60
    MAX_STEP_S = 0.25
    LANDING_TOLERANCE_M = 0.015

    def __init__(
        self,
        carton_path: str,
        pickup_center: Sequence[float],
        target_center: Sequence[float],
        *,
        target_half_extent: Sequence[float] = (0.12, 0.12),
    ):
        self.carton_path = carton_path
        self.pickup_center = _components(pickup_center, 3)
        self.target_center = _components(target_center, 3)
        self.target_half_extent = _components(target_half_extent, 2)
        if not isinstance(carton_path, str) or not carton_path:
            raise ValueError("A named carton is required")
        if self.pickup_center is None or self.target_center is None:
            raise ValueError("Pickup and target must each be three finite world coordinates")
        if self.target_half_extent is None or min(self.target_half_extent) <= 0:
            raise ValueError("The target needs two positive center tolerances")
        if self._in_target_xy(self.pickup_center, margin=0.15):
            raise ValueError("The pickup and delivery areas must be separate")
        self.reset()

    def reset(self) -> None:
        """Start a new round without writing to the carton, hands, or robot."""
        self.phase = "pickup"
        self.elapsed_s = 0.0
        self._settled_s = 0.0
        self._pickup_armed = False
        self._carried_m = 0.0
        self._entered_with_support = False
        self._placed_by_hand = False
        self._previously_held = False
        self._previous_position = None
        self._previous_orientation = None

    @property
    def settle_progress(self) -> float:
        """Fraction of the required continuous settling time, from zero to one."""
        return min(1.0, self._settled_s / self.SETTLE_S)

    @property
    def placed_by_hand(self) -> bool:
        """Whether the observed approach and supported descent have qualified this placement."""
        return self._placed_by_hand  # Let the destination sign explain when a new supported descent is needed.

    def _in_target_xy(self, xyz: Sequence[float], *, margin: float = 0.0) -> bool:
        return all(
            abs(xyz[axis] - self.target_center[axis]) <= self.target_half_extent[axis] + margin for axis in (0, 1)
        )

    def update(
        self,
        dt: float,
        carton_path: str,
        position: Sequence[float] | None,
        *,
        held: bool,
        upright: bool,
        orientation: Sequence[float] | None = None,
        fits_on_pad: bool = True,
        release_clear: bool = True,  # Earlier trajectory fixtures use held=False for a known clean release.
    ) -> str:
        """Advance the round by one observed physics step and return its phase.

        `held` means a grasp or supporting hand contacts on this carton. A lift
        must begin where the carton was spawned. A release must occur near the
        destination deck. A carton thrown onto the pad needs to be picked up
        there and set down deliberately. An optional (w, x, y, z) quaternion
        additionally rejects a carton spinning in place during settling. Supply
        `fits_on_pad` when the caller can test the rotated footprint at this pose.
        Set `release_clear` to False for residual hand loading or unknown contact
        coverage. Neither condition proves support or permits settling credit.
        """
        if self.phase == "delivered" or carton_path != self.carton_path or dt == 0:
            return self.phase
        xyz = _components(position, 3)
        quat = _components(orientation, 4)
        norm = math.hypot(*quat) if quat is not None else 0.0
        if (
            not isinstance(dt, (float, int))
            or not math.isfinite(dt)
            or not 0 < dt <= self.MAX_STEP_S
            or xyz is None
            or (orientation is not None and not 1e-9 <= norm < math.inf)
        ):
            self.reset()
            return self.phase
        if quat is not None:
            quat = tuple(value / norm for value in quat)
        previous, previous_quat = self._previous_position, self._previous_orientation
        distance = math.dist(xyz, previous) if previous is not None else 0.0
        # A scene reset or scripted teleport cannot establish a pickup or placement.
        if distance > 0.015 + 4.0 * dt:
            self.reset()
            self._previous_position, self._previous_orientation = xyz, quat
            return self.phase
        self._previous_position, self._previous_orientation = xyz, quat
        was_held, self._previously_held = self._previously_held, held
        if self.phase == "pickup":
            dz = xyz[2] - self.pickup_center[2]
            near_pickup = math.dist(xyz[:2], self.pickup_center[:2]) <= 0.15
            if not held or not near_pickup:
                self._pickup_armed = False
            elif abs(dz) <= 0.035:
                self._pickup_armed = True
            elif self._pickup_armed and dz >= self.LIFT_M:
                self.phase = "carry"
            return self.phase

        self.elapsed_s += dt
        height = xyz[2] - self.target_center[2]
        inside = self._in_target_xy(xyz)
        if held and was_held and previous is not None:
            # Measure actual hand-supported progress towards the shelf. A throw
            # followed by a touch at the destination supplies no carried travel.
            before = math.dist(previous[:2], self.target_center[:2])
            after = math.dist(xyz[:2], self.target_center[:2])
            self._carried_m = max(0.0, self._carried_m + before - after)
            if inside and (height >= 0.03 or not self._in_target_xy(previous)):
                self._entered_with_support = True
        # Let a just-released carton complete a short set-down under gravity.
        near_deck = inside and fits_on_pad and -self.LANDING_TOLERANCE_M <= height <= 0.065
        if held:
            self._placed_by_hand = near_deck and self._entered_with_support and self._carried_m >= 0.10
        elif not near_deck or not self._placed_by_hand:
            self._placed_by_hand = False
            self._entered_with_support = False
        if (
            held  # Actual support still owns the carton.
            or release_clear is not True  # A lone loaded finger or failed sensor cannot start a release.
            or not self._placed_by_hand  # A later touch cannot legitimize a thrown carton.
            or not upright  # Flat placement is independent of hand clearance.
            or abs(height) > self.LANDING_TOLERANCE_M  # Keep the landing plane requirement.
        ):
            self.phase = "carry"
            self._settled_s = 0.0
            return self.phase

        stationary = previous is not None and distance <= 0.025 * dt
        if quat is not None and previous_quat is not None:
            # q and -q describe the same orientation.
            dot = min(1.0, abs(sum(a * b for a, b in zip(quat, previous_quat))))
            stationary = stationary and 2.0 * math.acos(dot) <= 0.15 * dt
        if self.phase == "settling" and stationary:
            self._settled_s += dt
        else:
            self._settled_s = 0.0
        self.phase = "settling"
        if self._settled_s + 1e-9 >= self.SETTLE_S:
            self._settled_s = self.SETTLE_S
            self.phase = "delivered"
        return self.phase
