# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""An opt-in shelf-to-shelf delivery using the G1 warehouse's existing carton and grasp evidence."""

from __future__ import annotations

import math
from collections.abc import Sequence  # Accept both immutable poses and Isaac's Gf vectors.

import carb
import omni.timeline
import omni.usd
from isaacsim.core.simulation_manager import SimulationManager
from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents

from .carry_eye_study import CarryEyeStudy  # Optional paired gaze measurements, independent of the score.
from .carton_delivery import CartonDelivery
from .package_shelves import POST_WIDTH, SHELF_DEPTH, SHELF_PACKAGE_SPECS, SHELF_SPECS, SHELF_WIDTH
from .warehouse_delivery_scene import DeliveryMarkers


class WarehouseDelivery:
    """Observe physics and update shelf signs. The mission never writes to a rigid body."""

    _PRIORITY = {"clear": 0, "hand_contact": 1, "held": 2, "contact_unavailable": 3}  # Conservative per window.
    _MIN_LOAD_N = 0.02  # Match the physical grasp monitors' default contact floor.
    _MAX_GAP_M = 0.002  # A predicted contact beyond two millimetres cannot prove a hand is still loading it.

    def __init__(self, host, stage):
        self.host = host
        self.stage = stage
        self.markers = None
        self._physics_callback = None
        self._stage_subscription = None
        self._timeline_subscription = None
        self._interval = 0.0
        self._window_gate = "clear"  # Retain a brief obstruction until the next carton pose observation.
        self._release_gate = "contact_unavailable"  # No hand evidence exists before the first sample.
        self._hint = None  # Do not infer placement from an unobserved pose.
        self.eye_study = CarryEyeStudy() if getattr(host, "_delivery_eye_check", False) is True else None
        self.completed_deliveries = 0
        self.best_time_s = None
        self.last_delivery = None

        # The marked source is the upper carton's front-facing slot on the center rack.
        # Derive both landing heights and the free space from the authored shelf layout.
        carton_path = f"{host._sample_box_root_path}/Box_20"
        carton = stage.GetPrimAtPath(carton_path)
        if (
            not carton
            or carton.GetAttribute("g1:shelfIndex").Get() != 2
            or carton.GetAttribute("g1:shelfLevel").Get() != 1
            or not stage.GetPrimAtPath("/World/G1_PackageShelves/Shelf_00/Deck_1")
        ):
            raise ValueError("Open the shelf-carton Humanoid walking scene to start this delivery.")
        source = next(s for s in SHELF_PACKAGE_SPECS if s.shelf == 2 and s.level == 1 and s.lateral_offset < 0)
        width, depth, height = source.dimensions
        self.half_dimensions = (width / 2, depth / 2, height / 2)
        rack = SHELF_SPECS[source.shelf]
        pickup = (
            rack.position_xy[0] - SHELF_DEPTH / 2 + 0.005 + width / 2,
            rack.position_xy[1] + source.lateral_offset,
            rack.deck_heights[source.level],
        )
        left = SHELF_SPECS[0]
        neighbor_edge = max(
            s.lateral_offset + s.dimensions[1] / 2 for s in SHELF_PACKAGE_SPECS if s.shelf == 0 and s.level == 1
        )
        post_edge = SHELF_WIDTH / 2 - POST_WIDTH
        target = (left.position_xy[0], left.position_xy[1] + (neighbor_edge + post_edge) / 2, left.deck_heights[1])
        # Keep the painted bay inside the deck, with clearance from its neighbor and posts.
        self.pad_half_extents = (SHELF_DEPTH / 2 - 0.008, (post_edge - neighbor_edge) / 2 - 0.008)
        # Bound the center by the painted pad. Only the observed orientation determines edge clearance.
        self.task = CartonDelivery(
            carton_path,
            (*pickup[:2], pickup[2] + height / 2),
            (*target[:2], target[2] + height / 2),
            target_half_extent=self.pad_half_extents,  # _fits_on_pad checks the rotated footprint at every pose.
        )
        try:
            self.markers = DeliveryMarkers(stage, pickup, target, self.pad_half_extents)
            self.markers.update("pickup")
            # Run after the example's order-zero physics callback updates contact classifications.
            self._physics_callback = SimulationManager.register_callback(
                self.update, IsaacEvents.POST_PHYSICS_STEP, order=1
            )
            self._timeline_subscription = (
                omni.timeline.get_timeline_interface()
                .get_timeline_event_stream()
                .create_subscription_to_pop_by_type(
                    int(omni.timeline.TimelineEventType.STOP), self._on_stop, name="G1 delivery round reset"
                )
            )
            self._stage_subscription = (
                omni.usd.get_context()
                .get_stage_event_stream()
                .create_subscription_to_pop_by_type(
                    int(omni.usd.StageEventType.CLOSING), self._on_close, name="G1 delivery stage cleanup"
                )
            )
        except Exception:
            self.close()
            raise

    def _is_held(self) -> bool:
        """Identify support on this specific carton from either hand alone, opposing hands or an assisted joint."""
        path = self.task.carton_path
        if path in self.host._grabbed_objects_by_side.values():
            return True
        two_hands = self.host._bimanual_grasp_result
        return (two_hands.contact_supported and two_hands.object_path == path) or any(
            result.contact_supported and result.object_path == path
            for result in self.host._physical_grasp_results.values()
        )

    def _hand_gate(self) -> str:
        """Read current physics contacts independently of optical tracking and the grasp classifier."""
        host = self.host  # The challenge runs after the normal hand update and never polls a sensor again.
        if host._grasp_mode == "assisted":  # Assisted joints are the authority in this mode.
            return "held" if self._is_held() else "clear"  # A physical reader is not installed for assisted mode.
        if host._grasp_mode != "physical" or getattr(host, "_contact_health", None) != "ok":
            return "contact_unavailable"  # Never trust an earlier grasp result after a failed read.
        contacts = getattr(host, "_latest_hand_contacts", None)  # Empty lists are valid only on a complete read.
        if not isinstance(contacts, dict):  # An unavailable stream cannot prove release.
            return "contact_unavailable"
        loaded = False  # An actual touch may block settling but can never create pickup or carry credit.
        for side in ("left", "right"):  # Require both hands even if only one supported the load.
            readings = contacts.get(side)  # Distinguish missing coverage from a measured empty hand.
            if not isinstance(readings, (list, tuple)):
                return "contact_unavailable"  # Do not report a clean release from partial coverage.
            for sample in readings:
                path = getattr(sample, "object_path", None)  # The PhysX reader resolves each sample to its body.
                force = getattr(sample, "normal_force_n", None)  # Already expressed in newtons.
                gap = getattr(sample, "separation_m", None)  # Negative separation is ordinary penetration.
                if (
                    not isinstance(path, str) or not path.strip()  # An unknown body may be the nominated carton.
                    or type(force) not in (float, int) or not math.isfinite(force) or force < 0
                    or type(gap) not in (float, int) or not math.isfinite(gap)
                ):
                    return "contact_unavailable"  # Invalid samples cannot contribute affirmative evidence.
                if path == self.task.carton_path and force >= self._MIN_LOAD_N and gap <= self._MAX_GAP_M:
                    loaded = True  # Include a single fingertip even after the other palm leaves.
        if self._is_held():  # Only the qualified support decision can establish the transport history.
            return "held"
        return "hand_contact" if loaded else "clear"  # A hand near another carton cannot block this one.

    def _observe_eyes(self, gate: str) -> None:
        """Join the FACE result with confirmed two-hand support or a completely clear pre-lift reference."""
        context = None  # A single loaded finger or missing coverage is neither reference condition.
        if self.host._grasp_mode == "physical":  # An assisted joint cannot demonstrate measured two-hand support.
            if gate == "clear" and self.task.phase == "pickup":
                if not any(self.host._latest_hand_contacts.values()):  # Exclude even contact with a different box.
                    context = "free"  # No measured contacts on either hand before the scored lift.
            elif gate == "held" and self.task.phase == "carry":  # Require the designated carton's actual lift.
                palms = self.host._bimanual_grasp_result  # Do not infer two-hand support from a single-hand wrap.
                if palms.contact_supported and palms.object_path == self.task.carton_path:
                    context = "supported"  # A valid two-hand observation on this carton only.
        self.eye_study.consume(context)  # Consume every tick, including invalid support and missing eye samples.

    def _placement_hint(self, position: Sequence[float] | None, upright: bool, fits: bool) -> str | None:
        """Offer one relevant action only at the receiving rack while the carry is still incomplete."""
        if self.task.phase != "carry" or position is None:  # Existing labels handle all other phases.
            return None
        x, y, z = self.task.target_center  # Distance is the carton center's planar error in metres.
        if math.hypot(position[0] - x, position[1] - y) > 0.35:  # Leave distant transport on the route signs.
            return None
        if self._release_gate == "contact_unavailable":  # The operator cannot diagnose posture from missing input.
            return "contact"
        if not upright:  # Only explain the footprint after the carton is reasonably level.
            return "upright"
        if not fits:  # Check all rotated edges before suggesting a descent.
            return "center"
        if position[2] > z + self.task.LANDING_TOLERANCE_M:  # Do not suggest release above the shelf.
            return "lower" if self._release_gate == "held" else None
        if not self.task.placed_by_hand:  # A throw or unsupported entry needs a new supported set-down.
            return "regrip"
        if self._release_gate in ("held", "hand_contact"):  # The remaining blocker is a loaded hand.
            return "hands"
        return None  # Do not prompt a new action during a valid release.

    def _fits_on_pad(self, position, quaternion) -> bool:
        """Project the rotated carton onto the shelf, including overhang on either edge."""
        w, x, y, z = quaternion
        axes = (
            (1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)),
            (2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)),
        )
        for i, axis in enumerate(axes):
            radius = sum(abs(component) * half for component, half in zip(axis, self.half_dimensions))
            if abs(position[i] - self.task.target_center[i]) + radius > self.pad_half_extents[i] + 1e-6:
                return False
        return True

    def update(self, dt, context=None) -> None:
        """Sample the nominated carton at most 30 times per simulated second. Pauses advance no timer."""
        if not self.host._physics_ready or self.host._timeline_stopped or self.host._articulation_health_fault:
            return
        if self.task.phase == "delivered" or not math.isfinite(dt) or dt <= 0:
            return
        try:
            gate = self._hand_gate()  # Inspect contact coverage on every physics callback, even between poses.
            if self.eye_study is not None:  # Only an explicitly selected study consumes these observations.
                try:
                    self._observe_eyes(gate)  # Hand evidence follows FACE in the same host update.
                except Exception as error:  # Observation failure must not change a score or interrupt motion.
                    self.eye_study = None  # Never export an incomplete pair as a valid study.
                    carb.log_warn(f"Delivery eye comparison stopped ({type(error).__name__})")  # No sample data.
            if self._PRIORITY[gate] > self._PRIORITY[self._window_gate]:
                self._window_gate = gate  # A later clear reading cannot erase a tap or dropout within the window.
            self._interval += dt  # Pose queries and shelf writes remain limited to 30 Hz.
            if self._interval < 1 / 30:
                return
            interval, self._interval = self._interval, 0.0  # Align the evidence window with the observed pose.
            self._release_gate, self._window_gate = self._window_gate, "clear"  # Begin a fresh interval.
            pose = self.host._get_object_world_pose(self.task.carton_path)
            position, quaternion, upright, fits = None, None, False, False
            if pose is not None:
                position, q = pose
                x, y, z = q.GetImaginary()
                quaternion = (q.GetReal(), x, y, z)
                upright = 1.0 - 2.0 * (x * x + y * y) >= math.cos(math.radians(12))
                fits = self._fits_on_pad(position, quaternion)
            previous = self.task.phase
            phase = self.task.update(
                interval,
                self.task.carton_path,
                position,
                held=gate == "held" and self._release_gate != "contact_unavailable",  # Support at this pose.
                release_clear=self._release_gate == "clear",  # Require a complete interval without contact.
                upright=upright,
                orientation=quaternion,
                fits_on_pad=fits,
            )
            if self.eye_study is not None and phase != previous:  # Respect the actual mission boundaries.
                if phase == "delivered":
                    self.eye_study.finish()  # Preserve both conditions for inspection before a reset.
                elif phase == "pickup":
                    self.eye_study.reset()  # A lost pose or teleport started another attempt.
            hint = self._placement_hint(position, upright, fits)  # Determine feedback after the actual verdict.
            if phase != previous or hint != self._hint:  # Landing advice can change within the carry phase.
                self._hint = hint  # Avoid repeated USD edits for unchanged advice.
                if phase == "delivered":
                    elapsed = self.task.elapsed_s
                    self.completed_deliveries += 1
                    if self.best_time_s is None or elapsed < self.best_time_s:
                        self.best_time_s = elapsed
                    self.last_delivery = {
                        "elapsed_s": round(elapsed, 2),
                        "placement_error_cm": round(
                            100 * math.dist(tuple(position)[:2], self.task.target_center[:2]), 2
                        ),
                    }
                    self.markers.update(phase, elapsed_s=elapsed, best_s=self.best_time_s)
                else:
                    self.markers.update(phase, hint=hint)  # Keep the underlying mission phase unchanged.
        except Exception as error:
            carb.log_warn(f"Warehouse delivery disabled: {error}")
            self.close()

    def reset(self) -> None:
        """Clear the result on a new attempt; Isaac owns the box reset."""
        self._interval = 0.0
        self._window_gate = "clear"  # A previous trial's contact cannot block a new pickup.
        self._release_gate = "contact_unavailable"  # Await a complete observation before reporting clearance.
        self._hint = None  # Restart both signs at the pickup instruction.
        if self.eye_study is not None:  # A delivery reset cannot mix two attempts in the same comparison.
            self.eye_study.reset()  # Discard rolling references and completed rows.
        self.task.reset()
        if self.markers is not None:
            self.markers.update("pickup")

    def _on_stop(self, event) -> None:
        self.reset()

    def _on_close(self, event) -> None:
        self.close()

    def close(self) -> None:
        """Detach this observer and remove only its own scene markers."""
        self._stage_subscription = None
        self._timeline_subscription = None
        if self._physics_callback is not None:
            SimulationManager.deregister_callback(self._physics_callback)
            self._physics_callback = None
        if self.markers is not None:
            self.markers.cleanup()
            self.markers = None
        if getattr(self.host, "_delivery_challenge", None) is self:
            self.host._delivery_challenge = None

    def status(self) -> dict:
        """Return round progress in simulation seconds, independent of operator input mode."""
        task = self.task
        return dict(
            enabled=True,
            available=True,
            phase=task.phase,
            carton_path=task.carton_path,
            pickup_center=task.pickup_center,
            target_center=task.target_center,
            target_half_extent=task.target_half_extent,
            elapsed_s=round(task.elapsed_s, 2),
            settle_progress=task.settle_progress,
            release_gate=self._release_gate,  # Last pose interval, independent of XR tracking confidence.
            placement_hint=self._hint,  # Match the receiving plaque without reading back from USD.
            carry_eyes=self.eye_study.status() if self.eye_study is not None else None,  # No recording by default.
            completed_deliveries=self.completed_deliveries,
            best_time_s=round(self.best_time_s, 2) if self.best_time_s is not None else None,
            last_delivery=self.last_delivery,
        )


def enable_delivery(host) -> WarehouseDelivery:
    """Attach once to the loaded stage, including an already running warehouse."""
    stage = omni.usd.get_context().get_stage()
    if host is None or stage is None or host.g1 is None:
        raise ValueError("Load the Humanoid warehouse example first.")
    current = getattr(host, "_delivery_challenge", None)
    if current is not None:
        if current.stage == stage:
            return current
        current.close()
    host._delivery_challenge = WarehouseDelivery(host, stage)
    return host._delivery_challenge
