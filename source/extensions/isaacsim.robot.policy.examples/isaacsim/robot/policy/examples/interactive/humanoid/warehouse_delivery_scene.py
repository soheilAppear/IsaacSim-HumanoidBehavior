# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""World-space shelf signs for the G1 carton delivery challenge."""

from __future__ import annotations

import math

from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade

from isaacsim.robot.policy.examples.interactive.humanoid.gaze_controls_scene import _FONT
from isaacsim.robot.policy.examples.interactive.humanoid.package_shelves import SHELF_DEPTH, SHELF_SPECS


def suggested_route(pickup_xyz, destination_xyz):
    """Return the warehouse's outer-aisle waypoints from pickup to the receiving dock."""
    sx, sy, _ = pickup_xyz
    tx, ty, _ = destination_xyz
    return ((sx - 0.53, sy, 0.0), (-2.10, sy, 0.0), (-2.10, ty, 0.0), (tx - 0.61, ty, 0.0))


class DeliveryMarkers:
    """Draw the pickup and receiving slots on their decks in both headset views.

    Markers live in the stage's session layer, outside the robot, cartons and
    shelf hierarchies. They add no rigid bodies, collisions, or input handlers.
    Coordinates and half extents are in world metres; each input Z is a deck top.
    """

    ROOT_PATH = "/World/G1_DeliveryChallenge"
    _PHASE_LABELS = {
        "pickup": ("LIFT BOX", "DELIVER HERE"),
        "carry": ("FOLLOW ARROWS", "PLACE BOX HERE"),
        "settling": ("FOLLOW ARROWS", "LET BOX SETTLE"),
        "delivered": ("DELIVERED", "DELIVERED"),
    }
    _CARRY_HINTS = {  # Only these short, prebuilt labels can replace the receiving sign.
        "hands": "CLEAR HANDS",  # The operator still has a hand on the carton.
        "contact": "CHECK CONTACT",  # The observer lacks usable release evidence.
        "center": "CENTER BOX",  # Move the carton inside the receiving pad.
        "upright": "LEVEL BOX",  # Correct tilt before settling.
        "lower": "LOWER BOX",  # The carton has yet to reach deck height.
        "regrip": "LIFT AGAIN",  # A resting carton still needs a supported set-down.
    }

    def __init__(self, stage, pickup_xyz, destination_xyz, destination_half_extents_xy):
        points = (tuple(pickup_xyz), tuple(destination_xyz))
        half_size = tuple(destination_half_extents_xy)
        if any(len(point) != 3 or not all(math.isfinite(v) for v in point) for point in points):
            raise ValueError("Shelf markers require two finite world positions")
        if len(half_size) != 2 or not all(math.isfinite(v) and v > 0 for v in half_size):
            raise ValueError("Destination half extents must be finite and positive")
        if stage.GetPrimAtPath(self.ROOT_PATH):
            raise ValueError(f"Delivery marker path already exists: {self.ROOT_PATH}")
        self._stage = stage
        self._labels = {}
        self._hint_labels = {}  # Store visibility handles separately from the two ordinary phase labels.
        self._result_meshes = {}
        self._phase = None
        self._hint = None  # Start without a carrying instruction.
        self._had_session_world = bool(stage.GetSessionLayer().GetPrimAtPath("/World"))
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            root = UsdGeom.Xform.Define(stage, self.ROOT_PATH).GetPrim()
            self._phase_attr = root.CreateAttribute("delivery:phase", Sdf.ValueTypeNames.Token)
            self._hint_attr = root.CreateAttribute("delivery:hint", Sdf.ValueTypeNames.Token)  # For native checks.
            self._hint_attr.Set("none")  # Expose the initial absence of guidance separately from pickup.
            self._materials = {
                name: self._material(name, rgb)
                for name, rgb in (
                    ("Ink", (0.015, 0.024, 0.034)),
                    ("Pickup", (1.0, 0.59, 0.13)),
                    ("Destination", (0.12, 0.86, 0.94)),
                    ("Delivered", (0.48, 1.0, 0.40)),
                )
            }
            for index, (name, position, extent) in enumerate(
                (("Pickup", points[0], (0.11, 0.14)), ("Destination", points[1], half_size))
            ):
                path = f"{self.ROOT_PATH}/{name}"
                station = UsdGeom.Xform.Define(stage, path)
                station.AddTranslateOp().Set(Gf.Vec3d(*position))
                self._corners(path + "/Corners", extent, name)
                shelf = min(SHELF_SPECS, key=lambda s: math.dist(s.position_xy, position[:2]))
                # Keep the plaque below the deck and just aisle-side of its lip.
                face_x = shelf.position_xy[0] - SHELF_DEPTH / 2 - position[0] - 0.007
                panel = UsdGeom.Xform.Define(stage, path + "/Sign")
                # Shift the source sign a little toward the center of the rack.
                # At spawn this clears the headset's lower-right gaze button.
                lateral = 0.10 if name == "Pickup" else 0.0
                panel.AddTranslateOp().Set(Gf.Vec3d(face_x, lateral, -0.064))
                self._mesh(
                    path + "/Sign/Plate",
                    [(0, 0.24, -0.038), (0, -0.24, -0.038), (0, -0.24, 0.038), (0, 0.24, 0.038)],
                    "Ink",
                )
                for phase, labels in self._PHASE_LABELS.items():
                    label = labels[index]
                    ink = "Delivered" if phase == "delivered" else name
                    text = self._letters(path + "/Sign/" + phase, label, ink)
                    if phase == "delivered":
                        self._result_meshes[name] = text
                    self._labels.setdefault(phase, []).append(text.CreateVisibilityAttr(UsdGeom.Tokens.invisible))
                if name == "Destination":  # The pickup sign and the route stay unchanged throughout carrying.
                    for key, label in self._CARRY_HINTS.items():  # Build glyph geometry once in the session layer.
                        text = self._letters(f"{path}/Sign/hint_{key}", label, name)  # Use the same plaque and ink.
                        self._hint_labels[key] = text.CreateVisibilityAttr(UsdGeom.Tokens.invisible)  # Start hidden.
            self._pickup_corners = UsdGeom.Imageable(stage.GetPrimAtPath(self.ROOT_PATH + "/Pickup/Corners"))
            self._arrows = self._route_arrows(suggested_route(*points)).CreateVisibilityAttr()
            self.update("pickup")

    def _material(self, name, rgb):
        path = f"{self.ROOT_PATH}/Materials/{name}"
        material = UsdShade.Material.Define(self._stage, path)
        shader = UsdShade.Shader.Define(self._stage, path + "/Shader")
        shader.CreateIdAttr("UsdPreviewSurface")
        color = Gf.Vec3f(*rgb)
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(color)
        shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(color * 0.7)
        material.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        return material

    def _mesh(self, path, points, material):
        mesh = UsdGeom.Mesh.Define(self._stage, path)
        self._set_quads(mesh, points)
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateDoubleSidedAttr(True)
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(self._materials[material])
        return mesh

    @staticmethod
    def _set_quads(mesh, points):
        mesh.CreatePointsAttr().Set(points)
        mesh.CreateFaceVertexIndicesAttr().Set(list(range(len(points))))
        mesh.CreateFaceVertexCountsAttr().Set([4] * (len(points) // 4))

    def _corners(self, path, half_size, material):
        """Draw open corner brackets; the shelf surface stays visible inside them."""
        points = []
        hx, hy = half_size
        size = min(0.048, hx * 0.6, hy * 0.6)
        stroke = size / 6
        for sx, sy in ((1, 1), (1, -1), (-1, 1), (-1, -1)):
            for y0, width, y1 in ((0.0, size, stroke), (stroke, stroke, size)):
                for dx, dy in ((0, y0), (width, y0), (width, y1), (0, y1)):
                    points.append((sx * (hx - dx), sy * (hy - dy), 0.003))
        self._mesh(path, points, material)

    def _route_arrows(self, waypoints):
        """Draw a few V-shaped floor markers on each verified outer-aisle segment."""
        points = []
        for start, end in zip(waypoints, waypoints[1:]):
            dx, dy = end[0] - start[0], end[1] - start[1]
            length = math.hypot(dx, dy)
            if length < 0.01:
                continue
            ux, uy = dx / length, dy / length
            count = max(1, round(length))  # Roughly one arrow per metre.
            for index in range(count):
                t = (index + 0.5) / count
                cx, cy = start[0] + t * dx, start[1] + t * dy
                # The two quads meet across the centerline; the tip points down the aisle.
                for along, across in (
                    (0.14, 0), (-0.04, 0.14), (-0.12, 0.14), (0.06, 0),
                    (0.14, 0), (0.06, 0), (-0.12, -0.14), (-0.04, -0.14),
                ):
                    points.append((cx + along * ux - across * uy, cy + along * uy + across * ux, 0.005))
        return self._mesh(self.ROOT_PATH + "/RouteArrows", points, "Destination")

    @staticmethod
    def _letter_points(label):
        """Return glyph quads in the YZ plane, reading left to right from the aisle."""
        pixel = 0.005
        left = -(6 * len(label) - 1) * pixel / 2
        points = []
        for index, glyph in enumerate(label):
            for row, bits in enumerate(_FONT[glyph]):
                for col in range(5):
                    if bits & (16 >> col):
                        u = left + (6 * index + col) * pixel
                        v = (3.5 - row) * pixel
                        points.extend(
                            [
                                (-0.002, -u, v - pixel),
                                (-0.002, -u - pixel, v - pixel),
                                (-0.002, -u - pixel, v),
                                (-0.002, -u, v),
                            ]
                        )
        return points

    def _letters(self, path, label, material):
        mesh = self._mesh(path, self._letter_points(label), material)
        mesh.GetPrim().CreateAttribute("delivery:label", Sdf.ValueTypeNames.String).Set(label)
        return mesh

    def _show_time(self, station, prefix, seconds):
        label = "DELIVERED"
        if seconds is not None and math.isfinite(seconds) and seconds >= 0:
            # Scale long rounds to minutes so the result still fits on the physical plaque.
            label = f"{prefix} {seconds:.1f} S" if seconds < 1000 else f"{prefix} {seconds / 60:.0f} MIN"
            if len(label) > 15:
                label = "DELIVERED"
        mesh = self._result_meshes[station]
        label_attr = mesh.GetPrim().GetAttribute("delivery:label")
        if label_attr.Get() != label:
            self._set_quads(mesh, self._letter_points(label))
            label_attr.Set(label)

    def update(
        self,
        phase: str,
        *,
        elapsed_s: float | None = None,
        best_s: float | None = None,
        hint: str | None = None,
    ) -> None:
        """Select a prebuilt receiving instruction and latch final times once on delivery.

        Args:
            phase: Current delivery phase from the task observer.
            elapsed_s: Completed round time for the receiving sign.
            best_s: Session best time for the pickup sign.
            hint: Optional carrying instruction. Other phases always show their own labels.

        Raises:
            ValueError: The phase or hint is outside the sign vocabulary.
        """
        if type(phase) is not str or phase not in self._PHASE_LABELS:  # Check before any stage edit.
            raise ValueError("Unknown delivery phase")
        if hint is not None and (type(hint) is not str or hint not in self._CARRY_HINTS):
            raise ValueError("Unknown delivery hint")  # Never send untrusted text to USD or error logs.
        if phase != "carry":
            hint = None  # A stale carry observation cannot obscure settling, delivery or the next pickup.
        changed = phase != self._phase  # A new receiving instruction does not change the task phase.
        if self._stage is None or (not changed and hint == self._hint):
            return
        with Usd.EditContext(self._stage, self._stage.GetSessionLayer()):
            if phase == "delivered":
                self._show_time("Pickup", "BEST", best_s)
                self._show_time("Destination", "DONE", elapsed_s)
            if self._phase is not None:  # Only the currently displayed destination label needs hiding.
                previous = self._hint_labels[self._hint] if self._hint else self._labels[self._phase][1]
                previous.Set(UsdGeom.Tokens.invisible)  # Prevent a stale instruction showing through a new label.
            destination = self._hint_labels[hint] if hint else self._labels[phase][1]  # Restore the default on clear.
            destination.Set(UsdGeom.Tokens.inherited)  # Reuse the existing mesh without rebuilding the stage.
            if hint != self._hint:
                self._hint_attr.Set(hint or "none")  # Publish only a validated key, never a position or contact.
            if changed:  # A hint-only change must not touch the pickup sign, corners, arrows or phase token.
                if self._phase is not None:
                    self._labels[self._phase][0].Set(UsdGeom.Tokens.invisible)  # Hide the previous pickup text.
                self._labels[phase][0].Set(UsdGeom.Tokens.inherited)  # Show the new pickup instruction.
                self._pickup_corners.GetVisibilityAttr().Set(
                    UsdGeom.Tokens.inherited if phase == "pickup" else UsdGeom.Tokens.invisible
                )
                visible = phase in ("carry", "settling")  # Keep the original route through settling.
                self._arrows.Set(UsdGeom.Tokens.inherited if visible else UsdGeom.Tokens.invisible)
                self._phase_attr.Set(phase)  # The challenge state remains independent of advisory text.
        self._phase, self._hint = phase, hint  # Latch only after the edit completes.

    def cleanup(self) -> None:
        """Remove only the temporary signs from their own stage."""
        if self._stage is not None:
            layer = self._stage.GetSessionLayer()
            with Usd.EditContext(self._stage, layer):
                self._stage.RemovePrim(self.ROOT_PATH)
                # Defining a child authors a parent over. Remove it only when
                # we introduced it and nothing else now needs that session spec.
                world = layer.GetPrimAtPath("/World")
                if not self._had_session_world and world and world.isInert:
                    layer.ScheduleRemoveIfInert(world)
            self._stage = None
