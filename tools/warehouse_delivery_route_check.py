# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the marked G1 delivery route against the current warehouse colliders."""

import math


def verify_route(example) -> dict:
    """Check the real floor and body-width corridor along the marked route.

    The G1 can keep facing +X at both shelves by reversing, sidestepping left,
    and walking forward. These read-only queries validate the base path with the
    current props. The arms, carried carton, and tracker's reach are untested.
    """
    from isaacsim.robot.policy.examples.interactive.humanoid.warehouse_delivery_scene import (
        suggested_route,
    )

    scene = example._navigation_scene
    status = example.delivery_challenge_status()
    points = suggested_route(status["pickup_center"], status["target_center"])
    result = {
        "passed": False,
        "waypoints_m": points,
        "length_m": sum(math.dist(a, b) for a, b in zip(points, points[1:])),
        "corridor_width_m": 2 * (scene.CORRIDOR_HALF_WIDTH + 0.025),
        "floor_queries": 0,
        "heading": "fixed +X, forward/back and strafe only",
    }
    for first, last in zip(points, points[1:]):
        if not scene.is_path_clear(first, last, clearance_margin_m=0.025):
            result["blockers"] = list(scene.last_blocking_paths)
            result["failed_segment"] = (first, last)
            result["detail"] = scene.last_error
            return result
        samples = max(1, math.ceil(math.dist(first, last) / 0.25))
        for i in range(samples + 1):
            for dx, dy in (
                (0, 0),
                (-0.16, -0.16),
                (-0.16, 0.16),
                (0.16, -0.16),
                (0.16, 0.16),
            ):
                point = (
                    first[0] + (last[0] - first[0]) * i / samples + dx,
                    first[1] + (last[1] - first[1]) * i / samples + dy,
                    0.0,
                )
                result["floor_queries"] += 1
                floor = scene.floor_at(point)
                if floor is None or abs(floor[2]) > scene.FLOOR_TOLERANCE:
                    result["blockers"] = []
                    result["failed_floor_point"] = point
                    result["detail"] = scene.last_error or "Missing level walking support"
                    return result
    result["passed"] = True
    return result
