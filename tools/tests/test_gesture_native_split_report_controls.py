# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the six native rows without requiring any archive or simulator."""

import sys  # Resolve the offline tools from the checkout.
import unittest  # Standard library discovery.
from pathlib import Path  # Locate the repository without relying on the working directory.
from unittest.mock import patch  # Restore the import path after loading the renderer.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from gesture_lab.native_split_report import render_native_split  # Public suite renderer.


def _report() -> dict:
    """Construct independent observed counters instead of importing the producer."""
    rows = []  # Use explicit completed frames, including all preceding release intervals.
    for action, eye, number, fired in (
        ("forward", 340, 70, False),
        ("forward", 350, 146, True),  # Squint trials.
        ("turn_left", 170, 204, False),
        ("turn_left", 180, 263, True),  # Left wink trials.
        ("turn_right", 240, 328, False),
        ("turn_right", 250, 394, True),  # Right wink trials.
    ):
        rows.append(
            dict(
                action=action,
                eye_ms=eye,
                completion_ms=eye + 20,
                eye_sequence=number,
                sequence=number,
                observed=action if fired else None,
            )
        )  # Each pair is distinct.
    return dict(
        passed=True,
        phase="complete",
        mode="preview",
        fixture_restored=True,  # Successful fixture.
        control_mode="hold",
        forward_gesture="squint",
        split_preview=True,
        split_preview_passed=True,
        study_preview=False,
        retry_preview=False,
        verify_turns=False,
        follow_up=False,  # Ordinary recognition.
        hardware_tracking_tested=False,
        osc_transport_tested=False,
        payload_tested=False,
        headset_visual_acceptance_tested=False,
        rendered_image_content_reviewed=False,
        preview_max_sampled_position_delta_m=0.0,
        preview_max_sampled_yaw_delta_rad=0.0,  # Still base.
        split_motion=dict(position_delta_m=0, orientation_delta_rad=0, linear_speed_m_s=0, angular_speed_rad_s=0),
        split_checks=rows,  # All six effort boundaries.
        split_packet_timing=dict(full=399, together=392, delayed=6, unknown=1, upper_only=0, max_delay_ms=20),
    )


class TestNativeSplitReport(unittest.TestCase):
    def test_standalone_verified_counts(self) -> None:
        report = _report()  # Inject untrusted metadata outside the evidence fields.
        report["run_id"] = "<script>private</script>"
        report["split_checks"][0]["label"] = "private"  # The original device label must never be copied.
        page = render_native_split(report)  # Generate only the aggregate report.
        for label in ("3 commands confirmed", "3 short efforts rejected", "399 full faces", "default-src 'none'"):
            self.assertIn(label, page)  # Include counts and the local-only security policy.
        self.assertNotIn("private", page)  # No reflected metadata.
        self.assertNotIn("<script", page)  # No executable content.
        report["split_motion"]["position_delta_m"] = 1e-4  # Include the exact native tolerance.
        self.assertIn("0.0001 m", render_native_split(report))  # Preserve the measured value.

    def test_invalid_evidence(self) -> None:
        for section, key, value in (
            ("", "split_preview", 1),
            ("", "follow_up", True),
            ("", "split_checks", []),  # Protocol.
            ("", "preview_max_sampled_yaw_delta_rad", 0.3),
            ("split_motion", "linear_speed_m_s", False),
            ("split_motion", "orientation_delta_rad", 0.1),
            ("split_packet_timing", "unknown", True),
            ("split_motion", "position_delta_m", -1e-6),
            ("split_motion", "angular_speed_rad_s", float("nan")),
            ("split_packet_timing", "together", 391),
            ("split_packet_timing", "max_delay_ms", 21),
            ("row", "eye_ms", 350),
            ("row", "sequence", 69),
            ("row", "completion_ms", 370),
            ("row", "observed", "forward"),
            ("row", "action", "<script>"),  # No early or unknown action.
        ):
            report = _report()  # Change one observation at a time.
            target = report["split_checks"][0] if section == "row" else report[section] if section else report
            target[key] = value  # The top-level pass flag alone cannot rescue bad evidence.
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                render_native_split(report)  # No partial output for failed evidence.
