# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify and display the six native anchored FACE deadline checks."""

from gesture_lab.study_report import _ACTIONS, report_page  # Reuse local labels and a script-free page.


def _require_fields(data: dict, expected: dict) -> None:
    """Reject absent fields and numeric values masquerading as booleans or counters."""
    if not isinstance(data, dict) or any(
        type(data.get(key)) is not type(value) or key not in data or data[key] != value
        for key, value in expected.items()  # Ignore unrelated device metadata and saved paths.
    ):
        raise ValueError("The native split evidence does not match the anchored protocol.")


def render_native_split(report: dict) -> str:
    """Reconstruct the 100 Hz schedule before presenting any recorded outcome."""
    _require_fields(
        report,
        dict(
            passed=True,
            phase="complete",
            fixture_restored=True,  # Finished and restored the original inputs.
            mode="preview",
            control_mode="hold",
            forward_gesture="squint",  # Anchored ordinary FACE.
            split_preview=True,
            split_preview_passed=True,  # Require the separate native protocol.
            retry_preview=False,
            study_preview=False,
            verify_turns=False,
            follow_up=False,  # No extra observers.
            hardware_tracking_tested=False,
            osc_transport_tested=False,
            payload_tested=False,  # Synthetic packets.
            headset_visual_acceptance_tested=False,
            rendered_image_content_reviewed=False,  # No visual claims.
        ),
    )
    motion = report.get("split_motion")  # Check all four measured maxima, including angular speed.
    if not isinstance(motion, dict):
        raise ValueError("Missing native split motion measurements.")
    for key in ("position_delta_m", "orientation_delta_rad", "linear_speed_m_s", "angular_speed_rad_s"):
        if type(motion.get(key)) not in (int, float) or not 0 <= motion[key] <= 1e-4:  # Native limits.
            raise ValueError("The split preview exceeded the root motion limit.")
    for key in ("preview_max_sampled_position_delta_m", "preview_max_sampled_yaw_delta_rad"):
        if type(report.get(key)) not in (int, float) or not 0 <= report[key] <= 1e-4:  # Native preview tolerance.
            raise ValueError("The anchored preview exceeded the motion limit.")
    rows = report.get("split_checks")  # Retain the protocol order, including each negative control.
    if not isinstance(rows, list) or len(rows) != 6:
        raise ValueError("Expected six native split checks.")
    full = delayed = fired = 0  # Derive counts independently of the stored summary.
    body = []  # Only checked values and known action labels enter the page.
    for action, deadline in (("forward", 350), ("turn_left", 180), ("turn_right", 250)):
        for early in (10, 0):  # Test one tick short before testing the exact deadline.
            row = rows[delayed]  # One late lower-face completion per effort.
            eye = deadline - early  # Last pair measured from the first deliberate effort.
            full += 35 + eye // 10 + 1  # Neutral margin, ordinary high samples and the final completion.
            observed = None if early else action  # The mouth adds no eye time.
            _require_fields(
                row,
                dict(
                    action=action,
                    eye_ms=eye,
                    completion_ms=eye + 20,
                    observed=observed,  # Two ticks later.
                    eye_sequence=full,
                    sequence=full,  # Both receiver counters must agree at completion.
                ),
            )
            delayed += 1  # Count this validated regional split.
            fired += int(row["observed"] is not None)  # Count a verified activation once.
            full += 5  # Five fresh relaxed faces follow each check, including the last one.
            body.append(
                f'<tr><th scope="row">{_ACTIONS[action]}</th><td>{deadline}</td><td>{eye}</td>'
                f"<td>{eye + 20}</td><td>{_ACTIONS[observed]}</td></tr>"  # Never interpolate archive labels.
            )
    _require_fields(
        report.get("split_packet_timing"),
        dict(
            full=full,
            together=full - delayed - 1,
            delayed=delayed,  # First poll has no prior eye counter.
            unknown=1,
            upper_only=0,
            max_delay_ms=20,  # The complete face remained valid between polls.
        ),
    )
    html = (
        "<h2>Command timing</h2><p>Times start at the first deliberate eye pair. "
        "The mouth completed each face 20 ms after the final eye pair.</p>"
        '<div class="scroll"><table><thead><tr><th>Request</th><th>Deadline (ms)</th><th>Last eyes (ms)</th>'
        f"<th>Full face (ms)</th><th>Observed</th></tr></thead><tbody>{''.join(body)}</tbody></table></div>"
        f"<h2>Local polling</h2><p>Of {full} full faces, {full - delayed - 1} updated with the eyes, "
        f"{delayed} updated later and 1 had unknown timing. No eye-only fallback occurred.</p>"
        f"<p>Peak root displacement was {motion['position_delta_m']:g} m and rotation was "
        f"{motion['orientation_delta_rad']:g} rad. Peak speeds were {motion['linear_speed_m_s']:g} m/s and "
        f"{motion['angular_speed_rad_s']:g} rad/s during these checks.</p>"  # Display actual measured maxima.
    )
    return report_page(
        f"{fired} commands confirmed and {delayed - fired} short efforts rejected",  # Verified counts.
        "Scripted Isaac Sim preview",
        "100 Hz anchored hold with synthetic OSC packets.",
        html,
        footer="No headset tracking, network transport or wearer performance was tested.",  # Protocol limits.
    )
