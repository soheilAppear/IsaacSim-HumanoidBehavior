# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recover a full eye calibration rejected only by the former per-lid contrast rule."""

from __future__ import annotations

from copy import deepcopy

from .eye_calibration import (
    CAPTURE_PHASES,
    EYE_FIELDS,
    MAX_BLINK_CAPTURE_HZ,
    MAX_SAMPLES_PER_PHASE,
    MAX_TRACKING_GAP_S,
    MIN_SAMPLES,
    PHASES,
    RIGHT_WINK_ACTIVATION_FRACTION,
    SQUINT_ACTIVATION_FRACTION,
    SQUINT_RELEASE_FRACTION,
    EyeCalibrationError,
    _finite,
    _threshold_pair,
    _validated_retained_overrides,
    fit_squint_lid_thresholds,
)


def _checked_phases(summary: dict) -> dict:
    """Validate closure and lid percentiles, coverage and their provenance before reuse."""
    phases, fitted = summary.get("phases"), summary.get("fit_phases")
    if not all(isinstance(p, dict) and set(p) == set(CAPTURE_PHASES) for p in (phases, fitted)):
        raise EyeCalibrationError("profile", "Complete raw and blink-filtered phase summaries are required")
    duration = summary.get("duration_s")
    expected = sum(preparation + capture for _, preparation, capture in PHASES)
    if not _finite(duration) or not expected <= duration <= expected + len(PHASES) * MAX_TRACKING_GAP_S:
        raise EyeCalibrationError("profile", "Invalid full-calibration duration")
    for phase, _, capture_s in PHASES:
        limit = capture_s * MAX_BLINK_CAPTURE_HZ if phase == "blink" else MAX_SAMPLES_PER_PHASE
        for stage in (phases, fitted):
            stats = stage[phase]
            if (
                not isinstance(stats, dict)
                or type(stats.get("count")) is not int
                or not MIN_SAMPLES <= stats["count"] <= limit
            ):
                raise EyeCalibrationError("profile", f"Invalid sample count for {phase}")
            channels = stats.get("channels")
            if not isinstance(channels, dict) or set(channels) != set(EYE_FIELDS):
                raise EyeCalibrationError("profile", f"Incomplete channels for {phase}")
            for field, values in channels.items():
                if not isinstance(values, dict):
                    raise EyeCalibrationError("profile", f"Invalid statistics for {phase} {field}")
                q = [values.get(key) for key in ("p05", "p20", "p50", "p95")]
                if any(not _finite(v) or not 0 <= v <= 1 for v in q) or sorted(q) != q:
                    raise EyeCalibrationError("profile", f"Invalid quantiles for {phase} {field}")
        if fitted[phase]["count"] > phases[phase]["count"]:
            raise EyeCalibrationError("profile", f"Filtered count exceeds captured count for {phase}")
    return {phase: stats["channels"] for phase, stats in fitted.items()}


def recover_separated_eye_profile(failure: dict) -> dict:
    """Construct schema-1 settings from an explicitly completed, contrast-rejected session.

    The original fitter reached the squint contrast check only after validating
    blink closure/reopening and both winks against paired rows. Those rows have
    since been discarded. Bound competing gestures using opposing percentile
    extremes; the summaries cannot establish joint frequencies or hold timing.
    The caller must restrict reuse to the intended session. No file I/O occurs.
    """
    if (
        not isinstance(failure, dict)
        or (failure.get("state"), failure.get("mode"), failure.get("phase"), failure.get("issue"))
        != ("failed", "full", "squint", "squint_overlap")
        or failure.get("detail")
        not in ("Left squint overlaps the relaxed signal range", "Right squint overlaps the relaxed signal range")
    ):
        raise EyeCalibrationError("profile", "Recovery requires a full session rejected for insufficient lid contrast")
    summary = failure.get("summary")
    if (
        not isinstance(summary, dict)
        or summary.get("mode") != "full"
        or summary.get("completed_phases") != list(CAPTURE_PHASES)
    ):
        raise EyeCalibrationError("profile", "The wearer must have completed all five calibration phases")
    measured = _checked_phases(summary)
    neutral, squint = measured["neutral"], measured["squint"]
    blink = summary.get("blink_reference")
    if not _finite(blink) or not 0 < blink <= 1:
        raise EyeCalibrationError("profile", "Missing measured bilateral blink reference")
    limits = fit_squint_lid_thresholds(neutral, squint)
    closed_fields = ("EyesClosedL", "EyesClosedR")
    open_limit = max(neutral[f]["p95"] for f in closed_fields) + 0.02
    high_squint = max(squint[f]["p95"] for f in closed_fields)
    if open_limit > 0.35 or blink - max(open_limit, high_squint) < 0.08:
        raise EyeCalibrationError("profile", "Blinks overlap ordinary open eyes or measured squint closure")
    contrasts = []
    for side, closed, opened, activate_key, fraction in (
        ("left", "EyesClosedL", "EyesClosedR", "wink_threshold", 0.60),
        ("right", "EyesClosedR", "EyesClosedL", "right_wink_threshold", RIGHT_WINK_ACTIVATION_FRACTION),
    ):
        held = measured[f"{side}_wink"][closed]["p20"]
        other_high = measured[f"{side}_wink"][opened]["p95"]
        contrasts.append(held - other_high)
        activation, release = _threshold_pair(neutral[closed]["p95"], held, side, activation_fraction=fraction)
        limits[activate_key] = max(activation, squint[closed]["p95"] + 0.02)
        limits[f"{side}_wink_opposite_threshold"] = max(neutral[opened]["p95"], other_high) + 0.02
        limits[f"{side}_wink_release_threshold"] = release
    for side, other, field, key in (
        ("left", "right", closed_fields[0], "wink_threshold"),
        ("right", "left", closed_fields[1], "right_wink_threshold"),
    ):
        limits[key] = max(limits[key], limits[f"{other}_wink_opposite_threshold"] + 0.025)
        if limits[key] > measured[f"{side}_wink"][field]["p20"] - 0.02:
            raise EyeCalibrationError("profile", f"The {side} wink does not separate from the squint or other wink")
    min_contrast = min(contrasts)
    if min_contrast < 0.04:
        raise EyeCalibrationError("profile", "Wink direction cannot be recovered from opposite-eye ranges")
    left, right = (squint[f] for f in closed_fields)
    limits.update(
        eye_open_threshold=open_limit,
        wink_eye_difference=min(0.50, min_contrast / 2),
        squint_max_eye_closure=min(0.80, max(0.10, (blink + high_squint) / 2)),
        squint_max_eye_difference=max(left["p95"] - right["p05"], right["p95"] - left["p05"]) + 0.03,
    )
    if limits["squint_max_eye_closure"] <= high_squint + 0.01:
        raise EyeCalibrationError("profile", "Squint closure exceeds the supported range")
    checked = _validated_retained_overrides(limits)
    provenance = deepcopy(summary)
    provenance.update(
        fit_method="aggregate_recovery",
        source_issue=failure["detail"],
        squint_fit_fractions={"activation": SQUINT_ACTIVATION_FRACTION, "release": SQUINT_RELEASE_FRACTION},
    )
    return {"schema_version": 1, "overrides": checked, "summary": provenance}
