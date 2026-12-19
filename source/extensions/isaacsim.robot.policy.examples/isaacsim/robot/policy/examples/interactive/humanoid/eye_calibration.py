# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Fit per-eye controls from an explicitly started, bounded guided session.

This module accepts already-polled samples and keeps capture rows in memory only
while calibration runs. Its result contains thresholds and aggregate statistics.
The host owns user consent, movement inhibition, profile persistence, and applying
the validated settings to the facial controller.
"""

from __future__ import annotations

import math
from collections.abc import Iterator  # Share one receipt clock for positive and negative gesture checks.
from copy import deepcopy
from dataclasses import replace  # Validate legacy adjustments against the immutable FACE configuration.
from numbers import Real

EYE_FIELDS = ("EyesClosedL", "EyesClosedR", "LidTightenerL", "LidTightenerR")
_DEFAULT_WINK_DELAYS = (0.18, 0.25, 0.50)  # Left, right and post-blink seconds in the FACE launcher.
PROFILE_FIELDS = frozenset(
    (
        "wink_threshold",
        "left_wink_release_threshold",
        "right_wink_threshold",
        "right_wink_release_threshold",
        "left_wink_opposite_threshold",
        "right_wink_opposite_threshold",
        "wink_eye_difference",
        "eye_open_threshold",
        "squint_threshold",
        "squint_release_threshold",
        "right_squint_threshold",
        "right_squint_release_threshold",
        "squint_max_eye_closure",
        "squint_max_eye_difference",
    )
)
# Each tuple contains its prompt key, preparation duration, and capture duration.
PHASES = (
    ("neutral", 5.0, 4.0),
    ("blink", 5.0, 6.0),
    ("left_wink", 5.0, 4.0),
    ("right_wink", 5.0, 4.0),
    ("squint", 5.0, 4.0),
)
CAPTURE_PHASES = tuple(name for name, _, duration in PHASES if duration)
SQUINT_PHASES = tuple(phase for phase in PHASES if phase[0] in ("neutral", "blink", "squint"))
SQUINT_PROFILE_FIELDS = frozenset(
    (
        "squint_threshold",
        "squint_release_threshold",
        "right_squint_threshold",
        "right_squint_release_threshold",
        "squint_max_eye_closure",
        "squint_max_eye_difference",
    )
)
MIN_SAMPLES = 24
MIN_COVERAGE = 0.60
MAX_SAMPLE_AGE_S = 0.25
MAX_TRACKING_GAP_S = 1.0
MAX_CAPTURE_HZ = 30.0
MAX_SAMPLES_PER_PHASE = 200
MAX_BLINK_CAPTURE_HZ = 120.0
MAX_EVIDENCE_PER_PHASE = 2048  # Accommodate six seconds at 240 Hz while bounding all full-rate checks.
SQUINT_ACTIVATION_FRACTION = 0.15
SQUINT_RELEASE_FRACTION = 0.06
SQUINT_ACTIVATION_MARGIN = 0.04
SQUINT_RELEASE_MARGIN = 0.015
SQUINT_MINIMUM_GAP = 0.06
SQUINT_STRONG_LID_GAP = 0.12
SQUINT_CORROBORATING_LID_GAP = 0.025
RIGHT_WINK_ACTIVATION_FRACTION = 0.45


def _finite(value: object) -> bool:
    """Accept finite real values while excluding boolean flags."""
    return isinstance(value, Real) and not isinstance(value, bool) and math.isfinite(value)


def _quantile(values: list[float], fraction: float) -> float:
    """Interpolate a quantile of a nonempty finite sample sequence."""
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    lower = int(position)
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


class EyeCalibrationError(ValueError):
    """Describe a capture or separation failure without applying partial settings.

    Args:
        issue: Stable short code for the headset's failure display.
        detail: Human-readable explanation for status and logs.
        phase: Capture responsible for the failed fit, when known.
    """

    def __init__(self, issue: str, detail: str, *, phase: str = "") -> None:
        super().__init__(detail)
        self.issue = issue
        self.phase = phase
        self.summary: dict | None = None


def _threshold_pair(
    neutral_high: float,
    intent_low: float,
    name: str,
    *,
    phase: str = "",
    activation_fraction: float = 0.60,
) -> tuple[float, float]:
    """Place release and activation inside a measured neutral-to-intent gap."""
    gap = intent_low - neutral_high
    if gap < 0.08:
        raise EyeCalibrationError("overlap", f"{name} overlaps the relaxed signal range", phase=phase)
    release = min(0.50, neutral_high + 0.25 * gap)
    activation = max(0.05, neutral_high + activation_fraction * gap)
    if release <= neutral_high + 0.01 or activation <= release:
        raise EyeCalibrationError("overlap", f"{name} has insufficient room for release and activation", phase=phase)
    return activation, release


def _squint_threshold_pair(neutral_high: float, intent_low: float, name: str) -> tuple[float, float]:
    """Place one lid's start and release markers inside the measured signal gap.

    Args:
        neutral_high: 95th percentile of that lid's relaxed readings.
        intent_low: 20th percentile of that lid's deliberate small-squint readings.
        name: Eye and gesture to identify in a failed fit.

    Returns:
        Activation and release thresholds, in that order. The small fractions of
        the gap keep both markers within reach of a gentle squint. The absolute
        margins leave room for fluctuations above the measured relaxed range.

    Raises:
        EyeCalibrationError: If the measurements leave too little separation to
            fit two distinct markers above relaxation.
    """
    gap = intent_low - neutral_high
    if gap + 1e-12 < SQUINT_MINIMUM_GAP:
        raise EyeCalibrationError("squint_overlap", f"{name} overlaps the relaxed signal range", phase="squint")
    activation = max(0.05, neutral_high + max(SQUINT_ACTIVATION_MARGIN, SQUINT_ACTIVATION_FRACTION * gap))
    release = min(0.50, neutral_high + max(SQUINT_RELEASE_MARGIN, SQUINT_RELEASE_FRACTION * gap))
    if release <= neutral_high + 0.01 or not release < activation < intent_low:
        raise EyeCalibrationError(
            "squint_overlap", f"{name} has insufficient room for release and activation", phase="squint"
        )
    return activation, release


def fit_squint_lid_thresholds(neutral_channels: dict, squint_channels: dict) -> dict:
    """Fit two lid markers, allowing a smaller rise to corroborate a strong opposite lid.

    A narrow gap must exceed the upper neutral spread for that eye. Its markers
    stay inside that measured gap. The caller still checks that both markers
    were reached together and that eye closure separates the squint from winks.
    """
    fields = ("LidTightenerL", "LidTightenerR")
    gaps = {}
    for field in fields:
        rest = neutral_channels.get(field)
        intent = squint_channels.get(field)
        if not isinstance(rest, dict) or not isinstance(intent, dict):
            raise EyeCalibrationError("profile", f"Missing squint measurements for {field}")
        points = (rest.get("p50"), rest.get("p95"), intent.get("p20"))
        if any(not _finite(v) or not 0 <= v <= 1 for v in points) or points[0] > points[1]:
            raise EyeCalibrationError("profile", f"Invalid squint measurements for {field}")
        gaps[field] = points[2] - points[1]

    thresholds = {}
    for field, other, prefix in ((fields[0], fields[1], ""), (fields[1], fields[0], "right_")):
        high = neutral_channels[field]["p95"]
        low = squint_channels[field]["p20"]
        gap = gaps[field]
        noise = high - neutral_channels[field]["p50"]
        if (
            gap < SQUINT_MINIMUM_GAP
            and gaps[other] >= SQUINT_STRONG_LID_GAP
            and gap + 1e-12 >= max(SQUINT_CORROBORATING_LID_GAP, noise)
        ):
            # The standard 0.04 absolute margin can exceed this eye's complete
            # range. Put both markers above its relaxed upper tail.
            activation = max(0.05, high + 0.60 * gap)
            release = min(0.50, high + 0.30 * gap)
            if not high < release < activation < low:
                raise EyeCalibrationError("squint_overlap", "Insufficient corroborating lid range", phase="squint")
        else:
            side = "Right" if prefix else "Left"
            activation, release = _squint_threshold_pair(high, low, f"{side} squint")
        thresholds[f"{prefix}squint_threshold"] = activation
        thresholds[f"{prefix}squint_release_threshold"] = release
    return thresholds


def _summarize_captures(captures: dict[str, list[dict[str, float]]]) -> dict:
    """Keep aggregate diagnostics for accepted rows, including incomplete phases."""
    return {
        phase: {
            "count": len(rows),
            "channels": {
                field: {
                    label: _quantile([row[field] for row in rows], fraction)
                    for label, fraction in (("p05", 0.05), ("p20", 0.20), ("p50", 0.50), ("p95", 0.95))
                }
                for field in EYE_FIELDS
            },
        }
        for phase, rows in captures.items()
        if rows
    }


def _validated_statistics(captures: dict, phases: tuple[str, ...]) -> dict:
    """Validate every required labeled capture before computing its quantiles."""
    if not isinstance(captures, dict):
        raise EyeCalibrationError("samples", "Calibration captures must be a phase mapping")
    for phase in phases:
        rows = captures.get(phase)
        if not isinstance(rows, list) or len(rows) < MIN_SAMPLES:
            raise EyeCalibrationError("samples", f"Too few valid samples for {phase}", phase=phase)
        if any(
            not isinstance(row, dict)
            or any(not _finite(row.get(field)) or not 0 <= row[field] <= 1 for field in EYE_FIELDS)
            for row in rows
        ):
            raise EyeCalibrationError("samples", f"Invalid eye data in {phase}", phase=phase)
    return _summarize_captures({phase: captures[phase] for phase in phases})


def _trim_relaxed_edges(rows: list[dict], neutral_high: dict) -> list[dict]:
    """Ignore a late start or early release when the middle still shows a sustained hold.

    Only trim rows matching relaxation on all four channels. Keep interruptions
    inside the hold, and leave short or absent gestures for the fitter to reject.
    """

    def relaxed(row: dict) -> bool:
        return all(row[field] <= neutral_high[field] + 0.015 for field in EYE_FIELDS)

    first, last = 0, len(rows)
    while first < last and relaxed(rows[first]):
        first += 1
    while last > first and relaxed(rows[last - 1]):
        last -= 1
    if last - first < max(MIN_SAMPLES, math.ceil(0.60 * len(rows))):
        return rows
    return rows[first:last]


def _prepare_fitting(captures: dict, stats: dict) -> tuple[dict, dict, float, dict]:
    """Exclude brief bilateral closures using the dedicated blink capture.

    A closure must approach the measured blink peak and rise above the phase's
    median bilateral closure. This keeps a sustained asymmetric wink or closed
    neutral pose in the evidence. At least 80 percent and 24 rows must remain.
    """
    neutral = stats["neutral"]["channels"]
    if max(neutral[field]["p50"] for field in ("EyesClosedL", "EyesClosedR")) > 0.35:
        raise EyeCalibrationError("neutral", "Relaxed eyes stayed too closed during neutral", phase="neutral")
    left_closed = neutral["EyesClosedL"]["p50"] + 0.12
    right_closed = neutral["EyesClosedR"]["p50"] + 0.12
    blink_rows = []
    reopened = False
    for row in captures["blink"]:
        left, right = row["EyesClosedL"], row["EyesClosedR"]
        if left >= left_closed and right >= right_closed:
            blink_rows.append(row)
        elif blink_rows and left < left_closed and right < right_closed:
            reopened = True
    if len(blink_rows) < 3:
        raise EyeCalibrationError(
            "blink_samples", "Too few fresh samples showed both eyes closing during ordinary blinking", phase="blink"
        )
    if not reopened:
        raise EyeCalibrationError(
            "blink_samples", "Both eyes must reopen after closing during ordinary blinking", phase="blink"
        )
    blink_rows.sort(key=lambda row: min(row["EyesClosedL"], row["EyesClosedR"]), reverse=True)
    peaks = blink_rows[: max(3, math.ceil(len(blink_rows) * 0.5))]
    blink_floor = _quantile([min(row["EyesClosedL"], row["EyesClosedR"]) for row in peaks], 0.20)
    filtered = {"blink": captures["blink"]}
    excluded_counts = {}
    for phase in stats:
        if phase == "blink":
            continue
        rows = captures[phase]
        median_closure = _quantile([min(row["EyesClosedL"], row["EyesClosedR"]) for row in rows], 0.50)
        blink_cutoff = max(blink_floor - 0.08, median_closure + 0.15)
        retained = [row for row in rows if min(row["EyesClosedL"], row["EyesClosedR"]) < blink_cutoff]
        excluded_counts[phase] = len(rows) - len(retained)
        if len(retained) < MIN_SAMPLES or len(retained) / len(rows) < 0.80:
            error = EyeCalibrationError(
                "blink_interruptions", f"Too many bilateral blink interruptions during {phase}", phase=phase
            )
            error.summary = {"blink_reference": blink_floor, "blink_excluded_counts": dict(excluded_counts)}
            raise error
        filtered[phase] = retained
    neutral_high = {field: _quantile([row[field] for row in filtered["neutral"]], 0.95) for field in EYE_FIELDS}
    for phase in ("right_wink", "squint"):
        if phase in filtered:
            filtered[phase] = _trim_relaxed_edges(filtered[phase], neutral_high)
    return filtered, _summarize_captures(filtered), blink_floor, excluded_counts


def _wink_detected(
    row: dict, overrides: dict, side: str, *, pending: bool = False, continuing: bool = False
) -> bool:
    """Match the fitted wink predicate used ahead of squint recognition."""
    if side == "left":
        closed, opened = "EyesClosedL", "EyesClosedR"
        activation, opposite = overrides["wink_threshold"], overrides["left_wink_opposite_threshold"]
    else:
        closed, opened = "EyesClosedR", "EyesClosedL"
        activation, opposite = overrides["right_wink_threshold"], overrides["right_wink_opposite_threshold"]
    if continuing:  # Only an active turn can tolerate slightly more closure in the other eye.
        other = overrides["right_wink_threshold" if side == "left" else "wink_threshold"]
        opposite = min(opposite + 0.05, other - 0.02)  # Preserve separation from the other turn's onset.
    if pending or continuing:
        closed_enough = row[closed] > overrides[f"{side}_wink_release_threshold"]  # Equality ends a hold.
    else:
        closed_enough = row[closed] >= activation  # A new direction must cross its own higher marker.
    return (
        closed_enough  # A pending wink and an active turn share only the closed-side release rule.
        and row[opened] <= opposite  # Confirmation still needs the stricter opposite-eye gate.
        and row[closed] - row[opened] >= overrides["wink_eye_difference"]
    )


def _wink_conflict(captures: dict, phases: tuple[str, ...], overrides: dict) -> EyeCalibrationError | None:
    """Find an unintended turn start in the original rows of the validated prompts.

    A single activation can start confirmation, which then uses the lower
    release marker. Keep blink transitions and rows excluded from fitting.
    Return the error so a failed squint can keep its own diagnosis while
    the caller also checks whether a separate wink fit is safe to offer.
    """
    for phase in phases:  # A refresh has no newly captured deliberate winks.
        for side in ("left", "right"):  # Check each direction with its actual fitted activation and asymmetry.
            if phase == f"{side}_wink":  # Only this direction is intentional during its own wink prompt.
                continue
            if any(_wink_detected(row, overrides, side) for row in captures[phase]):  # Inspect untrimmed pairs.
                issue = {  # Match the headset instruction to the gesture that needs repeating.
                    "blink": "blink_samples",  # Ask for ordinary bilateral blinks.
                    "neutral": "neutral",  # Ask for both eyes relaxed.
                    "squint": "squint_overlap",  # Preserve the existing squint failure.
                }.get(phase, "wink_overlap")  # The other deliberate wink produced the wrong direction.
                prompt = phase.replace("_", " ").capitalize()  # Keep raw eye values out of the diagnosis.
                return EyeCalibrationError(issue, f"{prompt} overlaps a wink on the {side}", phase=phase)
    return None  # No other captured gesture could start either turn.


def _stable_hold(matches: list[bool]) -> bool:
    """Require majority evidence and a consistent interval in a variable four-second hold."""
    accepted = sum(matches)
    if accepted >= 0.80 * len(matches):
        return True
    if accepted < math.ceil(0.65 * len(matches)):
        return False
    # Require at least 85% agreement over 40% of the captured rows. Scattered
    # peaks cannot substitute for a hold even if they dominate the capture.
    width = math.ceil(0.40 * len(matches))
    needed = math.ceil(0.85 * width)
    count = sum(matches[:width])
    for i in range(width, len(matches)):
        if count >= needed:
            return True
        count += int(matches[i]) - int(matches[i - width])
    return count >= needed


def _fit_winks(captures: dict, stats: dict) -> tuple[dict, float]:
    """Fit the original wink thresholds independently of squint effort."""

    def percentile(phase: str, field: str, label: str) -> float:
        """Read one already-computed channel statistic."""
        return stats[phase]["channels"][field][label]

    neutral = {field: percentile("neutral", field, "p95") for field in EYE_FIELDS}
    open_limit = max(neutral["EyesClosedL"], neutral["EyesClosedR"]) + 0.02
    if open_limit > 0.35:
        raise EyeCalibrationError(
            "neutral", "Relaxed eye closure is above the supported open-eye range", phase="neutral"
        )
    left_activation, left_release = _threshold_pair(
        neutral["EyesClosedL"], percentile("left_wink", "EyesClosedL", "p20"), "Left wink", phase="left_wink"
    )
    right_activation, right_release = _threshold_pair(
        neutral["EyesClosedR"],
        percentile("right_wink", "EyesClosedR", "p20"),
        "Right wink",
        phase="right_wink",
        activation_fraction=RIGHT_WINK_ACTIVATION_FRACTION,
    )
    opposite_left = max(neutral["EyesClosedR"], percentile("left_wink", "EyesClosedR", "p95")) + 0.02
    opposite_right = max(neutral["EyesClosedL"], percentile("right_wink", "EyesClosedL", "p95")) + 0.02
    # A measured opposite-eye opening may sit above the neutral-based threshold.
    # Raise that eye's activation within its deliberate range before deciding
    # the gestures overlap. Release continues to describe actual relaxation.
    left_activation = max(left_activation, opposite_right + 0.025)
    right_activation = max(right_activation, opposite_left + 0.025)
    for phase, activation, field in (
        ("left_wink", left_activation, "EyesClosedL"),
        ("right_wink", right_activation, "EyesClosedR"),
    ):
        if activation > percentile(phase, field, "p20") - 0.02:
            raise EyeCalibrationError(
                "wink_overlap", "The opposite eye closes too far to separate left and right winks", phase=phase
            )
    left_difference = _quantile([row["EyesClosedL"] - row["EyesClosedR"] for row in captures["left_wink"]], 0.20)
    right_difference = _quantile([row["EyesClosedR"] - row["EyesClosedL"] for row in captures["right_wink"]], 0.20)
    wink_difference = min(left_difference, right_difference)
    if wink_difference < 0.04:
        raise EyeCalibrationError(
            "wink_overlap",
            "Hold one eye clearly more closed than the other during each wink",
            phase="left_wink" if left_difference <= right_difference else "right_wink",
        )
    required_difference = min(0.50, max(0.02, wink_difference * 0.5))
    overrides = {
        "wink_threshold": left_activation,
        "left_wink_release_threshold": left_release,
        "right_wink_threshold": right_activation,
        "right_wink_release_threshold": right_release,
        "left_wink_opposite_threshold": opposite_left,
        "right_wink_opposite_threshold": opposite_right,
        "wink_eye_difference": required_difference,
        "eye_open_threshold": open_limit,
    }
    for phase, side in (("left_wink", "left"), ("right_wink", "right")):
        matches = [_wink_detected(row, overrides, side) for row in captures[phase]]
        stable = _stable_hold(matches) if side == "right" else sum(matches) >= 0.80 * len(matches)
        if not stable:
            raise EyeCalibrationError("wink_overlap", f"{phase} varies too much for a stable threshold", phase=phase)
    return overrides, wink_difference


def _timed_rows(
    phase: str, rows: list[dict], times: list[float] | None, breaks: set[int] | None
) -> Iterator[tuple[dict, float, bool]]:
    """Yield complete rows and indicate when elapsed time must restart before the current observation."""
    if times is None:
        duration = next(length for name, _, length in PHASES if name == phase)  # Blinks occupy six seconds.
        times = [index * duration / len(rows) for index in range(len(rows))]  # Offline fixtures fill the prompt.
    if len(times) != len(rows) or not all(_finite(t) for t in times):
        raise EyeCalibrationError("samples", f"Missing or invalid {phase} timestamps", phase=phase)
    previous = None  # Never inherit timing from a different prompt.
    for index, (row, now) in enumerate(zip(rows, times, strict=True)):  # Locate the next packet after each outage.
        interrupted = breaks is not None and index in breaks  # A short invalid interval can fit between two receipts.
        gap = previous is not None and not 0 < now - previous <= MAX_SAMPLE_AGE_S  # Include reversed clocks.
        yield row, now, interrupted or gap  # Let the current observation begin the next continuous run.
        previous = now  # The next gap is always measured between adjacent packets.


def _released_pair(row: dict, settings: dict) -> bool:
    """Match the calibrated open-eye exception shared by blink recovery and squint activation."""
    left, right = row["EyesClosedL"], row["EyesClosedR"]  # Both wink release bounds must be satisfied.
    return (
        left <= settings["left_wink_release_threshold"]  # Reject even a slight remaining unilateral hold.
        and right <= settings["right_wink_release_threshold"]
        and max(left, right) <= settings["squint_max_eye_closure"]  # Preserve the common hard ceiling.
        and (
            max(left, right) <= settings["eye_open_threshold"]  # Either both eyes are clearly open...
            or abs(left - right) <= 0.75 * settings["wink_eye_difference"]  # ...or safely below wink contrast.
        )
    )


def _wink_runs(
    phase: str,
    evidence: dict,
    settings: dict,
    times: dict,
    breaks: dict,
    wink_delays: tuple[float, float, float],
    neutral_s: float = 0.25,  # The launcher can adjust release-band blink recovery independently.
) -> Iterator[tuple[dict, float, bool, str | None, float, bool]]:
    """Follow one uninterrupted eye-only wink for both the intended and unintended action checks."""
    if (
        not isinstance(wink_delays, tuple)  # Reject malformed settings before reading any packets.
        or len(wink_delays) != 3
        or not all(_finite(t) and 0.08 <= t <= limit for t, limit in zip(wink_delays, (1, 1, 5), strict=True))
        or wink_delays[2] < wink_delays[0]  # Match the ordinary controller's post-blink minimum.
        or not _finite(neutral_s)  # A malformed delay can never establish sustained relaxation.
        or not 0.10 <= neutral_s <= 1.0
    ):
        raise EyeCalibrationError("profile", "Unsupported wink confirmation durations", phase=phase)
    delays = {"left": wink_delays[0], "right": wink_delays[1]}  # Each eye uses its own confirmation window.
    side = held = None  # Separate a pending turn from a previously confirmed but briefly paused one.
    start = None  # A lone activation contributes zero elapsed seconds.
    relaxed = None  # Track a relaxed interval even if a headset gives a small nonzero closure offset.
    blink = confirmed = False  # Each capture begins from an independent preparation period.
    for row, now, interrupted in _timed_rows(phase, evidence[phase], times.get(phase), breaks.get(phase)):
        if interrupted:  # Do not join fragments through a receiver outage or an invalid observation.
            side = held = start = None  # Forget even an established turn after tracking loss.
            relaxed = None  # A receiver gap also ends evidence for recovery after a blink.
            blink = confirmed = False  # New packets must establish a new hold.
        left, right = row["EyesClosedL"], row["EyesClosedR"]  # Compare both closures on the same packet.
        if left >= settings["wink_threshold"] and right >= settings["right_wink_threshold"]:
            blink = True  # A one-sided tail after bilateral closure must last longer.
        elif left <= min(settings["eye_open_threshold"], settings["left_wink_release_threshold"]) and right <= min(
            settings["eye_open_threshold"], settings["right_wink_release_threshold"]
        ):
            blink = False  # A clearly open pair restores normal confirmation.
        if (
            blink  # Additional recovery only matters for a preceding bilateral closure.
            and "squint_max_eye_closure" in settings  # A wink-only fit has no qualified squint envelope.
            and _released_pair(row, settings)  # Both closures must stay inside their own release bands.
            and row["LidTightenerL"] <= settings["squint_release_threshold"]  # Both lids also relax.
            and row["LidTightenerR"] <= settings["right_squint_release_threshold"]
        ):
            relaxed = now if relaxed is None else relaxed  # Begin only at the first released sample.
            if now - relaxed >= neutral_s:  # Use the same recovery clock as a calibrated preview.
                blink = False  # The next unilateral closure can use its ordinary delay.
        else:
            relaxed = None  # A new closure or tightening breaks the interval.
        if held and (left if held == "left" else right) <= settings[f"{held}_wink_release_threshold"]:
            held = None  # Release ends permission to resume a paused turn.
        previous = side  # A new direction must cross its activation marker.
        side = None  # Silence interrupts a pending timer.
        for candidate in ("left", "right"):  # Preserve the production classifier's priority order.
            if _wink_detected(
                row,  # Evaluate the same complete pair for both sides.
                settings,  # Keep the proposed markers fixed across the entire capture.
                candidate,  # Each eye has its own activation and opposite limits.
                pending=candidate in (previous, held),  # A paused hold may resume above release.
                continuing=confirmed and previous == candidate,  # Only active turns allow extra opposite closure.
            ):
                side = candidate  # Only one side can qualify on a given eye pair.
                break
        if side is None or side != previous:  # A resumed turn must earn confirmation time again.
            start = now if side else None  # Exclude the pause from the measured interval.
            confirmed = False  # Restore the strict opposite-eye limit until the new hold qualifies.
        duration = now - start if start is not None else 0.0  # Use actual time across fresh observations.
        if side is not None:  # Delay applies to the unilateral portion only.
            required = max(delays[side], wink_delays[2] if blink else 0.0)  # Never shorten a side's own delay.
            if duration + 1e-12 >= required:  # Include equality at floating-point timer boundaries.
                confirmed = True  # Allow the established turn to use the larger opposite-eye limit.
                held = side  # A transient conflict may now pause this particular direction.
                blink = False  # The longer one-sided confirmation has been demonstrated.
        yield row, now, interrupted, side, duration, confirmed  # Share the same evidence with the Forward check.


def _check_wink_holds(
    evidence: dict, settings: dict, times: dict, breaks: dict, wink_delays: tuple[float, float, float], neutral_s: float
) -> dict[str, float]:
    """Check both deliberate turns before making either available as a fallback."""
    longest = {}  # Persist durations only, never timestamps or individual measurements.
    for side in ("left", "right"):  # A good right wink must not conceal a failed left one.
        phase = f"{side}_wink"  # Use the untrimmed prompt including blinks and release samples.
        runs = _wink_runs(phase, evidence, settings, times, breaks, wink_delays, neutral_s)  # Shared timing.
        best = max((dt for _, _, _, eye, dt, confirmed in runs if eye == side and confirmed), default=0.0)
        if not best:  # A high activation percentage can still consist entirely of short flashes.
            raise EyeCalibrationError(
                "wink_overlap", f"Hold the {side} wink steadily through confirmation", phase=phase
            )
        longest[side] = best  # Store only the longest confirmed interval for this direction.
    return longest  # A partial pair cannot reach a saved fit.


def _check_squint_hold(
    rows: list[dict], times: list[float] | None, confirm_s: float, thresholds: dict, breaks: set[int] | None = None
) -> float:
    """Check untrimmed pairs in order, including interruptions omitted from the amplitude fit."""
    if not _finite(confirm_s) or not 0.30 <= confirm_s <= 1.0:
        raise EyeCalibrationError("profile", "Unsupported squint confirmation duration", phase="squint")
    start = None  # A new pair must start this clock.
    longest = 0.0  # A single pair covers zero seconds.
    for row, now, interrupted in _timed_rows("squint", rows, times, breaks):
        if interrupted:
            start = None  # Do not count confirmation time across lost tracking or a stalled receiver.
        if not _squint_pair_matches(row, thresholds):
            start = None
            continue
        if start is None:
            start = now
        longest = max(longest, now - start)
    if longest + 1e-12 < confirm_s:
        raise EyeCalibrationError(
            "squint_overlap", f"Hold both lids above their markers together for {confirm_s:g} seconds", phase="squint"
        )
    return longest


def _squint_pair_matches(row: dict, thresholds: dict) -> bool:
    """Require both raised lids and a closure pair inside the fitted squint envelope."""
    left, right = row["EyesClosedL"], row["EyesClosedR"]
    return (
        row["LidTightenerL"] >= thresholds["squint_threshold"]
        and row["LidTightenerR"] >= thresholds["right_squint_threshold"]
        and max(left, right) <= thresholds["squint_max_eye_closure"]
        and abs(left - right) <= thresholds["squint_max_eye_difference"]
    )


def _can_start_forward(row: dict, settings: dict) -> bool:
    """Mirror the hold controller's open-eye exception when checking for unintended Forward."""
    if _squint_pair_matches(row, settings):  # The ordinary calibrated closure envelope already qualifies.
        return True
    return (
        row["LidTightenerL"] >= settings["squint_threshold"]  # Only activation can begin a new command.
        and row["LidTightenerR"] >= settings["right_squint_threshold"]  # Both lids must qualify together.
        and _released_pair(row, settings)  # Keep a slightly offset but released closure eligible.
    )


def _forward_conflict(
    evidence: dict,
    settings: dict,
    times: dict,
    breaks: dict,
    confirm_s: float,
    wink_delays: tuple[float, float, float] = _DEFAULT_WINK_DELAYS,  # Use the selected confirmation delays.
    neutral_s: float = 0.25,  # Keep post-blink behavior consistent with the active hold profile.
) -> EyeCalibrationError | None:
    """Check whether a non-squint cue could confirm Forward from an initially armed face."""
    if not _finite(confirm_s) or not 0.30 <= confirm_s <= 1.0:  # Reject malformed durations before comparison.
        return EyeCalibrationError("profile", "Unsupported squint confirmation duration", phase="squint")
    for phase in ("neutral", "blink", "left_wink", "right_wink"):
        if phase not in evidence:  # A three-prompt refresh has no new deliberate winks.
            continue
        start = None  # Every negative example must span the actual confirmation period.
        armed = True  # Replay each prompt independently from a relaxed pose.
        runs = _wink_runs(phase, evidence, settings, times, breaks, wink_delays, neutral_s)  # Same turn timeline.
        for row, now, interrupted, side, _, _ in runs:  # Pending and confirmed winks both take priority.
            if interrupted:  # Never accumulate support across invalid or stale packets.
                start = None
            if side is not None:  # Include release-band evidence while the same turn is still held.
                armed = False  # A clear turn wins and its tightening cannot become a new Forward request.
            elif (
                row["LidTightenerL"] <= settings["squint_release_threshold"]
                and row["LidTightenerR"] <= settings["right_squint_release_threshold"]
            ):
                armed = True  # Both lids have released since any preceding wink.
            if not armed or not _can_start_forward(row, settings):
                start = None  # Discard shorter runs and isolated high samples.
            elif start is None:
                start = now  # Begin at the first eligible observation, exactly as in hold preview.
            elif now - start + 1e-12 >= confirm_s:  # Include equality at the configured deadline.
                issue = {"neutral": "neutral", "blink": "blink_samples"}.get(phase, "wink_overlap")
                label = phase.replace("_", " ").capitalize()  # Keep measurements out of the diagnosis.
                return EyeCalibrationError(issue, f"{label} can trigger squint Forward", phase=phase)
    return None  # No uninterrupted unintended squint reached confirmation.


def _fit_squint(captures: dict, stats: dict, wink_overrides: dict, blink_floor: float) -> dict:
    """Fit squint against observed blinks and the wink predicates that will remain active."""

    def percentile(phase: str, field: str, label: str) -> float:
        """Read one already-computed channel statistic."""
        return stats[phase]["channels"][field][label]

    neutral = {field: percentile("neutral", field, "p95") for field in EYE_FIELDS}
    for field, release in (
        ("EyesClosedL", wink_overrides["left_wink_release_threshold"]),
        ("EyesClosedR", wink_overrides["right_wink_release_threshold"]),
    ):
        if neutral[field] > min(release, wink_overrides["eye_open_threshold"]):
            raise EyeCalibrationError(
                "neutral",
                "Relaxed eye closure exceeds the saved open-eye range; repeat full eye calibration",
                phase="neutral",
            )
    lids = fit_squint_lid_thresholds(stats["neutral"]["channels"], stats["squint"]["channels"])

    squint_closure = max(percentile("squint", field, "p95") for field in ("EyesClosedL", "EyesClosedR"))
    if blink_floor - squint_closure < 0.08:
        raise EyeCalibrationError(
            "blink_overlap", "Squint closure overlaps full blinking; keep the eyes partly open", phase="squint"
        )
    closure_limit = min(0.80, max(0.10, (blink_floor + squint_closure) / 2))
    if closure_limit <= squint_closure + 0.01:
        raise EyeCalibrationError(
            "blink_overlap", "The squint closes the eyes beyond the supported range", phase="squint"
        )
    squint_difference = (
        _quantile([abs(row["EyesClosedL"] - row["EyesClosedR"]) for row in captures["squint"]], 0.95) + 0.03
    )
    if squint_difference > 0.50:
        raise EyeCalibrationError("squint_overlap", "The two eyes are too uneven during the squint", phase="squint")
    overrides = {
        **lids,
        "squint_max_eye_closure": closure_limit,
        "squint_max_eye_difference": squint_difference,
    }
    if not _stable_hold([_squint_pair_matches(row, overrides) for row in captures["squint"]]):
        raise EyeCalibrationError("squint_overlap", "Squint varies too much", phase="squint")
    return overrides


def fit_eye_calibration(
    captures: dict[str, list[dict[str, float]]],
    *,
    squint_times: list[float] | None = None,
    squint_confirm_s: float = 0.50,
    wink_delays: tuple[float, float, float] = _DEFAULT_WINK_DELAYS,  # Mirror the active hold controller.
    neutral_s: float = 0.25,  # Blink recovery after a sustained released pose.
) -> dict:
    """Fit all eye controls from the five labeled captures.

    Wink release uses 25 percent of the measured gap. Activation uses 60
    percent on the left and 45 percent on the right, with a cross-eye margin.
    Gentle squint uses 6 and 15 percent with explicit margins above relaxation.
    Neither turn may start during another prompted gesture, including blink
    transitions and relaxation. A sustained Forward must occur only during
    the squint prompt. Other offline prompts cover their full duration uniformly.

    Args:
        captures: Phase-labeled rows of the four eye channels.
        squint_times: Receipt times in seconds. Omit only for uniformly sampled full-prompt fixtures.
        squint_confirm_s: Confirmation interval used by the facial controller.
        wink_delays: Required left, right and post-blink confirmation times in seconds.
        neutral_s: Continuous relaxed time required after a blink when closure offsets remain.

    Returns:
        Complete controller overrides and aggregate phase statistics.

    Raises:
        EyeCalibrationError: A capture is invalid or its gestures overlap.
    """
    # Offline callers supply a single complete set of rows for fitting and verification.
    times = {"squint": squint_times} if squint_times is not None else {}  # Preserve explicit offline timing.
    return _fit_full(captures, captures, times, squint_confirm_s, {}, wink_delays=wink_delays, neutral_s=neutral_s)


def _fit_full(
    captures: dict,
    evidence: dict,
    times: dict[str, list[float]],
    squint_confirm_s: float,
    breaks: dict[str, set[int]],
    fallback_overrides: dict | None = None,  # An existing squint may remain enabled after a failed fit.
    wink_delays: tuple[float, float, float] = _DEFAULT_WINK_DELAYS,  # No change to the saved marker schema.
    neutral_s: float = 0.25,  # Active recovery delay.
) -> dict:
    """Fit amplitudes at the established cadence and verify every observed eye pair."""
    stats = _validated_statistics(captures, CAPTURE_PHASES)
    summary = {"mode": "full", "phases": stats}
    try:
        fitting_rows, fit_stats, blink_floor, excluded = _prepare_fitting(captures, stats)
        summary.update(fit_phases=fit_stats, blink_reference=blink_floor, blink_excluded_counts=excluded)
        wink_overrides, wink_difference = _fit_winks(fitting_rows, fit_stats)
    except EyeCalibrationError as error:
        error.summary = {**summary, **(error.summary or {})}
        raise
    conflict = _wink_conflict(evidence, CAPTURE_PHASES, wink_overrides)  # Protect both full and fallback fits.
    try:
        squint_overrides = _fit_squint(fitting_rows, fit_stats, wink_overrides, blink_floor)
        proposed = {**wink_overrides, **squint_overrides}  # Match the complete proposed controller.
        conflict = conflict or _forward_conflict(
            evidence, proposed, times, breaks, squint_confirm_s, wink_delays, neutral_s
        )  # Verify the combined settings, including post-blink recovery.
        if conflict is not None:  # A valid intended hold cannot excuse a second, unintended action.
            raise conflict
        summary["squint_hold_s"] = _check_squint_hold(
            evidence["squint"], times.get("squint"), squint_confirm_s, proposed, breaks.get("squint")
        )
    except EyeCalibrationError as error:
        error.summary = dict(summary)
        mixed = {**(fallback_overrides or {}), **wink_overrides}  # Only a qualified prior Forward can survive.
        if conflict is None and fallback_overrides is not None:  # Check the profile that would actually remain.
            conflict = _forward_conflict(evidence, mixed, times, breaks, squint_confirm_s, wink_delays, neutral_s)
        if conflict is None:  # Offer the independent wink pair only when every negative example passed.
            try:  # The fallback may have different lid-release markers from a failed candidate.
                error.summary["wink_hold_s"] = _check_wink_holds(evidence, mixed, times, breaks, wink_delays, neutral_s)
            except EyeCalibrationError:  # Preserve the original squint diagnosis when both fits fail.
                pass  # Neither wink is offered without continuous evidence on both sides.
            else:
                error.summary["validated_wink_overrides"] = wink_overrides  # Never save the rejected squint.
        raise
    try:  # Qualify each positive gesture against the exact markers the launcher would install.
        summary["wink_hold_s"] = _check_wink_holds(evidence, proposed, times, breaks, wink_delays, neutral_s)
    except EyeCalibrationError as error:
        error.summary = dict(summary)  # No fallback from an unconfirmed turn.
        raise
    return {
        "overrides": {**wink_overrides, **squint_overrides},
        "summary": {
            **summary,
            "minimum_wink_difference": wink_difference,
            "squint_fit_fractions": {
                "activation": SQUINT_ACTIVATION_FRACTION,
                "release": SQUINT_RELEASE_FRACTION,
            },
            "squint_fit_margins": {"activation": SQUINT_ACTIVATION_MARGIN, "release": SQUINT_RELEASE_MARGIN},
        },
    }


def _validated_retained_overrides(overrides: dict) -> dict:
    """Require a complete numerical profile before retaining its wink settings."""
    if (
        not isinstance(overrides, dict)
        or set(overrides) != PROFILE_FIELDS
        or any(not _finite(value) or not 0 <= value <= 1 for value in overrides.values())
    ):
        raise EyeCalibrationError("profile", "The saved eye profile is incomplete or invalid")
    for activation, release in (
        ("wink_threshold", "left_wink_release_threshold"),
        ("right_wink_threshold", "right_wink_release_threshold"),
        ("squint_threshold", "squint_release_threshold"),
        ("right_squint_threshold", "right_squint_release_threshold"),
    ):
        if overrides[activation] < 0.05 or overrides[release] > 0.50 or overrides[release] >= overrides[activation]:
            raise EyeCalibrationError("profile", "The saved eye profile has invalid activation or release thresholds")
    for opposite, activation in (
        ("left_wink_opposite_threshold", "right_wink_threshold"),
        ("right_wink_opposite_threshold", "wink_threshold"),
    ):
        if overrides[opposite] > overrides[activation] - 0.02 + 1e-12:
            raise EyeCalibrationError("profile", "The saved wink thresholds cannot distinguish the opposite eye")
    if (
        overrides["eye_open_threshold"] > 0.35
        or not 0.10 <= overrides["squint_max_eye_closure"] <= 0.80
        or overrides["squint_max_eye_difference"] > 0.50
    ):
        raise EyeCalibrationError("profile", "The saved eye profile has invalid closure limits")
    return dict(overrides)


def fit_squint_calibration(
    captures: dict[str, list[dict[str, float]]],
    retained_overrides: dict,
    *,
    squint_times: list[float] | None = None,
    squint_confirm_s: float = 0.50,
) -> dict:
    """Refresh gentle squint from three phases while retaining a valid wink profile.

    Args:
        captures: Neutral, blink, and squint rows of the four eye channels.
        retained_overrides: Complete existing controller-validated eye profile.
        squint_times: Receipt times in seconds. Omit only for uniformly sampled full-prompt fixtures.
        squint_confirm_s: Confirmation interval used by the facial controller.

    Returns:
        Complete overrides with six refreshed squint fields and aggregate statistics.

    Raises:
        EyeCalibrationError: The old profile or new measurements cannot support a distinct squint.
    """
    # Offline refreshes verify the same complete rows used for estimating the new thresholds.
    times = {"squint": squint_times} if squint_times is not None else {}  # Use the same offline timing contract.
    return _fit_refresh(captures, retained_overrides, captures, times, squint_confirm_s, {})  # Uniform other cues.


def _fit_refresh(
    captures: dict,
    retained_overrides: dict,
    evidence: dict,
    times: dict[str, list[float]],
    squint_confirm_s: float,
    breaks: dict[str, set[int]],
    wink_delays: tuple[float, float, float] = _DEFAULT_WINK_DELAYS,  # No new deliberate winks on a refresh.
    neutral_s: float = 0.25,  # Negative observations still follow the current recovery profile.
) -> dict:
    """Recheck retained turn markers against the full stream while refreshing the squint fit."""
    overrides = _validated_retained_overrides(retained_overrides)
    stats = _validated_statistics(captures, tuple(name for name, _, _ in SQUINT_PHASES))
    evidence = {phase: evidence[phase] for phase in stats}  # A refresh only observes these three new prompts.
    summary = {"mode": "squint", "phases": stats}
    try:
        fitting_rows, fit_stats, blink_floor, excluded = _prepare_fitting(captures, stats)
        summary.update(fit_phases=fit_stats, blink_reference=blink_floor, blink_excluded_counts=excluded)
        squint_overrides = _fit_squint(fitting_rows, fit_stats, overrides, blink_floor)
        conflict = _wink_conflict(evidence, tuple(stats), overrides)  # Check even brief crossings of a saved marker.
        overrides.update(squint_overrides)  # Work on the validated copy, leaving the retained profile intact.
        conflict = conflict or _forward_conflict(
            evidence, overrides, times, breaks, squint_confirm_s, wink_delays, neutral_s
        )  # Check neutral and blink observations with the retained winks.
        if conflict is not None:  # Check retained turns and new Forward against the same three prompts.
            raise conflict
        summary["squint_hold_s"] = _check_squint_hold(
            evidence["squint"], times.get("squint"), squint_confirm_s, overrides, breaks.get("squint")
        )
    except EyeCalibrationError as error:
        error.summary = {**summary, **(error.summary or {})}
        raise
    return {
        "overrides": overrides,
        "summary": {
            **summary,
            "retained_fields": sorted(PROFILE_FIELDS - SQUINT_PROFILE_FIELDS),
            "squint_fit_fractions": {
                "activation": SQUINT_ACTIVATION_FRACTION,
                "release": SQUINT_RELEASE_FRACTION,
            },
            "squint_fit_margins": {"activation": SQUINT_ACTIVATION_MARGIN, "release": SQUINT_RELEASE_MARGIN},
        },
    }


def ease_right_wink_calibration(result: dict) -> dict:
    """Ease a legacy fitted right-eye threshold using only its saved full-session aggregates.

    A squint-only profile or a hand-tuned right wink keeps its settings. The
    stored release, opposite-eye limit and required asymmetry stay in force.
    """
    if not isinstance(result, dict):
        raise EyeCalibrationError("profile", "The saved calibration must be a mapping")
    overrides = _validated_retained_overrides(result.get("overrides"))
    updated = deepcopy(result)
    summary = result.get("summary")
    if not isinstance(summary, dict) or summary.get("mode") != "full":
        return updated
    phases = summary.get("fit_phases", summary.get("phases"))
    if not isinstance(phases, dict) or not all(p in phases for p in CAPTURE_PHASES):
        return updated

    def channel(phase: str, field: str, source: dict = phases) -> dict:
        stats = source[phase]  # Validate old carrying captures with the same checks as the fitted phases.
        if not isinstance(stats, dict) or type(stats.get("count")) is not int or stats["count"] < MIN_SAMPLES:
            raise EyeCalibrationError("profile", f"Insufficient saved samples for {phase}")
        channels = stats.get("channels")
        quantiles = channels.get(field) if isinstance(channels, dict) else None
        if not isinstance(quantiles, dict):
            raise EyeCalibrationError("profile", f"Missing saved {phase} {field}")
        values = [quantiles.get(key) for key in ("p05", "p20", "p50", "p95")]
        if any(not _finite(v) or not 0 <= v <= 1 for v in values) or values != sorted(values):
            raise EyeCalibrationError("profile", f"Invalid saved {phase} {field}")
        return quantiles

    neutral = channel("neutral", "EyesClosedR")["p95"]
    held = channel("right_wink", "EyesClosedR")["p20"]
    left_wink_right_eye = channel("left_wink", "EyesClosedR")["p95"]
    opposite_limit = max(neutral, left_wink_right_eye) + 0.02
    legacy, release = _threshold_pair(neutral, held, "Right wink", phase="right_wink")
    if not all(
        math.isclose(overrides[key], expected, rel_tol=0, abs_tol=1e-8)
        for key, expected in (
            ("right_wink_threshold", max(legacy, opposite_limit + 0.025)),
            ("right_wink_release_threshold", release),
            ("left_wink_opposite_threshold", opposite_limit),
        )
    ):
        return updated
    activation, _ = _threshold_pair(
        neutral, held, "Right wink", phase="right_wink", activation_fraction=RIGHT_WINK_ACTIVATION_FRACTION
    )
    # Aggregates omit the pairing between the two eyes. A carrying pose can
    # raise one closure even at rest, before a squint is requested.
    closure_high = channel("squint", "EyesClosedR")["p95"]  # Preserve the ordinary squint clearance.
    raw = summary.get("phases", {})  # Some older fits kept the carrying block only in their raw summary.
    if not isinstance(raw, dict):  # An unreadable history cannot establish that easing is safe.
        return updated
    carrying = collect_carrying_poses(raw, phases)  # Both raw and fitted resting closures can constrain a turn.
    if carrying is None:  # An orphaned carrying neutral lacks a measured squint.
        return updated
    for phase, group in carrying:  # A lower fitted percentile must not hide a higher recorded value.
        try:
            high = channel(phase, "EyesClosedR", group)["p95"]  # Require adequate, ordered evidence.
        except EyeCalibrationError:  # Keep the previous marker if either carrying summary is unusable.
            return updated
        closure_high = max(closure_high, high)  # Reserve space for each measured negative example.
    eased = max(activation, opposite_limit + 0.025, closure_high + 0.02)  # Leave clearance above the worst pose.
    if eased < overrides["right_wink_threshold"]:
        updated["overrides"]["right_wink_threshold"] = eased
    return updated


def collect_carrying_poses(raw: dict, fitted: dict) -> list[tuple[str, dict]] | None:
    """Locate recorded carrying poses that must stay clear of a new turn threshold.

    Args:
        raw: Saved prompt statistics before blink filtering.
        fitted: Statistics used to fit the markers, or the raw mapping if no separate fit was stored.

    Returns:
        Each prompt name paired with its source mapping, or None if carrying rest lacks a matching squint.
    """
    sources = (raw,) if raw is fitted else (raw, fitted)  # Some profiles have no separate filtered copy.
    prompts = ("neutral_box", "squint_box")  # Both rest and deliberate squint must stay clear of turns.
    found = [(phase, source) for source in sources for phase in prompts if phase in source]  # Keep both ranges.
    if found and not any(phase == "squint_box" for phase, _ in found):
        return None  # A neutral-only capture cannot bound the stronger effort.
    return found  # Historical squint-only blocks remain useful for turn clearance.


def _saved_eye_channels(stats: object) -> dict | None:
    """Require adequate coverage and ordered finite quantiles before using one saved prompt."""
    if not isinstance(stats, dict) or type(stats.get("count")) is not int or stats["count"] < MIN_SAMPLES:
        return None  # An interrupted capture cannot supply a measured range.
    channels = stats.get("channels")  # Validate closure and lid evidence together.
    if not isinstance(channels, dict):
        return None  # Missing channels cannot establish compatibility or a new marker.
    for field in EYE_FIELDS:  # A complete eye pair includes both closures and both tighteners.
        channel = channels.get(field)
        if not isinstance(channel, dict):
            return None  # Do not fill an absent channel with the other eye's data.
        values = [channel.get(name) for name in ("p05", "p20", "p50", "p95")]  # Check the stored order.
        if any(not _finite(v) or not 0 <= v <= 1 for v in values) or values != sorted(values):
            return None  # Ignore contradictory or out-of-range quantiles.
    return channels  # Preserve the original summary for persistence.


def _carrying_ranges(summary: dict) -> list[tuple[dict | None, dict | None]]:
    """Keep every recorded carrying pair, marking incomplete evidence so refits can decline it."""
    prompts = ("neutral_box", "squint_box")  # Relaxation and intent must come from the same carrying block.
    completed = summary.get("completed_phases")  # Historical full profiles often lack this list.
    ranges = []  # The raw and fitted summaries can contain different carrying ranges.
    for source in (summary.get("phases"), summary.get("fit_phases")):
        if not isinstance(source, dict) or not any(name in source for name in prompts):
            continue  # Ordinary five-prompt profiles contribute no carrying constraints.
        if completed is not None and not (isinstance(completed, list) and all(name in completed for name in prompts)):
            return [(None, None)]  # Explicitly incomplete phases cannot qualify through row counts.
        relaxed = _saved_eye_channels(source.get("neutral_box"))  # Retain higher carrying rest levels.
        held = _saved_eye_channels(source.get("squint_box"))  # Retain weaker deliberate carrying squints.
        ranges.append((relaxed, held))  # A malformed source must still block automatic easing.
    if not ranges and isinstance(completed, list) and any(name in completed for name in prompts):
        return [(None, None)]  # Missing historical measurements cannot silently disappear from a new fit.
    return ranges


def ease_squint_calibration(result: dict) -> dict:
    """Lower a saved profile's squint effort using its aggregate measurements.

    The host must validate the source profile and returned overrides against the
    controller configuration before applying or saving them. This function checks
    the supporting phase counts and ordered finite quantiles, preserves the
    measured neutral-to-intent separation, and changes only squint activation and
    release. Older profiles with both box phases retain their combined measured
    range. Raw samples and a new collection are unnecessary.

    Args:
        result: Existing profile containing overrides and aggregate summary.

    Returns:
        An independent copy with reduced squint thresholds and fit metadata.

    Raises:
        EyeCalibrationError: Supporting statistics are invalid or thresholds would increase.
    """
    if not isinstance(result, dict):
        raise EyeCalibrationError("profile", "The saved calibration must be a mapping")
    overrides, summary = result.get("overrides"), result.get("summary")
    if (
        not isinstance(overrides, dict)
        or set(overrides) != PROFILE_FIELDS
        or any(not _finite(value) or not 0 <= value <= 1 for value in overrides.values())
        or not isinstance(summary, dict)
        or not isinstance(summary.get("phases"), dict)
    ):
        raise EyeCalibrationError("profile", "The saved calibration is incomplete or invalid")
    phases = summary.get("fit_phases", summary["phases"])
    if not isinstance(phases, dict):
        raise EyeCalibrationError("profile", "The saved fitting statistics are invalid")
    neutral = _saved_eye_channels(phases.get("neutral"))  # Preserve the established free-hands fit.
    squint = _saved_eye_channels(phases.get("squint"))  # Require both deliberate lids and closures.
    if neutral is None or squint is None:
        raise EyeCalibrationError("profile", "Missing or invalid saved neutral or squint measurements")
    relaxed_ranges, held_ranges = [neutral], [squint]  # Add any historical carrying measurements independently.
    for relaxed, held in _carrying_ranges(summary):
        if relaxed is None or held is None:  # A partial carrying block cannot justify lowering either marker.
            raise EyeCalibrationError("profile", "Incomplete or invalid saved carrying measurements")
        relaxed_ranges.append(relaxed)  # Require room above both free and carrying relaxation.
        held_ranges.append(held)  # Preserve separation from blink closure under either condition.
    blink_floor = summary.get("blink_reference")
    squint_closure = max(
        channels[field]["p95"] for channels in held_ranges for field in ("EyesClosedL", "EyesClosedR")
    )
    if not _finite(blink_floor) or not 0 <= blink_floor <= 1 or blink_floor - squint_closure < 0.08:
        raise EyeCalibrationError("blink_overlap", "Saved squint and blink ranges are insufficiently separated")
    updated = deepcopy(result)
    for field, activation_key, release_key in (
        ("LidTightenerL", "squint_threshold", "squint_release_threshold"),
        ("LidTightenerR", "right_squint_threshold", "right_squint_release_threshold"),
    ):
        neutral_high = max(channels[field]["p95"] for channels in relaxed_ranges)  # Clear every relaxed range.
        intent_low = min(channels[field]["p20"] for channels in held_ranges)  # Stay within the weakest intent.
        activation, release = _squint_threshold_pair(
            neutral_high,
            intent_low,
            field,
        )
        if activation > overrides[activation_key] + 1e-9 or release > overrides[release_key] + 1e-9:
            raise EyeCalibrationError("profile", "The saved squint thresholds are already below the requested fit")
        updated["overrides"][activation_key] = activation
        updated["overrides"][release_key] = release
    updated["summary"]["squint_fit_fractions"] = {
        "activation": SQUINT_ACTIVATION_FRACTION,
        "release": SQUINT_RELEASE_FRACTION,
    }
    updated["summary"]["squint_fit_margins"] = {
        "activation": SQUINT_ACTIVATION_MARGIN,
        "release": SQUINT_RELEASE_MARGIN,
    }
    return updated


def resolve_legacy_profile(config: object, profile: dict) -> tuple[object, dict, list[str]]:
    """Return effective settings, the persistable fit and warnings for an already validated profile.

    Both the simulator and the optional offline replay start from a config containing
    the saved overrides. Only the simulator may persist a successful squint migration.
    A right-wink adjustment is always confined to the returned runtime settings.
    """
    warnings = []  # Report a rejected adjustment without discarding the original valid settings.
    summary = profile.get("summary")  # Legacy aggregate metadata is optional.
    summary = summary if isinstance(summary, dict) else {}  # Missing metadata cannot supply a replacement fit.
    fractions = {"activation": SQUINT_ACTIVATION_FRACTION, "release": SQUINT_RELEASE_FRACTION}
    if summary.get("mode") != "winks" and summary.get("squint_fit_fractions") != fractions:
        try:
            updated = ease_squint_calibration(profile)  # Reuse the existing aggregate-only migration.
            config = replace(config, **updated["overrides"])  # Validate the complete proposed controller first.
            profile = updated  # Only a fully validated change qualifies for persistence by the host.
        except (TypeError, ValueError) as error:
            warnings.append(f"Existing eye thresholds retained because aggregate squint refitting failed: {error}")
    if "wink_fit" not in profile:  # A separate fitted turn must not be eased again.
        try:
            effective = ease_right_wink_calibration(profile)  # Require clearance over saved carrying ranges too.
            config = replace(config, **effective["overrides"])  # Keep this adjustment in memory only.
        except (TypeError, ValueError) as error:
            warnings.append(f"Retaining measured wink thresholds: {error}")  # Preserve the last validated fit.
    return config, profile, warnings  # Leave all disk writes and diagnostics to the caller.


def calibration_profile_mismatch(status_or_summary: dict, overrides: dict) -> bool:
    """Identify squint thresholds contradicted by a completed neutral capture.

    False also means the evidence is incomplete. Hosts must keep any existing
    incompatibility flag until a successful calibration replaces the profile.
    This helper never estimates replacement thresholds or consumes live samples.

    Args:
        status_or_summary: Session status or an aggregate calibration summary.
        overrides: Current controller-validated eye profile.

    Returns:
        Whether relaxation could start Forward or prevent a fresh neutral arm.
    """
    if not isinstance(status_or_summary, dict) or not isinstance(overrides, dict):
        return False
    summary = status_or_summary.get("summary", status_or_summary)
    if not isinstance(summary, dict) or not isinstance(summary.get("phases"), dict):
        return False
    phases = summary["phases"]
    neutral = _saved_eye_channels(phases.get("neutral"))  # Use the same coverage and quantile checks as migration.
    if neutral is None:
        return False  # Incomplete baseline data cannot establish a mismatch.
    completed = summary.get("completed_phases")
    if completed is not None:
        qualified = isinstance(completed, list) and "neutral" in completed
    else:
        # Earlier successful fits stored all phases. An interrupted historical
        # run can also prove neutral completion by having reached a later phase.
        schedule = SQUINT_PHASES if summary.get("mode") == "squint" else PHASES  # Refreshes retain existing winks.
        full_capture = all(
            isinstance(phases.get(phase), dict)
            and type(phases[phase].get("count")) is int
            and phases[phase]["count"] >= MIN_SAMPLES
            for phase, _, duration_s in schedule if duration_s  # Only the prompts required by this type of fit.
        )
        duration = summary.get("duration_s")
        later_phase = status_or_summary.get("phase") in CAPTURE_PHASES[1:] or any(
            isinstance(phases.get(phase), dict)
            and type(phases[phase].get("count")) is int
            and phases[phase]["count"] > 0
            for phase in CAPTURE_PHASES[1:]
        )
        qualified = full_capture or (_finite(duration) and duration >= sum(PHASES[0][1:]) and later_phase)
    if not qualified:
        return False
    if _neutral_mismatch(neutral, overrides):  # Keep the existing free-hands safety check.
        return True
    return any(  # A profile migrated by an older build may conflict only while carrying a box.
        _neutral_mismatch(relaxed, overrides)
        for relaxed, held in _carrying_ranges(summary)
        if relaxed is not None and held is not None  # Only a complete carrying block can establish a conflict.
    )


def _neutral_mismatch(neutral: dict, overrides: dict) -> bool:
    """Evaluate each completed neutral pose independently to avoid combining different left and right poses."""
    neutral_can_start = True
    neutral_blocks_arming = False
    for field, activation_key, release_key in (
        ("LidTightenerL", "squint_threshold", "squint_release_threshold"),
        ("LidTightenerR", "right_squint_threshold", "right_squint_release_threshold"),
    ):
        activation, release = overrides.get(activation_key), overrides.get(release_key)
        if not _finite(activation) or not 0.05 <= activation <= 1:
            return False
        if not _finite(release) or not 0 <= release <= 0.50 or release >= activation:
            return False
        channel = neutral[field]  # Use the same pose for both sides of the bilateral start check.
        # Use the median here so a brief spike in a labelled neutral capture
        # cannot, by itself, invalidate the profile. Equality can start Forward.
        neutral_can_start = neutral_can_start and channel["p50"] >= activation
        # Either lid can end a hold, but both must release to arm FACE.
        # One persistently elevated channel can therefore block even winks.
        neutral_blocks_arming = neutral_blocks_arming or channel["p05"] > release
    return neutral_can_start or neutral_blocks_arming


class EyeCalibration:
    """Collect a finite sequence of explicitly labeled fresh eye samples.

    Start is an explicit host action. Every capture follows a visible preparation
    interval. Updates require a healthy XR session and fresh distinct complete
    receiver sequences. The host can inspect `status()` each frame to render the
    instruction and countdown while keeping body movement inhibited.
    The monotonic clock defines preparation and capture windows. Spoken cues run
    asynchronously, so audio completion does not advance or delay these windows.

    Args:
        squint_confirm_s: Required continuous hold in seconds, from the active controller.
        wink_delays: Left, right and post-blink confirmation times in seconds.
        neutral_s: Required relaxed time when released eye offsets remain after a blink.
    """

    def __init__(
        self,
        *,
        squint_confirm_s: float = 0.50,
        wink_delays: tuple[float, float, float] = _DEFAULT_WINK_DELAYS,
        neutral_s: float = 0.25,
    ) -> None:
        self._squint_confirm_s = squint_confirm_s
        self._wink_delays = wink_delays  # Check both sides against their actual configured delays.
        self._neutral_s = neutral_s  # Preserve the user's recovery delay across calibration restarts.
        self.state = "idle"
        self.mode = "full"
        self.issue = ""
        self.detail = ""
        self.failure_phase = ""
        self.result: dict | None = None
        self.summary: dict | None = None
        self.last_failure: dict | None = None
        self.last_cancellation: dict | None = None
        self._phases = PHASES
        self._completed_phases: list[str] = []
        self._retained_overrides: dict | None = None
        self._fallback_overrides: dict | None = None  # Full fits may retain a previously enabled squint.
        self._phase_index = 0
        self._phase_started_s = 0.0
        self._started_s = 0.0
        self._now_s = 0.0
        self._last_update_s = 0.0
        self._last_fresh_s = 0.0
        self._last_sequence = -1
        self._last_capture_s = -math.inf
        self._captures: dict[str, list[dict[str, float]]] = {}
        self._capture_times: dict[str, list[float]] = {}
        self._evidence: dict[str, list[dict[str, float]]] = {}  # Keep each fresh pair for turn checks.
        self._evidence_times: dict[str, list[float]] = {}  # Time each fresh pair, including negative examples.
        self._evidence_breaks: dict[str, set[int]] = {}  # Multiple invalid polls need one boundary per gap.

    @property
    def active(self) -> bool:
        """Return whether an explicitly started session is still running."""
        return self.state == "running"

    def start(
        self, *, now_s: float, retained_overrides: dict | None = None, fallback_overrides: dict | None = None
    ) -> dict:
        """Start a full calibration or a three-phase squint refresh.

        Args:
            now_s: Monotonic time when the first instruction appears.
            retained_overrides: Select the three-phase refresh and retain the saved winks.
            fallback_overrides: During a full fit, check any separate winks against this retained Forward profile.
        """
        if not _finite(now_s):
            raise ValueError("Calibration time must be finite")
        if retained_overrides is not None and fallback_overrides is not None:
            raise ValueError("A squint refresh cannot install separate winks")  # These are distinct protocols.
        fallback = _validated_retained_overrides(fallback_overrides) if fallback_overrides is not None else None
        retained = _validated_retained_overrides(retained_overrides) if retained_overrides is not None else None
        last_failure = self.last_failure
        last_cancellation = self.last_cancellation
        self.__init__(
            squint_confirm_s=self._squint_confirm_s, wink_delays=self._wink_delays, neutral_s=self._neutral_s
        )  # Preserve all controller delays while discarding previous capture state.
        self.last_failure = last_failure
        self.last_cancellation = last_cancellation
        self._fallback_overrides = fallback  # The prior profile cannot affect the new full fit itself.
        if retained is not None:
            self.mode = "squint"
            self._phases = SQUINT_PHASES
            self._retained_overrides = retained
        self.state = "running"
        self._started_s = self._phase_started_s = self._now_s = self._last_update_s = self._last_fresh_s = now_s
        self._captures = {phase: [] for phase, _, _ in self._phases}
        self._capture_times = {phase: [] for phase, _, _ in self._phases}
        self._evidence = {phase: [] for phase in self._captures}  # Refresh sessions have no deliberate wink rows.
        self._evidence_times = {phase: [] for phase in self._captures}  # Align times and complete eye rows.
        self._evidence_breaks = {phase: set() for phase in self._captures}  # Never share gaps across prompts.
        return self.status()

    def cancel(self, reason: str = "cancelled") -> dict:
        """Cancel an active session and discard captured rows."""
        if self.active:
            phase = self._phases[self._phase_index][0]
            self.state = "cancelled"
            self.issue = reason
            self.detail = "Calibration cancelled"
            self.summary = self._session_summary(completed_only=True)
            self.last_cancellation = deepcopy(
                {
                    "state": self.state,
                    "mode": self.mode,
                    "phase": phase,
                    "issue": reason,
                    "detail": self.detail,
                    "summary": self.summary,
                    "duration_s": self._now_s - self._started_s,
                    "ended_at_s": self._now_s,
                }
            )
            self._discard_rows()
        return self.status()

    def _session_summary(self, *, completed_only: bool = False) -> dict:
        """Summarize accepted rows and distinguish phases that passed coverage."""
        captures = {
            phase: rows
            for phase, rows in self._captures.items()
            if not completed_only or phase in self._completed_phases
        }
        return {
            "mode": self.mode,
            "phases": _summarize_captures(captures),
            "completed_phases": list(self._completed_phases),
            "duration_s": self._now_s - self._started_s,
        }

    def _discard_rows(self) -> None:
        """Release raw in-memory measurements on every terminal path."""
        self._captures.clear()
        self._capture_times.clear()
        self._evidence.clear()  # Release every full-rate row on success, failure or cancellation.
        self._evidence_times.clear()  # Keep no individual observation timestamps.
        self._evidence_breaks.clear()  # Never carry an interruption into another session.
        self._fallback_overrides = None  # Discard the in-memory copy of the previous profile.

    def _fail(self, issue: str, detail: str, *, phase: str = "", summary: dict | None = None) -> dict:
        """Keep aggregate diagnostics and identify the failed capture without applying a profile."""
        self.state, self.issue, self.detail = "failed", issue, detail
        self.failure_phase = phase or self._phases[min(self._phase_index, len(self._phases) - 1)][0]
        self.summary = deepcopy(summary) if summary is not None else self._session_summary()
        self.summary.update(
            mode=self.mode,
            completed_phases=list(self._completed_phases),
            duration_s=self._now_s - self._started_s,
        )
        self.last_failure = deepcopy(
            {
                "state": self.state,
                "mode": self.mode,
                "phase": self.failure_phase,
                "issue": self.issue,
                "detail": self.detail,
                "summary": self.summary,
                "ended_at_s": self._now_s,
            }
        )
        self.result = None
        self._discard_rows()
        return self.status()

    def _read_sample(self, sample: object, now_s: float) -> tuple[dict[str, float] | None, bool]:
        """Return any new complete eye row and whether the poll preserved tracking continuity."""
        if getattr(sample, "valid", False) is not True:
            return None, False  # Explicit confidence loss interrupts even a short hold.
        sequence = getattr(sample, "sequence", None)
        received = getattr(sample, "received_at", None)
        age = getattr(sample, "age_s", None)
        weights = getattr(sample, "weights", None)
        if (
            type(sequence) is not int
            or sequence < 0
            or sequence < self._last_sequence  # A regressing sequence cannot continue the earlier hold.
            or not _finite(received)
            or not 0 <= now_s - received <= MAX_SAMPLE_AGE_S
            or not _finite(age)
            or not 0 <= age <= MAX_SAMPLE_AGE_S
            or not isinstance(weights, dict)
            or any(not _finite(weights.get(field)) or not 0 <= weights[field] <= 1 for field in EYE_FIELDS)
        ):
            return None, False  # Stale or malformed observations cannot bridge two good rows.
        if sequence == self._last_sequence:  # A faster poller can reread a still-valid receiver packet.
            return None, True  # Neither count the same pair twice nor interrupt a valid hold.
        self._last_sequence = sequence
        self._last_fresh_s = now_s
        return {field: float(weights[field]) for field in EYE_FIELDS}, True  # Copy only the validated eye channels.

    def update(self, sample: object, *, now_s: float, ready: bool = True) -> dict:
        """Advance prompts and accept samples while the host inhibits locomotion."""
        if not self.active:
            return self.status()
        if not _finite(now_s) or now_s < self._last_update_s or now_s - self._last_update_s > MAX_TRACKING_GAP_S:
            return self._fail("timing", "Calibration update timing was interrupted")
        self._now_s = self._last_update_s = now_s
        if not ready:
            return self.cancel("session_lost")
        gap = now_s - self._last_fresh_s > MAX_SAMPLE_AGE_S  # Check for a poll stall before advancing freshness.
        row, valid = self._read_sample(sample, now_s)  # Separate valid repeated polls from tracking loss.
        if now_s - self._last_fresh_s > MAX_TRACKING_GAP_S:
            detail = "Fresh eye tracking was interrupted"
            reason = getattr(sample, "reason", "")
            if getattr(sample, "valid", False) is not True and isinstance(reason, str) and reason.strip():
                detail += ": " + " ".join(reason.split())[:160]
            return self._fail("tracking", detail)
        phase, preparation_s, capture_s = self._phases[self._phase_index]
        elapsed = now_s - self._phase_started_s
        if elapsed < preparation_s:  # Preparatory poses are outside the labeled window.
            return self.status()
        if gap or not valid:  # An interruption in any prompt can be shorter than one fitting interval.
            self._evidence_breaks[phase].add(len(self._evidence[phase]))  # Restart at the next valid pair.
        start = self._phase_started_s + preparation_s  # A closing poll may deliver an earlier in-window packet.
        in_window = row is not None and start <= sample.received_at < start + capture_s
        if in_window:  # Check receipt time before changing phases, including at the very last poll.
            if len(self._evidence[phase]) >= MAX_EVIDENCE_PER_PHASE:  # Never silently truncate a prompt.
                return self._fail("samples", f"Too many fresh samples to verify {phase}")
            self._evidence[phase].append(row)  # One packet can seed a turn below the next activation threshold.
            self._evidence_times[phase].append(float(sample.received_at))  # Include dips between fit ticks.
        if elapsed >= preparation_s + capture_s:
            if capture_s:
                times = self._capture_times[phase]
                if len(times) < MIN_SAMPLES or times[-1] - times[0] < capture_s * MIN_COVERAGE:
                    return self._fail("samples", f"Insufficient fresh coverage for {phase}")
            self._completed_phases.append(phase)
            self.summary = self._session_summary(completed_only=True)
            self._phase_index += 1
            if self._phase_index == len(self._phases):
                try:
                    checks = {
                        "evidence": self._evidence,  # Keep all negative examples, including between fit ticks.
                        "times": self._evidence_times,  # Align one receipt time to every complete eye pair.
                        "breaks": self._evidence_breaks,  # Split holds at explicit tracking failures.
                        "squint_confirm_s": self._squint_confirm_s,
                        "wink_delays": self._wink_delays,  # Include the longer post-blink confirmation.
                        "neutral_s": self._neutral_s,  # A sustained neutral after a blink restores normal timing.
                    }
                    if self._retained_overrides is None:
                        self.result = _fit_full(
                            self._captures, fallback_overrides=self._fallback_overrides, **checks  # Full capture.
                        )
                    else:
                        self.result = _fit_refresh(self._captures, self._retained_overrides, **checks)  # Saved winks.
                    self.result["summary"]["duration_s"] = now_s - self._started_s
                    self.result["summary"]["completed_phases"] = list(self._completed_phases)
                    self.summary = self.result["summary"]
                except EyeCalibrationError as error:
                    return self._fail(error.issue, str(error), phase=error.phase, summary=error.summary)
                self.state = "complete"
                self._discard_rows()
                return self.status()
            self._phase_started_s = now_s
            self._last_capture_s = -math.inf
            return self.status()
        if not in_window:
            return self.status()  # Ignore duplicate, invalid and late-arriving preparation packets.
        # Preserve the original sampling cadence for quantiles, coverage and blink reference peaks.
        capture_hz = MAX_BLINK_CAPTURE_HZ if phase == "blink" else MAX_CAPTURE_HZ
        row_limit = math.ceil(capture_s * capture_hz) if phase == "blink" else MAX_SAMPLES_PER_PHASE
        if now_s - self._last_capture_s + 1e-9 >= 1.0 / capture_hz and len(self._captures[phase]) < row_limit:
            self._captures[phase].append(row)
            self._capture_times[phase].append(float(sample.received_at))
            self._last_capture_s = now_s
        return self.status()

    def status(self) -> dict:
        """Return bounded UI feedback and a successful aggregate profile, if available."""
        phase, preparation_s, capture_s = self._phases[min(self._phase_index, len(self._phases) - 1)]
        elapsed = max(0.0, self._now_s - self._phase_started_s)
        preparing = self.active and elapsed < preparation_s
        duration = preparation_s if preparing else capture_s
        stage_elapsed = elapsed if preparing else elapsed - preparation_s
        remaining = max(0.0, duration - stage_elapsed) if self.active else 0.0
        return {
            "state": self.state,
            "mode": self.mode,
            "phase": (
                self.failure_phase
                if self.state == "failed"
                else phase
                if self.active
                else "done"
                if self.state == "complete"
                else "ready"
            ),
            "failure_phase": self.failure_phase,
            "preparing": preparing,
            "collecting": self.active and not preparing and capture_s > 0,
            "progress": min(1.0, max(0.0, stage_elapsed / duration)) if self.active and duration else 0.0,
            "time_remaining_s": int(math.ceil(remaining)),
            "result": self.result,
            "summary": self.summary,
            "last_failure": self.last_failure,
            "last_cancellation": self.last_cancellation,
            "issue": self.issue,
            "detail": self.detail,
        }
