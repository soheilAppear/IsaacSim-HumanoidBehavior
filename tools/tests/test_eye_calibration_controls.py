# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise guided eye calibration with synthetic, labeled receiver samples."""

from __future__ import annotations

import copy
import importlib.util
import math
import unittest
from pathlib import Path
from types import SimpleNamespace

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py"
)
SPEC = importlib.util.spec_from_file_location("eye_calibration_under_test", SOURCE)
CALIBRATION = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CALIBRATION)


def values(phase: str, index: int = 0) -> dict:
    """Generate distinct neutral, wink, blink, and squint ranges."""
    row = dict.fromkeys(CALIBRATION.EYE_FIELDS, 0.05)
    if phase == "left_wink":
        row.update(EyesClosedL=0.75, EyesClosedR=0.08, LidTightenerL=0.8, LidTightenerR=0.3)
    elif phase == "right_wink":
        row.update(EyesClosedL=0.08, EyesClosedR=0.50, LidTightenerL=0.3, LidTightenerR=0.7)
    elif phase == "squint":
        row.update(EyesClosedL=0.25, EyesClosedR=0.22, LidTightenerL=0.70, LidTightenerR=0.55)
    elif phase == "blink" and index % 20 < 4:
        row.update(EyesClosedL=0.8, EyesClosedR=0.75, LidTightenerL=0.8, LidTightenerR=0.8)
    return row


def captures() -> dict:
    """Build complete phase captures with ordinary blink intervals."""
    return {phase: [values(phase, index) for index in range(80)] for phase in CALIBRATION.CAPTURE_PHASES}


def old_profile() -> dict:
    """Reproduce the previous squint fractions in a valid aggregate profile."""
    result = CALIBRATION.fit_eye_calibration(captures())
    result["summary"].pop("squint_fit_fractions")
    result["summary"].pop("fit_phases")
    result["summary"].pop("blink_excluded_counts")
    for field, activation_key, release_key in (
        ("LidTightenerL", "squint_threshold", "squint_release_threshold"),
        ("LidTightenerR", "right_squint_threshold", "right_squint_release_threshold"),
    ):
        neutral = values("neutral")[field]
        gap = values("squint")[field] - neutral
        result["overrides"][activation_key] = neutral + 0.60 * gap
        result["overrides"][release_key] = neutral + 0.25 * gap
    return result


class TestEyeCalibrationControls(unittest.TestCase):
    def setUp(self) -> None:
        self.session = CALIBRATION.EyeCalibration()
        self.now = 10.0
        self.sequence = 0

    def tick(self, *, dt=0.05, fresh=True, valid=True, ready=True, changes=None):
        """Advance a synthetic complete receiver sequence with the current prompt."""
        phase = self.session.status()["phase"]
        self.now += dt
        self.sequence += int(fresh)
        sample = SimpleNamespace(
            valid=valid,
            weights=values(phase, self.sequence),
            age_s=0.0,
            received_at=self.now,
            sequence=self.sequence,
        )
        for name, value in (changes or {}).items():
            setattr(sample, name, value)
        return self.session.update(sample, now_s=self.now, ready=ready)

    def test_fitter_uses_independent_eyes_and_neutral_ranges(self) -> None:
        result = CALIBRATION.fit_eye_calibration(captures())
        fitted = result["overrides"]
        self.assertEqual(set(fitted), CALIBRATION.PROFILE_FIELDS)
        self.assertLess(fitted["right_wink_threshold"], fitted["wink_threshold"])
        self.assertLess(fitted["right_squint_threshold"], fitted["squint_threshold"])
        self.assertGreater(fitted["left_wink_release_threshold"], 0.08)
        self.assertGreater(fitted["right_squint_release_threshold"], 0.05)
        self.assertLess(fitted["right_squint_threshold"], 0.50)
        self.assertGreater(fitted["squint_max_eye_closure"], 0.30)
        self.assertLess(fitted["squint_max_eye_closure"], 0.75)
        self.assertNotIn("release_threshold", fitted)
        self.assertEqual(result["summary"]["phases"]["squint"]["count"], 80)
        self.assertNotIn("rows", result["summary"])

    def test_squint_fit_lowers_effort_and_preserves_wink_fit(self) -> None:
        result = CALIBRATION.fit_eye_calibration(captures())
        fitted = result["overrides"]
        self.assertAlmostEqual(fitted["squint_threshold"], 0.05 + 0.15 * 0.65)
        self.assertAlmostEqual(fitted["squint_release_threshold"], 0.05 + 0.06 * 0.65)
        self.assertAlmostEqual(fitted["right_squint_threshold"], 0.05 + 0.15 * 0.50)
        self.assertAlmostEqual(fitted["right_squint_release_threshold"], 0.05 + 0.06 * 0.50)
        self.assertAlmostEqual(fitted["wink_threshold"], 0.05 + 0.60 * 0.70)
        self.assertAlmostEqual(fitted["left_wink_release_threshold"], 0.05 + 0.25 * 0.70)
        self.assertAlmostEqual(fitted["right_wink_threshold"], 0.05 + 0.60 * 0.45)
        self.assertAlmostEqual(fitted["right_wink_release_threshold"], 0.05 + 0.25 * 0.45)
        self.assertEqual(result["summary"]["squint_fit_fractions"], {"activation": 0.15, "release": 0.06})

    def test_easing_saved_profile_changes_only_squint_thresholds(self) -> None:
        source = old_profile()
        source["version"] = 1
        original = copy.deepcopy(source)
        eased = CALIBRATION.ease_squint_calibration(source)
        changed = {
            "squint_threshold",
            "squint_release_threshold",
            "right_squint_threshold",
            "right_squint_release_threshold",
        }
        for field in CALIBRATION.PROFILE_FIELDS:
            if field in changed:
                self.assertLess(eased["overrides"][field], source["overrides"][field])
            else:
                self.assertEqual(eased["overrides"][field], source["overrides"][field])
        self.assertEqual(source, original)
        self.assertEqual(eased["version"], 1)
        self.assertEqual(eased["summary"]["phases"], original["summary"]["phases"])
        self.assertEqual(eased["overrides"], CALIBRATION.fit_eye_calibration(captures())["overrides"])
        self.assertEqual(CALIBRATION.ease_squint_calibration(eased), eased)

    def test_easing_older_profile_preserves_combined_measured_ranges(self) -> None:
        source = old_profile()
        phases = source["summary"]["phases"]
        phases["neutral_box"] = copy.deepcopy(phases["neutral"])
        phases["squint_box"] = copy.deepcopy(phases["squint"])
        for field, neutral, held, activation_key, release_key in (
            ("LidTightenerL", 0.10, 0.60, "squint_threshold", "squint_release_threshold"),
            ("LidTightenerR", 0.12, 0.50, "right_squint_threshold", "right_squint_release_threshold"),
        ):
            phases["neutral_box"]["channels"][field] = dict.fromkeys(("p05", "p20", "p50", "p95"), neutral)
            phases["squint_box"]["channels"][field] = dict.fromkeys(("p05", "p20", "p50", "p95"), held)
            source["overrides"][activation_key] = neutral + 0.60 * (held - neutral)
            source["overrides"][release_key] = neutral + 0.25 * (held - neutral)
        eased = CALIBRATION.ease_squint_calibration(source)
        self.assertAlmostEqual(eased["overrides"]["squint_threshold"], 0.10 + 0.15 * 0.50)
        self.assertAlmostEqual(eased["overrides"]["right_squint_threshold"], 0.12 + 0.15 * 0.38)
        self.assertAlmostEqual(eased["overrides"]["squint_release_threshold"], 0.10 + 0.06 * 0.50)
        self.assertAlmostEqual(eased["overrides"]["right_squint_release_threshold"], 0.12 + 0.06 * 0.38)

    def test_easing_rejects_invalid_aggregate_evidence_without_changing_input(self) -> None:
        for fault in ("missing", "count", "nan", "order", "overlap", "blink", "partial_legacy", "already_lower"):
            source = old_profile()
            phases = source["summary"]["phases"]
            if fault == "missing":
                phases.pop("neutral")
            elif fault == "count":
                phases["neutral"]["count"] = 1
            elif fault == "nan":
                phases["neutral"]["channels"]["LidTightenerL"]["p95"] = math.nan
            elif fault == "order":
                phases["squint"]["channels"]["LidTightenerR"]["p20"] = 0.95
            elif fault == "overlap":
                phases["neutral"]["channels"]["LidTightenerL"]["p95"] = 0.65
            elif fault == "blink":
                source["summary"]["blink_reference"] = 0.30
            elif fault == "partial_legacy":
                phases["neutral_box"] = copy.deepcopy(phases["neutral"])
            else:
                source["overrides"]["squint_threshold"] = 0.10
            original = copy.deepcopy(source)
            with self.subTest(fault=fault), self.assertRaises(CALIBRATION.EyeCalibrationError):
                CALIBRATION.ease_squint_calibration(source)
            self.assertEqual(source, original)
        with self.assertRaises(CALIBRATION.EyeCalibrationError):
            CALIBRATION.ease_squint_calibration(None)

    def test_squint_refresh_retains_winks_without_new_wink_captures(self) -> None:
        saved = CALIBRATION.fit_eye_calibration(captures())["overrides"]
        original = copy.deepcopy(saved)
        measured = {phase: rows for phase, rows in captures().items() if phase in ("neutral", "blink", "squint")}
        for row in measured["squint"]:
            row.update(LidTightenerL=0.30, LidTightenerR=0.28)
        result = CALIBRATION.fit_squint_calibration(measured, saved)
        retained = CALIBRATION.PROFILE_FIELDS - CALIBRATION.SQUINT_PROFILE_FIELDS
        self.assertEqual(saved, original)
        self.assertEqual(
            {name: result["overrides"][name] for name in retained}, {name: saved[name] for name in retained}
        )
        self.assertLess(result["overrides"]["squint_threshold"], saved["squint_threshold"])
        self.assertEqual(result["summary"]["mode"], "squint")
        self.assertEqual(set(result["summary"]["retained_fields"]), retained)
        self.assertEqual(set(result["summary"]["phases"]), {"neutral", "blink", "squint"})
        self.assertNotIn("minimum_wink_difference", result["summary"])

    def test_gentle_squint_keeps_floor_margins_and_measured_separation(self) -> None:
        saved = CALIBRATION.fit_eye_calibration(captures())["overrides"]
        measured = captures()
        for row in measured["neutral"]:
            row.update(LidTightenerL=0.0, LidTightenerR=0.0)
        for index, row in enumerate(measured["squint"]):
            row.update(LidTightenerL=0.060 + (index % 5) * 0.001, LidTightenerR=0.065 + (index % 5) * 0.001)
        result = CALIBRATION.fit_squint_calibration(measured, saved)
        self.assertAlmostEqual(result["overrides"]["squint_threshold"], 0.05)
        self.assertAlmostEqual(result["overrides"]["right_squint_threshold"], 0.05)
        self.assertAlmostEqual(result["overrides"]["squint_release_threshold"], 0.015)
        for row in measured["squint"]:
            row["LidTightenerL"] = 0.059
        with self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
            CALIBRATION.fit_squint_calibration(measured, saved)
        self.assertEqual(raised.exception.phase, "squint")
        for row in measured["squint"]:
            row["LidTightenerL"] = 0.08
        for row in measured["neutral"]:
            row["LidTightenerL"] = 0.03
        with self.assertRaises(CALIBRATION.EyeCalibrationError):
            CALIBRATION.fit_squint_calibration(measured, saved)

    def test_refresh_rechecks_neutral_and_squint_against_retained_winks(self) -> None:
        saved = CALIBRATION.fit_eye_calibration(captures())["overrides"]
        original = copy.deepcopy(saved)
        for fault in ("open_range", "wink_release", "squint_wink"):
            measured = captures()
            if fault == "squint_wink":
                for row in measured["squint"]:
                    row.update(EyesClosedL=0.06, EyesClosedR=0.38)
                expected_phase = "squint"
            else:
                for row in measured["neutral"]:
                    row["EyesClosedL"] = 0.08 if fault == "open_range" else 0.24
                expected_phase = "neutral"
            with self.subTest(fault=fault), self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
                CALIBRATION.fit_squint_calibration(measured, saved)
            self.assertEqual(raised.exception.phase, expected_phase)
            self.assertEqual(saved, original)

    def test_refresh_rejects_invalid_retained_profile_before_start(self) -> None:
        for fault in ("missing", "boolean", "release", "opposite", "closure"):
            saved = CALIBRATION.fit_eye_calibration(captures())["overrides"]
            if fault == "missing":
                saved.pop("right_wink_threshold")
            elif fault == "boolean":
                saved["wink_threshold"] = True
            elif fault == "release":
                saved["right_wink_release_threshold"] = saved["right_wink_threshold"]
            elif fault == "opposite":
                saved["left_wink_opposite_threshold"] = saved["right_wink_threshold"]
            else:
                saved["squint_max_eye_closure"] = 0.95
            with self.subTest(fault=fault), self.assertRaises(CALIBRATION.EyeCalibrationError):
                self.session.start(now_s=self.now, retained_overrides=saved)
            self.assertFalse(self.session.active)
            self.assertEqual(self.session._captures, {})

    def test_failed_full_fit_identifies_wink_and_keeps_only_aggregates(self) -> None:
        measured = captures()
        measured["left_wink"] = [values("neutral") for _ in range(80)]
        with self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
            CALIBRATION.fit_eye_calibration(measured)
        self.assertEqual(raised.exception.phase, "left_wink")
        self.assertEqual(raised.exception.summary["phases"]["squint"]["count"], 80)
        self.session.start(now_s=self.now)
        for _ in range(1000):
            changes = {"weights": values("neutral")} if self.session.status()["phase"] == "left_wink" else None
            state = self.tick(changes=changes)
            if not self.session.active:
                break
        self.assertEqual(state["state"], "failed")
        self.assertEqual(state["phase"], "left_wink")
        self.assertEqual(state["failure_phase"], "left_wink")
        self.assertIn("Left wink", state["detail"])
        self.assertIsNone(state["result"])
        self.assertGreater(state["summary"]["phases"]["squint"]["count"], CALIBRATION.MIN_SAMPLES)
        self.assertEqual(self.session._captures, {})
        self.assertEqual(self.session._capture_times, {})
        failure = copy.deepcopy(state["last_failure"])
        self.assertEqual(failure["phase"], "left_wink")
        self.assertEqual(failure["summary"], state["summary"])
        self.assertEqual(failure["ended_at_s"], self.now)
        state = self.session.start(now_s=self.now)
        self.assertEqual(state["last_failure"], failure)
        self.assertIsNone(state["summary"])
        state = self.session.cancel()
        self.assertEqual(state["last_failure"], failure)
        self.assertEqual(state["state"], "cancelled")
        self.session.start(now_s=self.now)
        for _ in range(1000):
            state = self.tick()
            if not self.session.active:
                break
        self.assertEqual(state["state"], "complete")
        self.assertEqual(state["last_failure"], failure)
        self.assertEqual(self.session._captures, {})

    def test_three_phase_refresh_completes_in_29_seconds_with_retained_winks(self) -> None:
        saved = CALIBRATION.fit_eye_calibration(captures())["overrides"]
        original = copy.deepcopy(saved)
        state = self.session.start(now_s=self.now, retained_overrides=saved)
        self.assertEqual(state["mode"], "squint")
        self.assertTrue(state["preparing"])
        observed = set()
        for _ in range(650):
            state = self.tick()
            observed.add(state["phase"])
            if not self.session.active:
                break
        self.assertEqual(state["state"], "complete", state)
        self.assertEqual(observed, {"neutral", "blink", "squint", "done"})
        self.assertEqual(sum(preparation + capture for _, preparation, capture in CALIBRATION.SQUINT_PHASES), 29.0)
        self.assertGreaterEqual(state["summary"]["duration_s"], 29.0)
        self.assertLess(state["summary"]["duration_s"], 30.0)
        self.assertEqual(saved, original)
        for field in CALIBRATION.PROFILE_FIELDS - CALIBRATION.SQUINT_PROFILE_FIELDS:
            self.assertEqual(state["result"]["overrides"][field], saved[field])
        self.assertEqual(self.session._captures, {})
        self.assertEqual(self.session._capture_times, {})

    def test_fitter_rejects_missing_invalid_and_overlapping_captures(self) -> None:
        with self.assertRaises(CALIBRATION.EyeCalibrationError):
            CALIBRATION.fit_eye_calibration(None)
        bad = captures()
        bad.pop("neutral")
        with self.assertRaises(CALIBRATION.EyeCalibrationError):
            CALIBRATION.fit_eye_calibration(bad)
        for invalid in (math.nan, math.inf, True, -0.01, 1.01):
            with self.subTest(invalid=invalid):
                bad = captures()
                bad["left_wink"][0]["EyesClosedL"] = invalid
                with self.assertRaises(CALIBRATION.EyeCalibrationError):
                    CALIBRATION.fit_eye_calibration(bad)

    def test_opposite_eye_range_can_raise_activation_while_release_stays_neutral_based(self) -> None:
        measured = captures()
        for row in measured["right_wink"]:
            row.update(EyesClosedL=0.50, EyesClosedR=0.75)
        fitted = CALIBRATION.fit_eye_calibration(measured)["overrides"]
        self.assertGreater(fitted["wink_threshold"], fitted["right_wink_opposite_threshold"] + 0.02)
        self.assertGreater(fitted["right_wink_opposite_threshold"], 0.50)
        self.assertLess(fitted["left_wink_release_threshold"], 0.30)

    def test_fitter_rejects_overlapping_neutral_ranges_and_wrong_way_winks(self) -> None:
        for phase, field, weight in (
            ("right_wink", "EyesClosedR", 0.07),
            ("squint", "LidTightenerR", 0.10),
            ("right_wink", "EyesClosedL", 0.55),
        ):
            with self.subTest(phase=phase, field=field):
                bad = captures()
                for row in bad[phase]:
                    row[field] = weight
                with self.assertRaises(CALIBRATION.EyeCalibrationError):
                    CALIBRATION.fit_eye_calibration(bad)

    def test_blink_reference_needs_multiple_observations_and_separated_squint(self) -> None:
        for spike_count in (0, 1):
            bad = captures()
            bad["blink"] = [values("neutral") for _ in range(80)]
            for index in range(spike_count):
                bad["blink"][index] = values("blink", 0)
            with self.subTest(spikes=spike_count), self.assertRaisesRegex(
                CALIBRATION.EyeCalibrationError, "blinking"
            ) as raised:
                CALIBRATION.fit_eye_calibration(bad)
            self.assertEqual(raised.exception.issue, "blink_samples")
        bad = captures()
        for row in bad["squint"]:
            row.update(EyesClosedL=0.74, EyesClosedR=0.74)
        with self.assertRaises(CALIBRATION.EyeCalibrationError):
            CALIBRATION.fit_eye_calibration(bad)

    def test_two_brief_blinks_are_enough_even_with_many_open_eye_samples(self) -> None:
        measured = captures()
        measured["blink"] = [values("neutral") for _ in range(180)]
        for index in (10, 11, 12, 90, 91, 92):
            measured["blink"][index] = values("blink", 0)
        result = CALIBRATION.fit_eye_calibration(measured)
        self.assertAlmostEqual(result["summary"]["blink_reference"], 0.75)
        self.assertGreater(result["overrides"]["squint_max_eye_closure"], 0.30)

    def test_guided_capture_retains_two_brief_blinks_at_sixty_hz(self) -> None:
        previous = CALIBRATION.fit_eye_calibration(captures())["overrides"]
        for profile, repeat_peak in ((None, False), (previous, False), (None, True)):
            with self.subTest(full=profile is None, repeat_peak=repeat_peak):
                self.setUp()
                self.session.start(now_s=self.now, retained_overrides=profile)
                in_peak = False
                for _ in range(3000):
                    phase = self.session.status()["phase"]
                    row = values(phase)
                    peak = False
                    if phase == "blink":
                        t = self.now + 1 / 60 - self.session._phase_started_s - 5.0
                        # Two 33 ms closure peaks separated by two seconds of open eyes.
                        peak = any(start <= t < start + 2 / 60 for start in (0.51, 2.51))
                        row = values("blink" if peak else "neutral")
                    state = self.tick(
                        dt=1 / 60, fresh=not (repeat_peak and peak and in_peak), changes={"weights": row}
                    )
                    in_peak = peak
                    if not self.session.active:
                        break
                if repeat_peak:
                    self.assertEqual(state["issue"], "blink_samples")
                    self.assertEqual(state["failure_phase"], "blink")
                else:
                    self.assertEqual(state["state"], "complete", state["detail"])
                    self.assertAlmostEqual(state["result"]["summary"]["blink_reference"], 0.75)
                self.assertEqual(self.session._captures, {})
                self.assertEqual(self.session._capture_times, {})

    def test_blink_reference_requires_both_eyes_to_close_and_reopen(self) -> None:
        for name, blink in (
            ("unilateral", [dict(values("neutral"), EyesClosedL=0.9) for _ in range(80)]),
            ("held closed", [values("blink", 0) for _ in range(80)]),
        ):
            measured = captures()
            measured["blink"] = blink
            with self.subTest(name=name), self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
                CALIBRATION.fit_eye_calibration(measured)
            self.assertEqual(raised.exception.issue, "blink_samples")

    def test_ordinary_blinks_do_not_contaminate_neutral_wink_or_squint_fit(self) -> None:
        expected = CALIBRATION.fit_eye_calibration(captures())["overrides"]
        for phase in ("neutral", "left_wink", "right_wink", "squint"):
            measured = captures()
            for index in range(30, 35):
                measured[phase][index] = values("blink", 0)
            with self.subTest(phase=phase):
                result = CALIBRATION.fit_eye_calibration(measured)
                self.assertEqual(result["overrides"], expected)
                self.assertEqual(result["summary"]["phases"][phase]["count"], 80)
                self.assertEqual(result["summary"]["fit_phases"][phase]["count"], 75)
                self.assertEqual(result["summary"]["blink_excluded_counts"][phase], 5)
                self.assertEqual(CALIBRATION.ease_squint_calibration(result)["overrides"], expected)

    def test_blink_filter_requires_eighty_percent_and_24_remaining_rows(self) -> None:
        for phase in ("neutral", "left_wink", "right_wink", "squint"):
            measured = captures()
            for index in range(16):
                measured[phase][index] = values("blink", 0)
            with self.subTest(phase=phase):
                result = CALIBRATION.fit_eye_calibration(measured)
                self.assertEqual(result["summary"]["fit_phases"][phase]["count"], 64)
                measured[phase][16] = values("blink", 0)
                with self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
                    CALIBRATION.fit_eye_calibration(measured)
                self.assertEqual(raised.exception.phase, phase)
                self.assertEqual(raised.exception.issue, "blink_interruptions")
                self.assertEqual(raised.exception.summary["blink_excluded_counts"][phase], 17)
        measured = captures()
        measured["neutral"] = [values("neutral") for _ in range(24)]
        measured["neutral"][0] = values("blink", 0)
        with self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
            CALIBRATION.fit_eye_calibration(measured)
        self.assertEqual(raised.exception.phase, "neutral")
        self.assertEqual(raised.exception.issue, "blink_interruptions")

    def test_blink_filter_preserves_sustained_asymmetric_wink_and_closed_neutral_failure(self) -> None:
        measured = captures()
        for row in measured["left_wink"]:
            row.update(EyesClosedL=0.95, EyesClosedR=0.08)
        for row in measured["right_wink"]:
            row.update(EyesClosedL=0.70, EyesClosedR=0.85)
        result = CALIBRATION.fit_eye_calibration(measured)
        self.assertEqual(result["summary"]["blink_excluded_counts"]["right_wink"], 0)
        self.assertGreater(result["overrides"]["right_wink_opposite_threshold"], 0.70)
        for row in measured["neutral"]:
            row.update(EyesClosedL=0.80, EyesClosedR=0.75)
        with self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
            CALIBRATION.fit_eye_calibration(measured)
        self.assertEqual(raised.exception.phase, "neutral")
        self.assertEqual(raised.exception.issue, "neutral")

    def test_full_calibration_accepts_gentle_point_zero_eight_squint(self) -> None:
        measured = captures()
        for row in measured["neutral"]:
            row.update(LidTightenerL=0.0, LidTightenerR=0.0)
        for index, row in enumerate(measured["squint"]):
            row.update(LidTightenerL=0.08 + (index % 5) * 0.001, LidTightenerR=0.08 + (index % 3) * 0.001)
        result = CALIBRATION.fit_eye_calibration(measured)
        self.assertEqual(result["summary"]["mode"], "full")
        self.assertEqual(set(result["summary"]["phases"]), set(CALIBRATION.CAPTURE_PHASES))
        self.assertAlmostEqual(result["overrides"]["squint_threshold"], 0.05)
        self.assertAlmostEqual(result["overrides"]["right_squint_threshold"], 0.05)
        for row in measured["squint"]:
            row.update(LidTightenerL=0.04, LidTightenerR=0.04)
        with self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
            CALIBRATION.fit_eye_calibration(measured)
        self.assertEqual(raised.exception.phase, "squint")

    def test_profile_mismatch_requires_completed_finite_neutral_evidence(self) -> None:
        result = CALIBRATION.fit_eye_calibration(captures())
        overrides = result["overrides"]
        overrides.update(
            squint_threshold=0.05,
            squint_release_threshold=0.015,
            right_squint_threshold=0.05054,
            right_squint_release_threshold=0.02554,
        )
        summary = result["summary"]
        for field, median, high in (
            ("LidTightenerL", 0.111724, 0.370755),
            ("LidTightenerR", 0.094023, 0.388432),
        ):
            summary["phases"]["neutral"]["channels"][field] = {"p05": 0.04, "p20": 0.07, "p50": median, "p95": high}
        self.assertTrue(CALIBRATION.calibration_profile_mismatch(summary, overrides))
        partial = {"phases": {"neutral": copy.deepcopy(summary["phases"]["neutral"])}, "duration_s": 18.672}
        self.assertFalse(CALIBRATION.calibration_profile_mismatch(partial, overrides))
        historical_failure = {"state": "failed", "phase": "blink", "summary": partial}
        self.assertTrue(CALIBRATION.calibration_profile_mismatch(historical_failure, overrides))
        partial["completed_phases"] = []
        self.assertFalse(CALIBRATION.calibration_profile_mismatch(historical_failure, overrides))
        partial["completed_phases"] = ["neutral"]
        self.assertTrue(CALIBRATION.calibration_profile_mismatch(partial, overrides))
        for fault in ("few", "nan", "boolean", "order", "missing", "one_eye", "threshold"):
            evidence = copy.deepcopy(partial)
            current = dict(overrides)
            neutral = evidence["phases"]["neutral"]
            if fault == "few":
                neutral["count"] = 23
            elif fault == "nan":
                neutral["channels"]["LidTightenerL"]["p50"] = math.nan
            elif fault == "boolean":
                neutral["channels"]["LidTightenerR"]["p50"] = True
            elif fault == "order":
                neutral["channels"]["LidTightenerR"]["p95"] = 0.01
            elif fault == "missing":
                neutral["channels"].pop("EyesClosedR")
            elif fault == "one_eye":
                neutral["channels"]["LidTightenerR"] = dict.fromkeys(("p05", "p20", "p50", "p95"), 0.02)
            else:
                current["squint_threshold"] = True
            with self.subTest(fault=fault):
                self.assertFalse(CALIBRATION.calibration_profile_mismatch(evidence, current))
        self.assertFalse(CALIBRATION.calibration_profile_mismatch(None, overrides))
        self.assertFalse(CALIBRATION.calibration_profile_mismatch({"summary": None}, overrides))

    def test_neutral_mismatch_uses_both_squint_start_and_hold_boundaries(self) -> None:
        result = CALIBRATION.fit_eye_calibration(captures())
        summary, profile = result["summary"], result["overrides"]
        self.assertFalse(CALIBRATION.calibration_profile_mismatch(summary, profile))
        profile.update(
            squint_threshold=0.10,
            right_squint_threshold=0.12,
            squint_release_threshold=0.04,
            right_squint_release_threshold=0.06,
        )
        channels = summary["phases"]["neutral"]["channels"]
        for label, left, right, expected in (
            ("median exactly at start", (0.02, 0.03, 0.10, 0.12), (0.02, 0.05, 0.12, 0.14), True),
            ("relaxation sustains a hold", (0.07, 0.07, 0.07, 0.07), (0.08, 0.08, 0.08, 0.08), True),
            ("one eye reaches release", (0.04, 0.04, 0.07, 0.12), (0.08, 0.08, 0.08, 0.14), False),
            ("high isolated neutral excursions", (0.01, 0.02, 0.03, 0.20), (0.02, 0.03, 0.04, 0.22), False),
        ):
            with self.subTest(label=label):
                for field, quantiles in (("LidTightenerL", left), ("LidTightenerR", right)):
                    channels[field] = dict(zip(("p05", "p20", "p50", "p95"), quantiles))
                self.assertEqual(CALIBRATION.calibration_profile_mismatch(summary, profile), expected)

    def test_invalid_release_cannot_establish_profile_mismatch(self) -> None:
        measured = captures()
        for row in measured["neutral"]:
            row.update(LidTightenerL=0.2, LidTightenerR=0.2)
        result = CALIBRATION.fit_eye_calibration(measured)
        summary, profile = result["summary"], result["overrides"]
        profile.update(
            squint_threshold=0.10,
            right_squint_threshold=0.12,
            squint_release_threshold=0.04,
            right_squint_release_threshold=0.06,
        )
        self.assertTrue(CALIBRATION.calibration_profile_mismatch(summary, profile))
        for invalid in (math.nan, False, -0.1, 0.51, 0.12, None):
            with self.subTest(release=invalid):
                profile["right_squint_release_threshold"] = invalid
                self.assertFalse(CALIBRATION.calibration_profile_mismatch(summary, profile))

    def test_completed_neutral_survives_cancellation_for_profile_diagnostics(self) -> None:
        overrides = CALIBRATION.fit_eye_calibration(captures())["overrides"]
        overrides.update(
            squint_threshold=0.05,
            squint_release_threshold=0.015,
            right_squint_threshold=0.05054,
            right_squint_release_threshold=0.02554,
        )
        neutral = values("neutral")
        neutral.update(LidTightenerL=0.111724, LidTightenerR=0.094023)
        self.session.start(now_s=self.now)
        for _ in range(120):
            state = self.tick(changes={"weights": neutral})
        self.assertIsNone(state["summary"])
        self.assertFalse(CALIBRATION.calibration_profile_mismatch(state, overrides))
        for _ in range(65):
            state = self.tick(changes={"weights": neutral})
        self.assertEqual(state["phase"], "blink")
        self.assertEqual(state["summary"]["completed_phases"], ["neutral"])
        self.assertTrue(CALIBRATION.calibration_profile_mismatch(state, overrides))
        state = self.session.cancel("recenter")
        cancellation = copy.deepcopy(state["last_cancellation"])
        self.assertEqual(cancellation["phase"], "blink")
        self.assertEqual(cancellation["issue"], "recenter")
        self.assertGreater(cancellation["duration_s"], 9.0)
        self.assertEqual(cancellation["ended_at_s"], self.now)
        self.assertEqual(set(state["summary"]["phases"]), {"neutral"})
        self.assertTrue(CALIBRATION.calibration_profile_mismatch(state, overrides))
        self.assertEqual(self.session._captures, {})
        self.assertEqual(self.session._capture_times, {})
        state = self.session.start(now_s=self.now)
        self.assertIsNone(state["summary"])
        self.assertEqual(state["last_cancellation"], cancellation)
        for _ in range(120):
            self.tick(changes={"weights": neutral})
        state = self.session.cancel("timeline_pause")
        self.assertEqual(state["summary"]["completed_phases"], [])
        self.assertEqual(state["summary"]["phases"], {})
        self.assertFalse(CALIBRATION.calibration_profile_mismatch(state, overrides))

    def test_asymmetric_squint_cannot_be_accepted_as_a_wink(self) -> None:
        bad = captures()
        for row in bad["squint"]:
            row.update(EyesClosedL=0.06, EyesClosedR=0.38)
        with self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "overlaps a wink"):
            CALIBRATION.fit_eye_calibration(bad)

    def test_start_is_explicit_and_capture_waits_for_prompt_countdown(self) -> None:
        self.tick()
        self.assertEqual(self.session.state, "idle")
        state = self.session.start(now_s=self.now)
        self.assertTrue(state["preparing"])
        self.assertEqual(state["time_remaining_s"], 5)
        for _ in range(98):
            self.tick()
        self.assertEqual(self.session._captures["neutral"], [])
        for _ in range(4):
            state = self.tick()
        self.assertTrue(state["collecting"])
        self.assertGreater(len(self.session._captures["neutral"]), 0)

    def test_complete_session_returns_aggregate_profile_and_discards_rows(self) -> None:
        self.session.start(now_s=self.now)
        observed = set()
        for _ in range(1000):
            state = self.tick()
            observed.add(state["phase"])
            if not self.session.active:
                break
        self.assertEqual(state["state"], "complete", state)
        expected_phases = {"neutral", "blink", "left_wink", "right_wink", "squint"}
        self.assertEqual(set(CALIBRATION.CAPTURE_PHASES), expected_phases)
        self.assertEqual(observed, expected_phases | {"done"})
        self.assertEqual(sum(preparation + capture for _, preparation, capture in CALIBRATION.PHASES), 47.0)
        self.assertGreaterEqual(state["result"]["summary"]["duration_s"], 47.0)
        self.assertLess(state["result"]["summary"]["duration_s"], 49.0)
        self.assertEqual(set(state["result"]["overrides"]), CALIBRATION.PROFILE_FIELDS)
        self.assertEqual(self.session._captures, {})
        self.assertEqual(self.session._capture_times, {})
        self.assertFalse(state["collecting"])

    def test_capture_memory_is_bounded(self) -> None:
        self.session.start(now_s=self.now)
        for _ in range(12000):
            state = self.tick(dt=1 / 240)
            self.assertTrue(
                all(len(rows) <= (720 if phase == "blink" else 200) for phase, rows in self.session._captures.items())
            )
            if not self.session.active:
                break
        self.assertEqual(state["state"], "complete", state)
        counts = state["result"]["summary"]["phases"]
        self.assertGreaterEqual(counts["blink"]["count"], 715)
        self.assertLessEqual(counts["neutral"]["count"], 120)

    def test_duplicate_sequences_and_stale_or_malformed_samples_abort(self) -> None:
        for changes in (
            {"age_s": 0.30},
            {"received_at": 1.0},
            {"weights": {"EyesClosedL": 0.0}},
            {"sequence": True},
        ):
            with self.subTest(changes=changes):
                self.setUp()
                self.session.start(now_s=self.now)
                for _ in range(22):
                    state = self.tick(changes=changes)
                self.assertEqual(state["state"], "failed")
                self.assertEqual(state["issue"], "tracking")
                self.assertIsNone(state["result"])
                self.assertEqual(self.session._captures, {})
        self.setUp()
        self.session.start(now_s=self.now)
        self.tick()
        for _ in range(22):
            state = self.tick(fresh=False)
        self.assertEqual(state["state"], "failed")
        self.assertEqual(state["issue"], "tracking")

    def test_tracking_failure_keeps_bounded_invalid_sample_reason(self) -> None:
        self.session.start(now_s=self.now)
        reason = "Upper-face tracking confidence is low\n" + "x" * 200
        for _ in range(22):
            state = self.tick(valid=False, changes={"reason": reason})
        self.assertEqual(state["state"], "failed")
        self.assertEqual(state["issue"], "tracking")
        prefix = "Fresh eye tracking was interrupted: "
        self.assertTrue(state["detail"].startswith(prefix + "Upper-face tracking confidence is low"))
        self.assertNotIn("\n", state["detail"])
        self.assertEqual(len(state["detail"]), len(prefix) + 160)
        self.assertEqual(state["last_failure"]["detail"], state["detail"])
        self.session.start(now_s=self.now)
        for _ in range(22):
            state = self.tick(changes={"age_s": 0.30, "reason": "Fresh test face"})
        self.assertEqual(state["detail"], "Fresh eye tracking was interrupted")

    def test_cancel_session_loss_and_clock_gap_discard_all_rows(self) -> None:
        for interruption in ("cancel", "session", "time"):
            with self.subTest(interruption=interruption):
                self.setUp()
                self.session.start(now_s=self.now)
                for _ in range(120):
                    self.tick()
                self.assertTrue(self.session._captures["neutral"])
                if interruption == "cancel":
                    state = self.session.cancel()
                elif interruption == "session":
                    state = self.tick(ready=False)
                else:
                    state = self.tick(dt=2.0)
                self.assertIn(state["state"], ("cancelled", "failed"))
                self.assertIsNone(state["result"])
                self.assertEqual(self.session._captures, {})

    def test_sparse_fresh_samples_cannot_complete_capture(self) -> None:
        self.session.start(now_s=self.now)
        for _ in range(20):
            state = self.tick(dt=0.5)
            if not self.session.active:
                break
        self.assertEqual(state["state"], "failed")
        self.assertEqual(state["issue"], "samples")

    def test_restart_discards_previous_result_and_starts_neutral_preparation(self) -> None:
        self.session.result = copy.deepcopy(CALIBRATION.fit_eye_calibration(captures()))
        self.session.state = "complete"
        state = self.session.start(now_s=self.now)
        self.assertEqual(state["state"], "running")
        self.assertEqual(state["phase"], "neutral")
        self.assertTrue(state["preparing"])
        self.assertIsNone(state["result"])
        for invalid in (math.nan, math.inf, True):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.session.start(now_s=invalid)


if __name__ == "__main__":
    unittest.main()
