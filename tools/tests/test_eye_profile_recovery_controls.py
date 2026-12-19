# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Recover a synthetic full-session summary and reject incomplete or ambiguous evidence."""

from __future__ import annotations

import copy
import importlib.util
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

from test_eye_calibration_controls import CALIBRATION

SOURCE = Path(CALIBRATION.__file__).with_name("eye_profile_recovery.py")
SPEC = importlib.util.spec_from_file_location("testeye.eye_profile_recovery", SOURCE)
RECOVERY = importlib.util.module_from_spec(SPEC)
with patch.dict(sys.modules, {"testeye.eye_calibration": CALIBRATION}):
    SPEC.loader.exec_module(RECOVERY)


def failed_contrast():
    """Synthetic marginal percentiles with a weaker right lid and well-separated winks."""
    shapes = {
        "neutral": ((0, 0.01, 0.02, 0.03), (0, 0, 0, 0.01), (0.07, 0.09, 0.11, 0.15), (0.19, 0.20, 0.22, 0.24)),
        "blink": ((0, 0, 0.01, 0.95), (0, 0, 0.01, 0.95), (0, 0, 0.01, 0.08), (0, 0.05, 0.10, 0.20)),
        "left_wink": (
            (0.55, 0.62, 0.70, 0.75),
            (0, 0.01, 0.02, 0.03),
            (0.40, 0.45, 0.50, 0.61),
            (0.35, 0.40, 0.44, 0.50),
        ),
        "right_wink": (
            (0.03, 0.05, 0.09, 0.16),
            (0.36, 0.42, 0.47, 0.56),
            (0.39, 0.46, 0.52, 0.63),
            (0.37, 0.41, 0.55, 0.64),
        ),
        "squint": ((0.15, 0.17, 0.19, 0.23), (0, 0, 0.01, 0.02), (0.46, 0.49, 0.51, 0.54), (0.25, 0.275, 0.32, 0.42)),
    }
    phases = {
        name: {
            "count": 75,
            "channels": {
                field: dict(zip(("p05", "p20", "p50", "p95"), values))
                for field, values in zip(CALIBRATION.EYE_FIELDS, channels)
            },
        }
        for name, channels in shapes.items()
    }
    return {
        "state": "failed",
        "mode": "full",
        "phase": "squint",
        "issue": "squint_overlap",
        "detail": "Right squint overlaps the relaxed signal range",
        "summary": {
            "mode": "full",
            "completed_phases": list(CALIBRATION.CAPTURE_PHASES),
            "duration_s": 47.03,
            "phases": phases,
            "fit_phases": copy.deepcopy(phases),
            "blink_reference": 0.9,
        },
    }


class TestEyeProfileRecoveryControls(unittest.TestCase):
    def test_recovered_settings_drive_the_intended_command_and_stop_on_relaxation(self):
        from test_facial_locomotion_controls import TestFacialLocomotionControls

        overrides = RECOVERY.recover_separated_eye_profile(failed_contrast())["overrides"]
        rest = (0.02, 0, 0.11, 0.22)
        for gesture, expected, hold_ticks in (
            ((0.03, 0.01, 0.15, 0.24), None, 18),  # elevated neutral
            ((0.95, 0.95, 0.08, 0.20), None, 2),  # ordinary blink
            ((0.63, 0.02, 0.55, 0.44), "turn_left", 18),
            ((0.16, 0.42, 0.55, 0.41), "turn_right", 18),  # opposite eye also moves
            ((0.23, 0.01, 0.49, 0.275), "forward", 18),  # asymmetric closure and weak right lid
        ):
            with self.subTest(gesture=gesture):
                fixture = TestFacialLocomotionControls()
                fixture.setUp()
                fixture.use_config(
                    **overrides, forward_gesture="squint", squint_confirm_s=0.35, right_wink_confirm_s=0.25
                )
                events = []
                for pose, ticks in ((rest, 20), (gesture, hold_ticks), (rest, 12)):
                    for _ in range(ticks):
                        command = fixture.tick(dict(zip(CALIBRATION.EYE_FIELDS, pose)))
                        if command.activated_action:
                            events.append(command.activated_action)
                self.assertEqual(events, [expected] if expected else [])
                self.assertFalse(any(command.velocity))

    def test_uses_supported_positive_and_competing_ranges_without_mutating_source(self):
        source = failed_contrast()
        before = copy.deepcopy(source)
        result = RECOVERY.recover_separated_eye_profile(source)
        values = result["overrides"]
        self.assertEqual(source, before)
        self.assertEqual(result["schema_version"], 1)
        self.assertEqual(result["summary"]["fit_method"], "aggregate_recovery")
        for release, active, neutral, intent in (
            ("right_squint_release_threshold", "right_squint_threshold", 0.24, 0.275),
            ("squint_release_threshold", "squint_threshold", 0.15, 0.49),
            ("right_wink_release_threshold", "right_wink_threshold", 0.01, 0.42),
        ):
            self.assertLess(neutral, values[release])
            self.assertLess(values[release], values[active])
            self.assertLess(values[active], intent)
        self.assertGreater(values["left_wink_opposite_threshold"], 0.03)
        self.assertGreater(values["right_wink_opposite_threshold"], 0.16)
        self.assertGreater(values["wink_threshold"], 0.23)
        self.assertLess(values["right_wink_threshold"], 0.42)
        self.assertGreaterEqual(values["squint_max_eye_difference"], 0.23)
        self.assertLess(values["squint_max_eye_closure"], 0.9)

    def test_declines_other_failures_or_incomplete_sessions(self):
        for key, value in (("issue", "wink_overlap"), ("state", "cancelled"), ("mode", "squint"), ("detail", "")):
            failure = failed_contrast()
            failure[key] = value
            with self.subTest(key=key), self.assertRaises(CALIBRATION.EyeCalibrationError):
                RECOVERY.recover_separated_eye_profile(failure)
        for key, value in (("completed_phases", ["neutral"]), ("duration_s", 4), ("duration_s", float("inf"))):
            failure = failed_contrast()
            failure["summary"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(CALIBRATION.EyeCalibrationError):
                RECOVERY.recover_separated_eye_profile(failure)

    def test_declines_ambiguous_or_corrupt_aggregate_data(self):
        for case in ("neutral", "wink", "blink", "squint_as_wink", "count", "order", "nan"):
            failure = failed_contrast()
            summary = failure["summary"]
            phases = summary["fit_phases"]
            if case == "neutral":
                phases["neutral"]["channels"]["LidTightenerR"]["p95"] = 0.28
            elif case == "wink":
                phases["right_wink"]["channels"]["EyesClosedL"]["p95"] = 0.43
            elif case == "squint_as_wink":
                phases["squint"]["channels"]["EyesClosedL"]["p95"] = 0.65
            elif case == "blink":
                summary["blink_reference"] = 0.29
            elif case == "count":
                phases["right_wink"]["count"] = 4
            elif case == "order":
                phases["neutral"]["channels"]["LidTightenerL"]["p50"] = 0.8
            else:
                phases["blink"]["channels"]["EyesClosedR"]["p95"] = float("nan")
            with self.subTest(case=case), self.assertRaises(CALIBRATION.EyeCalibrationError):
                RECOVERY.recover_separated_eye_profile(failure)
