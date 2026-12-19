# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise guided eye calibration with synthetic, labeled receiver samples."""

from __future__ import annotations

import copy
import importlib.util
import math
import unittest
from collections.abc import Callable  # The rate fixture accepts an edit of one synthetic receiver sample.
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


def carrying_profile() -> dict:
    """Recreate a five-prompt fit with extra carrying captures only in the raw summary."""
    profile = old_profile()  # Start with the historical, stronger squint markers.
    summary = profile["summary"]  # Keep recorded and fitted measurements independent.
    raw = summary["phases"]  # Previously stored carrying prompts survived only here on some versions.
    summary["fit_phases"] = copy.deepcopy(raw)  # The ordinary prompt fit omits the extra carrying block.
    raw["neutral_box"] = copy.deepcopy(raw["neutral"])  # Simulate greater baseline lid tension under load.
    raw["squint_box"] = copy.deepcopy(raw["squint"])  # Retain a distinct deliberate carrying squint.
    for side, level in (("L", 0.17), ("R", 0.15)):  # Both levels exceed the free-hands eased thresholds.
        channels = raw["neutral_box"]["channels"]  # Keep the observed eye closures unchanged.
        channels["LidTightener" + side] = dict.fromkeys(("p05", "p20", "p50", "p95"), level)
    return profile  # No file or operator-specific profile is needed.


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
        self.assertAlmostEqual(fitted["right_wink_threshold"], 0.05 + 0.45 * 0.45)
        self.assertAlmostEqual(fitted["right_wink_release_threshold"], 0.05 + 0.25 * 0.45)
        self.assertEqual(result["summary"]["squint_fit_fractions"], {"activation": 0.15, "release": 0.06})

    def test_relaxed_edges_do_not_erase_a_deliberate_right_wink_or_squint(self) -> None:
        measured = captures()
        for phase in ("right_wink", "squint"):
            measured[phase][:16] = [values("neutral") for _ in range(16)]
            measured[phase][-8:] = [values("neutral") for _ in range(8)]
        for result in (
            CALIBRATION.fit_eye_calibration(measured),
            CALIBRATION.fit_squint_calibration(measured, CALIBRATION.fit_eye_calibration(captures())["overrides"]),
        ):
            self.assertEqual(result["summary"]["phases"]["squint"]["count"], 80)
            self.assertEqual(result["summary"]["fit_phases"]["squint"]["count"], 56)
            self.assertFalse(CALIBRATION.calibration_profile_mismatch(result["summary"], result["overrides"]))
        for phase in ("right_wink", "squint"):
            bad = captures()
            bad[phase] = [values("neutral")] * 20 + [values(phase)] * 32 + [values("neutral")] * 28
            with self.subTest(phase=phase), self.assertRaises(CALIBRATION.EyeCalibrationError):
                CALIBRATION.fit_eye_calibration(bad)

    def test_right_wink_can_have_an_inconsistent_onset_and_a_clear_hold(self) -> None:
        measured = captures()
        # Of 53 right-wink samples, eight have weak closure and three close the
        # opposite eye. The remaining contiguous hold is unambiguous.
        rows = [values("right_wink") for _ in range(53)]
        for i, row in enumerate(rows):
            row.update(EyesClosedR=0.05 if i < 8 else 0.40, EyesClosedL=0.30 if i >= 50 else 0.012)
        measured["right_wink"] = rows
        with self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "Forward"):
            CALIBRATION.fit_eye_calibration(measured)  # The first eight tight pairs span 7 × 4/53 seconds.
        for row in rows[:8]:  # Keep the inconsistent closure onset without an unintended bilateral effort.
            row["LidTightenerL"] = 0.05  # Weak closure alone still permits the later clear hold.
        result = CALIBRATION.fit_eye_calibration(measured)
        cfg = result["overrides"]
        self.assertEqual(sum(CALIBRATION._wink_detected(row, cfg, "right") for row in rows), 42)
        for phase in ("neutral", "blink", "left_wink", "squint"):
            self.assertFalse(any(CALIBRATION._wink_detected(row, cfg, "right") for row in measured[phase]))

    def test_variable_squint_needs_a_sustained_bilateral_interval(self) -> None:
        for stable in (True, False):
            data = captures()
            for i, row in enumerate(data["squint"]):
                # Each lid separately meets its calibrated threshold in 85% of
                # the rows. Both lids meet it in 70%; only one trace has a hold.
                pos = i if stable else (i * 23) % 80
                if pos < 12:
                    row["LidTightenerL"] = 0.05
                elif pos >= 68:
                    row["LidTightenerR"] = 0.05
            if stable:
                result = CALIBRATION.fit_eye_calibration(data)
                self.assertGreater(result["overrides"]["squint_threshold"], 0.05)
            else:
                with self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "varies too much"):
                    CALIBRATION.fit_eye_calibration(data)

    def test_squint_cannot_seed_a_turn_or_pass_on_scattered_peaks(self) -> None:
        retained = CALIBRATION.fit_eye_calibration(captures())["overrides"]
        for fault in ("turn", "interrupted"):
            measured = captures()
            for index, row in enumerate(measured["squint"]):
                if fault == "turn":
                    # The first crossing seeds a wink. Later closure remains above release.
                    row.update(EyesClosedL=0.02, EyesClosedR=0.28 if index == 0 else 0.24)
                elif index % 6 == 5:
                    # 67/80 valid pairs, but at 20 Hz the longest run lasts only 0.20 s.
                    row["LidTightenerR"] = 0.05
            for mode in ("full", "refresh"):
                with self.subTest(mode=mode, fault=fault):
                    with self.assertRaises(CALIBRATION.EyeCalibrationError) as error:
                        if mode == "full":
                            CALIBRATION.fit_eye_calibration(measured)
                        else:
                            CALIBRATION.fit_squint_calibration(measured, retained)
                    self.assertEqual(error.exception.phase, "squint")
                    if fault == "turn":
                        self.assertNotIn("validated_wink_overrides", error.exception.summary)

    def test_squint_timing_cannot_bridge_missing_or_repeated_observations(self) -> None:
        measured = captures()
        for times in (
            [0.0] * 80,
            [0.40 * (index // 3) + 0.04 * (index % 3) for index in range(80)],
            [0.05 * index for index in range(79)],
            [0.05 * index for index in range(79)] + [math.nan],
        ):
            with self.subTest(last=times[-1]), self.assertRaises(CALIBRATION.EyeCalibrationError):
                CALIBRATION.fit_eye_calibration(measured, squint_times=times, squint_confirm_s=0.35)

    def test_guided_fit_checks_unfiltered_samples_at_configured_confirmation_time(self) -> None:
        for confirm_s, expected in ((0.35, "complete"), (0.50, "failed")):
            with self.subTest(confirm_s=confirm_s):
                self.session = CALIBRATION.EyeCalibration(squint_confirm_s=confirm_s)
                self.session.start(now_s=self.now)
                for _ in range(1000):
                    if not self.session.active:
                        break
                    phase = self.session.status()["phase"]
                    # One blink per 10 samples leaves 9 consecutive squints spanning 0.40 s.
                    if phase == "squint" and self.sequence % 10 == 0:
                        status = self.tick(changes={"weights": values("blink", 0)})
                    else:
                        status = self.tick()
                self.assertEqual(status["state"], expected, status["detail"])
                self.assertFalse(self.session._capture_times)
                if expected == "failed":
                    self.assertEqual(status["failure_phase"], "squint")
                else:
                    self.assertAlmostEqual(status["summary"]["squint_hold_s"], 0.40)

    def _guided_at_rate(
        self,
        hz: int,
        edit: Callable[[SimpleNamespace, str, int], None],
        *,
        refresh: bool = False,
        fallback: dict | None = None,
    ) -> dict:
        """Place brief events at exact receiver ticks relative to each capture window."""
        retained = CALIBRATION.fit_eye_calibration(captures())["overrides"] if refresh else None  # Reuse fitted turns.
        self.session.start(now_s=0.0, retained_overrides=retained, fallback_overrides=fallback)  # New session.
        tick = 0  # Integer ticks avoid drifting across the preparation boundary.
        for phase, preparation, duration in self.session._phases:  # Exercise both full and refresh schedules.
            for index in range(1 - int(preparation * hz), int(duration * hz) + 1):  # Include each transition poll.
                tick += 1  # The eye stream continues across prompts.
                now = tick / hz  # Use the same monotonic clock for receipt and polling.
                sample = SimpleNamespace(  # Match the fields consumed by the receiver adapter.
                    valid=True,  # Start with uninterrupted tracking.
                    weights=values(phase, index),  # Supply known, distinct bilateral signals.
                    received_at=now,  # Anchor each packet to its exact capture tick.
                    age_s=0.0,  # The synthetic receiver has no transport delay.
                    sequence=tick,  # Count each fresh packet exactly once.
                )
                if index >= 0:  # Include the closing poll, which may still deliver an in-window packet.
                    edit(sample, phase, index)  # Inject a known interruption before the fitter sees this packet.
                state = self.session.update(sample, now_s=now)  # Drive the real guided capture logic.
                if not self.session.active:  # Return the first terminal diagnosis, including early failure.
                    self.assertFalse(self.session._evidence)  # No raw eye pairs may survive completion or failure.
                    self.assertFalse(self.session._evidence_times)  # Per-packet timestamps stay private to capture.
                    self.assertFalse(self.session._evidence_breaks)  # Each new hold starts with a clean history.
                    self.assertIsNone(self.session._fallback_overrides)  # Release the temporary mixed-fit reference.
                    return state
        self.fail("Calibration did not finish on schedule")  # A timing bug must not silently skip assertions.

    def test_scattered_peak_percentage_does_not_establish_a_wink(self) -> None:
        """Four of five high rows at 20 Hz never give more than 150 ms of uninterrupted support."""
        for side in ("left", "right"):  # Exercise both independent confirmation delays.
            phase = f"{side}_wink"  # Use an otherwise ordinary five-prompt capture.
            with self.subTest(side=side):
                measured = captures()  # Reset the other side to a long valid hold.
                for index in range(2, 80, 5):  # Break every run before even the shorter 180 ms deadline.
                    measured[phase][index] = values("neutral")  # Release both eyes and both lids.
                with self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "through confirmation") as failure:
                    CALIBRATION.fit_eye_calibration(measured)  # An 80% acceptance rate alone used to pass.
                self.assertEqual(failure.exception.phase, phase)  # Ask to repeat the correct eye.
                self.assertNotIn("validated_wink_overrides", failure.exception.summary)  # No partial fit.
                accepted = CALIBRATION.fit_eye_calibration(measured, wink_delays=(0.15, 0.15, 0.50))
                self.assertAlmostEqual(accepted["summary"]["wink_hold_s"][side], 0.15)  # Inclusive boundary.

    def test_guided_wink_timing_uses_each_fresh_pair_and_the_active_delays(self) -> None:
        """Interrupt a wink between fitting ticks with a dip, invalid packet or harmless cached poll."""
        for side in ("left", "right"):  # Use a longer delay than the 115 ms available after a dip.
            for kind in ("dip", "invalid", "duplicate"):
                with self.subTest(side=side, kind=kind):
                    self.session = CALIBRATION.EyeCalibration(wink_delays=(0.20, 0.30, 0.50))  # Custom launcher.
                    target = side + "_wink"  # Leave all other gestures at their normal strength.

                    def disturb(
                        sample: SimpleNamespace, phase: str, index: int, *, chosen: str = target, event: str = kind
                    ) -> None:
                        if phase != chosen or index % 16 != 3:  # Alter one in sixteen polls on a 120 Hz clock.
                            return
                        if event == "invalid":  # Tracking loss must break a hold even for one poll.
                            sample.valid = False
                        elif event == "duplicate":  # An unchanged sequence cannot prove a new release.
                            sample.sequence -= 1
                        else:
                            sample.weights = values("neutral")  # End the hold between 30 Hz amplitude samples.

                    status = self._guided_at_rate(120, disturb)  # Start a real full calibration at the receiver rate.
                    if kind == "duplicate":
                        self.assertEqual(status["state"], "complete")  # A new pair still arrives within 17 ms.
                        self.assertGreater(status["summary"]["wink_hold_s"][side], 3.9)  # Continuous elapsed time.
                    else:
                        self.assertEqual(status["state"], "failed")  # No timely confirmation is possible.
                        self.assertEqual(status["failure_phase"], target)  # Keep the failure direction specific.

    def test_wink_duration_respects_blink_tail_and_invalid_configuration(self) -> None:
        """A partial reopening requires the longer delay until a clearly open pair intervenes."""
        measured = captures()  # Preserve the same bilateral blink distribution across ordinary prompts.
        row = values("blink", 0)  # A strong bilateral closure is excluded only from fitting.
        for index in range(0, 80, 10):  # Nine unilateral observations span 400 ms after each blink.
            measured["right_wink"][index] = dict(row)  # A new blink starts a new recovery interval.
        with self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "through confirmation"):
            CALIBRATION.fit_eye_calibration(measured)  # Neither 400 ms run reaches the default 500 ms.
        result = CALIBRATION.fit_eye_calibration(measured, wink_delays=(0.18, 0.25, 0.40))
        self.assertAlmostEqual(result["summary"]["wink_hold_s"]["right"], 0.40)  # Honor custom recovery timing.
        for invalid in ((True, 0.25, 0.5), (0.18, math.nan, 0.5), (0.20, 0.20, 0.10), (0.18, 0.25)):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "duration"):
                CALIBRATION.fit_eye_calibration(captures(), wink_delays=invalid)  # Never fit malformed delays.

    def test_calibrated_closure_offset_can_clear_the_longer_blink_delay(self) -> None:
        """Released eyes with a small sensor offset must relax for the configured interval."""
        settings = CALIBRATION.fit_eye_calibration(captures())["overrides"]  # Derive real release bands.
        offset = dict(values("neutral"), EyesClosedL=0.11, EyesClosedR=0.10)  # Above the 0.07 mouth gate.
        sequence = [values("blink"), *([offset] * 7), *([values("right_wink")] * 7)]  # Each hold spans 300 ms.
        times = {"right_wink": [i / 20 for i in range(len(sequence))]}  # Exact 20 Hz receipt times.
        for delay, expected in ((0.25, True), (0.4, False)):  # The same closure can remain blink-blocked.
            runs = CALIBRATION._wink_runs(
                "right_wink", {"right_wink": sequence}, settings, times, {}, (0.18, 0.25, 0.50), delay
            )  # Apply the selected neutral delay without changing the subsequent wink.
            self.assertEqual(any(confirmed for *_, confirmed in runs), expected)  # Expect only the short guard.

    def test_non_squint_prompts_cannot_confirm_forward(self) -> None:
        """Reject sustained bilateral tightening even when each intended gesture also succeeds."""
        saved = CALIBRATION.fit_eye_calibration(captures())["overrides"]  # Retain the original turn pair.
        for phase in ("blink", "left_wink", "right_wink"):
            measured = captures()  # All three negative examples begin from an armed neutral face.
            measured["blink"] = [values("blink", index) for index in range(120)]  # Six seconds at 20 Hz.
            for row in measured[phase][:8]:  # Eight packets span exactly the 350 ms launcher delay.
                row.update(EyesClosedL=0.12, EyesClosedR=0.11, LidTightenerL=0.30, LidTightenerR=0.30)
            with self.subTest(phase=phase):
                with self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "Forward") as err:
                    CALIBRATION.fit_eye_calibration(measured, squint_confirm_s=0.35)  # Actual launcher delay.
                self.assertEqual(err.exception.phase, phase)  # Identify the cue that produced the false request.
                self.assertNotIn("validated_wink_overrides", err.exception.summary)  # No partial install.
                if phase == "blink":  # A refresh must also inspect its newly measured blink prompt.
                    with self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "Forward"):
                        CALIBRATION.fit_squint_calibration(measured, saved, squint_confirm_s=0.35)
                CALIBRATION.fit_eye_calibration(measured, squint_confirm_s=0.50)  # Too short for a slower profile.
                measured[phase][7] = values(phase, 7)  # Seven consecutive packets span only 300 ms.
                CALIBRATION.fit_eye_calibration(measured, squint_confirm_s=0.35)  # A brief onset remains acceptable.

    def test_relaxed_closure_offsets_and_wink_release_use_runtime_rules(self) -> None:
        """The open-eye exception matters even when ordinary squint symmetry would reject the pair."""
        measured = captures()  # The fitted squint permits a closure difference of 0.06.
        for row in measured["right_wink"][-12:]:  # Start with an unambiguous right wink.
            row.update(EyesClosedL=0.14, EyesClosedR=0.05, LidTightenerL=0.30, LidTightenerR=0.30)
        CALIBRATION.fit_eye_calibration(measured)  # After a wink both lids must release before Forward can start.
        for left, right in ((0.02, 0.24), (0.19, 0.41)):  # Test continuing closure and opposite-eye tolerance.
            with self.subTest(left=left, right=right):
                held = measured["right_wink"][-13]  # Relax tightening while continuing the established turn.
                held.update(EyesClosedL=left, EyesClosedR=right, LidTightenerL=0.05, LidTightenerR=0.05)
                CALIBRATION.fit_eye_calibration(measured)  # A continuing wink still disarms the following tail.
        measured["right_wink"][-13] = values("neutral")  # Re-arm between the turn and the same tight tail.
        with self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "Forward"):
            CALIBRATION.fit_eye_calibration(measured)  # Both closures are released despite the 0.09 difference.

    def test_pending_and_active_winks_match_closure_and_opposite_gates(self) -> None:
        """Release is strict during confirmation. Opposite-eye tolerance starts only after a turn begins."""
        settings = CALIBRATION.fit_eye_calibration(captures())["overrides"]  # Use the fitted side-specific limits.
        settings["wink_eye_difference"] = 0.03  # Isolate the exact release boundary from the difference gate.
        for side, closed, opened in (("left", "EyesClosedL", "EyesClosedR"), ("right", "EyesClosedR", "EyesClosedL")):
            with self.subTest(side=side):
                wink = values(side + "_wink")  # Begin with a valid unilateral closure.
                wink[closed] = settings[side + "_wink_release_threshold"]  # Equality never sustains a turn.
                self.assertFalse(CALIBRATION._wink_detected(wink, settings, side, pending=True))
                self.assertFalse(CALIBRATION._wink_detected(wink, settings, side, continuing=True))
                wink[closed] += 0.01  # A release-band reading can sustain a candidate but cannot start it.
                self.assertFalse(CALIBRATION._wink_detected(wink, settings, side))
                self.assertTrue(CALIBRATION._wink_detected(wink, settings, side, pending=True))
                wink[closed] = 0.70  # Give the opposite-eye gate the only possible reason to reject.
                wink[opened] = settings[side + "_wink_opposite_threshold"] + 0.03
                self.assertFalse(CALIBRATION._wink_detected(wink, settings, side, pending=True))
                self.assertTrue(CALIBRATION._wink_detected(wink, settings, side, continuing=True))

    def test_unintended_forward_uses_full_rate_timestamps_and_tracking_interruptions(self) -> None:
        """Count the elapsed span of the original samples, including changes between fitted blink peaks."""
        for condition in ("continuous", "duplicate", "dip", "invalid", "short"):
            with self.subTest(condition=condition):
                def edit(sample: SimpleNamespace, phase: str, index: int, condition: str = condition) -> None:
                    end = 183 if condition == "short" else 184  # The last valid packet decides the boundary.
                    if phase != "blink" or not 100 <= index <= end:
                        return  # Preserve a complete blink and reopening elsewhere in the prompt.
                    sample.weights.update(EyesClosedL=0.12, EyesClosedR=0.11, LidTightenerL=0.30, LidTightenerR=0.30)
                    if index == 143:  # This observation falls between the 120 Hz fitting ticks.
                        if condition == "invalid":
                            sample.valid = False  # Explicit loss must break the unintended hold.
                        elif condition == "dip":
                            sample.weights["LidTightenerR"] = 0.05  # One lid falling breaks the pair.
                        elif condition == "duplicate":
                            sample.sequence -= 1  # Re-reading a valid frame cannot invent a break.
                            sample.received_at -= 1 / 240  # Retain the previous packet's receipt time.
                            sample.age_s = 1 / 240  # Keep the clock consistent.

                self.session = CALIBRATION.EyeCalibration(squint_confirm_s=0.35)  # Match the launcher.
                result = self._guided_at_rate(240, edit, refresh=True)  # Eighty-four intervals span 350 ms.
                if condition in ("continuous", "duplicate"):
                    self.assertEqual(result["failure_phase"], "blink")  # Wrong direction was confirmable.
                    self.assertIn("Forward", result["detail"])  # Name the specific competing action.
                else:
                    self.assertEqual(result["state"], "complete", result["detail"])  # No uninterrupted conflict.

    def test_fallback_winks_must_clear_the_previous_forward_settings(self) -> None:
        """The original squint can survive a failed fit, so check the would-be mixed profile too."""
        def edit(sample: SimpleNamespace, phase: str, index: int) -> None:
            if phase == "squint":
                sample.weights.update(LidTightenerL=0.055, LidTightenerR=0.055)  # Force a failed new squint.
            if phase == "blink" and index < 8:  # This onset can start only the more sensitive saved profile.
                sample.weights.update(EyesClosedL=0.12, EyesClosedR=0.11, LidTightenerL=0.30, LidTightenerR=0.30)

        self.session = CALIBRATION.EyeCalibration(squint_confirm_s=0.35)  # Use the actual activation interval.
        saved = CALIBRATION.fit_eye_calibration(captures())["overrides"]  # Previously validated Forward.
        original = copy.deepcopy(saved)  # A failed fit must never mutate the previous configuration.
        failed = self._guided_at_rate(20, edit, fallback=saved)  # Retain the more sensitive Forward.
        self.assertEqual(failed["failure_phase"], "squint")  # Keep the initial failure diagnosis.
        self.assertNotIn("validated_wink_overrides", failed["summary"])  # Reject the unsafe combination.
        self.assertEqual(saved, original)  # The caller's profile stayed intact.
        saved.update(squint_threshold=0.4, right_squint_threshold=0.4)  # Both markers exceed the disputed onset.
        clear = self._guided_at_rate(20, edit, fallback=saved)  # Independent winks remain useful when safe.
        self.assertIn("validated_wink_overrides", clear["summary"])  # The fallback is still available.

    def test_guided_turn_detection_is_independent_of_fit_tick(self) -> None:
        """One activation can start a turn below the next sampled activation threshold."""
        for hz, offset, side, refresh in ((60, 0, "R", False), (60, 1, "R", False), (120, 3, "L", True)):
            with self.subTest(hz=hz, offset=offset, side=side):  # Compare neighboring ticks and a saved wink fit.
                def spike(  # Bind the eye and offset to this individual replay.
                    sample: SimpleNamespace, phase: str, index: int, side: str = side, offset: int = offset
                ) -> None:
                    if phase == "squint":  # Keep both lids tight while one eye closes more strongly.
                        sample.weights.update(EyesClosedL=0.02, EyesClosedR=0.02)  # Leave the other eye open.
                        sample.weights["EyesClosed" + side] = 0.24  # Sustains a turn once the threshold is crossed.
                        if index == offset:  # Only one fresh packet reaches the fitted activation threshold.
                            sample.weights["EyesClosed" + side] = 0.28 if side == "R" else 0.48

                status = self._guided_at_rate(hz, spike, refresh=refresh)  # Verify the entire capture and fit.
                self.assertEqual(status["issue"], "squint_overlap")  # No sample alignment may hide a turn.
                self.assertIsNone(status["result"])  # Refuse to publish this profile.
                self.assertNotIn("validated_wink_overrides", status["summary"])  # Also refuse fallback turns.

    def test_guided_squint_needs_uninterrupted_full_rate_evidence(self) -> None:
        """Regular interleaved dips or loss of tracking prevent a continuous confirmation."""
        for hz, kind in ((60, "dip"), (120, "invalid"), (120, "duplicate")):  # Repeated polls are harmless.
            with self.subTest(hz=hz, kind=kind):
                def interrupt(  # Bind one receiver cadence and failure.
                    sample: SimpleNamespace, phase: str, index: int, hz: int = hz, kind: str = kind
                ) -> None:
                    if phase == "squint" and index % (hz // 5) == 1:  # Interrupt every 0.20 s between fit rows.
                        if kind == "dip":  # A fresh but released right lid must reset confirmation.
                            sample.weights["LidTightenerR"] = 0.05
                        elif kind == "invalid":  # Even brief explicit tracking losses split the hold.
                            sample.valid = False
                        else:  # Polling an unchanged valid packet neither advances nor resets the hold.
                            sample.sequence -= 1
                            sample.received_at -= 1 / hz  # Preserve the timestamp of the cached packet.
                            sample.age_s = 1 / hz  # Match the duplicate's true age.

                status = self._guided_at_rate(hz, interrupt, refresh=kind == "invalid")  # Test both fit modes.
                if kind == "duplicate":  # A valid hold still spans the actual first and last packets.
                    self.assertEqual(status["state"], "complete")
                    self.assertAlmostEqual(status["summary"]["squint_hold_s"], 4 - 1 / hz)
                else:  # The sampled amplitude alone would incorrectly accept both traces.
                    self.assertEqual(status["issue"], "squint_overlap")
                    self.assertIsNone(status["result"])  # An interrupted squint cannot replace a profile.

    def test_blink_checks_packets_between_peak_samples(self) -> None:
        """Protect blink onset even above the 120 Hz amplitude sampling limit."""

        for onset in (1, 6 * 240):  # Check the first skipped fit tick and a delayed last packet.
            with self.subTest(onset=onset):
                def asymmetric_blink(sample: SimpleNamespace, phase: str, index: int, onset: int = onset) -> None:
                    if phase == "blink" and index == onset:  # Only one packet can seed the wrong turn.
                        sample.weights = values("right_wink")  # A unilateral blink onset crosses the turn marker.
                        sample.age_s = 0.001  # The closing poll delivers a packet from inside the prompt.
                        sample.received_at -= sample.age_s  # Use receipt time to assign the evidence.

                status = self._guided_at_rate(240, asymmetric_blink)  # Retain ordinary blink peaks around the onset.
                self.assertEqual(status["issue"], "blink_samples")  # The conflict belongs to the blink prompt.
                self.assertNotIn("validated_wink_overrides", status["summary"])  # Neither turn is safe to offer.

    def test_full_rate_verification_preserves_fit_cadence(self) -> None:
        """Safe fluctuations between fit ticks must not reweight the threshold estimates."""

        def vary_lid(sample: SimpleNamespace, phase: str, index: int) -> None:
            if phase == "squint" and index % 2:  # Perturb only samples between the 30 Hz fit ticks.
                sample.weights["LidTightenerR"] = 0.90  # Stay safely above the fitted activation level.

        status = self._guided_at_rate(60, vary_lid)  # Retain the longer observed span for timing.
        self.assertEqual(status["state"], "complete")  # Both eyes remained active.
        self.assertEqual(status["result"]["overrides"], CALIBRATION.fit_eye_calibration(captures())["overrides"])
        self.assertEqual(status["summary"]["phases"]["squint"]["count"], 120)  # Preserve aggregate semantics.
        self.assertAlmostEqual(status["summary"]["squint_hold_s"], 239 / 60)  # Include the final fresh row.

    def test_saved_wink_easing_requires_the_legacy_fit_and_protects_squint(self) -> None:
        source = CALIBRATION.fit_eye_calibration(captures())
        source["overrides"]["right_wink_threshold"] = 0.05 + 0.60 * 0.45
        original = copy.deepcopy(source)
        eased = CALIBRATION.ease_right_wink_calibration(source)
        self.assertEqual(source, original)
        self.assertAlmostEqual(eased["overrides"]["right_wink_threshold"], 0.05 + 0.45 * 0.45)
        self.assertEqual(CALIBRATION.ease_right_wink_calibration(eased), eased)
        self.assertEqual(
            set(k for k in source["overrides"] if source["overrides"][k] != eased["overrides"][k]),
            {"right_wink_threshold"},
        )
        source["overrides"]["right_wink_threshold"] = 0.30
        self.assertEqual(CALIBRATION.ease_right_wink_calibration(source), source)
        source = copy.deepcopy(original)
        source["summary"]["fit_phases"]["squint"]["channels"]["EyesClosedR"]["p95"] = 0.50
        self.assertEqual(CALIBRATION.ease_right_wink_calibration(source), source)

    def test_legacy_wink_clearance_includes_both_carrying_poses(self) -> None:
        """Never lower the turn threshold into the measured range of a carrying rest."""
        for neutral in ("phases", "fit_phases"):  # Both raw and filtered rest levels can matter.
            for held in ("phases", "fit_phases"):  # Some profiles split the two poses across summaries.
                with self.subTest(neutral=neutral, held=held):
                    source = CALIBRATION.fit_eye_calibration(captures())  # Use a fresh synthetic full fit.
                    source["overrides"]["right_wink_threshold"] = 0.32  # Restore the legacy 60% marker.
                    summary = source["summary"]  # Record the squint first to check the older layout too.
                    summary[held]["squint_box"] = copy.deepcopy(summary[held]["squint"])  # A valid single prompt.
                    ease = CALIBRATION.ease_right_wink_calibration  # All checks use the startup migration.
                    self.assertAlmostEqual(ease(source)["overrides"]["right_wink_threshold"], 0.2525)
                    rest = copy.deepcopy(summary[neutral]["neutral"])  # Add a higher right closure at rest.
                    summary[neutral]["neutral_box"] = rest  # Preserve every ordinary negative example.
                    right = rest["channels"]["EyesClosedR"]  # Keep all quantiles in the measured range.
                    right.update(dict.fromkeys(right, 0.28))  # Above the nominal 45% marker.
                    self.assertAlmostEqual(ease(source)["overrides"]["right_wink_threshold"], 0.30)
                    right["p20"] = 0.5  # Unordered measurements cannot establish safe turn clearance.
                    self.assertEqual(ease(source), source)  # Retain the original 60% marker.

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

    def test_carrying_ranges_use_both_raw_and_fitted_evidence(self) -> None:
        source = carrying_profile()  # Raw-only carrying neutral previously triggered Forward after migration.
        raw, fitted = source["summary"]["phases"], source["summary"]["fit_phases"]
        for include_fit in (False, True):  # With two sources the lower intentional range must also constrain effort.
            with self.subTest(include_fit=include_fit):
                if include_fit:  # Give the fitted copy a lower relaxed level but also a weaker deliberate left lid.
                    fitted["neutral_box"] = copy.deepcopy(fitted["neutral"])  # Cannot overrule raw relaxation.
                    fitted["squint_box"] = copy.deepcopy(raw["squint_box"])  # Add an independent carrying fit.
                    left = fitted["squint_box"]["channels"]["LidTightenerL"]  # Tighten the usable signal gap.
                    left.update(dict.fromkeys(left, 0.50))  # All fitted quantiles support the same lower effort.
                eased = CALIBRATION.ease_squint_calibration(source)["overrides"]  # Compute proposed launch settings.
                held = 0.50 if include_fit else 0.70  # Preserve the lowest deliberate carrying range.
                self.assertAlmostEqual(eased["squint_threshold"], 0.17 + 0.15 * (held - 0.17))
                self.assertAlmostEqual(eased["right_squint_threshold"], 0.15 + 0.15 * (0.55 - 0.15))
                self.assertFalse(CALIBRATION.calibration_profile_mismatch(source, eased))  # Allow relaxed carrying.

    def test_carrying_mismatch_checks_only_complete_valid_evidence(self) -> None:
        eased = CALIBRATION.fit_eye_calibration(captures())["overrides"]  # Recreate an unsafe earlier migration.
        for location in ("phases", "fit_phases"):  # Either historical source may hold the only carrying block.
            source = carrying_profile()  # The original thresholds still permit neutral carrying.
            summary = source["summary"]  # Both ordinary neutral ranges are safe.
            if location == "fit_phases":  # Move the extra evidence to the other supported layout.
                summary["phases"], summary["fit_phases"] = summary["fit_phases"], summary["phases"]
            self.assertFalse(CALIBRATION.calibration_profile_mismatch(source, source["overrides"]))
            self.assertTrue(CALIBRATION.calibration_profile_mismatch(source, eased))  # Both lids could start Forward.
            for fault in ("missing", "count", "invalid", "unfinished"):  # Keep unusable evidence out of decisions.
                with self.subTest(location=location, fault=fault):
                    damaged = copy.deepcopy(source)  # Preserve valid controls for the next mutation.
                    phases = damaged["summary"][location]  # Damage only the selected carrying aggregate.
                    if fault == "missing":  # One prompt cannot establish the complete measured range.
                        phases.pop("squint_box")
                    elif fault == "count":  # A short interrupted neutral phase cannot disqualify a saved profile.
                        phases["neutral_box"]["count"] = CALIBRATION.MIN_SAMPLES - 1
                    elif fault == "invalid":  # Ignore unordered or nonfinite quantiles.
                        phases["neutral_box"]["channels"]["LidTightenerR"]["p20"] = math.nan
                    else:  # Explicit completion metadata takes precedence over a populated row count.
                        damaged["summary"]["completed_phases"] = list(CALIBRATION.CAPTURE_PHASES)
                    self.assertFalse(CALIBRATION.calibration_profile_mismatch(damaged, eased))
                    with self.assertRaises(CALIBRATION.EyeCalibrationError):  # Never ease from partial evidence.
                        CALIBRATION.ease_squint_calibration(damaged)

    def test_carrying_refit_requires_separation_and_recorded_ranges(self) -> None:
        source = carrying_profile()  # The fitted summary has no carrying data of its own.
        summary = source["summary"]  # Keep every ordinary prompt valid.
        raw = summary["phases"]  # Only the historical carrying pair changes in these cases.
        raw["squint_box"]["channels"]["EyesClosedL"]["p95"] = summary["blink_reference"]  # Overlap a blink.
        with self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
            CALIBRATION.ease_squint_calibration(source)  # Require blink clearance during carrying too.
        self.assertEqual(raised.exception.issue, "blink_overlap")  # Report the measured cause.
        summary["completed_phases"] = list(raw)  # Keep the record of the carrying prompts.
        summary["phases"] = copy.deepcopy(summary["fit_phases"])  # Simulate loss of their measurements.
        with self.assertRaises(CALIBRATION.EyeCalibrationError):
            CALIBRATION.ease_squint_calibration(source)  # Preserve existing settings when the block is missing.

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
        with self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "Forward"):
            CALIBRATION.fit_squint_calibration(measured, saved)  # Original blink rest equals both new markers.
        for row in measured["blink"]:  # Use the same zero baseline at every reopening.
            if row["EyesClosedL"] == 0.05:
                row.update(LidTightenerL=0.0, LidTightenerR=0.0)  # Preserve real bilateral blink peaks.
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

    def test_asymmetric_squint_uses_a_repeatable_small_rise_in_the_second_lid(self) -> None:
        # Synthetic rounded ranges reproduce a strong left lid and a right lid
        # whose entire usable gap above rest is smaller than the old 0.04 margin.
        for weak in ("LidTightenerR", "LidTightenerL"):
            with self.subTest(weak=weak):
                strong = "LidTightenerL" if weak.endswith("R") else "LidTightenerR"
                prefix = "right_" if weak.endswith("R") else ""
                measured = captures()
                for i, row in enumerate(measured["neutral"]):
                    row.update(EyesClosedL=0.021, EyesClosedR=0)
                    row[strong] = (0.10, 0.11, 0.148)[i % 3]
                    row[weak] = (0.207, 0.2165, 0.2371)[i % 3]
                for i, row in enumerate(measured["squint"]):
                    row.update(EyesClosedL=0.17 + i % 4 * 0.02, EyesClosedR=0)
                    row[strong] = 0.497 + (i % 3) * 0.01
                    row[weak] = (0.2723, 0.316, 0.41)[i % 3]
                fit = CALIBRATION.fit_eye_calibration(measured)["overrides"]
                self.assertAlmostEqual(fit[f"{prefix}squint_threshold"], 0.25822)
                self.assertAlmostEqual(fit[f"{prefix}squint_release_threshold"], 0.24766)
                self.assertTrue(
                    all(row[weak] <= fit[f"{prefix}squint_release_threshold"] for row in measured["neutral"])
                )
                for row in measured["squint"]:
                    self.assertGreater(row[weak], fit[f"{prefix}squint_threshold"])
                    self.assertLess(abs(row["EyesClosedL"] - row["EyesClosedR"]), fit["squint_max_eye_difference"])
                    self.assertFalse(any(CALIBRATION._wink_detected(row, fit, side) for side in ("left", "right")))
                for row in measured["neutral"] + measured["blink"]:
                    self.assertFalse(any(CALIBRATION._wink_detected(row, fit, side) for side in ("left", "right")))
                refreshed = CALIBRATION.fit_squint_calibration(measured, fit)["overrides"]
                self.assertEqual(refreshed, fit)

    def test_weak_lid_must_rise_above_its_noise_and_have_a_strong_partner(self) -> None:
        for strong, neutral_low, weak in ((0.50, 0.23, 0.23), (0.29, 0.23, 0.265), (0.50, 0.10, 0.265)):
            with self.subTest(strong=strong, neutral_low=neutral_low, weak=weak):
                measured = captures()
                for i, row in enumerate(measured["neutral"]):
                    row.update(LidTightenerL=0.20, LidTightenerR=0.23 if i % 4 == 0 else neutral_low)
                for row in measured["squint"]:
                    row.update(LidTightenerL=strong, LidTightenerR=weak)
                with self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
                    CALIBRATION.fit_eye_calibration(measured)
                self.assertEqual(raised.exception.phase, "squint")

    def test_failed_squint_exposes_only_winks_that_reject_all_other_prompted_gestures(self) -> None:
        for ambiguous_phase in (None, "squint", "blink", "neutral", "left_wink"):
            with self.subTest(ambiguous_phase=ambiguous_phase):
                measured = captures()
                for row in measured["squint"]:
                    row.update(LidTightenerL=0.05, LidTightenerR=0.05)
                if ambiguous_phase:
                    measured[ambiguous_phase][0] = values("right_wink")
                with self.assertRaises(CALIBRATION.EyeCalibrationError) as raised:
                    CALIBRATION.fit_eye_calibration(measured)
                summary = raised.exception.summary
                self.assertEqual(raised.exception.phase, "squint")
                if ambiguous_phase:
                    self.assertNotIn("validated_wink_overrides", summary)
                else:
                    self.assertEqual(
                        set(summary["validated_wink_overrides"]),
                        CALIBRATION.PROFILE_FIELDS - CALIBRATION.SQUINT_PROFILE_FIELDS,
                    )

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
            ("squint", "LidTightenerR", 0.06),  # Only 0.01 above this eye's relaxed range.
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
            with (
                self.subTest(spikes=spike_count),
                self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "blinking") as raised,
            ):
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

    def test_successful_fit_paths_reject_a_turn_during_blink_onset(self) -> None:
        saved = CALIBRATION.fit_eye_calibration(captures())["overrides"]  # Known good profile for refresh.
        original = copy.deepcopy(saved)  # A rejected refresh must leave the working settings intact.
        for side in ("left", "right"):  # Both turn directions take priority over a squint.
            for pulse in ("held", "peak"):  # A single crossing can also seed continuing confirmation.
                measured = captures()  # Keep all deliberate gestures well separated.
                rows = [values("neutral") for _ in range(120)]  # Six seconds sampled at 20 Hz.
                rows[15:21] = [values(f"{side}_wink") for _ in range(6)]  # Six packets span 0.25 s.
                if pulse == "peak":  # Drop below start but stay above release with sufficient asymmetry.
                    left, right = (0.35, 0.08) if side == "left" else (0.02, 0.24)  # Match the active side.
                    for row in rows[16:21]:  # Only the first observation crosses the activation gate.
                        row.update(EyesClosedL=left, EyesClosedR=right)  # Retain a continuing turn candidate.
                rows[21:24] = [values("blink") for _ in range(3)]  # Valid bilateral closure, then reopening.
                measured["blink"] = rows  # Do not let the bilateral peak hide the preceding unilateral onset.
                for refresh in (False, True):  # Newly fitted and retained wink predicates must both pass.
                    with self.subTest(side=side, pulse=pulse, refresh=refresh):
                        with self.assertRaises(CALIBRATION.EyeCalibrationError) as error:
                            if refresh:  # No new wink samples are required for a three-phase refresh.
                                CALIBRATION.fit_squint_calibration(measured, saved)
                            else:  # Both turn thresholds are newly fitted from clean deliberate winks.
                                CALIBRATION.fit_eye_calibration(measured)
                        self.assertEqual(error.exception.phase, "blink")  # Direct the user to the failed phase.
                        self.assertIn(side, str(error.exception))  # Identify the unintended turn in diagnostics.
                        self.assertNotIn("validated_wink_overrides", error.exception.summary)  # No partial install.
        self.assertEqual(saved, original)  # Retained wink settings remain unchanged.

    def test_negative_examples_include_neutral_and_the_other_wink(self) -> None:
        saved = CALIBRATION.fit_eye_calibration(captures())["overrides"]  # Use independent refresh thresholds.
        for side, opposite in (("left", "right_wink"), ("right", "left_wink")):  # Check both directions.
            for phase in ("neutral", opposite):  # Neither prompt can safely start this turn.
                measured = captures()  # One outlier leaves the fitted quantiles essentially unchanged.
                measured[phase][40] = values(f"{side}_wink")  # Preserve the original negative evidence.
                with self.subTest(side=side, phase=phase, mode="full"):  # Identify the conflicting gesture.
                    with self.assertRaises(CALIBRATION.EyeCalibrationError) as err:
                        CALIBRATION.fit_eye_calibration(measured)  # A clean squint cannot validate this wink.
                    self.assertEqual(err.exception.phase, phase)  # Report the contaminated prompt.
                    self.assertNotIn("validated_wink_overrides", err.exception.summary)  # No fallback.
                if phase == "neutral":  # Refresh includes neutral but has no new deliberate wink prompts.
                    with self.subTest(side=side, phase=phase, mode="refresh"):  # Exercise either retained gate.
                        with self.assertRaises(CALIBRATION.EyeCalibrationError) as err:
                            CALIBRATION.fit_squint_calibration(measured, saved)  # Check the retained settings too.
                        self.assertEqual(err.exception.phase, phase)  # A tail spike can evade neutral p95.

    def test_excluded_bilateral_samples_cannot_hide_a_wink(self) -> None:
        measured = captures()  # This profile tolerates substantial left closure during a right wink.
        for row in measured["left_wink"]:  # Keep deliberate left closure well above that opposite-eye limit.
            row.update(EyesClosedL=0.95, EyesClosedR=0.08)
        for row in measured["right_wink"]:  # The right wink can look like a bilateral blink to the outlier filter.
            row.update(EyesClosedL=0.70, EyesClosedR=0.85)
        saved = CALIBRATION.fit_eye_calibration(measured)["overrides"]  # Both deliberate holds qualify.
        measured["neutral"][10] = measured["right_wink"][0].copy()  # A high bilateral row excluded from fitting.
        for refresh in (False, True):  # Both fit modes must inspect the original measurement.
            with self.subTest(refresh=refresh):  # Keep both modes independently diagnosable.
                with self.assertRaises(CALIBRATION.EyeCalibrationError) as err:
                    if refresh:  # Recheck the saved high opposite-eye limit.
                        CALIBRATION.fit_squint_calibration(measured, saved)
                    else:  # The same deliberate winks yield the same high limit.
                        CALIBRATION.fit_eye_calibration(measured)
                self.assertEqual(err.exception.phase, "neutral")  # The raw negative invalidates the fit.
                self.assertEqual(err.exception.summary["blink_excluded_counts"]["neutral"], 1)  # Excluded row.

    def test_asymmetric_blink_transition_without_a_wink_is_still_valid(self) -> None:
        measured = captures()  # Ordinary blinks include small differences between eyes.
        saved = CALIBRATION.fit_eye_calibration(measured)["overrides"]  # Reference for both fit paths.
        measured["blink"][19].update(EyesClosedL=0.08, EyesClosedR=0.26)  # Too little difference to turn.
        measured["blink"][24].update(EyesClosedL=0.53, EyesClosedR=0.18)  # Opposite eye exceeds its gate.
        full = CALIBRATION.fit_eye_calibration(measured)  # Strong closure alone must not invalidate the fit.
        refreshed = CALIBRATION.fit_squint_calibration(measured, saved)  # Keep accepted wink settings.
        self.assertEqual(full["overrides"], saved)  # Correctly separated blinks leave thresholds unchanged.
        self.assertEqual(refreshed["overrides"], saved)  # The retained predicate uses the same full checks.

    def test_guided_blink_conflict_discards_rows_and_publishes_no_profile(self) -> None:
        saved = CALIBRATION.fit_eye_calibration(captures())["overrides"]  # Exercise retained and new thresholds.
        for retained, side in ((None, "left"), (saved, "right")):  # Cover both guided completion paths.
            self.session.start(now_s=self.now, retained_overrides=retained)  # Explicitly start each session.
            for _ in range(1000):  # Allow the full five-phase session to finish at 20 Hz.
                changes = {}  # Follow each ordinary prompt outside the blink window.
                if self.session.status()["phase"] == "blink":  # Introduce one asymmetric onset.
                    index = len(self.session._captures["blink"])  # Do not count preparation samples.
                    pose = "blink" if 21 <= index < 24 else "neutral"  # Close both eyes and reopen.
                    if 15 <= index < 21:  # Six consecutive observations span the 250 ms before closure.
                        pose = f"{side}_wink"  # A turn could confirm before ordinary blink suppression.
                    changes["weights"] = values(pose)  # Keep all other eye samples valid.
                status = self.tick(changes=changes)  # Run the same update used by the host.
                if not self.session.active:  # Inspect the terminal status before starting a refresh.
                    break
            self.assertEqual((status["state"], status["failure_phase"]), ("failed", "blink"))  # Direct feedback.
            self.assertEqual(status["issue"], "blink_samples")  # Existing HUD requests ordinary bilateral blinks.
            self.assertIsNone(status["result"])  # No unsafe full profile reaches the host.
            self.assertNotIn("validated_wink_overrides", status["summary"])  # No partial wink publication.
            self.assertFalse(self.session._captures or self.session._capture_times)  # Release raw observations.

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
                    state = self.tick(dt=1 / 60, fresh=not (repeat_peak and peak and in_peak), changes={"weights": row})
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
        with self.assertRaisesRegex(CALIBRATION.EyeCalibrationError, "Forward"):
            CALIBRATION.fit_eye_calibration(measured)  # A 0.05 blink rest meets the proposed activation floor.
        for row in measured["blink"]:  # Keep the deliberate, gentle squint distinct from the blink rest.
            if row["EyesClosedL"] == 0.05:
                row.update(LidTightenerL=0.0, LidTightenerR=0.0)  # Match the new neutral baseline.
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
        for fault in ("few", "nan", "boolean", "order", "missing", "threshold"):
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
            else:
                current["squint_threshold"] = True
            with self.subTest(fault=fault):
                self.assertFalse(CALIBRATION.calibration_profile_mismatch(evidence, current))
        self.assertFalse(CALIBRATION.calibration_profile_mismatch(None, overrides))
        self.assertFalse(CALIBRATION.calibration_profile_mismatch({"summary": None}, overrides))

    def test_refresh_neutral_mismatch_uses_its_three_required_prompts(self) -> None:
        """A completed refresh without session timing still supplies valid neutral evidence."""
        rows = captures()  # Independent offline captures have no completion metadata.
        prior = CALIBRATION.fit_eye_calibration(rows)["overrides"]  # Retain both previously measured turns.
        refresh = {name: rows[name] for name, _, _ in CALIBRATION.SQUINT_PHASES}  # No wink prompts are repeated.
        summary = CALIBRATION.fit_squint_calibration(refresh, prior)["summary"]  # Use a real three-prompt fit.
        prior.update(squint_threshold=0.05, squint_release_threshold=0.015)  # This side cannot rearm at rest.
        check = CALIBRATION.calibration_profile_mismatch  # Evaluate only the recorded evidence.
        self.assertTrue(check(summary, prior))  # Both the raw summary and saved form should detect the conflict.
        self.assertTrue(check({"summary": summary}, prior))
        self.assertFalse(check({**summary, "completed_phases": []}, prior))  # Explicit interruption wins.
        self.assertFalse(check({**summary, "mode": "full"}, prior))  # A full fit still requires both winks.
        summary["phases"]["squint"]["count"] = CALIBRATION.MIN_SAMPLES - 1  # Simulate a truncated prompt.
        self.assertFalse(check(summary, prior))  # Incomplete coverage cannot invalidate the previous profile.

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
            ("right blocks rearming", (0.04, 0.04, 0.07, 0.12), (0.08, 0.08, 0.08, 0.14), True),
            ("left blocks rearming", (0.07, 0.07, 0.07, 0.12), (0.02, 0.02, 0.02, 0.02), True),
            ("both reach release", (0.04, 0.04, 0.07, 0.12), (0.06, 0.06, 0.08, 0.14), False),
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

    def test_full_rate_overflow_rejects_instead_of_dropping_fresh_rows(self) -> None:
        """A burst exceeding the evidence budget cannot produce a truncated profile."""
        self.session.start(now_s=self.now)  # Begin the normal four-second neutral capture.
        for _ in range(5):  # Reach the first capture tick without crossing the update timeout.
            self.tick(dt=1.0)
        for _ in range(CALIBRATION.MAX_EVIDENCE_PER_PHASE - 1):  # Fill precisely to capacity.
            self.tick(dt=0.001)  # Deliver a burst faster than a typical receiver.
        self.assertEqual(len(self.session._evidence["neutral"]), CALIBRATION.MAX_EVIDENCE_PER_PHASE)
        status = self.tick(dt=0.001)  # Even one more unseen packet might contain a hazardous turn.
        self.assertEqual(status["issue"], "samples")  # Surface the failure during the affected phase.
        self.assertEqual(status["failure_phase"], "neutral")  # Identify the capture that exceeded its budget.
        self.assertIsNone(status["result"])  # Never publish a partly checked profile.
        self.assertFalse(self.session._evidence)  # Release the full buffer immediately.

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
                self.assertFalse(self.session._evidence)  # Cancellation also releases interleaved raw samples.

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
