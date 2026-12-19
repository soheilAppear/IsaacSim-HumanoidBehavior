# SPDX-License-Identifier: Apache-2.0

"""Exercise the real preview, its duplicate-packet behavior and the experimental veto."""

from __future__ import annotations

import json  # Construct a disposable profile without touching personal files.
import re  # Detect drift from the actual launcher settings.
import sys  # Prefer the local tools package while loading the lab.
import unittest  # Keep integration checks runnable without a simulator.
from dataclasses import replace  # Vary one setting at a time on the immutable preview configuration.
from pathlib import Path  # Resolve launcher and profile files portably.
from tempfile import TemporaryDirectory  # Remove only the temporary test fixture at exit.
from unittest.mock import patch  # Restore global state after each isolated test.

_TOOLS = Path(__file__).resolve().parents[1]  # Run from either standalone discovery or the Isaac wrapper.
with patch.object(sys, "path", [str(_TOOLS), *sys.path]):  # Keep the test runner's normal import paths intact.
    from gesture_lab.engine import STARTER, compare_trial, load_config, run_trials  # Test real preview outputs.
    from gesture_lab.runtime.eye_calibration import PROFILE_FIELDS  # Use the saved-profile allowlist.
    from gesture_lab.traces import synthetic_trials  # Reuse the same stress signals as the chart.


def _frames(name: str, hz: int = 60) -> list[dict]:
    """Get an independent copy of a named input with predictable noise and onset."""
    return next(frames for case, _, frames in synthetic_trials(42, 1, hz) if case == name)  # Ignore shuffle order.


class TestGestureLabEngine(unittest.TestCase):
    """Check both the expected gains and the deliberate costs of withholding an ambiguous turn."""

    def test_starter_tracks_face_launcher(self) -> None:
        script = (_TOOLS / "launch_facial_walking.bat").read_text(encoding="utf-8")  # Check the maintained entry point.
        settings = dict(re.findall(r'set "G1_FACE_(\w+)=([^"]+)"', script))  # Read literal BAT defaults.
        for field, raw in settings.items():  # Include future squint and wink settings if they gain launcher defaults.
            if field.startswith(("SQUINT_", "WINK_", "RIGHT_WINK_", "LEFT_WINK_")) or field in (
                "POST_BLINK_WINK_CONFIRM_S",
                "RELEASE_THRESHOLD",
                "EYE_OPEN_THRESHOLD",
            ):
                self.assertEqual(getattr(STARTER, field.lower()), float(raw), field)  # Report the setting that drifted.
        self.assertEqual(
            (STARTER.control_mode, STARTER.forward_gesture), (settings["MODE"], settings["FORWARD_GESTURE"])
        )
        self.assertTrue(STARTER.preview)  # The experiment must never import a physical movement mode.

    def test_no_motion_or_step_configuration(self) -> None:
        for change in ({"preview": False}, {"control_mode": "step"}, {"forward_gesture": "jaw"}):
            with self.assertRaisesRegex(ValueError, "preview"):  # Check before the first controller update.
                compare_trial("none", "rest", [], replace(STARTER, **change))

    def test_identical_trace_cannot_receive_different_decisions(self) -> None:
        for hz in (10, 12, 60, 90):  # Include the two sparse rates where a tie used to authorize a turn.
            for case, turn in (
                ("left_closure_spike", "turn_left"),  # The higher left activation also has hysteresis.
                ("squint_closure_spike", "turn_right"),  # One right peak is insufficient.
                ("double_spike_squint", "turn_right"),  # Two peaks out of four are still a tie.
            ):
                frames = _frames(case, hz)  # Keep counter, jitter and pose identical across labels.
                for prompt in ("squint", "left_wink" if turn == "turn_left" else "right_wink"):
                    result = compare_trial(case, prompt, frames)  # Neither branch gets to see the cue.
                    self.assertEqual(result["baseline"]["observed"], turn)  # Reproduce the unwanted turn first.
                    self.assertEqual(result["baseline"]["correct"], prompt != "squint")  # Same data, opposite cost.
                    self.assertEqual(result["guarded"]["outcome"], "miss")  # Silence never earns Forward credit.
                    self.assertEqual(result["vetoes"], 1)  # A held veto is one event.

    def test_clean_and_tight_winks_keep_activation_and_release(self) -> None:
        for case, prompt, frames in synthetic_trials(541, 1, 37):  # Use a second seed and a non-round polling rate.
            if case.startswith(("clean_", "tight_")) or case in ("rest", "blink", "uneven_blink"):
                pair = compare_trial(case, prompt, frames)  # Include a deliberate dip on the confirming tick.
                self.assertTrue(pair["baseline"]["correct"], case)  # A vacuous double failure cannot pass.
                self.assertEqual(pair["guarded"], pair["baseline"], case)  # Include timing and continuity.
                self.assertEqual(pair["vetoes"], 0)  # No neutral reset for clear expressions.

    def test_nonfresh_opposite_label_does_not_erase_pending_evidence(self) -> None:
        frames = _frames("squint_closure_spike")  # Only the onset will have simultaneous high lids.
        onset = next(i for i, frame in enumerate(frames) if frame["weights"]["EyesClosedR"] > 0.30)
        for frame in frames[onset + 1 :]:  # Remove all later opportunities to detect overlap.
            frame["weights"]["LidTightenerL"] = 0.08
        partial = frames[onset + 2]  # Several split OSC bundles may change a value before the full packet.
        partial["sequence"] = frames[onset + 1]["sequence"]  # No new complete eye sample.
        partial["weights"].update(EyesClosedL=0.60, EyesClosedR=0.08)  # Produce a transient opposite label.
        pair = compare_trial("partial", "squint", frames)
        self.assertEqual(pair["baseline"]["observed"], "turn_right")  # Original candidate was still pending.
        self.assertEqual(pair["vetoes"], 1)  # The original overlap must still veto the spike.

    def test_nonfresh_release_cannot_transfer_accepted_status(self) -> None:
        frames = _frames("clean_right_wink")  # The first right command will be accepted.
        cue = [frame for frame in frames if frame["phase"] == "prompt"]  # Avoid touching neutral or release.
        cue[30]["sequence"] = cue[29]["sequence"]  # Interrupt the confirmed hold with a partial packet.
        cue[30]["weights"].update(EyesClosedL=0.60, EyesClosedR=0.08)  # End the previous turn.
        for index, frame in enumerate(cue[31:]):  # A second right closure has only one qualifying sample.
            frame["weights"].update(EyesClosedL=0.13, EyesClosedR=0.31 if not index else 0.24)
            frame["weights"].update(LidTightenerL=0.41, LidTightenerR=0.41)  # Competing squint evidence.
        result = compare_trial("partial_release", "right_wink", frames)
        self.assertEqual(result["vetoes"], 1)  # Reject the disputed restart independently of the original hold.
        self.assertFalse(result["guarded"]["held_at_release"])  # No late leak through the veto.

    def test_pre_cue_candidate_cannot_claim_short_latency(self) -> None:
        frames = _frames("clean_squint")  # Start just before the command would be confirmed.
        for frame in frames:  # Sustain the same pose from before the cue through the prompt.
            if -1 / 3 <= frame["t"] < 1.2:
                frame["weights"].update(LidTightenerL=0.43, LidTightenerR=0.41)
        result = compare_trial("early", "squint", frames)
        self.assertEqual(result["baseline"]["observed"], "forward")  # Preserve the real activation.
        self.assertEqual(result["guarded"]["outcome"], "unarmed")  # No neutral pose on the final arming tick.

    def test_rearm_requires_a_new_neutral_interval(self) -> None:
        for stop_tick, recovered in ((38, False), (50, True)):  # Neutral for 8 or 20 ticks at 60 Hz.
            frames = _frames("squint_closure_spike")  # Trigger one veto early in the prompt.
            cue = [frame for frame in frames if frame["phase"] == "prompt"]  # Stay inside the same trial.
            for index, frame in enumerate(cue[30:], 30):  # Release, then make a deliberate strong left wink.
                frame["weights"].update(EyesClosedL=0.06 if index < stop_tick else 0.75, EyesClosedR=0.05)
                frame["weights"].update(LidTightenerL=0.07, LidTightenerR=0.08)  # Relax both lids independently.
            result = compare_trial("retry", "left_wink", frames)
            self.assertIn("turn_right", result["baseline"]["unexpected"])  # The baseline first took a wrong turn.
            self.assertEqual(result["guarded"]["correct"], recovered)  # A short neutral interval is insufficient.

    def test_duplicate_time_and_regressing_sequence(self) -> None:
        frames = _frames("rest")  # Inactivity should pass only when the evidence is valid.
        frames[10]["sequence"] = 0  # A receiver restart is a coverage interruption.
        self.assertFalse(compare_trial("reset", "rest", frames)["baseline"]["coverage_ok"])
        frames[2]["t"] = frames[1]["t"]  # A duplicate tick is a malformed input clock.
        with self.assertRaisesRegex(ValueError, "timestamps"):
            compare_trial("reset", "rest", frames)  # Reject the bad trace rather than sorting it.

    def test_cue_explains_opposite_eye_and_unreleased_lids(self) -> None:
        left = replace(STARTER, left_wink_opposite_threshold=0.05)  # Reject an otherwise clear left wink.
        blocked = compare_trial("left", "left_wink", _frames("clean_left_wink"), left)
        self.assertEqual(blocked["baseline"]["outcome"], "miss")  # Neither closure nor contrast is the issue.
        self.assertGreater(blocked["cue_blockers"]["right_eye"], 50)  # The opposite eye is the blocker.
        right = replace(STARTER, right_wink_release_threshold=0.27)  # The initial spike seeds a brief candidate.
        squint = compare_trial("spike", "squint", _frames("squint_closure_spike"), right)
        self.assertEqual(squint["baseline"]["observed"], "none")  # Neither a full turn nor a Forward request.
        self.assertEqual(squint["cue_blockers"]["confirming"], 1)  # Only the onset crossed the right marker.
        self.assertGreater(squint["cue_blockers"]["release_lids"], 50)  # Held tension blocks the next intent.

    def test_saved_profile_is_read_only_and_private(self) -> None:
        overrides = {name: getattr(STARTER, name) for name in PROFILE_FIELDS}  # Use a synthetic completed profile.
        overrides.update(left_wink_release_threshold=0.35, right_squint_threshold=0.39123)
        overrides.update(right_squint_release_threshold=0.15, left_wink_opposite_threshold=0.20)
        overrides.update(right_wink_opposite_threshold=0.15, right_wink_threshold=0.34123)  # Above the spike.
        profile = {"schema_version": 1, "overrides": overrides}  # No wearer data in this fixture.
        with TemporaryDirectory() as directory:  # Never read or write the operator's normal calibration.
            path = Path(directory) / "private-fit.json"
            contents = json.dumps(profile)  # Save the exact serialization to detect implicit migration.
            path.write_text(contents, encoding="utf-8")
            trace = [("spike", "squint", _frames("squint_closure_spike"))]  # The new threshold should avoid a turn.
            report = run_trials(trace, source="synthetic", seed=42, hz=60, repeats=1, profile=path)
            self.assertEqual(report["trials"][0]["baseline"]["observed"], "forward")  # Both lids still qualify.
            self.assertEqual(path.read_text(encoding="utf-8"), contents)  # No adjusting or resaving the profile.
            self.assertEqual(report["squint_hold_evidence"], "unknown")  # A legacy amplitude fit proves no hold.
            for duration, status in ((0.35, "sufficient"), (0.34, "short"), (True, "unknown")):
                saved = {**profile, "summary": {"squint_hold_s": duration}}  # Test timing without any raw samples.
                path.write_text(json.dumps(saved), encoding="utf-8")  # Keep the numerical profile identical.
                self.assertEqual(load_config(path)[1], status)  # Equality qualifies and booleans never count.
            for private in (path.name, "0.34123", "0.39123", "LidTightener", "EyesClosed"):
                self.assertNotIn(private, json.dumps(report))  # Neither path nor measurements belong in output.
            for change in (
                {"schema_version": True},  # Reject booleans posing as numeric schema IDs.
                {"overrides": {**overrides, "preview": False}},  # Never let files override preview.
                {"overrides": {**overrides, "squint_threshold": 0.1}},  # Reject a reversed release band.
                {"requires_recalibration": True},  # A disabled squint cannot be validly compared.
                {"summary": {"mode": "winks"}},  # No demonstration that Forward was calibrated.
            ):
                path.write_text(json.dumps({**profile, **change}), encoding="utf-8")  # Isolate each invalid field.
                with self.assertRaises(ValueError):
                    load_config(path)  # Invalid profiles must not silently select the starter settings.
