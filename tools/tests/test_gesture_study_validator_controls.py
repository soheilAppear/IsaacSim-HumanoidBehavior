# SPDX-License-Identifier: Apache-2.0

"""Exercise the optional native study validator without launching Isaac Sim."""

from __future__ import annotations  # Keep annotations independent of test discovery order.

import os  # Check that inherited environment settings cannot contaminate validation.
import sys  # Pass controlled CLI arguments and restore the caller's import path.
import unittest  # Keep these regressions runnable on system Python.
from pathlib import Path  # Import tools relative to this checkout.
from types import SimpleNamespace  # Model USD read access and stop before Kit startup.
from unittest.mock import Mock, patch  # Isolate files, native startup and progress output.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):  # Prefer local modules.
    import validate_facial_walking as validator  # Exercise the actual CLI and simulated input driver.
    from gesture_lab.engine import STARTER, PreviewStream  # Reuse the real preview recognizer.
    from gesture_lab.runtime.eye_study import EyeStudy  # Run the production scoring protocol.


def _panel(cue: str) -> SimpleNamespace:
    """Expose only the USD read operations used by the validator."""
    key = f"study_{cue}"  # Match the preauthored study option.
    return SimpleNamespace(
        _eye_label_selection={"Phase": key},  # Scene selection.
        _eye_label_attributes={"Phase": SimpleNamespace(Get=lambda: validator._STUDY_TEXT[cue])},  # USD text.
        _eye_label_materials={"Phase": {key: "active"}},  # Map geometry to its prebound material.
        _opacity_inputs={"active": SimpleNamespace(Get=lambda: 1.0)},  # Visible material.
        _mask_transform_ops={"active": SimpleNamespace(Get=lambda: (0, 0, 0))},  # In front of the camera.
    )


class TestStudyValidator(unittest.TestCase):
    """Require a real, motionless recognition result and honest reporting of one scripted error."""

    def test_replay_real_controller_and_study_at_two_rates(self) -> None:
        for hz, seed in ((20, 3), (60, 17)):  # Exercise different shuffled schedules and reaction clocks.
            report = {}  # Keep the exact evidence structure used by native validation.
            replay = validator._StudyReplay(report)  # Drive synthetic input only from the visible cue.
            protocol = EyeStudy(STARTER.neutral_s, STARTER.max_sample_age_s, seed=seed)  # Real timing rules.
            stream = PreviewStream(STARTER)  # No robot or socket needed for the actual expression classifier.
            for tick in range(1, 65 * hz):  # Bound the test even if a phase fails to advance.
                t = tick / hz  # The validator uses physics time rather than rendering latency.
                expression = replay.expression(t)  # Includes one deliberate error and two short blinks.
                weights = dict.fromkeys(("EyesClosedL", "EyesClosedR", "LidTightenerL", "LidTightenerR"), 0.0)
                if expression == "forward":  # Mirror the light uneven squint in the native fixture.
                    weights.update(EyesClosedL=0.12, EyesClosedR=0.04, LidTightenerL=0.32, LidTightenerR=0.31)
                elif isinstance(expression, str):  # Use the original held wink signals.
                    weights.update(validator.EXPRESSIONS[expression])
                elif expression:  # The brief blink and deliberate wrong turn supply explicit channel values.
                    weights.update(expression)
                frame = dict(t=t, valid=True, sequence=tick, weights=weights)  # One new packet per physics tick.
                command, diagnostic, now, _, _ = stream.step(frame)  # Run actual preview confirmation.
                protocol.observe(command, diagnostic, now, tick, replay.cue != "squint")  # Lose only the gaze ray.
                status = protocol.status()  # Score first and read the resulting visible cue second.
                face = {"practice_study": status, "retry_coach": None}  # Ordinary hints are disabled.
                replay.observe(face, _panel(status["cue"]), t)  # Check each display transition.
                if replay.done:  # Stop after both real score pages have been observed.
                    break
            self.assertTrue(replay.done)  # No timeout or early success after the first score.
            self.assertEqual(len(report["study_checks"]), 32)  # Thirty trial windows plus two summaries.
            self.assertEqual(len(report["study_results"]), 10)  # Exactly two complete cue blocks.
            squints = [row for row in report["study_results"] if row["prompt"] == "squint"]  # Both ray outages.
            self.assertEqual([row["first"] for row in squints], ["turn_right", "forward"])  # Error then recovery.
            self.assertTrue(all(row["ray_delta_pp"] == 100 for row in squints))  # Fresh facial data throughout.
            bad = dict(status, results=[{**row, "ray_delta_pp": 0.0} for row in status["results"]])  # Drop evidence.
            with self.assertRaisesRegex(RuntimeError, "paired ray change"):  # Totals alone cannot pass.
                replay._check_results(bad)  # Check every prompt against the observed outage schedule.

    def test_invisible_label_or_unexpected_hint_fails_validation(self) -> None:
        status = {"practice_study": EyeStudy(0.25, 0.25).status(), "retry_coach": None}  # Initial relaxation.
        for failure in ("text", "opacity", "translation", "hint"):  # Independent ways to invalidate the cue.
            panel = _panel("relax")  # Begin with a visible, correctly labelled phase.
            face = dict(status)  # Isolate this failure from the other cases.
            if failure == "text":  # An out-of-date authored attribute can disagree with the selector.
                panel._eye_label_attributes["Phase"].Get = lambda: "WRONG LABEL"
            elif failure == "opacity":  # A transparent mesh cannot display an instruction.
                panel._opacity_inputs["active"].Get = lambda: 0.0
            elif failure == "translation":  # The hidden option is parked behind the camera.
                panel._mask_transform_ops["active"].Get = lambda: (0, 0, 2)
            else:  # The separate advisory mode must stay disabled.
                face["retry_coach"] = {"state": "idle"}
            with self.subTest(failure=failure), self.assertRaises(RuntimeError):  # Reject each independent fault.
                validator._StudyReplay({}).observe(face, panel, 0.1)  # Read the actual validator's checks.

    def test_pose_and_velocity_must_remain_stationary(self) -> None:
        origin = dict(position_m=[0, 0, 1], quaternion_wxyz=[1, 0, 0, 0])  # Identity root orientation.
        origin.update(linear_velocity_m_s=[0, 0, 0], angular_velocity_rad_s=[0, 0, 0])  # Initial rest.
        report = {"start": origin, "motion_samples": [origin, dict(origin, quaternion_wxyz=[-1, 0, 0, 0])]}
        validator._check_study_motion(report)  # Opposite quaternion signs describe the same physical pose.
        self.assertFalse(any(report["study_motion"].values()))  # No false movement from the sign change.
        for field in origin:  # Check both pose quantities and both measured velocities.
            moved = list(origin[field])  # Keep the reference sample unchanged.
            moved[1] += 0.02  # Introduce a displacement, roll, or physical speed.
            report["motion_samples"][-1] = {**origin, field: moved}  # Mutate a single physical quantity.
            with self.subTest(field=field), self.assertRaisesRegex(RuntimeError, "moved"):
                validator._check_study_motion(report)  # A zero command alone cannot make the fixture pass.

    def test_incompatible_study_modes_fail_before_native_startup(self) -> None:
        base = ["validator", "--output-dir", "unused", "--study-preview"]  # No files should be created.
        for option in (
            ["--mode", "move"],  # Never accept physical locomotion.
            ["--forward-gesture", "jaw"],  # The prompt set requires squint-based Forward.
            ["--control-mode", "step"],  # A completed step cannot prove a sustained facial hold.
            ["--retry-preview"],  # A coaching message could change a scored response.
        ):
            with (
                patch.object(sys, "argv", base + option),  # Pass the unsafe combination to the actual parser.
                patch.object(sys, "stderr"),  # Silence the expected argument errors.
                patch.object(Path, "mkdir", side_effect=AssertionError("validation started")),  # Fail before Kit.
            ):
                with self.assertRaises(SystemExit) as error:  # Reject the request before importing Kit.
                    validator.main()
                self.assertEqual(error.exception.code, 2, option)  # Standard argument error exit status.

    def test_explicit_mode_isolation_preserves_kit_arguments(self) -> None:
        for option, study, retry in (([], "0", "0"), (["--study-preview"], "1", "0"), (["--retry-preview"], "0", "1")):
            args = ["validator", "--output-dir", "unused", *option, "--/app/vulkan=false"]  # Normal Kit option.
            start = Mock(side_effect=RuntimeError("stop before native startup"))  # No real application launch.
            with (
                patch.object(sys, "argv", args),  # Restore global command-line arguments afterward.
                patch.dict(sys.modules, {"isaacsim": SimpleNamespace(SimulationApp=start)}),  # Fake only startup.
                patch.dict(os.environ, G1_FACE_STUDY_PREVIEW="1", G1_FACE_RETRY_PREVIEW="1"),  # Polluted parent.
                patch.object(Path, "mkdir"),  # No output directory.
                patch.object(validator, "_write_report"),  # No local report files.
                patch.object(validator, "print", create=True),  # Silence the expected failure message.
            ):
                self.assertEqual(validator.main(), 1)  # The fake native startup deliberately fails.
                start.assert_called_once()  # Exercise the real CLI setup before the isolated exit.
                self.assertEqual(sys.argv, ["validator", "--/app/vulkan=false"])  # Pass only Kit options through.
                self.assertEqual(os.environ["G1_FACE_STUDY_PREVIEW"], study)  # Never inherit study mode.
                self.assertEqual(os.environ["G1_FACE_RETRY_PREVIEW"], retry)  # No simultaneous hints.
                self.assertEqual(os.environ["G1_FACE_MODE"], "hold")  # Match scoring semantics.
