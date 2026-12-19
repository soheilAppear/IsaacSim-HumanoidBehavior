# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise both facial/gaze Windows wrappers without starting Isaac Sim."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1]


@unittest.skipUnless(os.name == "nt", "The launcher requires Windows cmd.exe")
class TestFacialLauncherControls(unittest.TestCase):
    """Verify motion opt-in across wrappers and preservation of existing controls."""

    def _run_launcher(
        self, *args: str, overrides: dict[str, str] | None = None, exit_code: int = 0,
        practice: bool = False, study: bool = False,  # Select which fixed launcher wraps the regular FACE profile.
    ) -> tuple[subprocess.CompletedProcess[str], dict[str, str], str]:
        """Run the actual wrapper chain against a base-launcher reporting stub."""
        env = {key: value for key, value in os.environ.items() if not key.upper().startswith("G1_")}
        env.update(overrides or {})
        env["FACE_STUB_EXIT_CODE"] = str(exit_code)
        with tempfile.TemporaryDirectory(prefix="facial launcher ") as directory:
            root = Path(directory)
            for name in (  # Copy the real launch chain into a temporary path containing spaces.
                "launch_gesture_practice.bat", "launch_gesture_study.bat",  # Two independent anchored workflows.
                "launch_facial_walking.bat", "launch_gaze_walking.bat",  # Shared setup for both previews.
            ):
                shutil.copyfile(TOOLS / name, root / name)
            (root / "launch_isaac_vr.bat").write_text(
                "@echo off\nset G1_\necho FACE_STUB_ARGS=%*\nexit /b %FACE_STUB_EXIT_CODE%\n", encoding="ascii"
            )
            launcher = root / ("launch_gesture_practice.bat" if practice else "launch_facial_walking.bat")
            if study:  # Run the real wrapper, replacing only the simulator entry point.
                launcher = root / "launch_gesture_study.bat"
            # Only fixed test fixtures enter this command. /s encloses the full
            # invocation, with inner quotes protecting the launcher path.
            tail = " " + subprocess.list2cmdline(args) if args else ""
            command = f'"{env.get("COMSPEC", "cmd.exe")}" /d /s /c ""{launcher}"{tail}"'
            result = subprocess.run(command, env=env, capture_output=True, text=True, timeout=10, shell=False)
        values = {}
        forwarded = ""
        for line in result.stdout.splitlines():
            name, separator, value = line.partition("=")
            if separator and name.startswith("G1_"):
                values[name] = value
            elif name == "FACE_STUB_ARGS":
                forwarded = value
        return result, values, forwarded

    def test_eye_practice_pins_both_previews_and_rejects_motion(self) -> None:
        """Run all practice wrappers with an inherited movement configuration and a stubbed Kit entry point."""
        inherited = {
            "G1_GAZE_PREVIEW": "0",  # A stale gaze session requested motion.
            "G1_FACE_PREVIEW": "0",  # A stale face session also requested motion.
            "G1_FACE_FORWARD_GESTURE": "jaw",  # The exercise must still use both lids.
            "G1_FACE_MODE": "step",  # A step gesture is ineligible for retry advice.
            "G1_GAZE_MODE": "step",  # Use a consistent gaze response.
        }
        result, values, forwarded = self._run_launcher(practice=True, overrides=inherited, exit_code=19)
        self.assertEqual(result.returncode, 19, result.stderr)  # Do not swallow the underlying status.
        self.assertEqual(forwarded, "--no-recording")  # The standard VR launcher consumes this argument.
        for prefix in ("G1_GAZE", "G1_FACE"):  # A mixed-mode launch would lose the fixed-base guarantee.
            self.assertEqual(values[f"{prefix}_PREVIEW"], "1")  # Use an anchored preview in both profiles.
            self.assertEqual(values[f"{prefix}_MODE"], "hold")  # Never inherit step mode.
        self.assertEqual(values["G1_FACE_FORWARD_GESTURE"], "squint")  # Preserve the purpose of the exercise.
        self.assertEqual(values["G1_FACE_RETRY_PREVIEW"], "1")  # Enable the optional observer for this session.
        result, values, _ = self._run_launcher("--move", practice=True)  # No options are forwarded.
        self.assertEqual((result.returncode, values), (2, {}))  # Reject before calling the VR entry point.

    def test_follow_up_requires_both_explicit_flags_and_keeps_the_study_anchored(self) -> None:
        """Protect the optional retest against inherited state and mixed launch options."""
        env = {"G1_FACE_FOLLOW_UP": "1"}  # Simulate a terminal left over from another comparison.
        for flags in ((), ("--verify-turns",)):  # Neither existing launch command should change duration.
            _, values, _ = self._run_launcher(*flags, study=True, overrides=env)  # Stub only the Kit entry.
            self.assertEqual(values["G1_FACE_FOLLOW_UP"], "0")  # No implicit collection of extra trials.
        args = ("--verify-turns", "--follow-up")  # The only two-option form the wrapper accepts.
        result, values, tail = self._run_launcher(*args, study=True, exit_code=17)  # Check error propagation.
        self.assertEqual((result.returncode, tail), (17, "--no-recording"))  # Forward no study flags to Kit.
        for name in ("FACE_VERIFY_TURNS", "FACE_STUDY_PREVIEW", "FACE_FOLLOW_UP", "FACE_PREVIEW", "GAZE_PREVIEW"):
            self.assertEqual(values[f"G1_{name}"], "1")  # Require both anchored previews and both opt-ins.
        for flags in (("--follow-up",), args[::-1], (*args, "--move")):  # Refuse unsupported combinations.
            result, values, _ = self._run_launcher(*flags, study=True)  # Never launch on invalid options.
            self.assertEqual((result.returncode, values), (2, {}))  # Preserve the original bad-usage exit code.

    def test_study_is_anchored_without_retry_hints_or_recording(self) -> None:
        """Verify preview, explicit isolation, failure propagation and rejection of motion flags."""
        inherited = {  # Simulate an environment left over from a live walk and practice.
            "G1_FACE_PREVIEW": "0", "G1_GAZE_PREVIEW": "0",  # Both modes previously allowed movement.
            "G1_FACE_MODE": "step", "G1_GAZE_MODE": "step",  # Both controls need sustained holds.
            "G1_FACE_FORWARD_GESTURE": "jaw", "G1_FACE_RETRY_PREVIEW": "1",  # Incompatible exercise settings.
        }
        result, values, args = self._run_launcher(study=True, overrides=inherited, exit_code=21)  # Stub Kit.
        self.assertEqual((result.returncode, args), (21, "--no-recording"))  # Preserve errors and privacy.
        for mode in ("FACE", "GAZE"):  # Require both switches even when inherited settings requested motion.
            self.assertEqual(values[f"G1_{mode}_PREVIEW"], "1")  # Anchor the base.
            self.assertEqual(values[f"G1_{mode}_MODE"], "hold")  # Observe continuous commands.
        self.assertEqual(values["G1_FACE_STUDY_PREVIEW"], "1")  # Enable scored instructions.
        self.assertEqual(values["G1_FACE_RETRY_PREVIEW"], "0")  # Avoid simultaneous retry coaching.
        self.assertEqual(values["G1_FACE_FORWARD_GESTURE"], "squint")  # Require both eyelids.
        result, values, _ = self._run_launcher("--move", study=True)  # Never forward a movement flag.
        self.assertEqual((result.returncode, values), (2, {}))  # The simulator stub did not run.
        _, values, _ = self._run_launcher(practice=True, overrides={"G1_FACE_STUDY_PREVIEW": "1"})
        self.assertEqual(values["G1_FACE_STUDY_PREVIEW"], "0")  # Practice must still use the retry coach.

    def test_turn_check_is_explicit_and_cannot_forward_motion(self) -> None:
        """Exercise the comparison flag in the actual Windows launcher chain."""
        inherited = {"G1_FACE_VERIFY_TURNS": "1", "G1_FACE_PREVIEW": "0", "G1_GAZE_PREVIEW": "0"}
        _, values, _ = self._run_launcher(study=True, overrides=inherited)  # Ignore a stale opt-in.
        self.assertEqual(values["G1_FACE_VERIFY_TURNS"], "0")  # Keep the original condition reproducible.
        result, values, args = self._run_launcher("--verify-turns", study=True, overrides=inherited)
        self.assertEqual((result.returncode, args), (0, "--no-recording"))  # Never forward comparison flags.
        for key in ("G1_FACE_VERIFY_TURNS", "G1_FACE_STUDY_PREVIEW", "G1_FACE_PREVIEW", "G1_GAZE_PREVIEW"):
            self.assertEqual(values[key], "1")  # Require an explicit check in both anchored previews.
        for options in (("--verify-turns", "--move"), ("--move", "--verify-turns"), ("--other",)):
            result, values, _ = self._run_launcher(*options, study=True)  # Validate all unsupported shapes.
            self.assertEqual((result.returncode, values), (2, {}))  # Reject before starting Isaac Sim.

    def test_default_preview_overrides_inherited_motion(self) -> None:
        result, values, forwarded = self._run_launcher(
            overrides={"G1_GAZE_PREVIEW": "0", "G1_FACE_PREVIEW": "0", "G1_FACE_ENABLED": "0"}
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(forwarded, "")
        self.assertEqual(values["G1_FACE_ENABLED"], "1")
        self.assertEqual(values["G1_FACE_MODE"], "hold")
        self.assertEqual(values["G1_FACE_PREVIEW"], "1")
        self.assertEqual(values["G1_GAZE_PREVIEW"], "1")
        self.assertEqual(values["G1_GAZE_MODE"], "hold")
        self.assertEqual(values["G1_GAZE_DWELL_S"], "0")
        self.assertEqual(values["G1_LOCOMOTION_INPUT"], "gaze")
        self.assertEqual(values["G1_OPTICAL_HANDS_ONLY"], "0")
        self.assertEqual(values["G1_GAZE_CONTROLLER_OVERRIDE"], "1")
        self.assertTrue(values["G1_FACE_CALIBRATION_FILE"].endswith("output\\eye_calibration_profile.json"))

    def test_first_move_enables_both_profiles_and_preserves_quoted_arguments(self) -> None:
        result, values, forwarded = self._run_launcher("--MOVE", "--xr-verbose", "--/app/title=two words")
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(values["G1_FACE_PREVIEW"], "0")
        self.assertEqual(values["G1_GAZE_PREVIEW"], "0")
        self.assertEqual(forwarded, '--xr-verbose "--/app/title=two words"')

    def test_later_move_does_not_enable_either_profile(self) -> None:
        for args, expected in (
            (("--preview", "--move"), "--move"),
            (("--xr-verbose", "--move"), "--xr-verbose --move"),
        ):
            with self.subTest(args=args):
                result, values, forwarded = self._run_launcher(*args)
                self.assertEqual(result.returncode, 0, result.stderr)
                self.assertEqual(values["G1_FACE_PREVIEW"], "1")
                self.assertEqual(values["G1_GAZE_PREVIEW"], "1")
                self.assertEqual(forwarded, expected)

    def test_face_defaults_and_existing_gaze_speeds_are_independent(self) -> None:
        result, values, _ = self._run_launcher("--move")
        self.assertEqual(result.returncode, 0, result.stderr)
        for key, value in {
            "G1_FACE_OSC_PORT": "9015",
            "G1_FACE_FORWARD_GESTURE": "squint",
            "G1_FACE_SQUINT_THRESHOLD": "0.30",
            "G1_FACE_SQUINT_RELEASE_THRESHOLD": "0.15",
            "G1_FACE_SQUINT_CONFIRM_S": "0.35",
            "G1_FACE_SQUINT_MAX_EYE_CLOSURE": "0.55",
            "G1_FACE_SQUINT_MAX_EYE_DIFFERENCE": "0.20",
            "G1_FACE_DISTANCE_M": "0.15",
            "G1_FACE_TURN_DEG": "10",
            "G1_FACE_FORWARD_SPEED": "0.20",
            "G1_FACE_BACKWARD_SPEED": "0.15",
            "G1_FACE_LATERAL_SPEED": "0.15",
            "G1_FACE_YAW_SPEED": "0.25",
            "G1_FACE_COMMAND_ATTACK_S": "0.30",
            "G1_FACE_WINK_THRESHOLD": "0.45",
            "G1_FACE_RIGHT_WINK_THRESHOLD": "0.30",
            "G1_FACE_RIGHT_WINK_RELEASE_THRESHOLD": "0.20",
            "G1_FACE_RIGHT_WINK_CONFIRM_S": "0.25",
            "G1_FACE_RIGHT_MOUTH_THRESHOLD": "0.55",
            "G1_TELEOP_SPEED_SCALE": "3",
            "G1_FACE_JAW_THRESHOLD": "0.45",
            "G1_FACE_PUCKER_THRESHOLD": "0.40",
            "G1_FACE_MOUTH_SIDE_THRESHOLD": "0.45",
            "G1_FACE_RELEASE_THRESHOLD": "0.35",
            "G1_FACE_EYE_OPEN_THRESHOLD": "0.15",
            "G1_FACE_POST_BLINK_WINK_CONFIRM_S": "0.50",
            "G1_GAZE_FORWARD_SPEED": "0.60",
            "G1_GAZE_BACKWARD_SPEED": "0.35",
            "G1_GAZE_YAW_SPEED": "0.40",
        }.items():
            self.assertEqual(values[key], value)

    def test_explicit_tuning_and_hand_settings_survive(self) -> None:
        overrides = {
            "G1_FACE_OSC_PORT": "9020",
            "G1_FACE_MODE": "step",
            "G1_FACE_DISTANCE_M": "0.10",
            "G1_FACE_TURN_DEG": "5",
            "G1_FACE_FORWARD_SPEED": "0.12",
            "G1_FACE_FORWARD_GESTURE": "jaw",
            "G1_FACE_CALIBRATION_FILE": "C:\\calibration test\\eyes.json",
            "G1_FACE_SQUINT_THRESHOLD": "0.60",
            "G1_FACE_SQUINT_RELEASE_THRESHOLD": "0.25",
            "G1_FACE_SQUINT_CONFIRM_S": "0.60",
            "G1_FACE_SQUINT_MAX_EYE_CLOSURE": "0.50",
            "G1_FACE_SQUINT_MAX_EYE_DIFFERENCE": "0.15",
            "G1_FACE_BACKWARD_SPEED": "0",
            "G1_FACE_LATERAL_SPEED": "0.10",
            "G1_FACE_YAW_SPEED": "0.15",
            "G1_FACE_COMMAND_ATTACK_S": "0.65",
            "G1_FACE_WINK_THRESHOLD": "0.70",
            "G1_FACE_RIGHT_WINK_THRESHOLD": "0.40",
            "G1_FACE_RIGHT_WINK_RELEASE_THRESHOLD": "0.15",
            "G1_FACE_RIGHT_WINK_CONFIRM_S": "0.60",
            "G1_FACE_RIGHT_MOUTH_THRESHOLD": "0.60",
            "G1_TELEOP_SPEED_SCALE": "1.5",
            "G1_FACE_JAW_THRESHOLD": "0.60",
            "G1_FACE_PUCKER_THRESHOLD": "0.60",
            "G1_FACE_MOUTH_SIDE_THRESHOLD": "0.70",
            "G1_FACE_RELEASE_THRESHOLD": "0.25",
            "G1_FACE_EYE_OPEN_THRESHOLD": "0.10",
            "G1_FACE_POST_BLINK_WINK_CONFIRM_S": "0.70",
            "G1_GAZE_MODE": "step",
            "G1_OPTICAL_HANDS_ONLY": "1",
            "G1_GAZE_CONTROLLER_OVERRIDE": "0",
        }
        result, values, _ = self._run_launcher("--move", overrides=overrides)
        self.assertEqual(result.returncode, 0, result.stderr)
        for key, value in overrides.items():
            self.assertEqual(values[key], value)

    def test_base_exit_code_reaches_caller(self) -> None:
        result, _, _ = self._run_launcher("--move", exit_code=23)
        self.assertEqual(result.returncode, 23, result.stderr)


if __name__ == "__main__":
    unittest.main()
