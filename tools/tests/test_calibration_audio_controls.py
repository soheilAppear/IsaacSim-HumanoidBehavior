# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check calibration speech scheduling with a fake backend and no audio hardware."""

from __future__ import annotations

import importlib.util
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

SOURCE = (
    Path(__file__).resolve().parents[2]
    / "source/extensions/isaacsim.robot.policy.examples"
    / "isaacsim/robot/policy/examples/interactive/humanoid/calibration_audio.py"
)
SPEC = importlib.util.spec_from_file_location("calibration_audio_under_test", SOURCE)
AUDIO = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(AUDIO)


def phase(name: str, preparing: bool = True) -> dict:
    """Represent one current calibration instruction."""
    return {"state": "running", "phase": name, "preparing": preparing}


class TestCalibrationAudioControls(unittest.TestCase):
    def setUp(self) -> None:
        self.device = {"id": "headset-token", "name": AUDIO.DEFAULT_DEVICE}
        self.backend = SimpleNamespace(
            list_audio_outputs=Mock(return_value=[self.device]),
            speak=Mock(return_value={"selected_device": self.device}),
        )
        loader = patch.object(AUDIO, "_load_backend", return_value=self.backend)
        self.load_backend = loader.start()
        self.addCleanup(loader.stop)
        self.audio = AUDIO.CalibrationAudio()
        self.addCleanup(self.stop_worker)

    def stop_worker(self) -> None:
        """Close and join the fake worker so it cannot leak into another test."""
        worker = self.audio._worker
        self.audio.close()
        if worker is not None:
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())

    def wait_idle(self) -> None:
        """Wait for deterministic mock playback completion with a bounded timeout."""
        with self.audio._condition:
            self.assertTrue(
                self.audio._condition.wait_for(lambda: not self.audio._busy and self.audio._pending is None, timeout=2)
            )

    def test_idle_constructor_and_updates_do_not_open_backend(self) -> None:
        self.audio.update({"state": "idle"})
        self.audio.update(None)
        self.load_backend.assert_not_called()
        self.assertFalse(self.audio.status()["busy"])

    def test_historical_terminal_states_stay_silent_after_reset(self) -> None:
        for state in AUDIO.TERMINAL_CUES:
            with self.subTest(state=state):
                self.audio.reset()
                previous_calls = self.backend.speak.call_count
                self.audio.update({"state": state})
                self.wait_idle()
                self.assertEqual(self.backend.speak.call_count, previous_calls)
                self.audio.update(phase("neutral"))
                self.wait_idle()
                self.audio.update({"state": state})
                self.wait_idle()
                self.assertEqual(self.backend.speak.call_count, previous_calls + 2)
                self.audio.reset()
                self.audio.update({"state": state})
                self.wait_idle()
                self.assertEqual(self.backend.speak.call_count, previous_calls + 2)

    def test_prepare_capture_and_terminal_cues_are_once_per_change(self) -> None:
        expected = []
        for name in AUDIO.PREPARATION_CUES:
            for preparing, cues in ((True, AUDIO.PREPARATION_CUES), (False, AUDIO.CAPTURE_CUES)):
                for _ in range(10):
                    self.audio.update(phase(name, preparing))
                self.wait_idle()
                expected.append(cues[name])
        for _ in range(10):
            self.audio.update({"state": "complete"})
        self.wait_idle()
        expected.append(AUDIO.TERMINAL_CUES["complete"])
        self.assertEqual([call.args[0] for call in self.backend.speak.call_args_list], expected)
        self.backend.list_audio_outputs.assert_called_once_with(timeout=10.0)
        for call in self.backend.speak.call_args_list:
            self.assertEqual(call.kwargs, {"device_id": "headset-token", "volume": 60, "timeout": 12.0})
        self.assertIn("smallest comfortable squint", AUDIO.PREPARATION_CUES["squint"])
        self.assertIn("Avoid squeezing hard", AUDIO.PREPARATION_CUES["squint"])
        self.assertIn("easy squint", AUDIO.CAPTURE_CUES["squint"])
        self.assertIn("partly open", AUDIO.CAPTURE_CUES["squint"])

    def test_failure_names_fitted_gesture_even_after_final_squint_phase(self) -> None:
        for failed_phase in (*AUDIO.FAILURE_CUES, "unknown"):
            with self.subTest(failed_phase=failed_phase):
                self.audio.reset()
                self.audio.update(phase("squint", False))
                self.wait_idle()
                failed = {"state": "failed", "phase": failed_phase, "mode": "full"}
                for _ in range(10):
                    self.audio.update(failed)
                self.wait_idle()
                self.assertEqual(
                    self.backend.speak.call_args.args[0],
                    AUDIO.FAILURE_CUES.get(failed_phase, AUDIO.TERMINAL_CUES["failed"]),
                )

    def test_partial_fit_announces_available_wink_turns(self) -> None:
        self.audio.update(phase("squint", False))
        self.wait_idle()
        self.audio.update({"state": "failed", "phase": "squint", "winks_updated": True})
        self.wait_idle()
        self.assertIn("Both wink turns are ready", self.backend.speak.call_args.args[0])

    def test_squint_refresh_guides_three_stages_and_confirms_retained_winks(self) -> None:
        expected = []
        for name in ("neutral", "blink", "squint"):
            for preparing, cues in ((True, AUDIO.PREPARATION_CUES), (False, AUDIO.CAPTURE_CUES)):
                status = {**phase(name, preparing), "mode": "squint"}
                self.audio.update(status)
                self.wait_idle()
                expected.append(cues[name])
        self.audio.update({"state": "complete", "phase": "done", "mode": "squint"})
        self.wait_idle()
        expected.append(AUDIO.SQUINT_REFRESH_COMPLETE_CUE)
        self.assertEqual([call.args[0] for call in self.backend.speak.call_args_list], expected)

    def test_cancellation_names_interruption_cause_and_preserves_operator_cancel(self) -> None:
        for reason in (*AUDIO.CANCELLATION_CUES, "cancelled", "unknown"):
            with self.subTest(reason=reason):
                self.audio.reset()
                self.audio.update(phase("neutral"))
                self.wait_idle()
                before = self.backend.speak.call_count
                status = {"state": "cancelled", "phase": "neutral", "issue": reason}
                for _ in range(10):
                    self.audio.update(status)
                self.wait_idle()
                self.assertEqual(self.backend.speak.call_count, before + 1)
                self.assertEqual(
                    self.backend.speak.call_args.args[0],
                    AUDIO.CANCELLATION_CUES.get(reason, AUDIO.TERMINAL_CUES["cancelled"]),
                )
        self.assertIn("cancelled", AUDIO.CANCELLATION_CUES["operator_cancelled"])
        self.assertIn("cancelled", AUDIO.CANCELLATION_CUES["gaze_cancelled"])

    def test_tracking_and_coverage_failures_take_priority_over_gesture_failure(self) -> None:
        for reason, expected in AUDIO.INTERRUPTION_CUES.items():
            with self.subTest(reason=reason):
                self.audio.reset()
                self.audio.update(phase("blink", False))
                self.wait_idle()
                self.audio.update({"state": "failed", "phase": "blink", "issue": reason})
                self.wait_idle()
                self.assertEqual(self.backend.speak.call_args.args[0], expected)
                self.assertNotEqual(self.backend.speak.call_args.args[0], AUDIO.FAILURE_CUES["blink"])

    def test_backend_work_stays_off_caller_thread(self) -> None:
        caller = threading.get_ident()
        threads = []

        def list_outputs(**kwargs) -> list:
            threads.append(threading.get_ident())
            return [self.device]

        def speak(*args, **kwargs) -> dict:
            threads.append(threading.get_ident())
            return {}

        self.backend.list_audio_outputs.side_effect = list_outputs
        self.backend.speak.side_effect = speak
        self.audio.update(phase("neutral"))
        self.wait_idle()
        self.assertEqual(len(threads), 2)
        self.assertTrue(all(thread != caller for thread in threads))
        self.assertIsNone(self.audio.status()["error"])

    def test_latest_pending_cue_replaces_backlog_while_speaking(self) -> None:
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slow_speech(*args, **kwargs) -> None:
            started.set()
            self.assertTrue(release.wait(timeout=2))

        self.backend.speak.side_effect = slow_speech
        self.audio.update(phase("neutral"))
        self.assertTrue(started.wait(timeout=2))
        self.audio.update(phase("blink"))
        self.audio.update(phase("left_wink"))
        self.audio.update(phase("right_wink", False))
        release.set()
        self.wait_idle()
        self.assertEqual(
            [call.args[0] for call in self.backend.speak.call_args_list],
            [AUDIO.PREPARATION_CUES["neutral"], AUDIO.CAPTURE_CUES["right_wink"]],
        )

    def test_reset_discards_pending_and_obsolete_error_then_allows_same_prompt(self) -> None:
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def failed_old_speech(*args, **kwargs) -> None:
            started.set()
            self.assertTrue(release.wait(timeout=2))
            raise RuntimeError("Obsolete playback failure")

        self.backend.speak.side_effect = failed_old_speech
        self.audio.update(phase("neutral"))
        self.assertTrue(started.wait(timeout=2))
        self.audio.update(phase("blink"))
        self.audio.reset()
        release.set()
        self.wait_idle()
        self.assertEqual(self.backend.speak.call_count, 1)
        self.assertIsNone(self.audio.status()["error"])
        self.assertIsNone(self.audio.status()["device"])
        self.backend.speak.side_effect = None
        self.audio.update(phase("neutral"))
        self.wait_idle()
        self.assertEqual(self.backend.speak.call_count, 2)

    def test_reset_during_enumeration_prevents_old_speech(self) -> None:
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slow_devices(**kwargs) -> list:
            started.set()
            self.assertTrue(release.wait(timeout=2))
            return [self.device]

        self.backend.list_audio_outputs.side_effect = slow_devices
        self.audio.update(phase("neutral"))
        self.assertTrue(started.wait(timeout=2))
        self.audio.reset()
        release.set()
        self.wait_idle()
        self.backend.speak.assert_not_called()
        self.assertIsNone(self.audio.status()["device"])

    def test_phase_change_keeps_device_lookup_and_speaks_only_newest_cue(self) -> None:
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slow_devices(**kwargs) -> list:
            started.set()
            self.assertTrue(release.wait(timeout=2))
            return [self.device]

        self.backend.list_audio_outputs.side_effect = slow_devices
        self.audio.update(phase("neutral"))
        self.assertTrue(started.wait(timeout=2))
        self.audio.update(phase("blink"))
        self.audio.update(phase("left_wink"))
        release.set()
        self.wait_idle()
        self.backend.list_audio_outputs.assert_called_once_with(timeout=10.0)
        self.backend.speak.assert_called_once_with(
            AUDIO.PREPARATION_CUES["left_wink"], device_id="headset-token", volume=60, timeout=12.0
        )
        self.assertEqual(self.audio.status()["device"], self.device)

    def test_close_during_enumeration_discards_device_and_cue(self) -> None:
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slow_devices(**kwargs) -> list:
            started.set()
            self.assertTrue(release.wait(timeout=2))
            return [self.device]

        self.backend.list_audio_outputs.side_effect = slow_devices
        self.audio.update(phase("neutral"))
        self.assertTrue(started.wait(timeout=2))
        self.audio.close()
        release.set()
        self.wait_idle()
        self.backend.speak.assert_not_called()
        self.assertIsNone(self.audio.status()["device"])
        self.assertFalse(self.audio.status()["enabled"])

    def test_cancel_cue_replaces_unspoken_phase(self) -> None:
        started, release = threading.Event(), threading.Event()
        self.addCleanup(release.set)

        def slow_speech(*args, **kwargs) -> None:
            started.set()
            self.assertTrue(release.wait(timeout=2))

        self.backend.speak.side_effect = slow_speech
        self.audio.update(phase("neutral"))
        self.assertTrue(started.wait(timeout=2))
        self.audio.update(phase("blink"))
        self.audio.update({"state": "cancelled"})
        release.set()
        self.wait_idle()
        self.assertEqual(self.backend.speak.call_args.args[0], AUDIO.TERMINAL_CUES["cancelled"])
        self.assertEqual(self.backend.speak.call_count, 2)

    def test_missing_exact_headset_output_reports_error_without_fallback(self) -> None:
        self.backend.list_audio_outputs.return_value = [{"id": "desktop", "name": "Desktop speakers"}]
        self.audio.update(phase("neutral"))
        self.wait_idle()
        self.backend.speak.assert_not_called()
        self.assertIn("unavailable", self.audio.status()["error"])

    def test_exact_token_override_and_ambiguous_names(self) -> None:
        self.audio.device_name = "headset-token"
        self.audio.update(phase("neutral"))
        self.wait_idle()
        self.assertEqual(self.audio.status()["device"], self.device)
        self.audio.reset()
        self.audio.device_name = AUDIO.DEFAULT_DEVICE
        self.backend.list_audio_outputs.return_value = [self.device, {"id": "other", "name": AUDIO.DEFAULT_DEVICE}]
        self.audio.update(phase("neutral"))
        self.wait_idle()
        self.assertIn("ambiguous", self.audio.status()["error"])
        self.assertEqual(self.backend.speak.call_count, 1)

    def test_playback_failure_is_reported_and_next_phase_can_retry(self) -> None:
        self.backend.speak.side_effect = RuntimeError("Output disconnected")
        self.audio.update(phase("neutral"))
        self.wait_idle()
        self.assertEqual(self.audio.status()["error"], "Output disconnected")
        self.backend.speak.side_effect = None
        self.audio.update(phase("blink"))
        self.wait_idle()
        self.assertIsNone(self.audio.status()["error"])
        self.assertEqual(self.backend.list_audio_outputs.call_count, 2)

    def test_close_discards_pending_and_reset_supports_reuse(self) -> None:
        self.audio.update(phase("neutral"))
        self.wait_idle()
        self.stop_worker()
        self.audio.update(phase("blink"))
        self.assertEqual(self.backend.speak.call_count, 1)
        self.assertFalse(self.audio.status()["enabled"])
        self.assertIsNone(self.audio.status()["device"])
        self.audio.reset()
        self.audio.update(phase("neutral"))
        self.wait_idle()
        self.assertEqual(self.backend.speak.call_count, 2)

    def test_invalid_device_names_are_rejected(self) -> None:
        for value in (None, "", " ", "bad\0device", 12):
            with self.subTest(value=value), self.assertRaises(ValueError):
                AUDIO.CalibrationAudio(value)


if __name__ == "__main__":
    unittest.main()
