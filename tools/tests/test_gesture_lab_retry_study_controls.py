# SPDX-License-Identifier: Apache-2.0

"""Exercise visible and silent retry conditions against a deterministic simulated Steam Link clock."""

from __future__ import annotations  # Allow test discovery without Kit or a VR runtime.

import json  # Read the same session summary the caller receives.
import sys  # Resolve the local gesture lab independently of the test runner.
import unittest  # Keep the simulated experiment hardware independent.
from collections.abc import Iterator  # Preserve the real poller's frame protocol.
from contextlib import ExitStack  # Restore every replacement even when a capture fails.
from pathlib import Path  # Use private temporary session folders.
from tempfile import TemporaryDirectory  # Remove the generated test reports after each run.
from types import SimpleNamespace  # Stand in for the monotonic clock and validated sample snapshots.
from unittest.mock import Mock, patch  # Replace transport and terminal only, leaving recognition intact.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):  # Prefer this checkout.
    import run_gesture_lab as cli  # Run exactly the CLI used for headset sessions.
    from gesture_lab import acquisition, retry_study  # Exercise real polling windows and cleanup.
    from gesture_lab.engine import STARTER  # Hold the same thresholds for both conditions.
    from gesture_lab.traces import _BLINK, _CHANNELS, _REST, _SQUINT  # Preserve channel order and valid poses.


class TestGestureLabRetryStudy(unittest.TestCase):
    """Run the study without a socket, wall-clock sleeps or a physical device."""

    def setUp(self) -> None:
        stack = ExitStack()  # One fixture per independent acquisition.
        self.addCleanup(stack.close)  # Also clean up on cancellation.
        self.folder = Path(stack.enter_context(TemporaryDirectory())) / "recovery"  # CLI creates the last directory.
        self.now = 100.0  # Use a nonzero clock to check timing alignment.
        self.cue = "rest"  # Start with a complete, neutral warm-up packet.
        self.start = self.now  # An instruction will move this to the actual prompt onset.
        self.hints = []  # Save displayed advice only, never infer it from an assignment.
        self.clock = SimpleNamespace(monotonic=lambda: self.now, sleep=self._advance)  # Advance on real deadlines.
        stack.enter_context(patch.object(acquisition, "time", self.clock))  # Avoid patching the global clock.
        self.receiver = Mock(stale_after_s=0.25)  # Simulate the production timeout.
        self.receiver.eye_snapshot.side_effect = self._sample  # Use a new reading at each expected poll.
        factory = patch.object(acquisition, "SteamLinkFaceInput", return_value=self.receiver)  # No UDP transport.
        self.factory = stack.enter_context(factory)  # Check the CLI choices after the run.
        stack.enter_context(patch.object(retry_study, "print", self._display, create=True))  # Observe terminal cues.
        for module in (acquisition, cli):  # Keep startup and summary output quiet during discovery.
            stack.enter_context(patch.object(module, "print", create=True))
        self.args = ["--recovery", "--source", "osc", "--hz", "16", "--output-dir", str(self.folder)]  # Exact ticks.

    def _advance(self, seconds: float) -> None:
        self.assertGreater(seconds, 0)  # A missed deadline must never result in a busy loop.
        self.now += seconds  # Move only by the requested interval.

    def _display(self, message: str, *, flush: bool) -> None:
        self.assertTrue(flush)  # Buffered instructions would distort reaction times.
        token = message.split()[0]  # Ignore padding used for terminal alignment.
        if token == "NOW":  # Simulated participants respond to the same cue in either arm.
            self.cue = next(key for key, value in acquisition._CUES.items() if value in message)
            self.start = self.now  # Use actual display time as the response origin.
        elif token == "STOP":
            self.cue = "rest"  # Release before the final observation window.
        elif token in ("RELAX", "AGAIN"):
            self.hints.append((self.cue, token))  # No response depends on whether a hint appeared.

    def _sample(self, *, now_s: float) -> SimpleNamespace:
        t = now_s - self.start  # The participant sees the instructions, never internal coach state.
        pose = _REST  # Start and finish every gesture with both eyes relaxed.
        if 0.125 <= t < 0.8125:  # Provide a reproducible onset and a long enough confirmation.
            pose = {
                "squint": (0.13, 0.32 if t == 0.125 else 0.24, 0.43, 0.41),  # Exactly one strong sample.
                "left_wink": (0.70, 0.08, 0.60, 0.09),  # Intentional left.
                "right_wink": (0.06, 0.56, 0.09, 0.56),  # Intentional right.
                "blink": _BLINK if t < 0.25 else _REST,  # A single ordinary blink.
                "rest": _REST,  # Include an inactive cue.
            }[self.cue]
        elif self.cue == "squint" and 1.375 <= t < 2.5:  # Same second attempt with or without visible hints.
            pose = _SQUINT  # Clear, bilateral new evidence.
        return SimpleNamespace(
            valid=True,  # Supply a complete confident cycle.
            sequence=self.receiver.poll.call_count,  # Distinct eye sequence on every new poll.
            age_s=0.0,  # Immediate delivery.
            confidence_upper=1.0,  # No mouth signal is needed.
            weights=dict(zip(_CHANNELS, pose)),  # Keep readings in memory only.
        )

    def test_randomized_conditions_match_but_only_one_prints_hints(self) -> None:
        self.assertEqual(cli.main(self.args), 0)  # Complete one balanced live block.
        self.factory.assert_called_once_with(port=9015, require_squint=True)  # Use the existing eye-stream contract.
        self.receiver.close.assert_called_once_with()  # One receiver for the entire session.
        self.assertEqual(self.hints, [("squint", "RELAX"), ("squint", "AGAIN")])  # No hint on the silent trial.
        report = json.loads((self.folder / "scores.json").read_text(encoding="utf-8"))  # Inspect exported scores.
        self.assertEqual(report["summary"]["recovered"], 2)  # Equal attempts must have equal measured outcomes.
        for arm in ("hints_on", "hints_off"):  # Include every cue once per arm.
            rows = [r for r in report["trials"] if r["case"] == arm]  # No pairing by order.
            self.assertCountEqual([r["prompt"] for r in rows], acquisition._CUES.keys())  # Balanced design.
            self.assertTrue(all(r["same_input_correct"] for r in rows))  # The gesture alone also explains the hit.
            self.assertEqual(report["conditions"][arm]["requests"], 1)  # The silent invitation is still observed.
        self.assertEqual(report["conditions"]["hints_on"], report["conditions"]["hints_off"])  # Equal time windows.
        for path in self.folder.iterdir():  # Treat even temporary trial metrics as private.
            self.assertNotRegex(path.read_bytes(), rb"weights|EyesClosed|LidTightener|confidence_upper|profile_path")

    def test_missing_arm_prefix_cannot_earn_a_recovery(self) -> None:
        original = acquisition.poll_window  # Retain the scheduled start while delaying the first actual poll.

        def stalled(receiver: Mock, hz: int, start: float, duration: float) -> Iterator[dict]:
            if duration == 2.0:  # Leave enough contiguous neutral at the end to fool an endpoint-only test.
                self._advance(1.5)  # The receiver missed the first 1.5 seconds of arming.
            return original(receiver, hz, start, duration)  # Use the genuine scheduler for all remaining ticks.

        with patch.object(acquisition, "poll_window", stalled):  # Isolate the leading gap from the release tail.
            result = retry_study._capture(self.receiver, 16, STARTER, "hints_on", "squint")
        self.assertFalse(result["coverage_ok"])  # The last half second cannot represent two seconds of coverage.
        self.assertEqual(result["result"], "interrupted")  # Valid second evidence cannot hide the initial gap.

    def test_no_stream_or_cancellation_closes_without_scoring(self) -> None:
        self.receiver.eye_snapshot.side_effect = None  # Simulate a disconnected device.
        self.receiver.eye_snapshot.return_value = SimpleNamespace(valid=False)  # No usable warm-up packet.
        with self.assertRaises(SystemExit) as error, patch.object(sys, "stderr"):  # Suppress expected CLI output.
            cli.main(self.args)  # No fabricated misses after timeout.
        self.assertEqual((error.exception.code, self.now), (2, 110.0))  # Bound the wait to ten seconds.
        self.receiver.close.assert_called_once_with()  # Release the port on startup failure.
        self.assertFalse(list(self.folder.iterdir()))  # No misleading trial report.
        self.receiver.eye_snapshot.side_effect = [SimpleNamespace(valid=True), KeyboardInterrupt()]  # First arm poll.
        self.assertEqual(cli.main([*self.args[:-1], str(self.folder / "cancel")]), 130)  # A distinct destination.
        self.assertEqual(self.receiver.close.call_count, 2)  # Also release on Ctrl+C during capture.
        self.assertFalse(list((self.folder / "cancel").iterdir()))  # A cancelled session remains unscored.
