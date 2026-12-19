# SPDX-License-Identifier: Apache-2.0

"""Exercise guided acquisition against simulated time and in-memory Steam Link datagrams."""

from __future__ import annotations  # Defer annotations during test discovery.

import struct  # Encode standard big-endian OSC field lengths and floats.
import sys  # Expose the local command and its companion package together.
import unittest  # Require no headset, UDP port or simulator.
from contextlib import ExitStack  # Restore all module bindings after each test.
from pathlib import Path  # Locate the tools directory independently of the working directory.
from types import SimpleNamespace  # Substitute only the capture module's clock.
from unittest.mock import Mock, patch  # Replace transport and file output while preserving recognition.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):  # Prefer this checkout.
    import run_gesture_lab as cli  # Exercise the actual source-selection logic.
    from gesture_lab import acquisition, engine  # Keep packet decoding and preview scoring real.


def _packet(right: float = 0.05) -> bytes:
    """Build an eye bundle with an unrelated mouth weight to check channel isolation."""
    fields = {"facew/EyesClosedL": 0.05, "facew/EyesClosedR": right}  # Allow an intentional right closure.
    fields.update({f"facew/LidTightener{side}": 0.08 for side in "LR"})  # Keep both lids relaxed.
    fields.update({"facec/UpperFace": 0.90, "facew/JawDrop": 0.80})  # No lower-face confidence is needed.
    bundle = b"#bundle\0" + struct.pack(">Q", 1)  # Immediate OSC delivery.
    for name, value in fields.items():  # Use the same per-channel addresses as Steam Link.
        address = f"/sl/xrfb/{name}".encode() + b"\0"  # Terminate each address before alignment.
        message = address + b"\0" * (-len(address) % 4) + b",f\0\0" + struct.pack(">f", value)  # One float.
        bundle += struct.pack(">i", len(message)) + message  # Include the size of every bundle element.
    return bundle  # Feed bytes directly to the production parser.


class TestGestureLabAcquisition(unittest.TestCase):
    """Drive the real guided runner without binding a socket or sleeping."""

    def setUp(self) -> None:
        stack = ExitStack()  # Group the short-lived substitutions for this one trial harness.
        self.addCleanup(stack.close)  # Also restore patches after an interrupted capture.
        self.now = 100.0  # Start away from zero to exercise cue-relative timing.
        clock = SimpleNamespace(monotonic=lambda: self.now, sleep=self._advance)  # Let deadlines drive time.
        stack.enter_context(patch.object(acquisition, "time", clock))  # Leave global Python time alone.
        self.bundle = _packet()  # Use the same input bytes throughout a neutral session.
        self.receiver = acquisition.SteamLinkFaceInput(require_squint=True)  # Real parser and freshness checks.
        self.receiver.start = Mock()  # Never open UDP, including on the CLI path.
        self.receiver.poll = Mock(side_effect=self._deliver)  # Inject a datagram at each simulated poll.
        self.receiver.close = Mock(wraps=self.receiver.close)  # Count calls and actually clear cached values.
        factory = patch.object(acquisition, "SteamLinkFaceInput", return_value=self.receiver)  # Isolate construction.
        self.factory = stack.enter_context(factory)  # Check the exact port and eye coverage requested.
        self.terminal = stack.enter_context(patch.object(acquisition, "print", create=True))  # Record cue order.
        stack.enter_context(patch.object(cli, "print", create=True))  # Suppress routine report announcements.
        stack.enter_context(patch.object(Path, "mkdir"))  # Do not reserve an output folder.
        self.export = stack.enter_context(patch.object(cli, "_export"))  # Inspect the report in memory.

    def _advance(self, seconds: float) -> None:
        self.assertGreater(seconds, 0)  # A disconnected receiver must wait without spinning.
        self.now += seconds  # Progress by the requested sleep exactly.

    def _deliver(self, *, now_s: float) -> None:
        self.assertEqual(now_s, self.now)  # Poll with measured time even after a missed deadline.
        self.assertTrue(self.receiver.ingest_packet(self.bundle, now_s=now_s))  # Parse a complete eye cycle.

    def test_guided_source_and_visible_prompt_order(self) -> None:
        code = cli.main(["--source", "osc", "--port", "9241", "--hz", "16", "--seed", "65"])  # Opt in.
        self.assertEqual(code, 0)  # Finish a whole guided block.
        self.factory.assert_called_once_with(port=9241, require_squint=True)  # Preserve the selected port.
        self.receiver.start.assert_called_once_with()  # One binding for the entire session.
        self.receiver.close.assert_called_once_with()  # Release it after the final trial.
        report = self.export.call_args.args[1]  # Examine derived output without touching disk.
        self.assertEqual((report["source"], report["repeats"]), ("osc", 1))  # Default to one live block.
        cues = [row["prompt"] for row in report["trials"]]  # Compare terminal instructions to saved labels.
        self.assertCountEqual(cues, ["squint", "left_wink", "right_wink", "blink", "rest"])  # Balanced cues.
        calls = self.terminal.call_args_list  # The waiting message precedes all prompt windows.
        self.assertIn("127.0.0.1:9241", calls[0].args[0])  # Explain the actual receiver address.
        self.assertTrue(all(c.kwargs.get("flush") for c in calls))  # A buffered prompt would bias latency.
        for i, cue in enumerate(cues):  # Check every instruction against its associated trial.
            lines = [c.args[0].strip() for c in calls[1 + i * 4 : 5 + i * 4]]  # Header and three transitions.
            self.assertIn(f"Trial {i + 1}/5", lines[0])  # Keep the participant oriented.
            self.assertTrue(lines[1].startswith(f"Ready for {cue.replace('_', ' ')}."))  # Use a readable name.
            self.assertEqual(lines[2], f"NOW   {acquisition._CUES[cue]}")  # Prompt starts after arming.
            self.assertTrue(lines[3].startswith("STOP"))  # Release precedes the next trial.
        self.assertEqual(self.now, 122.5)  # Five trials of 2.0 + 1.5 + 1.0 seconds.

    def test_lower_packet_rate_preserves_age_sequence_and_timing(self) -> None:
        def every_other(*, now_s: float) -> None:
            if self.receiver.poll.call_count % 2:  # Emulate an 8 Hz sender against a 16 Hz polling clock.
                self._deliver(now_s=now_s)  # Hold the previous packet on all other polls.

        self.receiver.poll.side_effect = every_other  # Exercise cached snapshots through the real receiver.
        frames = acquisition._capture(self.receiver, "rest", 16)  # Exclude startup from the poll count.
        phases = ["arm"] * 32 + ["prompt"] * 24 + ["release"] * 16  # Exactly 72 polls across all windows.
        self.assertEqual([f["phase"] for f in frames], phases)  # No duplicating window endpoints.
        for i, frame in enumerate(frames):  # Inspect the oldest field age and independent eye clock.
            self.assertEqual(frame["t"], i / 16 - 2.0)  # The first NOW frame is exactly zero.
            self.assertEqual(frame["sequence"], 1 + i // 2)  # Sequence advances only on a full eye update.
            self.assertEqual(frame["age_s"], (i % 2) / 16)  # A duplicate is valid but older.
            self.assertAlmostEqual(frame["confidence_upper"], 0.90)  # Preserve upper-face confidence.
            self.assertNotIn("JawDrop", frame["weights"])  # The unrelated mouth field must stay out.
        result = engine.compare_trial("rest", "rest", frames)  # Score the original epoch and cached polls.
        self.assertEqual((result["fresh"], result["polls"]), (36, 72))  # No fabricated fresh observations.
        self.assertEqual(result["baseline"]["outcome"], "correct")  # Adequately sampled silence earns credit.

    def test_poll_stall_skips_deadlines_without_backfilling(self) -> None:
        def stall(*, now_s: float) -> None:
            self._deliver(now_s=now_s)  # Receive the current sample before a simulated processing delay.
            if now_s == 100.5:  # Miss the next two ticks during arming.
                self._advance(3 / 16)  # Return exactly on the third scheduled tick.

        self.receiver.poll.side_effect = stall  # Exercise missed deadlines with a still-valid receiver.
        frames = acquisition._capture(self.receiver, "rest", 16)  # Actual poll times must survive alignment.
        expected = [i / 16 - 2.0 for i in range(72) if i not in (9, 10)]  # Two missing observations.
        self.assertEqual([f["t"] for f in frames], expected)  # No artificial bursts or shifted cue.

    def test_release_tail_needs_recent_distinct_evidence(self) -> None:
        for gap, skip in ((0.25, True), (0.3125, True), (0.3125, False)):  # Exact boundary and both failures.
            end = self.now + 4.5  # End of this trial's release window.

            def truncate(*, now_s: float) -> None:
                if now_s <= end - gap:  # Freeze the last packet while the final polls are still fresh enough.
                    self._deliver(now_s=now_s)  # Keep every actually delivered packet valid.
                if skip and now_s == end - gap:  # A scheduler stall can also skip the final polls altogether.
                    self._advance(gap)  # Jump to the end of release.

            self.receiver.poll.side_effect = truncate  # Test both scheduler and sender interruption.
            frames = acquisition._capture(self.receiver, "rest", 16)  # No observed command during the gap.
            self.assertTrue(frames[-1]["valid"])  # Retain the last real observation for the recognizer.
            self.assertEqual(frames[-1].get("tail_gap", False), gap > 0.25)  # Check the unobserved remainder.
            result = engine.compare_trial("rest", "rest", frames)  # Withhold credit in both reports.
            for branch in ("baseline", "guarded"):  # Both see exactly the same acquisition evidence.
                self.assertEqual(result[branch]["outcome"], "invalid" if gap > 0.25 else "correct")

    def test_release_gap_cannot_erase_a_turn_on_the_final_observation(self) -> None:
        def stall_after_turn(*, now_s: float) -> None:
            if now_s == 103.9375:  # A right closure begins during the release window.
                self.bundle = _packet(right=0.65)  # Keep the opposite eye open and both lids relaxed.
            self._deliver(now_s=now_s)  # Hold the wink for exactly the right confirmation duration.
            if now_s == 104.1875:  # Confirmation first becomes possible on this last observed tick.
                self._advance(0.3125)  # Miss the final portion of release.

        self.receiver.poll.side_effect = stall_after_turn  # Leave no later sample to reveal the turn.
        frames = acquisition._capture(self.receiver, "rest", 16)  # Rest forbids motion in every phase.
        result = engine.compare_trial("rest", "rest", frames)  # Score real evidence and gaps independently.
        for branch in ("baseline", "guarded"):  # Neither policy may erase a visible movement error.
            self.assertFalse(result[branch]["coverage_ok"])  # The trailing gap remains reportable.
            self.assertEqual(result[branch]["unexpected"], ["turn_right"])  # Retain the final command.
            self.assertEqual(result[branch]["outcome"], "wrong")  # Observed errors take priority.

    def test_missing_stream_times_out_and_closes(self) -> None:
        self.receiver.poll.side_effect = None  # No channel ever receives a value.
        with self.assertRaisesRegex(TimeoutError, "No valid eye stream"):  # No fabricated scored trial.
            next(acquisition.osc_trials(12, 1, 16, 9015))  # Advance the lazy receiver into startup.
        self.assertEqual(self.now, 110.0)  # Bound the wait to ten seconds.
        self.receiver.close.assert_called_once_with()  # The port is available for the next attempt.

    def test_cancel_during_capture_closes_without_export(self) -> None:
        self._deliver(now_s=self.now)  # Warm-up succeeds before the user interrupts the guided trial.
        self.receiver.poll.side_effect = [None, KeyboardInterrupt()]  # Cancel on the first arm poll.
        self.assertEqual(cli.main(["--source", "osc"]), 130)  # Propagate standard interrupted status.
        self.receiver.close.assert_called_once_with()  # Close on Ctrl+C even during capture.
        self.export.assert_not_called()  # A cancelled session cannot appear complete.

    def test_start_failure_also_closes(self) -> None:
        self.receiver.start.side_effect = OSError("port unavailable")  # Simulate an occupied local port.
        with self.assertRaisesRegex(OSError, "port unavailable"):  # Do not consume fake samples after failure.
            next(acquisition.osc_trials(12, 1, 16, 9015))  # Trigger the failing start.
        self.receiver.close.assert_called_once_with()  # Clean up partially initialized state.

    def test_consumer_failure_closes_paused_generator(self) -> None:
        with patch.object(engine, "compare_trial", side_effect=RuntimeError("scoring failed")):  # After yield.
            with patch.object(sys, "stderr"), self.assertRaises(SystemExit) as failure:  # CLI error handling.
                cli.main(["--source", "osc", "--hz", "16"])  # The receiver is still live at the first score.
        self.assertEqual(failure.exception.code, 2)  # Distinguish failed scoring from cancellation.
        self.receiver.close.assert_called_once_with()  # A paused generator must also release its receiver.
        self.export.assert_not_called()  # Never save a misleading partial report.
