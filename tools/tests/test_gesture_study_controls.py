# SPDX-License-Identifier: Apache-2.0

"""Replay real split OSC packets and controller previews through the guided eye check."""

from __future__ import annotations

import sys  # Resolve local modules without a simulator installation.
import unittest  # Exercise the study on standard Python.
from pathlib import Path  # Locate both the lab and the OSC fixtures.
from types import SimpleNamespace  # Supply only the read-only command fields consumed by the study.
from unittest.mock import patch  # Restore normal import paths after loading the controls.

_TESTS = Path(__file__).resolve().parent  # Support standalone runs and discovery from the repository root.
with patch.object(sys, "path", [str(_TESTS.parent), str(_TESTS), *sys.path]):  # Keep imports local to this suite.
    from gesture_lab.engine import STARTER  # Use the launcher's actual hold thresholds.
    from gesture_lab.runtime import FacialLocomotion  # Score commands from the production recognizer.
    from gesture_lab.runtime.eye_study import EyeStudy  # Exercise the study independently of the native validator.
    from gesture_lab.runtime.face_tracking_input import SteamLinkFaceInput  # Parse packets in memory.
    from test_face_tracking_input_controls import eye_frame, frame  # Encode real OSC addresses and confidence.

_OPEN = frame(LidTightenerL=0.06, LidTightenerR=0.07)  # Relaxed lids below both release thresholds.
_PARTIAL = frame(EyesClosedL=0.05, EyesClosedR=0.05, LidTightenerL=0.20, LidTightenerR=0.20)  # Open, still tight.
_SQUINT = frame(LidTightenerL=0.45, LidTightenerR=0.45)  # Bilateral Forward request.
_LEFT = frame(EyesClosedL=0.75, LidTightenerL=0.06, LidTightenerR=0.07)  # Isolate the left wink.
_RIGHT = frame(EyesClosedR=0.75, LidTightenerL=0.06, LidTightenerR=0.07)  # Isolate the right wink.
_BLINK = frame(EyesClosedL=0.90, EyesClosedR=0.90, LidTightenerL=0.70, LidTightenerR=0.70)  # Both eyes closed.


class _Replay:
    """Run one armed preview on a deterministic 20 Hz clock, without opening a socket."""

    def __init__(self, seed: int = 0) -> None:
        self.study = EyeStudy(STARTER.neutral_s, STARTER.max_sample_age_s, seed=seed)  # Use a private schedule.
        self.receiver = SteamLinkFaceInput(require_squint=True)  # Keep eye and full-face counters distinct.
        self.controller = FacialLocomotion(STARTER)  # Never carry arming evidence between exercises.
        self.tick = 0  # Derive each timestamp directly to avoid accumulating rounding error.

    def send(self, packet: bytes | None = _OPEN, count: int = 1, *, ray: bool = True) -> None:
        """Read once per poll, including cached polls when the sender falls silent."""
        for _ in range(count):  # Each tick represents one post-dispatch observation.
            now = 10 + self.tick / 20  # Use a nonzero origin to expose absolute-time leakage.
            self.tick += 1  # Missing packets still advance the polling clock.
            if packet is not None:  # A silent tick must not refresh the receiver.
                self.receiver.ingest_packet(packet, now_s=now)  # Exercise OSC completeness and expiry checks.
            face = self.receiver.snapshot(now_s=now)  # Preserve the original full-face evidence.
            sample = self.receiver.movement_snapshot(face, now_s=now)  # Allow the normal eye-only fallback.
            command = self.controller.update(  # The recognizer receives no information about the requested cue.
                sample=sample, now_s=now, dt=0.05, pose=None, linear_speed_m_s=0.0, yaw_speed_rad_s=0.0
            )
            diagnostic = self.controller.recognition_diagnostics(sample, now_s=now)  # Include actual gate and bars.
            self.study.observe(command, diagnostic, now, sample.eye_sequence, ray)  # Mirror integration ordering.

    def row(self) -> dict:
        """Finish the current first trial with fresh open eyes."""
        for _ in range(81):  # At most 50 prompt ticks and 30 release ticks, plus the final read.
            rows = self.study.status()["results"]  # Read through the same public interface as the panel.
            if rows:  # Never rescue a failed test by scoring a later instruction.
                return rows[0]  # Return the committed verdict and its evidence.
            self.send()  # Continue relaxing unless the trial has already finished.
        raise AssertionError(self.study.status())  # Surface any interruption instead of hanging.


def _prompt(cue: str) -> _Replay:
    """Find a first visible cue without relying on a private order or changing the schedule."""
    for seed in range(64):  # Bound the search if a cue disappears.
        run = _Replay(seed)  # Give the real controller a fresh neutral baseline.
        run.send(_OPEN, 26)  # Inclusive samples from 0 to 1.25 s cover arming and the reference interval.
        if run.study.cue == cue:  # Never direct a response before its cue appears.
            return run  # The next tick is the first possible response.
    raise AssertionError(f"No first cue for {cue}")  # Report an unbalanced or delayed schedule.


class TestGestureStudy(unittest.TestCase):
    """Check scoring, timing and privacy at the boundary between recognition and display."""

    def test_missing_or_invalid_original_cannot_be_scored_as_a_prevented_turn(self) -> None:
        quiet = SimpleNamespace(state="idle", neutral_ready=True, target=None, velocity=(0, 0, 0))  # Ready.
        diagnostic = {"valid": True, "gesture": "neutral", "blocker": "none"}  # Good primary evidence.
        for original in (  # Check the comparison independently of the valid displayed preview.
            None,  # A missing controller is different from an observed idle response.
            SimpleNamespace(state="unavailable"),  # Do not pool a tracking interruption.
            SimpleNamespace(state="fault"),  # An unobserved failure could otherwise improve the comparison.
            SimpleNamespace(state="preview", velocity=(0.1, 0, 0)),  # Both controls must be motionless.
        ):
            with self.subTest(original=original):
                study = EyeStudy(0.25, 0.25, compare_original=True)  # Require a paired result.
                study.observe(quiet, diagnostic, 0.1, 1, True, original=original)  # One bad observation suffices.
                study.observe(quiet, diagnostic, 0.2, 2, True, original=quiet)  # Recovery needs a new run.
                self.assertEqual(study.phase, "interrupted")  # Never display a misleading zero-error score.
                self.assertEqual(study.status()["reason"], "original_preview")  # Explain why it stopped.
                self.assertEqual(study.status()["results"], [])  # Do not fabricate either command.

    def test_original_on_split_update_cannot_move_the_visible_schedule(self) -> None:
        study = EyeStudy(0.25, 0.25, seed=3, compare_original=True)  # The displayed preview remains idle.
        ready = SimpleNamespace(state="idle", neutral_ready=True, target=None, velocity=(0, 0, 0))  # Relaxed.
        turning = SimpleNamespace(state="preview", target="turn_right", velocity=(0, 0, 0))  # Comparison only.
        diagnostic = {"valid": True, "gesture": "neutral", "blocker": "none"}  # Stable displayed rest.
        for tick in range(101):  # Exactly 1 s of reference, 2.5 s of prompt and 1.5 s of release at 20 Hz.
            study.observe(ready, diagnostic, tick / 20, tick, True, original=ready)  # Complete eye packets.
            if tick == 15:  # A command on a delayed mouth refresh occurs in the original baseline.
                study.observe(ready, diagnostic, 0.76, tick, False, original=turning)  # Reuse this eye counter.
        row = study.status()["results"][0]  # Only the displayed preview determines cue and release boundaries.
        self.assertEqual(row["original_first"], "turn_right")  # A single off-clock turn is still real.
        self.assertEqual(row["original_unexpected"], "turn_right")  # A premature response is always an error.
        self.assertIsNone(row["first"])  # The comparison never changes the primary response.
        self.assertIsNone(row["unexpected"])  # The panel's score stays independent.
        self.assertEqual((row["baseline_samples"], row["baseline_ray_missing"]), (21, 0))  # No duplicated ray.
        self.assertEqual((row["samples"], row["original_longest_ms"]), (50, 0))  # Unchanged prompt duration.

    def test_split_confirmation_records_onset_without_extra_eye_sample(self) -> None:
        for cue, verdict, onset in (("squint", "brief", 450), ("rest", "unexpected", None)):  # Same signal.
            run = _prompt(cue)  # The cue may change scoring but cannot change recognition.
            run.send(_SQUINT, 7)  # Begin confirmation at +50 ms with a full face.
            run.send(eye_frame(LidTightenerL=0.45, LidTightenerR=0.45))  # Eyes reach 350 ms at +400 ms.
            run.send(frame(), ray=False)  # Complete the face at +450 ms with no new lid pair.
            row = run.row()  # Relax immediately so only the split completion can have published Forward.
            # Both prompts saw Forward, but only the requested direction earns an onset.
            self.assertEqual((row["first"], row["onset_ms"], row["verdict"]), ("forward", onset, verdict))
            self.assertEqual((row["longest_ms"], row["samples"], row["ray_missing"]), (0, 49, 0))  # No extra vote.

    def test_split_confirmation_needs_eye_evidence_through_the_deadline(self) -> None:
        for cue, verdict in (("squint", "missed"), ("rest", "rest_disturbed")):  # Tight lids still disturb rest.
            run = _prompt(cue)
            run.send(_SQUINT, 6)  # First observation at +50 ms, sixth at +300 ms.
            run.send(eye_frame(LidTightenerL=0.45, LidTightenerR=0.45))  # Only 300 ms between eye endpoints.
            run.send(frame(), ray=False)  # The mouth arrives at +400 ms. It cannot supply the missing 50 ms.
            row = run.row()
            self.assertEqual((row["first"], row["onset_ms"], row["verdict"]), (None, None, verdict))
            self.assertEqual((row["samples"], row["ray_missing"]), (49, 0))  # Still no extra eye vote.

    def test_distinct_blinks_even_before_lid_tension_fully_relaxes(self) -> None:
        run = _prompt("blink")  # The wearer is asked to blink exactly once.
        run.send(_BLINK, 2)  # One 100 ms closure.
        run.send(_PARTIAL, 2)  # Fully open eyes with residual lid tightening separate the two closures.
        run.send(eye_frame(EyesClosedL=0.90, EyesClosedR=0.90, LidTightenerL=0.70, LidTightenerR=0.70))  # Blink two.
        run.send(frame())  # The delayed face completes without another distinct lid pair.
        row = run.row()  # Silence cannot hide the extra blink.
        self.assertEqual((row["verdict"], row["samples"]), ("blink_unverified", 49))  # Count the split once.

    def test_blink_and_rest_require_distinct_evidence(self) -> None:
        for cue, packet, ticks, verdict in (
            ("blink", _OPEN, 1, "blink_unverified"),  # Never closed.
            ("blink", _BLINK, 12, "matched"),  # Exactly 600 ms until fresh neutral.
            ("blink", _BLINK, 13, "blink_unverified"),  # Prolonged closure.
            ("rest", _PARTIAL, 1, "rest_disturbed"),  # No action but no quiet rest either.
        ):
            run = _prompt(cue)  # Start a separate negative control.
            run.send(packet, ticks)  # Change only the requested portion of the prompt window.
            self.assertEqual(run.row()["verdict"], verdict, (cue, ticks))  # Include boundaries in failures.

    def test_wrong_turn_survives_later_correct_sustained_preview(self) -> None:
        run = _prompt("squint")  # Forward is the only requested action.
        run.send(_RIGHT, 10)  # Confirm the wrong turn.
        run.send(_OPEN, 12)  # Give the recognizer ample time to rearm.
        run.send(_SQUINT, 25)  # Follow with a genuine, sustained correct response.
        row = run.row()  # Both pieces of evidence must survive.
        # The original turn still determines both the confusion count and the verdict.
        self.assertEqual((row["first"], row["unexpected"], row["verdict"]), ("turn_right", "turn_right", "unexpected"))
        self.assertGreater(row["longest_ms"], 250)  # Recovery would otherwise qualify.

    def test_hold_and_release_boundaries(self) -> None:
        for ticks, verdict, held in (
            (7, "missed", 0),  # A pending target alone earns no preview.
            (12, "brief", 200),  # Five observations span only four intervals.
            (13, "matched", 250),  # Exactly the required hold.
            (74, "matched", 2100),  # A continuing hold leaves precisely 250 ms of quiet release.
            (75, "release", 2100),  # One more held tick leaves too little quiet time.
        ):
            run = _prompt("squint")  # Confirmation first publishes at tick eight.
            run.send(_SQUINT, ticks)  # The release window starts after tick fifty.
            row = run.row()  # Never add post-cue time to a hold.
            self.assertEqual((row["verdict"], row["longest_ms"]), (verdict, held), ticks)  # Exact boundaries.

    def test_new_activation_after_release_label_is_unexpected(self) -> None:
        run = _prompt("squint")  # Start with an otherwise successful prompt.
        run.send(_SQUINT, 20)  # Sustain Forward through the minimum hold.
        run.send(_OPEN, 30)  # End the first activation before RELAX NOW.
        run.send(_SQUINT, 12)  # Restart the same action after its window.
        row = run.row()  # A subsequent quiet release cannot erase the late start.
        # Report the extra action independently of the final neutral interval.
        self.assertEqual((row["verdict"], row["unexpected"], row["released"]), ("unexpected", "forward", True))

    def test_fresh_ray_pair_drops_abandoned_baseline_and_cached_poll(self) -> None:
        run = _Replay()  # Begin with unavailable gaze but healthy eyes.
        run.send(_OPEN, 18, ray=False)  # A partial relaxed reference.
        run.send(_PARTIAL)  # Silent lid tension resets the reference clock and both counters.
        run.send(_OPEN, 8, ray=False)  # Eight missing rays in the new baseline.
        run.send(_OPEN, 13)  # Complete exactly one second on 21 fresh samples.
        run.send(None, ray=False)  # Cached prompt tick contributes to neither ray count.
        run.send(_OPEN, 20, ray=False)  # Twenty missing rays among 49 distinct prompt packets.
        row = run.row()  # Remaining samples have valid rays.
        self.assertEqual((row["baseline_samples"], row["baseline_ray_missing"]), (21, 8))  # Discard the fragment.
        self.assertEqual((row["samples"], row["ray_missing"], row["ray_delta_pp"]), (49, 20, 2.7))  # Signed pp.

    def test_cached_polls_never_bridge_packet_gap_or_revive_interrupted_trial(self) -> None:
        run = _prompt("rest")  # Quiet controls are particularly susceptible to a frozen packet.
        run.send(None, 4)  # Four cached polls, then a fresh sample at the permitted 250 ms limit.
        run.send()  # The boundary is inclusive.
        self.assertEqual(run.study.phase, "prompt")  # The valid gap must not end the exercise.
        run.send(None, 5)  # Still valid at the last cached poll.
        run.send()  # A valid packet after 300 ms cannot fill the gap retroactively.
        run.study.interrupt("disarmed")  # The first failure must survive a second interruption.
        run.send(_OPEN, 90)  # Enough time for a full prompt and release had collection continued.
        status = run.study.status()  # No partial row may escape.
        # A disarm after signal loss must preserve the specific initial failure.
        self.assertEqual((status["phase"], status["reason"], status["results"]), ("interrupted", "packet_gap", []))
        self.assertTrue(_prompt("rest").row()["matched"])  # A new activation can start cleanly.

    def test_stale_input_and_failure_to_relax_end_without_a_score(self) -> None:
        run = _prompt("blink")  # Begin with valid tracking and an established reference.
        run.send(None, 6)  # 300 ms without input expires both the eye and face snapshots.
        self.assertEqual(run.study.status()["reason"], "input")  # A stale packet cannot verify a blink.
        self.assertEqual(run.study.status()["results"], [])  # Keep incomplete prompts out of the report.
        run = _Replay()  # Exercise the other failure mode with continuously fresh input.
        run.send(_PARTIAL, 161)  # Eight seconds elapse without a single fully relaxed observation.
        self.assertEqual(run.study.status()["reason"], "neutral_timeout")  # Never assume the baseline is ready.
        self.assertEqual(run.study.status()["results"], [])  # No prompt was shown.

    def test_complete_schedule_is_balanced_bounded_and_excludes_personal_fields(self) -> None:
        run = _Replay()  # Follow only visible prompts, including both wink directions.
        # Keep the expected prompt set independent of the production schedule.
        packets = {"wink_left": _LEFT, "wink_right": _RIGHT, "squint": _SQUINT, "rest": _OPEN, "blink": _BLINK}
        for _ in range(1100):  # Leave room for ten neutral, prompt and release windows.
            cue = run.study.cue  # Read the previous display update before selecting the next packet.
            if cue == "score_10":  # All ten must match without a false activation.
                break
            if cue == "blink":  # Produce exactly one short bilateral closure.
                run.send(_BLINK, 2)  # Close for 100 ms.
                run.send(_OPEN, 48)  # Remain relaxed until the end of this prompt.
            else:
                run.send(packets.get(cue, _OPEN))  # Keep active gestures through the displayed hold.
        status = run.study.status()  # The study owns no external report or sensor history.
        # A clean run should publish ten matches before the summary pages rotate.
        self.assertEqual((status["phase"], status["matched"], status["unexpected"]), ("complete", 10, 0))
        self.assertEqual(set(status), {"phase", "cue", "reason", "matched", "unexpected", "results"})  # Allowlist.
        order = [row["prompt"] for row in status["results"]]  # Check the public, completed sequence only.
        self.assertCountEqual(order[:5], packets.keys())  # Every cue once in the first block.
        self.assertCountEqual(order[5:], packets.keys())  # Every cue once again, no additional rows.
        self.assertNotEqual(order[4], order[5])  # No adjacent repeats across blocks.
        keys = (  # No raw weights, gaze geometry, profile paths or absolute time.
            "prompt expected first unexpected withheld verdict matched onset_ms longest_ms released gate "
            "baseline_samples baseline_ray_missing samples ray_missing ray_delta_pp"
        )
        for row in status["results"]:  # Require the same allowlist on movement and control trials.
            self.assertEqual(set(row), set(keys.split()))  # Reject newly exposed fields.
            # No approved key should hide a nested sensor record.
            self.assertTrue(all(value is None or isinstance(value, (str, int, float)) for value in row.values()))
        status["results"][0].clear()  # Tamper with the returned copy.
        run.send(_OPEN, 41)  # Rotate the final display with fresh inputs for just over two seconds.
        self.assertEqual(run.study.cue, "wrong_0")  # Second summary reports unexpected actions.
        self.assertEqual([row["prompt"] for row in run.study.status()["results"]], order)  # Still ten intact rows.


if __name__ == "__main__":  # Permit a single direct offline run.
    unittest.main()  # Propagate failing verdicts to the caller.
