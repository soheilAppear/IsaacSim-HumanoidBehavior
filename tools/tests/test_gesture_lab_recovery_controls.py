# SPDX-License-Identifier: Apache-2.0

"""Exercise advisory eye recovery against the real preview and controlled packet clocks."""

from __future__ import annotations  # Keep annotations independent of test discovery order.

import sys  # Temporarily expose this checkout's tools package.
import unittest  # Run offline without Kit, an eye device or a UDP receiver.
from pathlib import Path  # Resolve the runner independently of the working directory.
from types import SimpleNamespace  # Isolate clock boundaries from recognition thresholds.
from unittest.mock import patch  # Restore the import path before other suites run.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):  # Prefer local tools.
    from gesture_lab.engine import STARTER, PreviewStream, WinkGuard  # Independent first-pass comparison.
    from gesture_lab.recovery import RecoveryTrial, replay_recovery  # Exercise streaming and batch scoring.
    from gesture_lab.retry_traces import retry_trials  # Pure synthetic observations and known instructions.
    from gesture_lab.runtime.eye_retry import EyeRetryCoach  # Use the same observer as the anchored preview.


class TestGestureRecovery(unittest.TestCase):
    """Check end-to-end behavior on one continuous controller per trial."""

    @classmethod  # Share immutable test inputs across scoring and timing checks.
    def setUpClass(cls) -> None:
        cls.cases = {name: (cue, fs) for name, cue, fs in retry_trials(42, 1, 20)}  # Exact 50 ms test ticks.
        cls.rows = {k: replay_recovery(k, cue, fs) for k, (cue, fs) in cls.cases.items()}  # Score once per case.

    def test_all_scripted_outcomes(self) -> None:
        groups = {  # Every scenario has a single intended verdict, including quiet and unsafe controls.
            "recovered": (
                "retry_squint",  # The second bilateral effort becomes Forward.
                "retry_right_wink",  # A clear closure resolves the matched first signal.
                "duplicate_neutral",  # Cached packets leave sufficient fresh neutral afterward.
                "left_spike_squint",  # The same dispute is possible on the left.
                "dropped_wink_squint",  # Release both lids after an aborted candidate.
                "blocked_left_wink",  # Reopen the right eye before turning left.
                "blocked_right_wink",  # Reopen the left eye before turning right.
            ),
            "unchanged": ("clean_squint", "clean_right_wink", "sustained_spike_wink", "blink", "rest"),
            "wrong_retry": ("wrong_direction", "late_wrong_turn"),  # Audit the entire second effort.
            "no_retry": ("no_retry", "weak_retry", "late_retry"),  # Insufficient or untimely confirmation.
            "no_release": ("no_neutral",),  # Held through the first deadline.
            "early_retry": ("short_neutral",),  # New effort before neutral completed.
            "repeat_conflict": ("repeated_ambiguity",),  # One invitation cannot turn into a third attempt.
            "interrupted": ("lost_neutral",),  # Coverage fails during recovery.
            "unsafe_first": ("sustained_spike_squint",),  # A supported but unintended first turn passes.
        }
        expected = {name: result for result, cases in groups.items() for name in cases}  # Reject missing scenarios.
        self.assertEqual({k: r["result"] for k, r in self.rows.items()}, expected)  # Compare all 22 verdicts.
        for name in groups["recovered"]:  # A repair requires a correct new action after a silent first effort.
            row = self.rows[name]  # Inspect derived events without inspecting raw weights.
            self.assertEqual((row["guarded"], row["retry_action"]), ("none", row["expected"]))  # A new hit.
            self.assertTrue(row["request_ms"] < row["ready_ms"] < row["retry_ms"])  # Strict event order.
            self.assertTrue(row["armed"] and row["coverage_ok"] and row["same_input_correct"])  # No gaps.
        self.assertEqual(self.rows["blocked_left_wink"]["reason"], "right_eye")  # Contralateral limit.
        self.assertEqual(self.rows["blocked_right_wink"]["reason"], "left_eye")  # Opposite limit is separate.
        self.assertEqual(self.rows["dropped_wink_squint"]["reason"], "release_lids")  # Aborted wink.
        self.assertEqual(self.rows["late_wrong_turn"]["retry_action"], "forward")  # Later turn overrides hit.
        self.assertTrue(self.rows["late_retry"]["same_input_correct"])  # Timely recovery is a stricter test.
        self.assertIsNone(self.rows["late_retry"]["retry_ms"])  # Expiry forbids accepting a late response.

    def test_identical_sustained_signals_turn_under_both_labels(self) -> None:
        squint = self.rows["sustained_spike_squint"]  # Forward was requested despite sustained closure.
        wink = self.rows["sustained_spike_wink"]  # An identical right turn was requested deliberately.
        for row in (squint, wink):  # The observer cannot infer intent from identical measurements.
            self.assertEqual((row["baseline"], row["guarded"]), ("turn_right", "turn_right"))  # Same outputs.
        self.assertEqual((squint["result"], wink["result"]), ("unsafe_first", "unchanged"))  # Different costs.
        self.assertFalse(squint["same_input_correct"])  # A wrong turn remains an error.
        self.assertTrue(wink["same_input_correct"])  # The intended wink was already correct.

    def test_weakening_turn_is_observed_after_activation_and_clears_on_release(self) -> None:
        squint = self.rows["sustained_spike_squint"]  # Same first signal as a correct right wink.
        wink = self.rows["sustained_spike_wink"]  # Only the scored instruction differs.
        self.assertEqual(squint["check_turn_ms"], wink["check_turn_ms"])  # No inference of intent.
        self.assertEqual((squint["baseline_wrong"], wink["baseline_wrong"]), (True, False))  # Preserve both.
        trial = RecoveryTrial()  # Keep the preview and its packet history across the entire signal.
        started = warned = None  # Measure the first eligible status of each kind.
        for frame in self.cases["sustained_spike_squint"][1]:
            status = trial.observe(frame)  # Observe the whole hold, including a fresh neutral release.
            row = trial.rows[-1]  # Inspect the actual controller's command.
            if row["baseline"] and started is None:
                started = row["t"]  # The original right turn passed the guard before any alert.
            if status["hint"] == "retry_check_turn":
                self.assertEqual(row["action"], "turn_right")  # The alert never suppresses the turn.
                self.assertFalse(row["requested"])  # A warning is separate from a repeat invitation.
                if warned is None:
                    warned = row["t"]  # Do not move the first alert as the command continues.
        self.assertAlmostEqual(warned - started, 0.20)  # A supported onset gives way to 200 ms of weak closure.
        self.assertIsNone(status["hint"])  # Release must clear the alert entirely.
        self.assertIsNone(self.rows["clean_right_wink"]["check_turn_ms"])  # An ordinary wink needs no warning.

    def test_miss_without_request_keeps_a_fresh_gate(self) -> None:
        cue, source = self.cases["clean_squint"]  # Start with valid neutral coverage and no wink conflict.
        frames = []  # Replace just one lid's evidence during the intended effort.
        for frame in source:
            weights = dict(frame["weights"])  # Preserve the shared reference trial.
            if weights["LidTightenerL"] > 0.30:  # Keep neutral samples untouched.
                weights["LidTightenerR"] = 0.19  # Deliberately miss only the right activation marker.
            frames.append(dict(frame, weights=weights))  # Use the same distinct packet clocks.
        row = replay_recovery("weak_first", cue, frames)  # Observe without any retry invitation.
        self.assertEqual((row["result"], row["request_ms"]), ("miss", None))  # Never call a miss unchanged.
        self.assertEqual(row["first_blocker"], "right_squint_strength")  # Keep the observed side visible.

    def test_labels_enter_only_at_scoring_and_origin_is_relative(self) -> None:
        trial = RecoveryTrial()  # No case or cue is supplied to the observer.
        for frame in self.cases["retry_squint"][1]:  # Shift every timestamp equally to mimic a live origin.
            trial.observe({**frame, "t": frame["t"] + 5})  # Keep the original samples and clock intervals.
        hit = trial.score("retry_squint", "squint", origin=5)  # Restore the same cue-relative timestamps.
        self.assertEqual(hit, self.rows["retry_squint"])  # Streaming and replay expose identical events.
        other = trial.score("another_label", "right_wink", origin=5)  # Reinterpret the identical observations.
        self.assertEqual(other["result"], "wrong_retry")  # The direction was observed before assigning intent.
        for field in ("baseline", "guarded", "reason", "request_ms", "ready_ms", "retry_ms", "retry_action"):
            self.assertEqual(hit[field], other[field], field)  # No label leaks into recognition or coaching.

    def test_shared_guard_observes_the_same_actions(self) -> None:
        for name, (_, frames) in self.cases.items():  # Include tracking loss and partial neutral periods.
            trial = RecoveryTrial()  # Advisory path under test.
            stream, guard = PreviewStream(STARTER), WinkGuard(STARTER.neutral_s)  # Reference preview path.
            for frame in frames:  # Compare every poll, including late turns after a successful retry.
                command, diagnostic, now, _, fresh = stream.step(frame)  # Feed the exact same measurements.
                muted = guard.observe(command, diagnostic, now, fresh)  # No coach in this branch.
                raw = command.target if command.state == "preview" else None  # Ignore pending candidates.
                trial.observe(frame)  # The observer may suppress only the alternative view.
                row = trial.rows[-1]  # Compare the two visible actions, including explicit silence.
                self.assertEqual((row["baseline"], row["action"]), (raw, None if muted else raw), name)

    def test_empty_stale_restart_and_missing_end_cannot_earn_credit(self) -> None:
        empty = replay_recovery("empty", "rest", [])  # No data is never proof of successful inhibition.
        self.assertEqual((empty["result"], empty["coverage_ok"]), ("invalid", False))  # Never credit silence.
        cue, source = self.cases["retry_squint"]  # Start from an otherwise successful trial.
        for change in ({"age_s": 0.26}, {"sequence": 1}, {"valid": False}, {"tail_gap": True}):
            frames = list(source)  # Change just one record without modifying shared fixtures.
            index = -1 if "tail_gap" in change else next(i for i, f in enumerate(frames) if f["t"] == 0.60)
            frames[index] = {**frames[index], **change}  # Break coverage after the original invitation.
            row = replay_recovery("loss", cue, frames)  # A later visible success cannot erase the gap.
            self.assertEqual((row["result"], row["coverage_ok"]), ("interrupted", False), change)

    def test_invalid_phase_order_and_clock_are_rejected(self) -> None:
        cue, source = self.cases["retry_squint"]  # Retain all otherwise valid evidence.
        for change in ({"phase": "prompt"}, {"t": 2.15}):  # Regression into prompt or repeated timestamp.
            frames = [{**f, **change} if f["t"] == 2.20 else f for f in source]  # Inside the retry window.
            with self.assertRaises(ValueError):  # Validate phases before merging the two efforts for scoring.
                replay_recovery("malformed", cue, frames)  # Never repair evidence by reordering it.

    def test_partial_non_neutral_packet_restarts_relaxation(self) -> None:
        cue, source = self.cases["retry_squint"]  # Relaxation ordinarily spans 1.10 to 1.35 s.
        frames = list(source)  # Preserve the clean comparison run.
        i = next(i for i, f in enumerate(frames) if f["t"] == 1.25)  # Interrupt the middle of neutral.
        weights = dict(EyesClosedL=0.08, EyesClosedR=0.12, LidTightenerL=0.45, LidTightenerR=0.44)  # Tight lids.
        frames[i] = {**frames[i], "weights": weights, "sequence": frames[i - 1]["sequence"]}  # Partial update.
        row = replay_recovery("partial", cue, frames)  # First new complete neutral sample is at 1.30 s.
        self.assertEqual((row["result"], row["ready_ms"]), ("recovered", 1550.0))  # Wait a full 250 ms.

    def test_pending_pre_cue_conflict_cannot_become_a_new_request(self) -> None:
        cue, source = self.cases["retry_squint"]  # Move the cue into the brief relaxation after the veto.
        frames = []  # Preserve every packet on the shifted clock.
        for frame in source:  # The last arm packet is relaxed, but the coach is still waiting for neutral.
            phase = "arm" if frame["t"] < 1.20 else frame["phase"]  # Dispute occurred entirely before NOW.
            frames.append({**frame, "phase": phase, "t": frame["t"] - 1.20})  # Keep original intervals.
        row = replay_recovery("pre_cue", cue, frames)  # An existing hint cannot create a new invitation.
        self.assertEqual((row["result"], row["armed"]), ("unarmed", False))  # Require idle before the cue.
        self.assertIsNone(row["request_ms"])  # Do not count a spurious zero-latency request.
        self.assertIsNone(row["retry_ms"])  # A later clean effort cannot become a recovery.

    def test_ramped_early_effort_cannot_turn_a_third_attempt_into_recovery(self) -> None:
        cue, source = self.cases["retry_squint"]  # First neutral packet after the dispute arrives at 1.10 s.
        i = next(i for i, f in enumerate(source) if f["t"] == 1.20)  # Interrupt after only 100 ms of rest.
        for partial in (False, True):  # Start the effort with a weak right lid or a partial packet.
            frames = source[:i]  # Preserve the initial disputed turn and brief relaxation.
            sequence = source[i]["sequence"] - int(partial)  # A partial first poll keeps the previous counter.
            for tick in range(10):  # Sustain this early effort for half a second, enough to confirm Forward.
                right = 0.19 if tick == 0 and not partial else 0.50  # Begin below threshold only on the ramp.
                weights = dict(EyesClosedL=0.1, EyesClosedR=0.1, LidTightenerL=0.5, LidTightenerR=right)
                frames.append(dict(source[i], t=1.20 + tick / 20, sequence=sequence + tick, weights=weights))
            for f in source[i:]:  # Retain the full neutral interval and final correct effort.
                frames.append(dict(f, t=f["t"] + 0.50, sequence=f["sequence"] + 10 - int(partial)))
            row = replay_recovery("premature", cue, frames)  # The third effort cannot earn credit.
            self.assertEqual(row["result"], "early_retry", partial)  # Both interruptions count.

    def test_last_clear_requires_a_complete_release_packet(self) -> None:
        cue, source = self.cases["retry_squint"]  # Start with an otherwise correct second effort.
        frames = list(source)  # Replace the release evidence independently of other tests.
        for i, frame in enumerate(frames[:-1]):  # Keep every complete release packet active.
            if frame["phase"] == "release":  # Carry Forward to the final poll.
                frames[i] = dict(frame, weights=frames[i - 1]["weights"])  # The last fresh packet still holds.
        frames[-1] = dict(frames[-1], sequence=frames[-2]["sequence"])  # A partial neutral update clears it.
        row = replay_recovery("partial_release", cue, frames)  # No complete observation confirms that release.
        self.assertEqual(row["result"], "interrupted")  # A single partial clearance cannot earn recovery.

    def test_retry_window_does_not_supply_missing_original_prompt_coverage(self) -> None:
        cue, source = self.cases["clean_squint"]  # Keep an uninterrupted signal with a valid response.
        frames = [dict(f, phase="retry") if f["phase"] == "prompt" else f for f in source]  # Omit first cue.
        row = replay_recovery("absent_prompt", cue, frames)  # Check original windows before merging attempts.
        self.assertEqual((row["coverage_ok"], row["result"]), (False, "invalid"))  # No original cue evidence.


def _tick(
    coach: EyeRetryCoach,  # Keep one observer across successive test observations.
    now: float,  # Measured time in seconds.
    sequence: int,  # Eye counter, possibly repeated.
    *,
    gesture: str = "neutral",  # Use a relaxed face unless testing a gesture.
    blocker: str = "none",  # Override with a specific observed limitation.
    action: str | None = None,  # An optional confirmed preview action.
    **changes: object,  # Inject faults without replacing the observer.
) -> dict:
    """Supply only the read-only command and diagnostic fields used by the coach."""
    state = "preview" if action else "idle"  # Use a confirmed Forward to avoid manufacturing wink evidence.
    command = SimpleNamespace(state=state, velocity=(0.0, 0.0, 0.0), target=action, neutral_ready=True)  # Preview.
    diagnostic = dict(valid=True, gesture=gesture, blocker=blocker)  # A valid fresh observation by default.
    for name, value in changes.items():  # Introduce one deliberately invalid field for fail-closed checks.
        if name == "valid":  # Tracking confidence belongs to the diagnostic path.
            diagnostic[name] = value
        else:
            setattr(command, name, value)  # The command carries controller state and requested velocity.
    return coach.observe(command, diagnostic, now, sequence)  # No trial label or phase is passed.


class TestEyeRetryCoach(unittest.TestCase):
    """Check exact deadlines separately from the sampled gesture thresholds."""

    def _arm(self) -> None:
        self.coach = EyeRetryCoach()  # A new observer must first see genuine neutral.
        _tick(self.coach, 0, 1)  # Begin arming.
        _tick(self.coach, 0.25, 2)  # The exact neutral boundary is eligible.

    def _request(self) -> None:
        self._arm()  # Never reuse a prior cancellation or expired deadline.
        _tick(self.coach, 0.30, 3, gesture="ambiguous", blocker="left_eye")  # Start persistent conflict.
        row = _tick(self.coach, 0.50, 4, gesture="ambiguous", blocker="left_eye")  # Exactly 200 ms.
        self.assertEqual((row["state"], row["hint"]), ("relax", "retry_relax"))  # One invitation.

    def test_contradictory_partial_evidence_and_duplicate_neutral(self) -> None:
        self._arm()  # Start with two distinct relaxed observations.
        _tick(self.coach, 0.30, 3, gesture="ambiguous", blocker="left_eye")  # Start a short blocker.
        _tick(self.coach, 0.40, 3)  # Incomplete neutral interrupts the conflict but cannot arm.
        row = _tick(self.coach, 0.50, 4, gesture="ambiguous", blocker="left_eye")  # New blocker interval.
        self.assertEqual(row["state"], "idle")  # Do not count two fragments as one sustained difficulty.
        _tick(self.coach, 0.70, 5, gesture="ambiguous", blocker="left_eye")  # Now invite a retry.
        _tick(self.coach, 0.75, 6)  # Begin a fresh neutral interval.
        _tick(self.coach, 0.90, 7)  # Another distinct observation before completion.
        self.assertEqual(_tick(self.coach, 1.00, 7)["state"], "relax")  # Cached neutral cannot finish.
        self.assertEqual(_tick(self.coach, 1.05, 8)["state"], "retry")  # A new complete sample can.

    def test_interruptions_cancel_without_suggesting_an_action(self) -> None:
        invalid = (  # Each event occurs after a real invitation.
            (0.55, 5, {"valid": False}),  # Tracking is unreliable.
            (0.55, 5, {"state": "fault"}),  # Controller failure.
            (0.55, 5, {"state": "unavailable"}),  # Preview disabled.
            (0.55, 5, {"velocity": (0.1, 0.0, 0.0)}),  # A physical command cannot solicit advice.
            (0.55, 1, {}),  # Counter restart.
            (0.55, True, {}),  # A boolean is not a packet number.
            (0.55, -1, {}),  # Negative counter.
            (float("nan"), 5, {}),  # Invalid clock reading.
            (0.45, 5, {}),  # Clock went backward.
            (0.76, 4, {}),  # No new packet within the allowed gap.
        )
        for now, sequence, changes in invalid:  # Isolate each interruption with a newly armed observer.
            self._request()  # Begin at 0.50 s with sequence 4.
            row = _tick(self.coach, now, sequence, **changes)  # Break exactly one admission condition.
            self.assertEqual((row["state"], row["stop"], row["action"]), ("cancelled", "interrupted", None))

    def _release(self, end: float) -> dict:
        self._request()  # Release deadline falls at 3.00 s.
        for seq in range(5, 13):  # The first unresolved effort continues to 2.50 s.
            _tick(self.coach, 0.50 + (seq - 4) * 0.25, seq, gesture="ambiguous")  # No coverage gaps.
        _tick(self.coach, 2.75, 13)  # First relaxed observation.
        _tick(self.coach, 2.90, 14)  # Keep the late case fresh enough to isolate deadline behavior.
        return _tick(self.coach, end, 15)  # Attempt to finish neutral at the requested boundary.

    def test_exact_deadlines_include_the_boundary(self) -> None:
        self.assertEqual(self._release(3.00)["state"], "retry")  # Ready at the last eligible tick.
        for seq in range(16, 23):  # Advance to 4.75 s while remaining fresh.
            _tick(self.coach, 3.00 + (seq - 15) * 0.25, seq)  # No intervening gesture.
        row = _tick(self.coach, 5.00, 23, gesture="squint", action="forward")  # Exactly two seconds later.
        self.assertEqual((row["state"], row["action"]), ("accepted", "forward"))  # Count confirmed action.

    def test_late_release_or_confirmation_is_not_accepted(self) -> None:
        self.assertEqual(self._release(3.01)["stop"], "no_release")  # Miss the first deadline by 10 ms.
        self._release(3.00)  # Open a valid two-second window.
        for seq in range(16, 25):  # Fresh through 4.80 s.
            _tick(self.coach, 3.00 + (seq - 15) * 0.20, seq)  # No stale-data fallback.
        row = _tick(self.coach, 5.01, 25, gesture="squint", action="forward")  # Confirm 10 ms too late.
        self.assertEqual((row["state"], row["stop"], row["action"]), ("expired", "no_retry", None))
