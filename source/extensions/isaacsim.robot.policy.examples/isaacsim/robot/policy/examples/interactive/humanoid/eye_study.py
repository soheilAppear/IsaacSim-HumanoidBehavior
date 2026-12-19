# SPDX-License-Identifier: Apache-2.0

"""Score guided G1 eye checks after recognition, without writing data or issuing commands."""

from __future__ import annotations

import math  # Refuse to measure a hold across an invalid clock.
import random  # Shuffle locally without changing the scene or policy's random state.
from collections import Counter  # Keep counts of categorical recognition gates, never the underlying signals.

from .eye_follow_up import select_follow_up  # The plan uses completed outcomes only, never live weights.

_EXPECTED = {  # The controller never receives this answer key.
    "squint": "forward",  # Only a confirmed Forward preview counts.
    "wink_left": "turn_left",  # The robot turns toward the closed eye.
    "wink_right": "turn_right",  # Test each direction independently.
    "blink": None,  # A blink must be observed without triggering an action.
    "rest": None,  # Quiet eyes provide a separate negative control.
}
_EPS = 1e-9  # Include intervals exactly on a boundary despite monotonic clock subtraction.


class _Trial:
    """Retain bounded evidence for one cue and its adjacent neutral reference."""

    def __init__(self, prompt: str) -> None:
        self.prompt = prompt  # Expose this instruction only when baseline collection finishes.
        self.expected = _EXPECTED[prompt]  # Check the published command, never the raw expression alone.
        self.baseline_samples = self.baseline_missing = 0  # Count only the final continuous relaxed interval.
        self.samples = self.missing = 0  # Pair ray availability with distinct eye packets during the prompt.
        self.first = self.unexpected = None  # Keep an incorrect action even if a correct one follows.
        self.withheld = None  # Keep the first rejected turn separate from any actual activation.
        self.onset_ms = None  # Measure latency to the first correct preview from the cue's appearance.
        self.hold_start = None  # A break in preview ends a continuous hold.
        self.longest_s = 0.0  # Brief correct flickers must not pass a sustained command check.
        self.gates = Counter()  # The dominant blocker helps explain a miss.
        self.blinks = 0  # Count separate episodes of bilateral closure.
        self._was_blink = False  # A reopened eye with residual lid tension can separate two closures.
        self.blink_start = None  # A prolonged closure does not demonstrate a brief blink.
        self.reopened = False  # Require a fresh return to neutral during the blink prompt.
        self.rest_quiet = True  # A failed expression is evidence against a relaxed reference.
        self.last_action = None  # A continued hold during release differs from a new activation.

    def observe_action(self, phase: str, action: str | None, elapsed: float) -> None:
        """Preserve actual preview errors even on a full-face poll with an unchanged eye counter."""
        if action is not None:  # Confirming targets and paused actions do not enter this method as commands.
            self.first = self.first or action  # Preserve the first action for a confusion table.
            new_release = phase == "release" and action != self.last_action  # No new command after RELAX NOW.
            if phase == "relax" or action != self.expected or new_release:  # Include premature starts.
                self.unexpected = self.unexpected or action  # Recovery cannot erase the initial error.
            elif phase == "prompt" and self.onset_ms is None:  # A delayed mouth packet may complete a preview.
                self.onset_ms = round(1000 * elapsed)  # Record the actual first response, even before fresh eyes.
        if action != self.expected:  # A single missing or conflicting command interrupts the hold.
            self.hold_start = None  # Never join two short holds into one long success.
        self.last_action = action  # Use the immediately preceding tick for release checks.

    def observe_hold(self, elapsed: float) -> None:
        """Measure a continuous correct preview on fresh eyes for either decision stream."""
        if self.expected is not None and self.last_action == self.expected:  # Require a confirmed hold.
            if self.hold_start is None:  # Begin or restart the current uninterrupted run.
                self.hold_start = elapsed  # Do not backdate to the pending candidate.
            self.longest_s = max(self.longest_s, elapsed - self.hold_start)  # Retain the best continuous hold.

    def observe_prompt(self, diagnostic: dict, elapsed: float, ray: bool) -> None:
        """Advance cue evidence exactly once for each distinct, valid eye packet."""
        self.samples += 1  # Duplicated polling must not improve coverage.
        self.missing += int(not ray)  # Missing rays are informative even when facial control works.
        gesture = diagnostic["gesture"]  # Use the controller's own validated interpretation.
        gate = diagnostic["blocker"]  # Read the original gate before any optional coaching.
        if gate != "none":  # Preserve the most frequent reason for a delayed or absent confirmation.
            self.gates[gate] += 1  # One vote per eye sample.
        self.observe_hold(elapsed)  # Apply the same hold definition to the preview the participant saw.
        self.rest_quiet &= gesture == "neutral"  # Silent conflicts must not qualify as quiet rest.
        if gesture == "blink" and not self._was_blink:  # Detect a fresh closure after any distinct reopening.
            self.blink_start = elapsed  # Start the observed closure interval.
            self.blinks += 1  # Another episode after reopening counts separately.
        self._was_blink = gesture == "blink"  # Full relaxation is a separate requirement for blink recovery.
        if gesture == "neutral" and self.blink_start is not None:  # Require both eyes to reopen.
            self.reopened = elapsed - self.blink_start <= 0.60 + _EPS  # Ignore long closures.
            self.blink_start = None  # A subsequent blink needs its own observation.

    def _verdict(self, released: bool) -> str:
        """Use ordered failure reasons while retaining independent timing and direction evidence."""
        if self.unexpected:  # Include activation on a blink, at rest or after the cue.
            return "unexpected"  # Give a wrong action priority over a later miss.
        if self.expected and self.longest_s + _EPS < 0.25:  # Pending and momentary actions do not count.
            return "missed" if self.onset_ms is None else "brief"  # Separate no confirmation from a short hold.
        if self.prompt == "blink" and (self.blinks != 1 or not self.reopened):  # Silence alone proves little.
            return "blink_unverified"  # The requested one brief blink was not observed.
        if self.prompt == "rest" and not self.rest_quiet:  # Include attempted but blocked expressions.
            return "rest_disturbed"  # Ask for a fresh negative control.
        return "matched" if released else "release"  # A successful trial must also return to neutral.

    def result(self, released: bool) -> dict:
        """Return only categorical outcomes, relative timing and paired sample counts."""
        verdict = self._verdict(released)  # Commit a single result at the end of the release window.
        baseline = self.baseline_missing / self.baseline_samples  # Both windows require fresh samples.
        prompted = self.missing / self.samples  # An absent ray never changes the recognition verdict.
        return {
            "prompt": self.prompt,  # The instruction displayed in this trial.
            "expected": self.expected,  # Empty for negative controls.
            "first": self.first,  # First actual action across the trial.
            "unexpected": self.unexpected,  # First out-of-place command, including a late reactivation.
            "withheld": self.withheld,  # An intentionally blocked command is still a missed request.
            "verdict": verdict,  # One reason per trial for the summary.
            "matched": verdict == "matched",  # Simplify callers that only need totals.
            "onset_ms": self.onset_ms,  # Actual first requested preview, including a split packet completion.
            "longest_ms": round(self.longest_s * 1000),  # Keep the unrounded value for scoring.
            "released": released,  # Preserve release failures alongside other errors.
            "gate": self.gates.most_common(1)[0][0] if self.gates else None,  # Never return face measurements.
            "baseline_samples": self.baseline_samples,  # Denominator for the preceding relaxed interval.
            "baseline_ray_missing": self.baseline_missing,  # Number of missing rays at rest.
            "samples": self.samples,  # Denominator for the prompt.
            "ray_missing": self.missing,  # Count only ticks with distinct eye data.
            "ray_delta_pp": round(100 * (prompted - baseline), 1),  # Signed percentage points, not a causal claim.
        }


class EyeStudy:
    """Guide two balanced blocks with a fresh neutral reference before each instruction.

    The caller supplies only decisions already published in anchored preview.
    The tick changing the label belongs to the old phase because the person
    could not have seen the new instruction when that tick was captured.
    """

    def __init__(
        self,
        neutral_s: float,
        max_gap_s: float,
        *,
        seed: int | None = None,
        compare_original: bool = False,
        follow_up: bool = False,
    ) -> None:
        if follow_up and not compare_original:  # A retry must retain evidence from both verification streams.
            raise ValueError("A follow-up requires the paired turn study.")
        rng = random.Random(seed)  # Use a private generator; deterministic tests supply their own seed.
        block = list(_EXPECTED)  # Each cue appears exactly once per block.
        rng.shuffle(block)  # Avoid beginning every run with a squint.
        offset = rng.choice((2, 3))  # Move every cue to another position and avoid repeating at the join.
        self._order = block + block[offset:] + block[:offset]  # Ten trials with two observations per cue.
        self._neutral_s = max(0.25, neutral_s)  # Respect stricter profiles during release.
        self._gap_s = min(0.25, max_gap_s)  # Never bridge a quarter second of missing eye evidence.
        self._trial = _Trial(self._order[0])  # Do not reveal the first cue before the initial baseline.
        self._original = _Trial(self._trial.prompt) if compare_original else None  # No second schedule or panel.
        self._rows: list[dict] = []  # This run is bounded to ten aggregate rows.
        self._retest_rng = rng if follow_up else None  # Keep the initial ten cues identical across modes.
        self._plan: list[tuple[int, str]] = []  # Select sources only after the final primary release.
        self._extra: list[dict] = []  # Link at most three repeats without changing either primary total.
        self._last_poll = self._last_fresh = self._sequence = None  # A cached poll cannot establish coverage.
        self._start = self._quiet = None  # Record phase entry and uninterrupted relaxation separately.
        self.phase = self.cue = "relax"  # The first visible instruction is always neutral.
        self._reason = None  # Only interruptions carry a stop reason.

    def status(self) -> dict:
        """Expose copies so reading a score cannot change an ongoing trial."""
        summary = {
            "phase": self.phase,  # Distinguish guided activity from final feedback.
            "cue": self.cue,  # The current preauthored display key only.
            "reason": self._reason,  # Explain a stopped run without leaking paths or sensor data.
            "matched": sum(row["matched"] for row in self._rows),  # Count full prompt and release successes.
            "unexpected": sum(row["unexpected"] is not None for row in self._rows),  # Count trials, not ticks.
            "results": [dict(row) for row in self._rows],  # Rows contain only immutable scalars.
        }
        if self._retest_rng is not None:  # Old studies keep their existing public shape.
            summary["follow_up"] = {  # Do not expose future instructions or the current trial's role.
                "planned": len(self._plan),  # An interruption cannot turn an unseen cue into a failure.
                "results": [dict(row) for row in self._extra],  # Keep caller edits out of the live score.
                **self._extra_counts(),  # The panel and the terminal share one definition of recovery.
            }
        return summary  # A partially completed retest still has a full primary result.

    def _extra_counts(self) -> dict[str, int]:
        """Score successful retries, preserved controls and all new wrong actions independently."""
        return {
            "recovered": sum(row["matched"] and row["role"] == "retry" for row in self._extra),  # Missed before.
            "retained": sum(row["matched"] and row["role"] == "control" for row in self._extra),  # Clean before.
            "unexpected": sum(row["unexpected"] is not None for row in self._extra),  # Include lost controls.
        }

    def _finish_trial(self, row: dict, now: float) -> None:
        """Lock the primary result before scheduling any fresh, role-hidden attempts."""
        if len(self._rows) < len(self._order):  # The first ten observations always follow the same protocol.
            self._rows.append(row)  # Commit once, after the complete release opportunity.
            if len(self._rows) == len(self._order) and self._retest_rng is not None:
                self._plan = select_follow_up(self._rows)  # Never reschedule based on a repeat's outcome.
                self._retest_rng.shuffle(self._plan)  # Do not always present the failed gesture first.
        else:  # Never let a successful retest rescue an earlier error.
            source, role = self._plan[len(self._extra)]  # Bind the result to its displayed instruction.
            self._extra.append(dict(row, source=source, role=role))  # Expose the role only after release.
        if len(self._rows) < len(self._order):  # Continue the unchanged two-block schedule.
            prompt = self._order[len(self._rows)]  # Count only primary outcomes here.
        elif len(self._extra) < len(self._plan):  # Every repeat has its own preceding neutral reference.
            source, _ = self._plan[len(self._extra)]  # Both roles receive exactly the same instructions.
            prompt = self._rows[source - 1]["prompt"]  # Source numbers in reports begin at one.
        else:  # A perfect run or a run without eligible misses ends after ten prompts.
            self._enter("complete", now)  # Preserve the final observations until the next explicit restart.
            self._pages = [f"score_{sum(r['matched'] for r in self._rows)}"]  # Always out of ten.
            self._pages.append(f"wrong_{sum(r['unexpected'] is not None for r in self._rows)}")  # Primary only.
            if self._extra:  # With no retry opportunity, never show a misleading zero recovered.
                totals = self._extra_counts()  # No need to rescore on every idle display tick.
                self._pages.extend((f"recovered_{totals['recovered']}", f"extra_wrong_{totals['unexpected']}"))
            self.cue = self._pages[0]  # Keep the original result first.
            return
        self._trial = _Trial(prompt)  # Never carry evidence across trials or blocks.
        if self._original is not None:  # Reset accumulators, preserving both recognizers' histories.
            self._original = _Trial(prompt)  # Share only the cue and its clock.
        self._enter("relax", now)  # Start a fresh neutral window even if the previous trial released cleanly.

    def interrupt(self, reason: str) -> None:
        """Require a deliberate FACE restart after a gap or change of input owner."""
        if self.phase not in ("complete", "interrupted"):  # Preserve finished trials and the first cause.
            self.phase = self.cue = "interrupted"  # Never publish a score for an incomplete run.
            self._reason = reason  # Keep earlier completed rows available for diagnosis.

    def _enter(self, phase: str, now: float) -> None:
        """Begin one visible phase without carrying neutral time across its boundary."""
        self.phase = phase  # Keep controller state and cue state independent.
        self._start = now  # Timings begin on the display update, never a predicted frame.
        self._quiet = None  # Every release and baseline needs new evidence.
        self.cue = self._trial.prompt if phase == "prompt" else phase  # Reveal the instruction at cue onset.

    def _advance(self, now: float, diagnostic: dict, ready: bool, ray: bool) -> None:
        """Use only fresh observations for timers, denominators and trial completion."""
        trial = self._trial  # The current bounded accumulator is discarded after scoring.
        if self._start is None:  # Start timing on the first valid packet.
            self._start = now  # An inactive launcher contributes no elapsed time.
        elapsed = now - self._start  # No catch-up through unseen phases.
        if self.phase == "prompt":  # A reaction can occur anywhere within the displayed window.
            trial.observe_prompt(diagnostic, elapsed, ray)  # Include the last tick before release appears.
            if self._original is not None:  # Both streams see identical fresh eye packets and cue boundaries.
                self._original.observe_hold(elapsed)  # The comparison cannot alter release timing or a verdict.
            if elapsed + _EPS >= 2.5:  # Allow time to read, respond and confirm.
                self._enter("release", now)  # The next observation is the first possible reaction to RELAX NOW.
            return
        if ready and self._quiet is None:  # Start the clock only on a fresh, relaxed sample.
            self._quiet = now  # Never count a cached idle reading as duration.
        quiet_s = now - self._quiet if self._quiet is not None else 0.0  # Interrupted relaxation starts over.
        if self.phase == "relax":  # Gather the immediately preceding open-eye reference.
            if ready:  # Discarded fragments do not contribute to either denominator.
                trial.baseline_samples += 1  # Count only fresh neutral evidence.
                trial.baseline_missing += int(not ray)  # Preserve the separate gaze availability signal.
            if quiet_s + _EPS >= 1.0:  # Require one continuous second before every prompt.
                self._enter("prompt", now)  # Use the just-completed neutral interval as this cue's baseline.
            elif elapsed >= 8.0:  # A stuck gate must not leave the wearer waiting indefinitely.
                self.interrupt("neutral_timeout")  # The operator can restart after checking the panel.
        elif elapsed + _EPS >= 1.5:  # Give every response the same release opportunity.
            row = trial.result(quiet_s + _EPS >= self._neutral_s)  # Grade only the displayed controller.
            if self._original is not None:  # Keep just four scalar fields from the undisplayed original preview.
                row.update(
                    original_first=self._original.first,  # Include early movement during the relaxed reference.
                    original_unexpected=self._original.unexpected,  # A later correction cannot erase a wrong turn.
                    original_onset_ms=self._original.onset_ms,  # Compare first correct commands on the same clock.
                    original_longest_ms=round(self._original.longest_s * 1000),  # Preserve short holds as well.
                )
            self._finish_trial(row, now)  # Keep primary and follow-up denominators independent.

    def observe(
        self,
        command: object,
        diagnostic: dict,
        now: float,
        sequence: int,
        ray_present: bool,
        *,
        original: object | None = None,
    ) -> None:
        """Observe one post-dispatch sample without calling the receiver or altering the controller."""
        if self.phase == "interrupted":  # Lost evidence cannot be repaired by a later good reading.
            return
        if not math.isfinite(now) or (self._last_poll is not None and now < self._last_poll):
            self.interrupt("clock")  # A backward timestamp cannot establish a hold.
            return
        self._last_poll = now  # Compare even polls that reuse the previous eye packet.
        if self.phase == "complete":  # Rotate the preauthored summaries on the existing display clock.
            self.cue = self._pages[int((now - self._start) / 2) % len(self._pages)]  # Two seconds per result.
            return
        if not diagnostic["valid"] or command.state in ("fault", "unavailable") or any(command.velocity):
            self.interrupt("input")  # Only a valid, motionless preview can support a result.
            return
        if type(sequence) is not int or sequence < 0 or (self._sequence is not None and sequence < self._sequence):
            self.interrupt("sequence")  # Receiver restarts cannot join two exercises.
            return
        if self._last_fresh is not None and now - self._last_fresh > self._gap_s + _EPS:
            self.interrupt("packet_gap")  # A frozen stream cannot pass rest or release.
            return
        action = command.target if command.state == "preview" else None  # Ignore pending and stale targets.
        elapsed = now - self._start if self._start is not None else 0.0  # Keep time relative to cue onset.
        if self._original is not None:  # Missing comparison evidence must never look like a blocked turn.
            if original is None or original.state in ("fault", "unavailable") or any(original.velocity):
                self.interrupt("original_preview")  # Discard the unfinished comparison if either stream fails.
                return
            reference = original.target if original.state == "preview" else None  # Ignore pending gestures.
            self._original.observe_action(self.phase, reference, elapsed)  # Capture split mouth completions too.
        self._trial.observe_action(self.phase, action, elapsed)  # Count real actions even on split face refreshes.
        withheld = diagnostic.get("withheld_turn")  # Never count a blocked turn as an actual response.
        if self.phase == "prompt" and withheld in ("turn_left", "turn_right"):  # Only the two defined sides.
            self._trial.withheld = self._trial.withheld or withheld  # Do not let a later release erase the veto.
        ready = command.neutral_ready and diagnostic["gesture"] == "neutral" and command.state == "idle"
        if not ready:  # Even a partial update can invalidate a continuous relaxed interval.
            self._quiet = None  # A new neutral sample must restart timing.
            if self.phase == "relax":  # A later blink must not erase an already completed reference.
                self._trial.baseline_samples = self._trial.baseline_missing = 0  # Drop only this fragment.
        if sequence == self._sequence:  # Neither mouth changes nor cached polling prove an eye response.
            return
        self._sequence = sequence  # Advance once per distinct eye packet.
        self._last_fresh = now  # Bound the next gap from this observation.
        self._advance(now, diagnostic, ready, ray_present)  # Update only the study, after production dispatch.
