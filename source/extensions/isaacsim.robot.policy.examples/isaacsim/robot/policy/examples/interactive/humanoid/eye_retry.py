# SPDX-License-Identifier: Apache-2.0

"""Read-only eye retry guidance for anchored G1 preview and the standalone gesture lab."""

from __future__ import annotations

import math  # Reject invalid observation clocks before starting a recovery interval.

_EYE = {"turn_left": "EyesClosedL", "turn_right": "EyesClosedR"}  # Resolve the closing eye for either direction.
_LIDS = ("LidTightenerL", "LidTightenerR")  # Both tightening channels must cross their own activation markers.


class WinkGuard:
    """Mask a disputed turn until a new neutral interval, without ever proposing an action.

    The classifier receives neither the intended gesture nor the trial phase.
    Its only inputs are preview state, live diagnostics and the eye packet clock.
    """

    def __init__(self, neutral_s: float) -> None:
        """Start each trial with no evidence and no blocked requests."""
        self.neutral_s = neutral_s  # Use the same neutral duration as the source controller.
        self.neutral_since: float | None = None  # Never backdate the start of recovery.
        self.blocked = False  # Until a veto the branch can pass through each preview.
        self.vetoes = 0  # Count rejected onsets once, even when the turn stays held.
        self._reset_candidate()  # A previous trial cannot contribute closure evidence.

    def _reset_candidate(self) -> None:
        """Forget evidence when the direction changes or confirmation breaks."""
        self.target: str | None = None  # Isolate left and right wink evidence.
        self.start = 0.0  # Time of the first fresh sample in this candidate.
        self.samples = 0  # Polling the same eye packet repeatedly must never inflate this count.
        self.strong = 0  # Count samples that meet the stricter start threshold.
        self.last_strong = -float("inf")  # No corroboration yet.
        self.overlap = False  # Track whether both lids ever tightened during this confirmation.
        self.accepted = False  # A confirmed, accepted hold may use the usual release hysteresis.

    def observe(self, command: object, diagnostic: dict, now: float, fresh: bool) -> bool:
        """Return whether to suppress this tick of the production preview."""
        if self.blocked:  # Silence persists through changes of direction, blinks and packet loss.
            # A valid relaxed packet is the only evidence that the dispute has ended.
            if command.state == "unavailable" or not diagnostic["valid"] or diagnostic["gesture"] != "neutral":
                self.neutral_since = None  # A gap or conflicting reading restarts the clock.
            elif fresh:  # Cached neutral values cannot finish the interval.
                if self.neutral_since is None:  # Start timing at the first observed relaxed packet.
                    self.neutral_since = now  # A fresh neutral observation starts the wait.
                if now - self.neutral_since + 1e-12 >= self.neutral_s and command.neutral_ready:  # Check both clocks.
                    self.blocked = False  # Only future requests are eligible.
                    self.neutral_since = None  # A subsequent veto will need a new interval.
            return True  # The recovery tick never releases a pending turn.

        target = command.target  # Ignore the historical last_action field, which survives release.
        if not fresh and command.state == "confirming" and target is not None:  # Do not count an incomplete eye cycle.
            if self.accepted:  # Even a partial packet can release an active hold before a new confirmation.
                self._reset_candidate()  # A subsequent turn cannot inherit that hold's accepted state.
            return False  # Partial packets may change a pending label without replacing the actual candidate.
        if command.state not in ("confirming", "preview") or target not in _EYE:  # Ignore non-wink actions.
            self._reset_candidate()  # A pause or non-wink breaks the evidence window.
            return False  # Preserve the original response, including an ordinary Forward hold.
        if target != self.target:  # A change of side must not borrow the other eye's closure history.
            self._reset_candidate()  # A different eye starts with no support.
            self.target = target  # Keep direction even across duplicate polls.
        if self.accepted:  # Do not reinterpret an established wink in the release band.
            return False  # Keep a supported hold unchanged.
        if fresh and diagnostic["valid"]:  # Count only new, validated eye readings.
            bars = diagnostic["bars"]  # Use the live per-eye limits, including any explicit calibration.
            if self.samples == 0:  # A stale poll cannot start our clock.
                self.start = now  # Use the time of the first qualifying observation.
            self.samples += 1  # The confirmation sample belongs to the evidence window too.
            self.overlap |= all(bars[key]["value"] >= bars[key]["activation"] for key in _LIDS)  # Require both lids.
            eye = bars[_EYE[target]]  # Compare closure and tightening separately.
            if eye["value"] >= eye["activation"]:  # Release-band readings count only toward the denominator.
                self.strong += 1  # Count only closure at or above activation.
                self.last_strong = now  # Support must extend into the second half of the measured interval.
        if command.state != "preview":  # Leave the production confirmation timer entirely unchanged.
            return False  # Continue gathering evidence during confirmation.
        midpoint = (self.start + now) / 2  # Include a longer confirmation when a blink preceded the wink.
        # Two isolated peaks can tie two weak readings at 10 or 12 Hz. A tie is insufficient evidence.
        majority = self.strong >= 2 and 2 * self.strong > self.samples  # At least two and strictly more than half.
        supported = majority and self.last_strong + 1e-12 >= midpoint  # Require late support even after a long stall.
        if self.overlap and not supported:  # Reject weak evidence only when both lid signals compete.
            self.blocked = True  # Abstain instead of guessing Forward or turning the other way.
            self.vetoes += 1  # Record an event without retaining the underlying facial measurements.
            self._reset_candidate()  # Discard the disputed evidence.
            return True  # Withhold this onset in the guarded score.
        self.accepted = True  # Normal hysteresis governs the remainder of this hold.
        return False  # No added latency for a supported turn.


class EyeRetryCoach:
    """Invite a single new gesture after ambiguous eye evidence in preview.

    The observer never changes commands, thresholds or controller state. It
    receives no cue label. Only the separate experiment can tell whether a
    detected retry matched the instructed gesture.

    Args:
        neutral_s: Required continuous relaxation before a new attempt.
        max_gap_s: Longest permitted interval between distinct eye samples.
    """

    _HINTS = {  # Map advisory state to the panel's pre-authored labels.
        "idle": None,  # Preserve the usual controller feedback.
        "relax": "retry_relax",  # The first gesture is disputed.
        "retry": "retry_now",  # A complete new neutral interval has been observed.
        "accepted": "retry_accepted",  # A fresh gesture confirmed, with intent still unknown.
        "expired": "retry_timeout",  # Either the release or the second attempt took too long.
        "cancelled": "retry_cancelled",  # Do not suggest a third attempt.
    }
    RELEASE_S = 2.5  # Allow time to read the instruction and relax both lids.
    RETRY_S = 2.0  # Include reaction and the controller's normal confirmation time.
    BLOCKER_S = 0.20  # Disregard brief changes in the opposite eye during an ordinary blink.

    def __init__(self, neutral_s: float = 0.25, max_gap_s: float = 0.25) -> None:
        self.neutral_s = neutral_s  # Follow this controller's neutral time.
        self.max_gap_s = max_gap_s  # Follow its tracking timeout as well.
        self.reset()  # Never inherit evidence from another profile or input owner.

    def reset(self) -> None:
        """Forget all gesture evidence and require an observed neutral interval."""
        self._guard = WinkGuard(self.neutral_s)  # Clear earlier hold and veto decisions.
        self._state = "idle"  # Remain silent until an actual conflict.
        self._reason = None  # Record only the first cause of an invitation.
        self._stop = None  # Report an expired or cancelled invitation separately.
        self._action = None  # Never guess a direction from the first movement.
        self._deadline = 0.0  # No opportunity exists while idle.
        self._sequence = None  # Begin a new series of validated eye packets.
        self._last_fresh = None  # The next packet cannot bridge a tracking interruption.
        self._last_poll = None  # Prevent negative time intervals on a clock restart.
        self._neutral_since = None  # Both lids must relax continuously.
        self._release_started = False  # A weak or partial update cannot erase an attempted release.
        self._eligible = False  # A successful command also disarms the coach until neutral.
        self._pending = None  # A different blocker cannot complete an earlier one.
        self._since = 0.0  # Start timing with the first matching fresh observation.
        self._suppressed = False  # This flag describes the guard's hypothetical view only.
        self._pending_veto = False  # A delayed full-face update can confirm an already observed eye candidate.
        self._weak_turn = None  # Time the right and left holds independently.
        self._weak_since = 0.0  # Only a fresh reading can start a weak interval.
        self._check_turn = False  # A warning after activation never counts as a prevented turn.

    def status(self) -> dict:
        """Expose an independent snapshot without face values or saved settings."""
        return {  # Return a copy, safe to retain after the next sample.
            "state": self._state,  # The current coaching phase.
            "hint": "retry_check_turn" if self._check_turn else self._HINTS[self._state],  # Advisory text only.
            "reason": self._reason,  # Initial ambiguity, independent of eventual result.
            "stop": self._stop,  # Distinguish an early response, loss or timeout.
            "action": self._action,  # Only the confirmed second response.
            "suppressed": self._suppressed,  # Never feed this back into robot control.
        }

    def _finish(self, state: str, stop: str | None = None) -> None:
        """Latch one terminal decision until a separate neutral interval."""
        self._state = state  # Keep the outcome visible during the rest of this attempt.
        self._stop = stop  # Record why no further action will be considered.
        self._eligible = False  # Prevent a repeated ambiguous hold from requesting another retry.
        self._neutral_since = None  # Recovery cannot reuse old relaxed samples.
        self._pending = None  # Discard partial blocker evidence.

    def _conflict(self, diagnostic: dict, now: float, veto: bool) -> str | None:
        """Distinguish an actual veto from a sustained failed start."""
        if veto:  # A confirmed but poorly supported turn already consumed its confirmation interval.
            return "wink_conflict"  # No additional 200 ms delay after an actual veto.
        reason = diagnostic["blocker"]  # Use the same per-eye decisions as the existing panel.
        # Use only persistent blockers that can be resolved by releasing an eye.
        if reason not in ("left_eye", "right_eye", "release_lids") or diagnostic["gesture"] == "blink":
            self._pending = None  # Never accumulate fragments across a blink or an unrelated gate.
            return None  # No invitation on a single blink.
        if self._pending != reason:  # Require sustained evidence for a single specific limitation.
            self._pending = reason  # Track one persistent limitation at a time.
            self._since = now  # Do not count the preceding nonqualifying tick.
        return reason if now - self._since + 1e-12 >= self.BLOCKER_S else None  # Ignore brief cross-talk.

    def _check_hold(self, command: object, diagnostic: dict, now: float, fresh: bool) -> None:
        """Flag a previously accepted turn that now relies on its release band while both lids tighten."""
        target = command.target if command.state == "preview" else None  # Never flag a pending gesture.
        if self._state != "idle" or self._suppressed or target not in _EYE:  # Existing advice takes priority.
            target = None  # Preserve existing retry instructions and ignore vetoed turns.
        else:
            bars = diagnostic["bars"]  # Use this profile's per-eye limits.
            eye = bars[_EYE[target]]  # The direction determines which closure sustained the hold.
            tight = all(bars[key]["value"] >= bars[key]["activation"] for key in _LIDS)  # Check both sides.
            if not tight or eye["value"] >= eye["activation"]:  # Strong support or relaxed lids clears the alert.
                target = None  # Stop timing this weak hold.
        if target != self._weak_turn:  # A partial packet can end evidence but cannot start a new interval.
            self._weak_turn = target if fresh else None  # A new side requires fresh evidence.
            self._weak_since = now  # Never backdate the change to the turn onset.
            self._check_turn = False  # A released command must lose its alert immediately.
        if fresh and target is not None:  # A cached reading alone cannot trigger this label.
            self._check_turn = now - self._weak_since + 1e-12 >= self.BLOCKER_S  # Ignore brief confirmation dips.

    def observe(self, command: object, diagnostic: dict, now: float, sequence: int) -> dict:
        """Observe one read-only preview tick using the eye counter, never the mouth counter."""
        invalid = (  # Interrupt an exercise whenever time or input is unreliable.
            not diagnostic["valid"]  # Ignore stale or incomplete eye fields.
            or command.state in ("fault", "unavailable")  # Disabling FACE interrupts any opportunity.
            or command.velocity != (0.0, 0.0, 0.0)  # No coaching on physical movement commands.
            or not math.isfinite(now)  # Never infer a duration from an invalid timestamp.
            or type(sequence) is not int  # Booleans must not masquerade as sequence numbers.
            or sequence < 0  # Require a real packet counter.
            or (self._sequence is not None and sequence < self._sequence)  # A restart breaks continuity.
            or (self._last_poll is not None and now < self._last_poll)  # The caller's clock must be monotonic.
            or (self._last_fresh is not None and now - self._last_fresh > self.max_gap_s + 1e-12)  # Bound packet gaps.
        )
        if invalid:  # Never carry timing across input loss.
            reason = self._reason if self._state in ("relax", "retry") else None  # Remember an interrupted request.
            self.reset()  # Discard the original candidate and every timer on loss.
            if reason:  # An active invitation needs a terminal result.
                self._reason = reason  # Preserve only the categorical trigger for the report.
                self._finish("cancelled", "interrupted")  # Stale packets cannot complete the retry.
            return self.status()  # The failed packet cannot rearm the observer.
        fresh = sequence != self._sequence  # A confirmed gesture needs distinct eye updates.
        self._sequence = sequence  # Remember the last complete eye packet.
        self._last_poll = now  # Keep wall time moving even on duplicate polls.
        if fresh:  # Only changed eye sequences can refresh the clock.
            self._last_fresh = now  # A repeated sequence never refreshes coverage.
        before = self._guard.vetoes  # Separate the veto onset from its subsequent suppression period.
        self._suppressed = self._guard.observe(command, diagnostic, now, fresh)  # Observe without editing the command.
        self._pending_veto |= self._guard.vetoes != before  # Retain a veto reached on a mouth-only completion.
        self._check_hold(command, diagnostic, now, fresh)  # Separate a weakening accepted turn from a veto.
        # Cached polls still respect the deadline.
        if self._state in ("relax", "retry") and now > self._deadline + 1e-12:
            self._finish("expired", "no_release" if self._state == "relax" else "no_retry")  # Bound both waits.
            return self.status()  # Late evidence cannot rescue this episode.
        # Exclude active commands, even if the eye measurements have already relaxed.
        neutral = diagnostic["gesture"] == "neutral" and command.state in ("idle", "awaiting_neutral")
        if not fresh:  # A partial update may invalidate evidence, never confirm it.
            if not neutral:  # A partial gesture can break continuous relaxation.
                self._neutral_since = None  # A non-neutral eye field interrupts recovery even before a full packet.
            if diagnostic["blocker"] != self._pending or diagnostic["gesture"] == "blink":  # Require one stable gate.
                self._pending = None  # Never bridge two short limitations across a contradictory observation.
            return self.status()  # Wait for fresh eyes before giving new advice.
        veto = self._pending_veto  # Deliver a deferred veto on the next complete eye sample only.
        self._pending_veto = False  # Never carry that result to a second action or neutral interval.
        was_relaxed = self._neutral_since is not None  # Detect an early new attempt before release completes.
        if neutral:  # Measure relaxation independently of candidate duration.
            if not was_relaxed:  # Keep the earliest uninterrupted instant.
                self._neutral_since = now  # Start at a genuinely observed relaxed packet.
        else:
            self._neutral_since = None  # Require adjacent neutral samples.
        # The controller and observer must independently complete their neutral intervals.
        ready = neutral and command.neutral_ready and now - self._neutral_since + 1e-12 >= self.neutral_s
        if self._state == "relax":  # Resolve the first effort before accepting a second.
            self._release_started |= neutral  # Keep the attempt separate from the continuous neutral timer.
            if ready and not self._guard.blocked:  # The original guard must have seen the same neutral release.
                self._state = "retry"  # Now a fresh gesture can confirm.
                self._deadline = now + self.RETRY_S  # The new window includes the full confirmation time.
                self._pending = None  # Never carry the first failed gate into the second attempt.
            # A confirmed gesture shape during incomplete relaxation arrived too soon.
            elif self._release_started and diagnostic["gesture"] in ("squint", "left_wink", "right_wink"):
                self._finish("cancelled", "early_retry")  # A partial release is insufficient.
            return self.status()  # Do not count the release tick as a new effort.
        if self._state != "retry" and ready:  # A full release ends any previous terminal indication.
            self._state = "idle"  # A completed attempt can now be cleared.
            self._reason = self._action = self._stop = None  # No stale context on the next request.
            self._eligible = True  # The normal controller and the coach have both observed neutral.
        # Wait for arming and never reuse a terminal outcome.
        if self._state not in ("idle", "retry") or (not self._eligible and self._state == "idle"):
            return self.status()  # No request until the previous session has ended.
        conflict = self._conflict(diagnostic, now, veto)  # Ignore the requested label.
        if conflict:  # Resolve competing evidence before counting an action.
            if self._state == "retry":  # Permit only one repeat.
                self._finish("cancelled", "repeat_conflict")  # Never ask for a third gesture.
            else:
                self._reason = conflict  # Store the evidence that initiated the invitation.
                self._state = "relax"  # Ask for neutral without suggesting a direction.
                self._deadline = now + self.RELEASE_S  # Leave time for a deliberate release.
                self._release_started = False  # Neutral since the previous episode cannot start this release.
                self._neutral_since = None  # The next distinct packet must begin recovery.
        elif command.state == "preview" and not self._suppressed:  # Only a confirmed command ends eligibility.
            self._eligible = False  # Do not prompt on incidental tension following a normal action.
            if self._state == "retry":  # A normal first success never counts as a retry.
                if command.target in ("forward", "turn_left", "turn_right"):  # Exclude mouth controls.
                    self._action = command.target  # Only an independently confirmed eye action may count.
                    self._finish("accepted")  # The offline scorer can compare direction with the requested cue.
                else:
                    self._finish("cancelled", "interrupted")  # A mouth action is a different control path.
        return self.status()  # Only categorical advice leaves the observer.
