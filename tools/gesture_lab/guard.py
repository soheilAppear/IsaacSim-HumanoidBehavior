# SPDX-License-Identifier: Apache-2.0

"""Experiment with abstention when a confirmed wink also looks like a squint."""

from __future__ import annotations

from gesture_lab.runtime.facial_locomotion import FacialLocomotionCommand  # Read only the production preview.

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

    def observe(self, command: FacialLocomotionCommand, diagnostic: dict, now: float, fresh: bool) -> bool:
        """Return whether to suppress this tick of the production preview."""
        if self.blocked:  # Silence persists through changes of direction, blinks and packet loss.
            if command.state == "unavailable" or not diagnostic["valid"] or diagnostic["gesture"] != "neutral":
                self.neutral_since = None  # A gap or conflicting reading restarts the clock.
            elif fresh:  # Cached neutral values cannot finish the interval.
                if self.neutral_since is None:  # Start timing at the first observed relaxed packet.
                    self.neutral_since = now
                if now - self.neutral_since + 1e-12 >= self.neutral_s and command.neutral_ready:
                    self.blocked = False  # Only future requests are eligible.
                    self.neutral_since = None  # A subsequent veto will need a new interval.
            return True  # The recovery tick never releases a pending turn.

        target = command.target  # Ignore the historical last_action field, which survives release.
        if not fresh and command.state == "confirming" and target is not None:
            if self.accepted:  # Even a partial packet can release an active hold before a new confirmation.
                self._reset_candidate()  # A subsequent turn cannot inherit that hold's accepted state.
            return False  # Partial packets may change a pending label without replacing the actual candidate.
        if command.state not in ("confirming", "preview") or target not in _EYE:
            self._reset_candidate()  # A pause or non-wink breaks the evidence window.
            return False  # Preserve the original response, including an ordinary Forward hold.
        if target != self.target:  # A change of side must not borrow the other eye's closure history.
            self._reset_candidate()
            self.target = target  # Keep direction even across duplicate polls.
        if self.accepted:  # Do not reinterpret an established wink in the release band.
            return False
        if fresh and diagnostic["valid"]:  # Count only new, validated eye readings.
            bars = diagnostic["bars"]  # Use the live per-eye limits, including any explicit calibration.
            if self.samples == 0:  # A stale poll cannot start our clock.
                self.start = now
            self.samples += 1  # The confirmation sample belongs to the evidence window too.
            self.overlap |= all(bars[key]["value"] >= bars[key]["activation"] for key in _LIDS)
            eye = bars[_EYE[target]]  # Compare closure and tightening separately.
            if eye["value"] >= eye["activation"]:  # Release-band readings count only toward the denominator.
                self.strong += 1
                self.last_strong = now  # Support must extend into the second half of the measured interval.
        if command.state != "preview":  # Leave the production confirmation timer entirely unchanged.
            return False
        midpoint = (self.start + now) / 2  # Include a longer confirmation when a blink preceded the wink.
        # Two isolated peaks can tie two weak readings at 10 or 12 Hz. A tie is insufficient evidence.
        majority = self.strong >= 2 and 2 * self.strong > self.samples  # At least two and strictly more than half.
        supported = majority and self.last_strong + 1e-12 >= midpoint  # Require late support even after a long stall.
        if self.overlap and not supported:  # Reject weak evidence only when both lid signals compete.
            self.blocked = True  # Abstain instead of guessing Forward or turning the other way.
            self.vetoes += 1  # Record an event without retaining the underlying facial measurements.
            self._reset_candidate()  # Discard the disputed evidence.
            return True
        self.accepted = True  # Normal hysteresis governs the remainder of this hold.
        return False  # No added latency for a supported turn.
