# SPDX-License-Identifier: Apache-2.0

"""Pair gaze coverage at rest and during bilateral lid tightening under one unchanged hand condition."""

from __future__ import annotations

import math  # Require monotonic observations before extending a hold.
from collections import deque  # Keep only a short rolling reference, never a face trace.

_WINDOW = 0.50  # Seconds of continuous relaxed eyes and seconds of consecutive bilateral tightening.
_GAP = 0.25  # Bound both missing eye data and the transition from the reference into a new effort.
_EPS = 1e-9  # Include exact boundaries on floating-point simulation and receipt clocks.
_LIMIT = 64  # Keep every row auditable without retaining an unbounded stream.


class CarryEyeStudy:
    """Accept one post-dispatch FACE observation and join it with hand evidence later in the same physics tick.

    The observer has no receiver, input mapping, prompt, file or command output.
    The first complete tightening window consumes its own preceding relaxed reference.
    A sustained effort cannot generate a series of overlapping successes.
    """

    def __init__(self) -> None:
        self.reset()  # A fresh delivery starts without observations from a previous attempt.

    def reset(self) -> None:
        """Forget every current and completed pair when the operator resets the delivery."""
        self._rows: list[dict] = []  # One row records two denominators and command flags only.
        self._excluded = dict(short=0, coverage=0, support=0, baseline=0)  # Count discarded efforts separately.
        self._mode = self._profile = None  # Never pool moving and preview responses or different controllers.
        self._complete = False  # Delivery completion freezes the summary.
        self._pending = None  # FACE precedes hand physics, so the two callbacks share one small observation.
        self._prior: deque[tuple[float, bool]] = deque(maxlen=512)  # Time and ray-presence bit only.
        self._current = None  # At most one tightening interval can be active.
        self._start = self._last_poll = self._fresh = self._sequence = None  # Ignore prior receipt generations.
        self._support = None  # Require a new quiet period on a change in hand support.
        self._rising = False  # A partial effort can lead into tightening, never bridge two quiet periods.
        self._wait_for_rest = False  # A first effort without a baseline should be counted once.

    def _discard(self, reason: str) -> None:
        """Exclude a partial effort once and require a fresh reference before trying again."""
        if self._current is not None:  # Idle tracking loss must never invent a missed effort.
            self._excluded[reason] += 1  # Keep contact transitions distinct from short or interrupted eye holds.
            self._wait_for_rest = True  # The tail of this attempt cannot start a second observation.
        self._prior.clear()  # Neither support nor coverage may be inherited.
        self._rising = False  # A new reference must start with actual rest.
        self._current = self._start = None  # Discard unfinished sample counts.

    def offer(
        self,
        command: object,
        diagnostic: dict,
        now_s: float,
        sequence: int,
        ray_present: bool,
        *,
        preview: bool,
        profile_token: int | None = None,
    ) -> None:
        """Reduce the existing panel data to categorical evidence without keeping any eye values."""
        if self._complete or len(self._rows) == _LIMIT:
            return  # Stop processing as soon as this attempt closes or reaches its cap.
        if self._pending is not None:
            self._discard("coverage")  # Missing the intervening hand callback invalidates continuity.
            self._pending = None  # Do not attach a previous FACE result to the next hand sample.
        if (
            not diagnostic.get("valid")  # A missing gaze ray alone does not invalidate facial tracking.
            or command.state in ("fault", "unavailable")
            or type(sequence) is not int
            or sequence < 0
            or not math.isfinite(now_s)
            or type(ray_present) is not bool
            or type(preview) is not bool
        ):
            return  # An absent offer causes the hand callback to discard any active effort.
        mode = "preview" if preview else "move"  # Use the actual FACE mode, independent of the carton fixture.
        if self._mode is not None and (self._mode != mode or self._profile != profile_token):
            self.reset()  # Restart the comparison after a refit. Earlier thresholds cannot describe this run.
        bars = diagnostic["bars"]  # These bars already reflect the active per-eye calibration.
        tight = diagnostic["gesture"] != "blink" and all(
            bars[name]["value"] >= bars[name]["activation"] for name in ("LidTightenerL", "LidTightenerR")
        )  # Do not require a successful Forward. A competing wink is an important observation.
        quiet = command.neutral_ready and command.state == "idle" and diagnostic["gesture"] == "neutral"
        rising = diagnostic["gesture"] == "partial_squint" and command.state in ("idle", "confirming")
        action = command.target if command.state == ("preview" if preview else "active") else None
        self._pending = (now_s, sequence, ray_present, quiet, rising, tight, action, mode, profile_token)

    def _start_effort(self, now: float, support: str) -> None:
        """Require at least half a second of recent quiet samples with the same physical support."""
        if self._wait_for_rest:  # A completed or discarded effort must first return to neutral.
            return
        if (
            not self._prior
            or self._prior[-1][0] - self._prior[0][0] + _EPS < _WINDOW  # Both endpoints must be observed.
            or now - self._prior[-1][0] > _GAP + _EPS  # Limit the time spent moving into the gesture.
        ):
            self._excluded["baseline"] += 1  # Count the onset once, even for a long unsupported hold.
            self._wait_for_rest = True  # A baseline cannot be assembled from the end of the current effort.
        else:
            self._start = now  # Begin the timing window on the first qualifying fresh pair.
            self._current = dict(
                support=support,  # Hold this condition constant throughout the effort.
                baseline_samples=len(self._prior),  # Denominator for the immediately preceding quiet window.
                baseline_missing=sum(not valid for _, valid in self._prior),  # Every entry is a distinct pair.
                tight_samples=0,  # The caller counts the current fresh observation below.
                tight_missing=0,  # Keep each denominator independent of eye sample rate.
                forward=False,  # Record actual published decisions, without interpreting user intention.
                turn=False,  # A later Forward cannot erase an earlier turn.
                other=False,  # Mouth and alternate commands also remain visible.
            )
        self._prior.clear()  # No neutral reference may be used twice.
        self._rising = False  # The transition into this effort has ended.

    def consume(self, support: str | None) -> None:
        """Join the just-dispatched observation with the current hands, including cached-eye and mouth ticks."""
        frame, self._pending = self._pending, None  # A missed FACE callback cannot reuse the preceding packet.
        if self._complete or len(self._rows) == _LIMIT:
            return  # Completed rows remain readable without processing more biometric observations.
        if support != self._support:
            self._discard("support")  # A single contact transition invalidates the entire pending pair.
            self._support = support  # The next accepted period must begin with its own baseline.
        if frame is None:
            self._discard("coverage")  # Never count unavailable or stale ticks as eye observations.
            return
        now, seq, ray, quiet, rising, tight, action, mode, profile = frame  # Scalar values only.
        if self._last_poll is not None and (now < self._last_poll or seq < self._sequence):
            self._discard("coverage")  # A receiver restart or reversed clock cannot complete a prior interval.
            self._last_poll, self._sequence, self._fresh = now, seq, now  # Ignore repeats of this discontinuity.
            return
        self._last_poll = now  # Check even callbacks that see the same eye counter.
        if self._fresh is not None and now - self._fresh > _GAP + _EPS:
            self._discard("coverage")  # Split evidence at the first stale interval.
        fresh = seq != self._sequence  # Mouth packets may change commands without refreshing the eyes.
        if fresh:
            self._fresh, self._sequence = now, seq  # A cached sample can never extend the hold.
        if support not in ("free", "supported"):
            self._discard("support")  # Remember this sequence so its next cached poll cannot enter a new context.
            return
        if fresh:
            self._mode, self._profile = mode, profile  # Bind the study to the first eligible controller.
        if not tight:
            if self._current is not None:
                self._discard("short")  # The lids fell below activation before the complete observation window.
            if quiet and fresh:
                if self._rising:
                    self._prior.clear()  # Returning to neutral after a partial effort restarts the quiet clock.
                    self._rising = False  # A later onset needs a full reference of its own.
                self._wait_for_rest = False  # A new neutral packet starts an independent attempt.
                self._prior.append((now, ray))  # Keep the immediately preceding reference, not all earlier rests.
                while len(self._prior) > 1 and now - self._prior[1][0] + _EPS >= _WINDOW:
                    self._prior.popleft()  # Keep the nearest preceding boundary sample at irregular rates.
            elif not quiet:
                self._rising = rising and bool(self._prior) and now - self._prior[-1][0] <= _GAP + _EPS
                if not self._rising:
                    self._prior.clear()  # Blink, competing action or long rise invalidates the neutral reference.
            return
        if self._current is None and fresh:
            self._start_effort(now, support)  # A new effort can start only on a distinct eye packet.
        row = self._current  # Both fresh and split face updates can publish an action during a hold.
        if row is None:
            return  # No eligible onset yet, or the same effort already produced a row.
        if action is not None:
            key = "forward" if action == "forward" else "turn" if action in ("turn_left", "turn_right") else "other"
            row[key] = True  # Store presence only, regardless of how long an action remained active.
        if fresh:
            row["tight_samples"] += 1  # Count each fresh packet once, regardless of simulator frame rate.
            row["tight_missing"] += int(not ray)  # A missing ray must never change an action flag.
            if now - self._start + _EPS >= _WINDOW:
                self._rows.append(row)  # Complete the pair before any future observation can affect it.
                self._current = self._start = None  # The next pair needs another neutral reference.
                self._wait_for_rest = True  # Long efforts get one vote, independent of duration.

    def finish(self) -> None:
        """Freeze completed evidence at delivery and exclude a truncated final effort."""
        self._discard("coverage")  # Never give credit to an incomplete window.
        self._pending = None  # Even an offered final packet may not outlive a closed mission.
        self._complete = True  # Reset is the only way to reopen this study.

    def status(self) -> dict:
        """Return a bounded aggregate of observed windows without raw values, times, paths or device details."""
        return {
            "mode": self._mode,  # None when neither eligible support condition has been observed.
            "complete": self._complete,  # A report can also be read while the task is still running.
            "limited": len(self._rows) == _LIMIT,  # Do not present a capped sample as the full session.
            "rows": [dict(row) for row in self._rows],  # Protect the active study from caller modifications.
            "excluded": dict(self._excluded),  # Reasons remain separate from measured gaze losses.
        }
