# SPDX-License-Identifier: Apache-2.0

"""Count how often an observed eye pair precedes the rest of a full FACE update."""

from __future__ import annotations

import math  # Accept finite local poll times only.


class EyePacketTiming:
    """Observe a single preview study without polling the receiver or retaining its samples.

    One call corresponds to one controller poll. Several packets can arrive between calls,
    so together means visible on the same poll. Delays measure local observation time.
    """

    def __init__(self) -> None:
        self._together = 0  # Both generation counters advanced on the same observed poll.
        self._delayed = 0  # The latest complete eye pair was visible on a preceding poll.
        self._unknown = 0  # A full sample arrived without a comparable eye observation.
        self._upper_only = 0  # Fresh upper-face fallback samples are separate from the full stream.
        self._max_delay_ms: int | None = None  # Distinguish no measured delay from a rounded zero.
        self._full_id: int | None = None  # Deduplicate full samples even across temporary tracking loss.
        self._eye_id: int | None = None  # The upper generation is shared by full and eye-only snapshots.
        self._last_full_poll: float | None = None  # Missing continuity makes the next full timing unknown.
        self._pending: float | None = None  # Keep only the newest unmatched upper observation time.
        self._finished = False  # A completed study cannot collect additional observations.

    def _interrupt(self) -> None:
        """Forget timing continuity while still recognizing repeated cached generations."""
        self._pending = None  # Never join a later lower-face update across a gap.
        self._last_full_poll = None  # A new full stream must establish its own reference.

    def observe(self, sample: object, now_s: float) -> None:
        """Account for a previously polled sample using only validity, coverage and generation counters."""
        if self._finished:
            return  # Do not even access the receiver sample after the study closes.
        sequence = getattr(sample, "sequence", None)  # This means upper generation during eye-only fallback.
        eye = getattr(sample, "eye_sequence", None)  # Older receivers have no independent upper counter.
        upper = getattr(sample, "eye_only", False)  # Legacy full-face snapshots omit this field.
        if (
            getattr(sample, "valid", False) is not True  # The transport owns freshness and confidence checks.
            or type(upper) is not bool  # Never guess which generation a malformed packet represents.
            or type(sequence) is not int  # Booleans are not counters.
            or sequence < 0  # Generation zero is valid.
            or (eye is not None and (type(eye) is not int or eye < 0))  # A missing legacy counter is allowed.
            or type(now_s) not in (float, int)  # Require a numeric observation time.
            or not math.isfinite(now_s)  # Reject broken clock readings.
        ):
            self._interrupt()  # Keep totals, but discard the evidence for a pending completion.
            return  # Invalid observations contribute no full or upper counts.
        if upper:
            current = sequence if eye is None else eye  # A fallback sample may only expose its own sequence.
            self._upper_only += int(current != self._eye_id)  # Never count a cached pair again on fallback.
            self._eye_id = current  # Preserve upper identity without replacing the last full-face counter.
            self._interrupt()  # The next mouth recovery cannot complete an earlier full-stream pair.
            return
        comparable = (
            self._last_full_poll is not None  # Require an uninterrupted full stream.
            and now_s >= self._last_full_poll  # Local time cannot run backward.
            and self._full_id is not None  # The first full sample has no ordering baseline.
            and sequence >= self._full_id  # A receiver restart begins a new stream.
            and self._eye_id is not None  # Require an earlier independent upper generation.
            and eye is not None  # Legacy samples do not separate the regions.
            and eye >= self._eye_id  # Either counter can restart independently.
        )
        if not comparable:
            self._interrupt()  # Never reuse an unmatched pair across a restart or missing upper counter.
        if sequence != self._full_id:  # Count observed changes, without inferring unseen intermediate frames.
            if comparable and eye != self._eye_id:
                self._together += 1  # Any new pair supersedes the older pending one.
            elif comparable and self._pending is not None:
                delay = round(1000 * (now_s - self._pending))  # Include same-clock and sub-millisecond delays.
                self._max_delay_ms = max(self._max_delay_ms or 0, delay)  # Keep a single aggregate maximum.
                self._delayed += 1  # This exact upper generation was observed before full completion.
            else:
                self._unknown += 1  # First, legacy or unpaired full sample.
            self._pending = None  # A single eye observation cannot explain two subsequent completions.
        elif comparable and eye != self._eye_id:
            self._pending = now_s  # Repeated polls leave the original observation time untouched.
        self._full_id = sequence  # Save only generation identities for the next comparison.
        self._eye_id = eye  # None prevents a legacy full frame from seeding paired timing.
        self._last_full_poll = now_s  # Even a cached poll can expose a backward clock jump.

    def finish(self) -> None:
        """Freeze the aggregates and remove the two generation identifiers and both poll times."""
        self._finished = True  # Repeated cleanup calls are harmless.
        self._interrupt()  # No unfinished observation survives completion.
        self._full_id = self._eye_id = None  # Keep only aggregate counters and the maximum delay.

    def status(self) -> dict[str, int | None]:
        """Return a new, fixed-size summary without timestamps, channel values or sample identifiers."""
        return {
            "full": self._together + self._delayed + self._unknown,  # Every observed full frame has one category.
            "together": self._together,  # Observed on the same poll, regardless of packet ordering on the wire.
            "delayed": self._delayed,  # A previously observed eye pair completed later.
            "unknown": self._unknown,  # The two clocks could not be compared.
            "upper_only": self._upper_only,  # No mouth timing can be inferred for these observations.
            "max_delay_ms": self._max_delay_ms,  # None until the first measured delayed completion.
        }
