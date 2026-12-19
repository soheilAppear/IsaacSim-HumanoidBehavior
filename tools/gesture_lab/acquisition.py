# SPDX-License-Identifier: Apache-2.0

"""Guide optional eye trials from the same localhost OSC input as the G1 preview."""

from __future__ import annotations

import random  # Counterbalance the five prompts in each reproducible block.
import time  # Use measured poll times and a bounded startup wait.
from collections.abc import Iterator  # Release one trial at a time for immediate scoring.
from contextlib import contextmanager  # Always release a real receiver, including on cancellation.

from gesture_lab.runtime.face_tracking_input import SteamLinkFaceInput  # Reuse validation and packet clocks.

_CUES = {
    "squint": "Gently tighten BOTH lids and hold",  # Forward should require bilateral effort.
    "left_wink": "Wink LEFT and hold",  # Use the wearer's own left side.
    "right_wink": "Wink RIGHT and hold",  # Include the more sensitive right-wink threshold.
    "blink": "Blink ONCE, then relax",  # A normal blink should never start a turn.
    "rest": "Stay relaxed with eyes open",  # Measure unsolicited actions without an intended command.
}


def poll_window(receiver: SteamLinkFaceInput, hz: int, start: float, duration: float) -> Iterator[dict]:
    """Yield measurements at real poll times without backfilling missed deadlines."""
    due = start  # Take the first reading immediately.
    while True:  # Wait for each distinct poll without inventing ticks after a stall.
        now = time.monotonic()
        if now >= start + duration:  # Stop this window before printing the next instruction.
            break
        if now < due:  # Do not sleep past the next cue.
            time.sleep(min(due, start + duration) - now)
            continue
        receiver.poll(now_s=now)  # Drain packets once using the shared monotonic timestamp.
        sample = receiver.eye_snapshot(now_s=now)  # Ignore mouth, device and sender metadata.
        yield {  # The caller supplies the cue phase after observation.
            "t": now,  # Keep the receiver's absolute clock until cue alignment.
            "valid": sample.valid,  # Preserve packet loss and confidence failures.
            "sequence": sample.sequence,  # A duplicate poll is still the same observation.
            "age_s": sample.age_s,  # Preserve the oldest required field's age.
            "confidence_upper": sample.confidence_upper,  # Carry only upper-face confidence.
            "weights": sample.weights,  # Keep four eye values in memory until scoring.
        }
        due += 1 / hz  # Schedule relative to the previous deadline to avoid drift.
        if due <= now:  # Drop missed ticks instead of polling multiple times to catch up.
            due = now + 1 / hz


def _capture(receiver: SteamLinkFaceInput, cue: str, hz: int) -> list[dict]:
    """Display the three timed windows and retain only the eye channels in memory."""
    frames = []  # No trial is streamed to disk or another application.
    last_fresh = -float("inf")  # Check the unsampled tail even if a stall skips the last part of release.
    windows = (
        ("arm", 2.0, f"Ready for {cue.replace('_', ' ')}. Keep both eyes open until NOW."),  # Read before acting.
        ("prompt", 1.5, f"  NOW   {_CUES[cue]}"),  # Include reaction and confirmation time.
        ("release", 1.0, "  STOP  Relax both eyes."),  # Allow observation of late starts and stuck holds.
    )
    for phase, duration, message in windows:  # Print every transition before starting its clock.
        print(message, flush=True)  # Display the cue even when stdout is buffered.
        start = time.monotonic()  # Each visible cue receives its full allocation.
        if phase == "prompt":  # Use the actual onset, including any delay in displaying it.
            origin = start
        for frame in poll_window(receiver, hz, start, duration):  # Both studies use the same acquisition clock.
            if frame["valid"] and (not frames or frame["sequence"] != frames[-1]["sequence"]):
                last_fresh = frame["t"]  # Repeated polls cannot extend the last trustworthy observation.
            frames.append({**frame, "phase": phase})  # Retain the three displayed cue windows.
    if frames and start + duration - last_fresh > receiver.stale_after_s + 1e-12:
        frames[-1]["tail_gap"] = True  # Keep real commands visible even if the release window was truncated.
    for frame in frames:  # Align all three windows without assuming an exact nominal polling rate.
        frame["t"] -= origin
    return frames  # The report contains only derived scores.


@contextmanager  # Both studies must close immediately when the wearer cancels.
def connected_receiver(hz: int, port: int) -> Iterator[SteamLinkFaceInput]:
    """Warm up one explicitly requested loopback stream, then close it even on failure."""
    receiver = SteamLinkFaceInput(port=port, require_squint=True)  # Use the production eye coverage requirements.
    try:
        receiver.start()  # Exclusive binding prevents accidentally sharing Isaac's control input.
        print(f"Waiting up to 10 s for Steam Link eye OSC on 127.0.0.1:{port}. Ctrl+C cancels.", flush=True)
        deadline = time.monotonic() + 10  # Missing input must not generate a full run of apparent misses.
        while True:  # Warm up before the first arming window.
            now = time.monotonic()
            receiver.poll(now_s=now)  # Refresh all available channels.
            if receiver.eye_snapshot(now_s=now).valid:  # Only fresh confident upper-face coverage is required.
                break
            if now >= deadline:  # Give actionable feedback when the sender is absent.
                raise TimeoutError("No valid eye stream. Check Steam Link face tracking, confidence and OSC port.")
            time.sleep(1 / hz)  # Avoid spinning on a disconnected headset.
        yield receiver  # Begin collecting trials only after a complete, valid eye sample.
    finally:
        receiver.close()  # Clear cached expressions on success, cancellation, timeout or processing error.


def osc_trials(seed: int, repeats: int, hz: int, port: int) -> Iterator[tuple[str, str, list[dict]]]:
    """Listen on loopback during an explicitly requested guided session and always release the port."""
    rng = random.Random(seed)  # Randomize each block independently of headset data.
    with connected_receiver(hz, port) as receiver:  # One warm-up for all cues in this session.
        for block in range(repeats):  # Balance each of the five cues once per block.
            for index, cue in enumerate(rng.sample(list(_CUES), len(_CUES)), start=1):
                print(f"\nBlock {block + 1}/{repeats}   Trial {index}/{len(_CUES)}", flush=True)
                yield cue, cue, _capture(receiver, cue, hz)  # Never expose a label to the recognizer itself.
