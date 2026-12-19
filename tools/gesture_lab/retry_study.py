# SPDX-License-Identifier: Apache-2.0

"""Run a recovery study with scripted retries or a balanced, opt-in OSC session."""

from __future__ import annotations

import csv  # Keep each original cue and its retry on one row.
import json  # Preserve null timings when the opportunity never occurred.
import random  # Assign visible hints independently of the observed input.
from collections import Counter  # Retain all failure outcomes in the denominator.
from pathlib import Path  # Keep derived reports in the folder reserved by the CLI.
from statistics import median  # Estimate typical elapsed time for verified recoveries only.

from gesture_lab import acquisition  # Share the OSC receiver, poll clock, prompts and cleanup rules.
from gesture_lab.engine import FacialLocomotionConfig, load_config  # Never modify a saved profile.
from gesture_lab.recovery import RecoveryTrial, replay_recovery  # Apply the same live and offline decisions.
from gesture_lab.retry_report import render_retry_report  # Local HTML with no facial measurements.
from gesture_lab.retry_traces import retry_trials  # Include unsuccessful attempts and quiet controls.
from gesture_lab.runtime.face_tracking_input import SteamLinkFaceInput  # Only validated upper-face samples enter.


def _capture(receiver: SteamLinkFaceInput, hz: int, config: FacialLocomotionConfig, case: str, prompt: str) -> dict:
    """Observe one live cue with identical eligibility and time limits in both conditions."""
    trial = RecoveryTrial(config)  # A single state machine includes both efforts and all neutral samples.
    visible = case == "hints_on"  # Change only what is printed, never how cues are detected.
    print(f"Ready for {prompt.replace('_', ' ')}. Keep eyes open until NOW.", flush=True)  # Announce the cue first.
    start = acquisition.time.monotonic()  # Use the actual display clock rather than an assumed frame rate.
    for frame in acquisition.poll_window(receiver, hz, start, 2.0):  # Observe neutral before asking for movement.
        trial.observe({**frame, "phase": "arm"})  # Start collecting neutral evidence.
    first_fresh = next((r["t"] for r in trial.rows if r["fresh"]), float("inf"))  # Check the unsampled prefix.
    if trial.rows and first_fresh - start > receiver.stale_after_s + 1e-12:  # Check the beginning of the window.
        trial.rows[0]["valid"] = False  # Do not silently shorten the scheduled arming window after a stall.
    print(f"  NOW    {acquisition._CUES[prompt]}", flush=True)  # Same first cue for visible and silent trials.
    origin = acquisition.time.monotonic()  # All exported latencies refer to this first instruction.
    request = None  # Only the first invitation can extend this trial.
    retry = False  # Mark the retry window only after genuine neutral evidence.
    finished = False  # A later expression cannot create a second invitation.

    def observe_prompt(frame: dict) -> None:
        nonlocal request, retry, finished  # Persist the displayed episode through the optional extension.
        status = trial.observe({**frame, "phase": "retry" if retry else "prompt"})  # Score every actual poll.
        if finished:  # Preserve later wrong commands for scoring without issuing a third instruction.
            return  # Ignore any later request for advice.
        if request is None and trial.rows[-1]["requested"]:  # Ignore invitations that began before NOW.
            request = frame["t"]  # Register the same event in the silent condition.
            if visible:  # Silent trials keep identical deadlines.
                print("  RELAX  Open both eyes. Wait for AGAIN.", flush=True)  # No direction is suggested.
        elif request is not None and status["state"] == "retry" and not retry:  # Invite a single repeat.
            retry = True  # Subsequent frames belong to the requested second attempt.
            if visible:  # Leave the silent terminal unchanged.
                print("  AGAIN  Repeat the intended gesture once.", flush=True)  # Never reveal the model's guess.
        elif status["state"] in ("accepted", "expired", "cancelled"):  # Keep observing after the outcome.
            finished = True  # The full observation window is retained even after early confirmation.

    for frame in acquisition.poll_window(receiver, hz, origin, 1.5):  # Same response period as the original lab.
        observe_prompt(frame)  # Process each cue poll on its original clock.
    if request is not None:  # Give the two arms equal observation time after an eligible first attempt.
        end = request + trial.coach.RELEASE_S + trial.coach.RETRY_S + 1 / hz  # Include the last deadline tick.
        now = acquisition.time.monotonic()  # A stall cannot extend the scheduled end.
        for frame in acquisition.poll_window(receiver, hz, now, end - now):  # Use the remaining time only.
            observe_prompt(frame)  # The original controller continues through the middle relaxation.
    print("  STOP   Rest both eyes.", flush=True)  # Check for late restarts and commands that never released.
    release = acquisition.time.monotonic()  # Time release from the actual STOP instruction.
    last_fresh = -float("inf")  # A missed release tail must not grant recovery.
    for frame in acquisition.poll_window(receiver, hz, release, 1.0):  # Inspect the entire release tail.
        trial.observe({**frame, "phase": "release"})  # Consume the last real command before testing coverage.
        if trial.rows[-1]["fresh"]:  # Require new evidence after STOP.
            last_fresh = frame["t"]  # Cached samples cannot prove continued observation.
    if trial.rows and release + 1.0 - last_fresh > receiver.stale_after_s + 1e-12:  # Flag a truncated release window.
        trial.rows[-1]["valid"] = False  # Preserve the observed action but withhold credit across a gap.
    return trial.score(case, prompt, origin)  # Only derived cue-relative outcomes leave the in-memory observer.


def _live(seed: int, repeats: int, hz: int, port: int, config: FacialLocomotionConfig) -> list[dict]:
    """Balance one visible and one silent observation of every cue per randomized block."""
    # Disclose the local data policy before opening the receiver.
    print("Preview only. Saving outcomes and timings locally. No raw face samples are saved.", flush=True)
    # Give identical timing instructions to both groups.
    print("Hold comfortably for about one second, then relax. Some trials include hints.", flush=True)
    # Allow an unprompted repeat in the silent condition, too.
    print("If needed you may repeat once before STOP. After RELAX, wait for AGAIN.", flush=True)
    rng = random.Random(seed)  # Randomize cue order before observing any attempted gesture.
    schedule = [(case, cue) for case in ("hints_on", "hints_off") for cue in acquisition._CUES]  # Pair each cue twice.
    rows = []  # Collect scores only, with no reuse of gesture state between cues.
    with acquisition.connected_receiver(hz, port) as receiver:  # Always release the port, even on Ctrl+C.
        for block in range(repeats):  # Complete all ten trials before reshuffling.
            for i, (case, cue) in enumerate(rng.sample(schedule, len(schedule)), 1):  # Shuffle without replacement.
                print(f"\nBlock {block + 1}/{repeats}   Trial {i}/{len(schedule)}", flush=True)  # Hide assignment.
                rows.append(_capture(receiver, hz, config, case, cue))  # Score before advancing to the next cue.
    return rows  # The same submission format is used for both conditions.


def _summary(rows: list[dict]) -> dict:
    """Keep wrong directions separate from mere nonresponse, using all invited trials as denominator."""
    counts = Counter(row["result"] for row in rows)  # Exactly one outcome per cue.
    requests = sum(row["request_ms"] is not None for row in rows)  # Include interrupted or timed-out requests.
    hits = [row for row in rows if row["result"] == "recovered"]  # Only correct, released retries have a latency.
    return {  # Keep denominators and time costs explicit.
        "trials": len(rows),  # Keep the total exposure next to the number of requests.
        "requests": requests,  # Number of opportunities to relax after a conflict.
        "ready": sum(row["ready_ms"] is not None for row in rows),  # Number completing fresh neutral recovery.
        "turn_warnings": sum(row["check_turn_ms"] is not None for row in rows),  # A turn already occurred.
        "recovered": len(hits),  # Number of retries meeting every direction and timing check.
        "recovered_with_baseline_error": sum(row["baseline_wrong"] for row in hits),  # Preview is still unfiltered.
        "recovery_fraction": len(hits) / requests if requests else None,  # No estimate without an invitation.
        "median_from_cue_ms": median(row["retry_ms"] for row in hits) if hits else None,  # Include initial effort.
        "same_input_correct_among_recovered": sum(row["same_input_correct"] for row in hits),  # Full-trace control.
        "outcomes": dict(counts),  # Include early releases, interruptions and later wrong directions.
    }


def run_recovery(
    directory: Path, *, source: str, seed: int, repeats: int, hz: int, port: int, profile: Path | None
) -> dict:
    """Run the selected protocol and export the complete derived ledger, never input samples."""
    config, evidence = load_config(profile)  # Validate the profile before binding a live socket.
    if source == "osc":  # The default source has no network side effects.
        rows = _live(seed, repeats, hz, port, config)  # Only explicit OSC sessions bind to localhost.
    else:
        trials = retry_trials(seed, repeats, hz)  # Held, interrupted and absent second attempts all count.
        rows = [replay_recovery(case, cue, frames, config) for case, cue, frames in trials]  # Reset per cue.
    report = {  # Preserve sufficient metadata for a repeatable run.
        "source": source,  # Never describe scripted behavior as participant data.
        "seed": seed,  # Reproduce the schedule without persisting facial readings.
        "repeats": repeats,  # Each live block contains ten cues.
        "hz": hz,  # Target poll rate rather than measured packet delivery.
        "profile": "saved" if profile else "starter",  # Keep paths and profile values private.
        "squint_hold_evidence": evidence,  # Preserve the original calibration warning.
        "summary": _summary(rows),  # Include every eligible incident.
        "trials": rows,  # A single row covers both attempts and the final release.
    }
    if source == "osc":  # Scripted second gestures cannot estimate a human response to hints.
        report["conditions"] = {
            arm: _summary([row for row in rows if row["case"] == arm]) for arm in ("hints_on", "hints_off")
        }
    with (directory / "scores.json").open("x", encoding="utf-8") as stream:  # Avoid overwriting previous data.
        json.dump(report, stream, indent=2, allow_nan=False)  # Null represents an unavailable measurement.
    with (directory / "trials.csv").open("x", encoding="utf-8", newline="") as stream:  # Never replace an earlier run.
        writer = csv.DictWriter(stream, fieldnames=["trial", *rows[0]])  # Flat derived outcomes only.
        writer.writeheader()  # Preserve the units of all three elapsed times.
        for number, row in enumerate(rows, 1):  # Keep the actual randomized presentation order.
            writer.writerow({"trial": number, **row})  # Keep both efforts on one row.
    with (directory / "report.html").open("x", encoding="utf-8") as stream:  # Works without a web server.
        stream.write(render_retry_report(report))  # Render precisely the same outcome ledger.
    return report  # The CLI presents the denominator and time cost from the measured results.
