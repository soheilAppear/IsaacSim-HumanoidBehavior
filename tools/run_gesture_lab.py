# SPDX-License-Identifier: Apache-2.0

"""Compare eye gestures in preview. The default synthetic study needs only Python and this checkout."""

from __future__ import annotations

import argparse  # Require an explicit choice before opening a loopback receiver.
import csv  # Write one matched pair per row for later analysis.
import json  # Preserve typed outcomes, coverage and latency distributions.
from contextlib import closing  # Close the live generator if scoring aborts halfway through.
from datetime import datetime, timezone  # Give each local run its own sortable name.
from pathlib import Path  # Keep generated reports inside the checkout's ignored output folder by default.

from gesture_lab.acquisition import osc_trials  # Optional visual cues and loopback samples.
from gesture_lab.engine import run_trials  # Run the same preview engine in both modes.
from gesture_lab.report import render_report  # Produce a self-contained HTML report.
from gesture_lab.traces import synthetic_trials  # Default reproducible stress tests.

_OUTPUT = Path(__file__).resolve().parents[1] / "output/gesture_lab"  # No dependency on the caller's current directory.


def _export(directory: Path, report: dict) -> None:
    """Write scores only, keeping individual trials aligned across both views."""
    with (directory / "scores.json").open("x", encoding="utf-8") as stream:  # Exclusive creation avoids overwrites.
        json.dump(report, stream, indent=2, allow_nan=False)  # Keep absent measurements as JSON null.
    with (directory / "report.html").open("x", encoding="utf-8") as stream:  # A local file needs no server.
        stream.write(render_report(report))  # Render summary counts from the very same scores.
    fields = (  # Keep activation and continuous control separately filterable.
        "observed",
        "outcome",
        "armed",
        "latency_ms",
        "release_ms",
        "hold_ms",
        "held_at_release",
        "continuity",
    )
    columns = ["trial", "case", "prompt", "expected", "polls", "fresh", "coverage_ok", "vetoes", "cue_blockers"]
    for branch in ("baseline", "guarded"):  # Match the report's left-to-right comparison.
        columns.extend(f"{branch}_{key}" for key in (*fields, "unexpected"))
    with (directory / "trials.csv").open("x", encoding="utf-8", newline="") as stream:  # Use portable CSV newlines.
        writer = csv.DictWriter(stream, fieldnames=columns)  # Explicit names guard against adding private input fields.
        writer.writeheader()  # Keep the units alongside the measured values.
        for index, pair in enumerate(report["trials"], start=1):  # Preserve randomized presentation order.
            row = {key: pair[key] for key in ("case", "prompt", "polls", "fresh", "vetoes")}  # Common evidence.
            row.update(trial=index, expected=pair["baseline"]["expected"], coverage_ok=pair["baseline"]["coverage_ok"])
            details = sorted(pair["cue_blockers"].items())  # Keep comparable labels in a reproducible order.
            row["cue_blockers"] = "|".join(f"{key}={count}" for key, count in details)  # Fresh prompt samples only.
            for branch in ("baseline", "guarded"):  # The two arms never need a separate join key.
                score = pair[branch]  # Pick one set of derived outcomes.
                row.update({f"{branch}_{key}": score[key] for key in fields})  # Missing times become empty cells.
                row[f"{branch}_unexpected"] = "|".join(score["unexpected"])  # Preserve all wrong actions.
            writer.writerow(row)  # Never include the raw sample dictionary.


def main(argv: list[str] | None = None) -> int:
    """Run the requested study and show the principal tradeoff in the terminal."""
    parser = argparse.ArgumentParser(description=__doc__)  # Provide a discoverable command-line protocol.
    parser.add_argument("--source", choices=("synthetic", "osc"), default="synthetic", help="OSC is opt-in.")
    parser.add_argument("--seed", type=int, default=42, help="Shuffle order and synthetic noise seed.")
    parser.add_argument("--hz", type=int, default=60, help="Target polling frequency, 10 to 240 Hz.")
    parser.add_argument("--repeats", type=int, help="Complete blocks, default 10 synthetic or 1 OSC.")
    parser.add_argument("--port", type=int, help="Local Steam Link UDP port for OSC only, default 9015.")
    parser.add_argument("--profile", type=Path, help="Explicit local schema 1 eye profile, read only as stored.")
    parser.add_argument("--output-dir", type=Path, help="Create this new directory instead of a timestamped one.")
    parser.add_argument("--sweep", action="store_true", help="Add the starter-profile closure pulse experiment.")
    # Keep the recovery protocol separate from the original paired comparison.
    parser.add_argument("--recovery", action="store_true", help="Test a fresh gesture after ambiguous evidence.")
    args = parser.parse_args(argv)  # Reject misspelled source names and unknown flags.
    live = args.source == "osc"  # A saved profile alone must never enable a socket.
    repeats = args.repeats if args.repeats is not None else (1 if live else 10)  # Keep a first guided run short.
    if repeats < 1 or not 10 <= args.hz <= 240:  # Validate before acquiring input or reserving output.
        parser.error("Use positive repeats and a rate between 10 and 240 Hz.")
    if args.port is not None and (not live or not 1 <= args.port <= 65535):  # Never silently ignore a port option.
        parser.error("--port requires --source osc and a UDP port between 1 and 65535.")
    if args.sweep and args.recovery:  # Pulse widths and repeated attempts use different trial designs.
        parser.error("Run --recovery and --sweep as separate studies.")  # No mixed trial ledger.
    if args.sweep and (live or args.profile):  # The sensitivity chart models fixed starter markers.
        parser.error("--sweep requires synthetic input and the starter profile.")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")  # Separate runs even within one second.
    study = f"recovery-{args.source}" if args.recovery else args.source  # Keep unrelated protocols separate.
    directory = args.output_dir or _OUTPUT / f"{study}-{stamp}"  # A custom folder must also be new.
    try:
        directory.mkdir(parents=True, exist_ok=False)  # Fail before a guided session if the destination exists.
        if args.recovery:  # Run one uninterrupted preview through the second attempt and final release.
            from gesture_lab.retry_study import run_recovery  # Keep the normal paired protocol independent.

            session = run_recovery(  # Reserve one controller timeline for each cue.
                directory,  # Use the same exclusive output policy for all protocols.
                source=args.source,  # A synthetic session never opens a receiver.
                seed=args.seed,  # Record this value for replay.
                hz=args.hz,  # Poll all trials at the same target rate.
                repeats=repeats,  # Complete blocks only.
                port=args.port or 9015,  # Bind only for an explicit OSC session.
                profile=args.profile,  # Keep the selected calibration read-only.
            )
            if session["squint_hold_evidence"] in ("unknown", "short"):  # Retain legacy profile guidance.
                # A stored threshold cannot prove a continuous hold.
                print("The saved profile lacks a verified hold for this timer. Recheck in full preview calibration.")
            summary = session["summary"]  # Include interruptions and wrong responses in the request count.
            print(  # Include errors and nonresponses alongside successful retries.
                # Keep the request denominator visible.
                f"Trials {summary['trials']}, retry requests {summary['requests']}, "
                f"ready {summary['ready']}, recovered {summary['recovered']}, "  # Separate neutral and success.
                # A wrong second effort counts as failure.
                f"wrong retries {summary['outcomes'].get('wrong_retry', 0)}, "
                # Report late warnings separately from missing first responses.
                f"turn warnings {summary['turn_warnings']}, misses without advice {summary['outcomes'].get('miss', 0)}"
            )
            print(f"Recovery report     {directory / 'report.html'}")  # Local report contains derived results only.
            return 0  # No second acquisition or standard paired export for this trial format.
        if live:  # Print data-handling details before opening a receiver.
            print("Preview only. Watch this terminal. Saving cue outcomes and times locally, without face weights.")
            trials = osc_trials(args.seed, repeats, args.hz, args.port or 9015)  # Defer binding until validation.
        else:
            trials = synthetic_trials(args.seed, repeats, args.hz)  # No headset, receiver, or simulator needed.
        with closing(trials):  # Ensure immediate socket cleanup even if recognition raises.
            report = run_trials(
                trials, source=args.source, seed=args.seed, hz=args.hz, repeats=repeats, profile=args.profile
            )
        _export(directory, report)  # Only completed sessions produce a paired score report.
        if args.sweep:  # Run the independent duration experiment only on request.
            from gesture_lab.sensitivity import write_sensitivity  # Avoid loading the optional chart in live mode.

            write_sensitivity(directory)  # Export model responses at eight sampling rates.
            print(f"Pulse experiment    {directory / 'sensitivity.html'}")
    except KeyboardInterrupt:  # A wearer can cancel with Ctrl+C.
        print("Session interrupted. No further trials will run.")
        return 130
    except (OSError, ValueError, RuntimeError) as error:  # Include path, port and profile issues in CLI diagnostics.
        parser.exit(2, f"Gesture lab stopped. {error}\n")
    if report["squint_hold_evidence"] in ("unknown", "short"):  # Do not infer a valid hold from a stored threshold.
        print("The saved profile lacks a verified hold for this timer. Recheck in full preview calibration.")
    for branch in ("baseline", "guarded"):  # Report misses beside avoided turns.
        scores = report[branch]
        print(
            f"{branch.title():<10} {scores['correct']}/{scores['trials']} correct, "
            f"squints with a turn {scores['squint_turns']}, misses {scores['outcomes']['miss']}, "
            f"coverage gaps {scores['invalid']}, unarmed {scores['unarmed']}"
        )
    print(f"Paired report       {directory / 'report.html'}")  # Point directly to the offline results.
    return 0  # A stress case failing recognition is data, not a tool error.


if __name__ == "__main__":  # Importing the module never opens a socket or creates a report.
    raise SystemExit(main())  # Propagate argument, capture and export errors to the calling shell.
