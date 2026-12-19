# SPDX-License-Identifier: Apache-2.0

"""Inspect a completed G1 eye check, a native validation run or a controlled offline comparison."""

from __future__ import annotations

import argparse  # Require an explicit source, especially for a live session.
import io  # Hold the selected summary in memory, without writing an intermediate JSON file.
import json  # Read the same structured evidence from Kit or a native replay.
from contextlib import redirect_stderr, redirect_stdout  # Do not echo a Kit exception or unrelated diagnostics.
from pathlib import Path  # Create an HTML report only when explicitly requested.

from gesture_lab.study_report import render  # Export only whitelisted counts, decisions and relative timings.


def _live_study() -> dict:
    """Ask the project's existing local Kit helper for the study summary alone."""
    import kit_exec  # Neither the demo nor an archived validation needs a running simulator.

    output = io.StringIO()  # Capture just the response to a fixed read-only expression.
    code = "import json; print(json.dumps(EX.facial_locomotion_status().get('practice_study')))"
    with redirect_stdout(output), redirect_stderr(io.StringIO()):  # Keep raw helper errors out of the report.
        status = kit_exec.execute(code, kit_exec.DEFAULT_HOST, kit_exec.DEFAULT_PORT, 5.0)  # Loopback only.
    if status:  # Never fall back to a synthetic result on connection or evaluation failure.
        raise ValueError("Could not read the running humanoid. Check the local Isaac session and study launcher.")
    return json.loads(output.getvalue())  # The renderer rejects absent and unfinished runs.


def _validation(path: Path) -> dict:
    """Select the ten scored rows from a successful scripted Isaac Sim run."""
    report = json.loads(path.read_text(encoding="utf-8"))  # The large native log stays on this computer.
    if (
        not isinstance(report, dict)
        or report.get("passed") is not True
        or report.get("study_preview_passed") is not True
    ):
        raise ValueError("Choose a successful native --study-preview validation JSON file.")
    return {"phase": "complete", "results": report.get("study_results")}  # Drop paths and other session data.


def main(argv: list[str] | None = None) -> int:
    """Print an exercise summary and optionally create a new self-contained HTML report."""
    parser = argparse.ArgumentParser(description=__doc__)  # Show the three distinct sources in command help.
    sources = parser.add_mutually_exclusive_group(required=True)  # A local file never implies a live connection.
    sources.add_argument("--demo", action="store_true", help="Run eight rates and four scripted conditions offline.")
    sources.add_argument(
        "--live", action="store_true", help="Read the finished check in the running local Isaac scene."
    )
    sources.add_argument("--validation", type=Path, help="Read an existing --study-preview validator JSON.")
    parser.add_argument("--profile", type=Path, help="Use this local schema 1 profile for the offline demo only.")
    parser.add_argument("--html", type=Path, help="Write a new, local .html file. Existing files are protected.")
    args = parser.parse_args(argv)  # Refuse mixed or implicit input sources.
    if args.profile and not args.demo:  # A recorded result cannot be rescored using different settings.
        parser.error("--profile requires --demo.")
    if args.html and (args.html.suffix.lower() != ".html" or args.html.exists()):  # Reject before reading Kit.
        parser.error("Choose a new .html filename.")
    try:
        demo = None  # A completed session has no synthetic control matrix.
        if args.demo:
            from gesture_lab.study_replay import experiment  # Only this path constructs a preview controller.

            demo = experiment(args.profile)  # Keep optional legacy adjustments entirely in memory.
            study = demo["study"]  # Report one representative run alongside the paired matrix.
            profile = "saved profile" if args.profile else "starter"  # Never print the selected path.
            source = f"Scripted pulse and missing rays · {demo['hz']} Hz · {profile}"
            if demo["evidence"] in ("unknown", "short"):  # Historical amplitude alone cannot prove a hold.
                source += " · Recheck full eye calibration. Saved hold duration is short or unknown."
        elif args.validation:
            study = _validation(args.validation)  # Native replays are always labeled as scripted.
            source = "Scripted Isaac Sim validation"  # No implication of wearer input.
        else:
            study = _live_study()  # Query the existing local session once, without polling a receiver.
            source = "Local Isaac Sim session"  # Sensor provenance cannot be inferred from this summary.
        console, page = render(study, source, demo)  # Finish validation before creating a report.
        if args.html:  # Printing a result never implicitly saves a wearer's exercise.
            args.html.parent.mkdir(parents=True, exist_ok=True)  # Permit a fresh ignored output directory.
            with args.html.open("x", encoding="utf-8") as file:  # Prevent a race from overwriting existing files.
                file.write(page)  # Save a standalone artifact with no network dependencies.
        print(console)  # Include all ten trial outcomes even when writing HTML.
    except (KeyError, TypeError, json.JSONDecodeError):  # Never echo unexpected keys from a malformed payload.
        parser.exit(2, "Eye check stopped. The source does not contain a recognized study summary.\n")
    except (OSError, ValueError, RuntimeError) as error:  # Surface actionable coverage or I/O problems.
        parser.exit(2, f"Eye check stopped. {error}\n")
    return 0  # Successful export does not certify suitability for movement.


if __name__ == "__main__":
    raise SystemExit(main())  # Preserve failures for scripted validation.
