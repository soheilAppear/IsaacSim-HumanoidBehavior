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
    study = {  # Drop all paths, measurements and other session data.
        "phase": "complete",  # The validator passed every required phase.
        "results": report.get("study_results"),  # Export only the ten rows.
        "verify_turns": report.get("verify_turns") is True,  # Do not pool two different controller settings.
    }
    if report.get("follow_up") is True:  # Require the native check to include the requested extra observations.
        study["follow_up"] = report["study_follow_up"]  # The renderer separately validates the source links.
    elif "study_follow_up" in report:  # Never suppress recorded errors through a mismatched method flag.
        raise ValueError("Check the follow-up setting in the validation file.")
    return study  # Older ten-prompt reports require no migration.


def _summary(args: argparse.Namespace) -> tuple[str, str]:
    """Prepare both output formats before creating anything on disk."""
    if args.audit_holds:  # This experiment depends only on synthetic capture order.
        from gesture_lab.hold_audit import audit_holds  # Fit and replay each independent pair.
        from gesture_lab.hold_report import render_audit  # Report decisions and mark intervals only.

        return render_audit(audit_holds())  # Never mix a saved wearer's settings with synthetic refits.
    if args.map_closures:  # Isolate one source of interference without changing a profile.
        from gesture_lab.closure_map import map_closures  # Sweep synthetic closures on both previews.
        from gesture_lab.closure_report import render_map  # Show observed responses at every input level.
        from gesture_lab.engine import load_config  # Use the same profile checks as the scripted study.

        config, evidence = load_config(args.profile, as_launched=True)  # Never write a legacy adjustment.
        return render_map(map_closures(config), evidence)  # Keep all local paths out of the report.
    if args.compare_turns:  # Keep the alternative controller experiment independent of a real wearer.
        from gesture_lab.engine import load_config  # Use effective markers without saving a legacy migration.
        from gesture_lab.turn_experiment import compare_timing, compare_turns  # Fixed and shifted poll clocks.
        from gesture_lab.turn_report import render_comparison  # Show abstentions, lost winks and added latency.

        config, evidence = load_config(args.profile, as_launched=True)  # No application or receiver is needed.
        regular = compare_turns(config)  # Aligned pulses and fixed-rate control trials.
        timing = compare_timing(config)  # Repeat with timestamp jitter and onsets between polls.
        return render_comparison(regular, evidence, timing)  # Never pass a private filename to the renderer.
    demo = None  # A completed session has no synthetic control matrix.
    if args.demo:
        from gesture_lab.study_replay import experiment  # Simulate each pre-cue and prompt on a real preview.

        demo = experiment(args.profile, verify_turns=args.verify_turns, follow_up=args.follow_up)  # Local replay.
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
    if isinstance(study, dict) and study.get("verify_turns") is True:  # Label the nondefault comparison.
        source += " · Turn verification enabled"  # Prevent experimental scores being read as ordinary ones.
    return render(study, source, demo)  # Finish validation before creating a report.


def main(argv: list[str] | None = None) -> int:
    """Print an exercise summary and optionally create a new self-contained HTML report."""
    parser = argparse.ArgumentParser(description=__doc__)  # Show all supported inputs in command help.
    sources = parser.add_mutually_exclusive_group(required=True)  # A local file never implies a live connection.
    sources.add_argument("--demo", action="store_true", help="Run eight rates and four scripted conditions offline.")
    sources.add_argument("--compare-turns", action="store_true", help="Measure false turns and missed winks offline.")
    sources.add_argument("--map-closures", action="store_true", help="Vary one scripted eye closure at a time.")
    sources.add_argument("--audit-holds", action="store_true", help="Reorder identical packets in synthetic fits.")
    sources.add_argument(
        "--live", action="store_true", help="Read the finished check in the running local Isaac scene."
    )
    sources.add_argument("--validation", type=Path, help="Read an existing --study-preview validator JSON.")
    parser.add_argument(  # A live or saved run already chose its own controller at startup.
        "--verify-turns", action="store_true", help="Run --demo with an ordinary and a verified preview together."
    )
    parser.add_argument(  # This never changes a recorded run or an already active headset session.
        "--follow-up", action="store_true", help="Retest missed holds and stable controls in --demo --verify-turns."
    )
    parser.add_argument("--profile", type=Path, help="Use a local schema 1 profile for an offline experiment.")
    parser.add_argument("--html", type=Path, help="Write a new, local .html file. Existing files are protected.")
    args = parser.parse_args(argv)  # Refuse mixed or implicit input sources.
    if args.verify_turns and not args.demo:  # Never relabel live or archived decisions with a different rule.
        parser.error("--verify-turns requires --demo. Choose the study launcher option for a headset run.")
    if args.follow_up and not args.verify_turns:  # Reject before loading a profile or connecting to local Kit.
        parser.error("--follow-up requires --demo --verify-turns.")
    if args.profile and not (args.demo or args.compare_turns or args.map_closures):  # Recorded settings are fixed.
        parser.error("--profile requires --demo, --compare-turns or --map-closures.")
    if args.html and (args.html.suffix.lower() != ".html" or args.html.exists()):  # Reject before reading Kit.
        parser.error("Choose a new .html filename.")
    try:
        console, page = _summary(args)  # Use the same exclusive output policy for every source.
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
