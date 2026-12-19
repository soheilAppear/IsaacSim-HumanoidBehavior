# SPDX-License-Identifier: Apache-2.0

"""Inspect a completed G1 eye check, a native validation run or a controlled offline comparison."""

from __future__ import annotations

import argparse  # Require an explicit source, especially for a live session.
import io  # Hold the selected summary in memory, without writing an intermediate JSON file.
import json  # Read the same structured evidence from Kit or a native replay.
from contextlib import redirect_stderr, redirect_stdout  # Do not echo a Kit exception or unrelated diagnostics.
from pathlib import Path  # Create an HTML report only when explicitly requested.

from gesture_lab.study_report import render  # Export only whitelisted counts, decisions and relative timings.


def _live_study(*, carry: bool = False) -> dict:
    """Ask the project's existing local Kit helper for the study summary alone."""
    import kit_exec  # Neither the demo nor an archived validation needs a running simulator.

    output = io.StringIO()  # Capture just the response to a fixed read-only expression.
    code = "import json; print(json.dumps(EX.facial_locomotion_status().get('practice_study')))"
    if carry:  # Neither the output filename nor any other user input enters the remote expression.
        code = "import json; print(json.dumps(EX.delivery_challenge_status().get('carry_eyes')))"
    with redirect_stdout(output), redirect_stderr(io.StringIO()):  # Keep raw helper errors out of the report.
        status = kit_exec.execute(code, kit_exec.DEFAULT_HOST, kit_exec.DEFAULT_PORT, 5.0)  # Loopback only.
    if status:  # Never fall back to a synthetic result on connection or evaluation failure.
        raise ValueError("Could not read the running humanoid. Check the local Isaac session and study launcher.")
    study = json.loads(output.getvalue())  # The renderer validates the requested schema before writing.
    if carry and study is None:  # Do not mistake a disabled observer for an empty cohort.
        raise ValueError("No delivery eye check is active. Start launch_carry_check.bat and load the delivery.")
    return study  # A live delivery may still be in progress.


def _carry_validation(path: Path, number: int) -> dict:
    """Select one round after checking both delivery and eye results in a two-round native replay."""
    from gesture_lab.carry_report import verify_scripted_round  # Share the native crossover assertions.

    report = json.loads(path.read_text(encoding="utf-8"))  # No Kit import or network request for an archive.
    flags = ("passed", "check_release", "check_eyes")  # Reject a successful run of a different protocol.
    if not isinstance(report, dict) or any(report.get(key) is not True for key in flags):
        raise ValueError("Choose a successful --check-release --check-eyes delivery.json file.")
    checks, studies = report.get("release_checks"), report.get("carry_eyes")  # Require the paired reset check.
    if any(not isinstance(group, list) or len(group) != 2 for group in (checks, studies)):
        raise ValueError("Both scripted deliveries must be present.")
    for index, (check, study) in enumerate(zip(checks, studies, strict=True), 1):
        if (
            not isinstance(check, dict)
            or type(check.get("round")) is not int
            or check["round"] != index
            or check.get("passed") is not True
        ):
            raise ValueError("Missing or out-of-order release results.")
        verify_scripted_round(study, index)  # Reject corruption in the selected round or its control.
    return studies[number - 1]  # Keep the reversed dropout independent of the first round.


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
    if "study_packet_timing" in report:  # Earlier native files retain their own observation format.
        study["packet_timing"] = report["study_packet_timing"]  # The renderer checks all six fields.
    if report.get("follow_up") is True:  # Require the native check to include the requested extra observations.
        study["follow_up"] = report["study_follow_up"]  # The renderer separately validates the source links.
    elif "study_follow_up" in report:  # Never suppress recorded errors through a mismatched method flag.
        raise ValueError("Check the follow-up setting in the validation file.")
    return study  # Older ten-prompt reports require no migration.


def _summary(args: argparse.Namespace) -> tuple[str, str]:
    """Prepare both output formats before creating anything on disk."""
    if args.carry_demo or args.carry_validation or args.carry_live:
        from gesture_lab.carry_report import render_carry  # Keep moving and stationary results visibly distinct.

        if args.carry_demo:
            from gesture_lab.carry_replay import carry_demo  # Pure preview. No Kit or personal profile.

            return render_carry(carry_demo(), "demo")  # Compare constant and effort-specific losses.
        if args.carry_validation:
            number = args.round or 1  # Make the default round visible in the generated report.
            return render_carry(_carry_validation(args.carry_validation, number), f"validation_{number}")
        return render_carry(_live_study(carry=True), "live")  # Never start tracking from the report command.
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
    sources.add_argument("--audit-split", action="store_true", help="Vary the delay between eye and mouth packets.")
    sources.add_argument("--carry-demo", action="store_true", help="Compare gaze loss before and during a squint.")
    sources.add_argument("--carry-live", action="store_true", help="Read the opt-in local delivery eye check.")
    sources.add_argument("--carry-validation", type=Path, help="Read an Isaac Sim --check-eyes delivery.json.")
    parser.add_argument("--round", type=int, choices=(1, 2), help="Choose the scripted delivery (default 1).")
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
    if args.round is not None and not args.carry_validation:  # A live study observes only the current delivery.
        parser.error("--round requires --carry-validation.")
    if args.verify_turns and not args.demo:  # Never relabel live or archived decisions with a different rule.
        parser.error("--verify-turns requires --demo. Choose the study launcher option for a headset run.")
    if args.follow_up and not args.verify_turns:  # Reject before loading a profile or connecting to local Kit.
        parser.error("--follow-up requires --demo --verify-turns.")
    if args.profile and not (args.demo or args.compare_turns or args.map_closures):  # Recorded settings are fixed.
        parser.error("--profile requires --demo, --compare-turns or --map-closures.")
    if args.html and (args.html.suffix.lower() != ".html" or args.html.exists()):  # Reject before reading Kit.
        parser.error("Choose a new .html filename.")
    try:
        failed = False  # Observational scores by themselves cannot fail an experiment.
        if args.audit_split:  # This synthetic replay has a known outcome for every input sequence.
            from gesture_lab.split_audit import audit_split  # Decode OSC bundles locally without a socket.
            from gesture_lab.split_report import render_split  # Show failures even when run from a test job.

            audit = audit_split()  # No Kit, network or wearer profile.
            console, page = render_split(audit)  # Preserve the mismatches for offline investigation.
            failed = bool(audit["failed"])  # Make a changed controller response visible to automation.
        else:
            console, page = _summary(args)  # Use the same exclusive output policy for every source.
        if args.html:  # Printing a result never implicitly saves a wearer's exercise.
            args.html.parent.mkdir(parents=True, exist_ok=True)  # Permit a fresh ignored output directory.
            with args.html.open("x", encoding="utf-8") as file:  # Prevent a race from overwriting existing files.
                file.write(page)  # Save a standalone artifact with no network dependencies.
        print(console)  # Include all ten trial outcomes even when writing HTML.
    except (KeyError, TypeError, json.JSONDecodeError):  # Never echo unexpected keys from a malformed payload.
        parser.exit(2, "Eye check stopped. The source does not contain a recognized study summary.\n")
    except OSError:  # File exceptions can include a private path or account name.
        parser.exit(2, "Eye check stopped. Check the input file and access to the output directory.\n")
    except (ValueError, RuntimeError) as error:  # Surface actionable coverage problems.
        parser.exit(2, f"Eye check stopped. {error}\n")
    return int(failed)  # A protocol mismatch exits 1. Input or export failures exit 2 above.


if __name__ == "__main__":
    raise SystemExit(main())  # Preserve failures for scripted validation.
