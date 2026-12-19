# SPDX-License-Identifier: Apache-2.0

"""Check three G1 eye-control experiments locally without launching Isaac or reading a wearer profile."""

from __future__ import annotations

import argparse  # There are no implicit live inputs.
import json  # Read only the native validation archives explicitly selected by the caller.
from html import escape  # Treat experiment descriptions as text, never executable markup.
from pathlib import Path  # Write only to an explicitly requested new directory.

from gesture_lab.carry_replay import carry_demo  # Use the four scripted hand and gaze conditions.
from gesture_lab.carry_report import render_carry  # Validate each window before showing it.
from gesture_lab.hold_audit import audit_holds  # Compare fits and decisions on reordered captures.
from gesture_lab.hold_report import _agrees, render_audit  # Use the same acceptance rule as the detailed matrix.
from gesture_lab.split_audit import audit_split  # Feed in-memory OSC bundles to the production receiver.
from gesture_lab.split_report import render_split  # Include case-level explanations for timing failures.
from gesture_lab.study_report import render, report_page  # Keep the shared offline layout and content policy.
from run_eye_study import _carry_validation, _validation  # Recheck both native formats before including them.


def _carry_matches(study: dict) -> int:
    """Score each known intervention independently so equal averages cannot hide swapped conditions."""
    expected = (("free", 0, 0), ("free", 7, 7), ("supported", 0, 0), ("supported", 0, 7))
    if (
        study["mode"] != "preview"  # Require the motionless demo.
        or not study["complete"]  # Never count a partial demonstration.
        or study["limited"]
        or len(study["rows"]) != len(expected)
        or any(study["excluded"].values())  # A dropped observation should never improve the result.
    ):
        return 0
    correct = 0  # Count the intended pose, both denominators and all responses on the same pair.
    for row, intervention in zip(study["rows"], expected, strict=True):
        measured = row["support"], row["baseline_missing"], row["tight_missing"]
        counts = row["baseline_samples"] == row["tight_samples"] == 14  # Distinct 25 Hz samples.
        action = row["forward"] and not row["turn"] and not row["other"]  # Reject competing commands too.
        correct += int(measured == intervention and counts and action)
    return correct


def _collect(
    study_path: Path | None, carry_path: Path | None, split_path: Path | None
) -> tuple[bool, list[str], dict[str, str]]:
    """Prepare a complete set of local pages in memory before attempting any file creation."""
    pages = {}  # All filenames and links come from the program, never a supplied path.
    optional = []  # Native observations do not alter the scores of the synthetic checks.
    if split_path is not None:  # Recheck real callback timing separately from the pure Python matrix.
        from gesture_lab.native_split_report import render_native_split  # No Kit or receiver dependencies.

        native = json.loads(split_path.read_text(encoding="utf-8"))  # Do not embed the raw native archive.
        pages["split-native.html"] = render_native_split(native)  # Export only validated, bounded evidence.
        optional.append(("split-native.html", "Six eye deadlines and measured base motion"))
    if study_path is not None:
        study = _validation(study_path)  # Require the native study success flags and validated trial rows.
        method = "Scripted Isaac Sim validation"  # Identify the ordinary and paired previews correctly.
        if study["verify_turns"]:
            method += " · Turn verification enabled"
        pages["guided.html"] = render(study, method)[1]  # Keep all ten outcomes and any follow-up together.
        optional.append(("guided.html", "Guided exercise and follow-up" if "follow_up" in study else "Guided exercise"))
    if carry_path is not None:
        for number in (1, 2):  # Each hand assignment must keep its own sign and denominator.
            observation = _carry_validation(carry_path, number)  # Check both deliveries before export.
            filename = f"delivery-{number}.html"  # A local file name never appears in another report.
            pages[filename] = render_carry(observation, f"validation_{number}")[1]
            optional.append((filename, f"Delivery round {number}"))

    split = audit_split()  # Each scripted clock, expression and control mode gets its own fresh receiver.
    pages["split.html"] = render_split(split)[1]  # Count a case once even if several assertions failed.
    timings = sum(not row["issues"] for row in split["rows"]) if len(split["rows"]) == 768 else 0
    holds = audit_holds()  # Each row contains two orders of the identical set of bilateral samples.
    pages["holds.html"] = render_audit(holds)[1]  # The renderer checks the pair structure and missing cells.
    matched = sum(_agrees(row["phase"], row[key]) for row in holds for key in ("grouped", "scattered"))
    if len(holds) != 48:  # Do not reward incomplete or enlarged matrices with coincidentally matching totals.
        matched = 0
    carry = carry_demo()  # This demo scripts the hand labels and never claims a physical lift.
    pages["carry-demo.html"] = render_carry(carry, "demo")[1]  # Report which interval lost gaze.
    checks = (
        ("split.html", "Eye and mouth timing", timings, 768, "Was the correct action published at the right time?"),
        ("holds.html", "Calibration and holds", matched, 96, "Did each fit agree with the ordinary preview decision?"),
        ("carry-demo.html", "Gaze during tightening", _carry_matches(carry), 4, "Did we recover the scripted loss?"),
    )
    lines, cards = [], []  # The terminal and report use the same verified counts.
    passed = sum(score == total for _, _, score, total, _ in checks)  # Do not pool the three denominators.
    for filename, title, score, total, question in checks:
        verdict = "Pass" if score == total else "Review"  # Text makes failures visible independently of color.
        color = "#046752" if score == total else "#9d3d19"
        lines.append(f"{title} | {score}/{total} | {verdict}")
        cards.append(
            '<article style="display:flex;flex-direction:column;padding:22px;background:white;border-radius:15px">'
            f'<b style="color:{color};font-size:14px">{verdict}</b>'
            f'<strong style="font-size:32px;letter-spacing:-.03em">{score}/{total}</strong>'
            f'<h2 style="font-size:19px;margin:.4em 0">{escape(title)}</h2><p>{escape(question)}</p>'
            f'<a style="margin-top:auto;color:#075e71" href="{filename}">Inspect {escape(title.lower())}</a></article>'
        )
    body = '<div style="display:grid;gap:14px;grid-template-columns:repeat(auto-fit,minmax(min(270px,100%),1fr));'
    body += 'margin:24px 0">' + "".join(cards) + "</div>"  # Stack cards on narrow screens.
    if optional:  # Only show links to validations actually supplied by the operator.
        body += "<h2>Scripted Isaac Sim runs</h2><p>Listed separately from the three software checks.</p><ul>"
        for filename, title in optional:
            body += f'<li><a style="color:#075e71" href="{filename}">{escape(title)}</a></li>'
            lines.append(f"Isaac Sim | {title} | Included")  # Do not infer perfection from a validated exercise.
        body += "</ul>"
    body += "<h2>What to check in preview</h2><p>Compare a gentle squint with each wink. Check whether Forward, "
    body += "a turn or no action appears. Then compare missing gaze rays during rest and the gesture.</p>"
    title = f"{passed} of 3 software checks passed"  # Keep each experiment independent.
    pages["index.html"] = report_page(
        title,
        "Offline results",
        "These checks replay known inputs. A pass means the software reproduced the expected response.",
        body,
        footer="No headset, saved wearer profile or network input was used. Wearer accuracy remains unmeasured.",
    )
    return passed == len(checks), [title, *lines], pages


def main(argv: list[str] | None = None) -> int:
    """Print the checks and optionally write their linked pages to a new folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, help="Create this new directory and open index.html manually.")
    parser.add_argument("--study-validation", type=Path, help="Include an existing scripted --study-preview JSON.")
    parser.add_argument("--split-validation", type=Path, help="Include an existing scripted --split-preview JSON.")
    parser.add_argument("--carry-validation", type=Path, help="Include both rounds from a --check-eyes delivery.json.")
    args = parser.parse_args(argv)  # No live option, external program or implicit search for private sources.
    folder = args.output_dir
    if folder is not None and (folder.exists() or folder.is_symlink()):
        parser.error("Choose a new report directory.")  # Even an empty existing directory is protected.
    try:
        ok, lines, pages = _collect(args.study_validation, args.carry_validation, args.split_validation)
        if folder is not None:
            folder.mkdir(parents=True, exist_ok=False)  # Recheck on creation if another process won a race.
            for name, html in pages.items():  # The index is last, so it never links to unfinished reports.
                with (folder / name).open("x", encoding="utf-8") as output:
                    output.write(html)  # Never overwrite output from a previous run.
            lines.append("Open index.html in the new report directory.")
        print("\n".join(lines))  # The console is sufficient for an automated local check.
    except (ValueError, KeyError, TypeError, RuntimeError, OSError):
        parser.exit(2, "Eye checks stopped. Check the validation files and access to a new output directory.\n")
    return int(not ok)  # A measured regression retains its report and produces exit status one.


if __name__ == "__main__":
    raise SystemExit(main())  # Preserve the outcome for PowerShell and other callers.
