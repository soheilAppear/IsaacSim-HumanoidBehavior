# SPDX-License-Identifier: Apache-2.0

"""Exercise the real gesture lab CLI and compare its offline exports."""

from __future__ import annotations

import csv  # Read exported columns with the same newline rules on each platform.
import json  # Verify typed scores independently of their display formatting.
import subprocess  # Keep the socket audit hook local to a short-lived interpreter.
import sys  # Launch the same Python version that is running the tests.
import unittest  # Require only the standard library.
from pathlib import Path  # Resolve the CLI regardless of the discovery directory.
from tempfile import TemporaryDirectory  # Never write into an existing experiment folder.
from xml.etree import ElementTree  # The generated chart table is a self-contained XML fragment.

_TOOLS = Path(__file__).resolve().parents[1]  # Import the checkout's CLI, including its real preview backend.
_CLI = """
import runpy, sys  # Enter the actual __main__ block after installing the observer.
def reject_network(event, args):
    if event.startswith("socket."):  # Even constructing an unbound socket is unexpected here.
        raise AssertionError(event)
sys.addaudithook(reject_network)  # Observe imports, recognition and export without replacing any runtime code.
sys.path.insert(0, ".")  # The isolated child's working directory is tools/.
runpy.run_module("run_gesture_lab", run_name="__main__", alter_sys=True)  # Preserve normal argument handling.
"""


def _rows(path: Path) -> list[dict]:
    """Return CSV records after closing the file so Windows can remove the temporary directory."""
    with path.open(encoding="utf-8", newline="") as stream:  # Keep quoted fields intact.
        return list(csv.DictReader(stream))  # Use column names to compare recordings.


class TestGestureLabExport(unittest.TestCase):
    """Check reproducibility, privacy and consistency through the public command line."""

    def setUp(self) -> None:
        work = TemporaryDirectory()  # Keep even the error cases isolated from prior experiments.
        self.addCleanup(work.cleanup)  # Close the directory after assertions or failures.
        self.root = Path(work.name)  # Each run must create its own subdirectory.

    def _run(self, folder: Path, *flags: str, expected: int = 0) -> None:
        """Require the documented exit status and reject socket activity."""
        result = subprocess.run(
            [sys.executable, "-I", "-B", "-c", _CLI, "--output-dir", str(folder), *flags],  # Skip bytecode writes.
            cwd=_TOOLS,  # Load the tested checkout without ambient PYTHONPATH entries.
            capture_output=True,  # Report diagnostics when the command fails unexpectedly.
            timeout=60,  # Never leave an accidental live acquisition waiting for input.
        )
        self.assertEqual(result.returncode, expected, result.stderr.decode(errors="replace"))  # Catch audit failures.

    def test_synthetic_exports_match_and_repeat_without_network(self) -> None:
        """Compare both complete replays byte for byte and verify the primary report against each trial."""
        first, second = self.root / "first run", self.root / "second run"  # Include spaces in output paths.
        for folder in (first, second):  # Omit --source to exercise the safe default.
            self._run(folder, "--repeats", "1", "--hz", "30", "--seed", "19")
        files = {"scores.json", "trials.csv", "report.html"}  # No extra recording or sensitivity files.
        self.assertEqual({p.name for p in first.iterdir()}, files)  # Require explicit opt-in to the sweep.
        for name in files:  # Catch timestamps and paths that would break identical replays.
            payload = (first / name).read_bytes()
            self.assertEqual(payload, (second / name).read_bytes(), name)  # Check actual bytes, including newlines.
            self.assertNotIn(self.root.name.encode(), payload)  # Do not include the private output path.
            self.assertNotRegex(payload, rb"weights|EyesClosed|LidTightener|profile_path|[A-Za-z]:[\\/]")  # No inputs.
        report = json.loads((first / "scores.json").read_text(encoding="utf-8"))  # Inspect the typed score ledger.
        self.assertEqual((report["source"], report["profile"]), ("synthetic", "starter"))  # No implicit profile.
        self.assertEqual((report["seed"], report["hz"], report["repeats"]), (19, 30, 1))  # Preserve parameters.
        pairs = report["trials"]  # The random order is shared across both exports.
        rows = _rows(first / "trials.csv")  # Compare each pair by position and cue.
        self.assertEqual(len(rows), len(pairs))  # Prevent zip from concealing a missing row.
        html = (first / "report.html").read_text(encoding="utf-8")  # Check displayed counts independently.
        self.assertIn(f"{len(pairs)} paired trials", html)  # Every prompt must reach the report.
        for index, (row, pair) in enumerate(zip(rows, pairs), 1):  # Trial numbers are one-based.
            self.assertEqual(int(row["trial"]), index)  # Check presentation order.
            counts = dict(item.split("=") for item in row["cue_blockers"].split("|") if item)  # Parse all labels.
            self.assertEqual({k: int(v) for k, v in counts.items()}, pair["cue_blockers"])  # Counts match JSON.
            for key in ("case", "prompt", "polls", "fresh", "vetoes"):  # Compare shared evidence.
                self.assertEqual(row[key], str(pair[key]), key)
            for key in ("expected", "coverage_ok"):  # These scoring inputs are common to both modes.
                self.assertEqual(row[key], str(pair["baseline"][key]), key)
            for mode in ("baseline", "guarded"):  # Check even the missing timing fields and multi-action errors.
                for key, value in pair[mode].items():  # Ignore only JSON fields already represented elsewhere.
                    if key in ("correct", "prompt", "expected", "coverage_ok"):
                        continue  # The outcome field already captures correctness.
                    text = "|".join(value) if key == "unexpected" else "" if value is None else str(value)
                    self.assertEqual(row[f"{mode}_{key}"], text, (index, mode, key))  # Identify the offending trial.
        for mode in ("baseline", "guarded"):  # Compute accuracy independently of the summary fields.
            hits = sum(pair[mode]["correct"] for pair in pairs)  # Include failures in the denominator.
            self.assertEqual(report[mode]["correct"], hits)  # Verify the JSON totals.
            self.assertIn(f"{mode.title()}</th><td>{hits} ({hits / len(pairs):.1%})", html)  # Bind hits to mode.

    def test_invalid_flags_and_existing_output_stop_before_acquisition(self) -> None:
        """Bad arguments must leave no output and cannot reach an OSC receiver."""
        folder = self.root / "results"  # A rejected argument must not even reserve the destination.
        for flags in (
            ("--repeats", "0"),  # Avoid an empty experiment.
            ("--hz", "9"),  # Reject rates just below the supported range.
            ("--hz", "241"),  # Reject rates just above it.
            ("--port", "9015"),  # A port alone cannot select live input.
            ("--source", "osc", "--port", "0"),  # Require a valid port before binding.
            ("--source", "osc", "--sweep"),  # Keep the synthetic sweep separate from wearer sessions.
            ("--sweep", "--recovery"),  # Avoid applying two different protocols to one result folder.
            ("--profile", "unused.json", "--sweep"),  # The sweep models the starter profile only.
        ):
            with self.subTest(flags=flags):  # Pinpoint the rejected combination.
                self._run(folder, *flags, expected=2)  # Argument errors use the standard argparse exit status.
                self.assertFalse(folder.exists())  # No partial reports for invalid arguments.
        folder.mkdir()  # Simulate an earlier run that the user needs to keep.
        saved = folder / "scores.json"  # Protect an actual output filename.
        saved.write_bytes(b"existing")  # Give the file recognizable content.
        self._run(folder, "--source", "osc", expected=2)  # Refuse the directory before opening a receiver.
        self.assertEqual(list(folder.iterdir()), [saved])  # No second session mixed into the original folder.
        self.assertEqual(saved.read_bytes(), b"existing")  # No truncation or replacement.

    def test_recovery_scores_repeat_without_network_or_private_data(self) -> None:
        """Verify the full CLI, including the no-network audit and all three output formats."""
        first, second = self.root / "first retry", self.root / "repeat"  # Separate output directories.
        for folder in (first, second):
            self._run(folder, "--recovery", "--repeats", "1", "--hz", "20")  # Repeat the same scripted session.
        for name in ("scores.json", "trials.csv", "report.html"):  # Compare even ordering and derived timings.
            payload = (first / name).read_bytes()  # No timestamps or absolute paths in the export.
            self.assertEqual(payload, (second / name).read_bytes(), name)  # Identical input must be reproducible.
            self.assertNotRegex(payload, rb"weights|EyesClosed|LidTightener|profile_path|[A-Za-z]:[\\/]")  # No inputs.
        report = json.loads((first / "scores.json").read_text(encoding="utf-8"))  # Check the typed summary.
        self.assertNotIn("conditions", report)  # A synthetic session cannot measure how people respond to hints.
        summary = report["summary"]  # Keep unsuccessful requests in the recovery denominator.
        self.assertEqual((summary["trials"], summary["requests"], summary["recovered"]), (22, 16, 7))
        self.assertEqual(summary["turn_warnings"], 2)  # A warning is possible for either underlying intention.
        self.assertEqual(summary["recovered_with_baseline_error"], 3)  # The original turn must remain visible.
        self.assertEqual(summary["same_input_correct_among_recovered"], 7)  # No extra recognizer wins claimed.
        rows = _rows(first / "trials.csv")  # All clocks and categorical labels must match the JSON ledger.
        self.assertEqual(len(rows), len(report["trials"]))  # Never hide missing cases with zip.
        for number, (row, trial) in enumerate(zip(rows, report["trials"]), 1):  # Preserve the presentation order.
            self.assertEqual(int(row.pop("trial")), number)  # Trial numbers start at one.
            self.assertEqual(row, {key: "" if value is None else str(value) for key, value in trial.items()})
        html = (first / "report.html").read_text(encoding="utf-8")  # Verify the actual printed summary.
        self.assertIn("43.8% of requests", html)  # Seven of sixteen, rounded to one decimal place.
        self.assertIn("Turn warnings</b> &nbsp; 2", html)  # Existing holds are separate from invitations.

    def test_sweep_chart_matches_all_csv_cells(self) -> None:
        """Check the static grid and interactive controls against every measured combination."""
        folder = self.root / "sweep"  # The optional study should coexist with the main report.
        self._run(folder, "--repeats", "1", "--sweep")  # Run all pulse durations against the real controller.
        rows = _rows(folder / "sensitivity.csv")  # Keep measured order for the printed grid.
        html = (folder / "sensitivity.html").read_text(encoding="utf-8")  # The chart must work offline.
        self.assertNotRegex(html, r"(?i)<script[^>]+src=|<link\b|{{(?:ticks|grid)}}")  # No external or missing data.
        grid_html = html[html.index("<table") : html.index("</table>") + len("</table>")]  # Extract the static table.
        table = ElementTree.fromstring(grid_html)  # Parse attributes independently of their order.
        cells = table.findall("tbody/tr/td")  # Each cell supplies both a printed symbol and interactive data.
        rates = (10, 12, 15, 20, 30, 60, 90, 120)  # Test the published rates independently of the generator.
        grid = [(hz, ms) for hz in rates for ms in range(0, 301, 10)]  # Include both endpoints.
        self.assertEqual(tuple(int(h.text) for h in table.findall("tbody/tr/th")), rates)  # Align printed rates.
        ticks = [h.get("aria-label") for h in table.findall("thead/tr/th")[1:]]  # Skip the leading Hz header.
        self.assertEqual(ticks, [f"{ms} milliseconds" for ms in range(0, 301, 10)])  # Label every duration.
        self.assertEqual([(int(r["hz"]), int(r["duration_ms"])) for r in rows], grid)  # All 248 CSV rows once.
        self.assertEqual(len(cells), len(grid))  # Never silently truncate the final rate.
        labels = {"none": "Silent", "forward": "Forward", "turn_right": "Right"}  # Human-readable actions.
        for row, cell in zip(rows, cells):  # Verify both modes even though the static color encodes only one.
            for attr, key in (("hz", "hz"), ("ms", "duration_ms"), ("n", "strong_samples")):
                self.assertEqual(cell.get(f"data-{attr}"), row[key], row)  # Validate slider lookup and sample count.
            before, after = labels[row["baseline"]], labels[row["guarded"]]  # Translate the two measured actions.
            self.assertEqual((cell.get("data-base"), cell.get("data-guard")), (before, after), row)  # Live readings.
            self.assertEqual((cell.get("class"), cell.text), (after, after[0]), row)  # Color and printed symbol.
            self.assertIn(f"Baseline {before}. Guarded {after}.", cell.get("aria-label", ""))  # Spoken decisions.
