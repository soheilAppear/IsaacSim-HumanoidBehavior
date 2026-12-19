# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the complete offline eye pipeline and its operator-facing failure paths."""

from __future__ import annotations

import io  # Capture the console summary separately from file output.
import re  # Inspect the static report's relative links without a browser.
import socket  # Reject any attempt to open a live receiver.
import sys  # Load tools without installing the simulator package.
import unittest  # Use the repository's ordinary discovery runner.
from contextlib import redirect_stderr, redirect_stdout  # Keep expected usage errors out of CI logs.
from copy import deepcopy  # Avoid contaminating cached results when injecting a failure.
from functools import cache  # Run the expensive parser matrix once per class.
from pathlib import Path  # Resolve all fixture paths in this checkout.
from tempfile import TemporaryDirectory  # Never overwrite operator reports.
from unittest.mock import patch  # Replace only the specified boundaries for each test.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import check_eye_pipeline as cli  # Exercise the operator's actual command line.


class TestGesturePipeline(unittest.TestCase):
    """Check the integrated experiment once and reuse its measured values for the CLI edge cases."""

    @classmethod
    def setUpClass(cls) -> None:
        names = ("audit_split", "audit_holds", "carry_demo")  # All three functions run unmodified initially.
        cls.cached = {name: cache(getattr(cli, name)) for name in names}  # No fabricated success results.
        with TemporaryDirectory() as root, patch.multiple(cli, **cls.cached):
            folder = Path(root) / "eye checks"  # Start without a directory, including a space in the path.
            with patch.object(socket, "socket", side_effect=AssertionError("Offline checks opened a socket")):
                with redirect_stdout(io.StringIO()) as output:  # Capture the concise summary as an operator sees it.
                    cls.status = cli.main(["--output-dir", str(folder)])  # Run all experiments and renderers.
                cls.summary = output.getvalue()  # Read before the temporary directory is removed.
            cls.pages = {path.name: path.read_text(encoding="utf-8") for path in folder.iterdir()}

    def test_integrated_reports_are_portable_and_script_free(self) -> None:
        self.assertEqual(self.status, 0, self.summary)  # A clean checkout should pass all measurements.
        for count in ("768/768", "96/96", "4/4"):  # Keep the three independent denominators visible.
            self.assertIn(count, self.summary)  # Even a file export needs a concise console result.
            self.assertIn(count, self.pages["index.html"])  # The dashboard reflects the same decisions.
        reports = {"split.html", "holds.html", "carry-demo.html"}  # The default run needs no validation files.
        self.assertEqual(set(self.pages), reports | {"index.html"})  # No raw packet or profile exports.
        for page in self.pages.values():
            self.assertIn("default-src 'none'", page)  # All pages must work without network resources.
            self.assertNotIn("<script", page.lower())  # Open locally with scripting disabled.
        links = re.findall(r"""href=["']([^"']+)["']""", self.pages["index.html"], re.IGNORECASE)
        self.assertEqual({link.removeprefix("./") for link in links}, reports)  # Reject absolute paths or URLs.
        self.assertIn("768/768", self.pages["split.html"])  # Confirm the linked artifact is the measured run.

    def test_no_output_flag_is_console_only(self) -> None:
        with patch.multiple(cli, **self.cached), redirect_stdout(io.StringIO()) as output:
            with patch.object(Path, "mkdir", side_effect=AssertionError("Unexpected report directory")):
                self.assertEqual(cli.main([]), 0)  # A console check needs no destination.
        self.assertTrue(output.getvalue().strip())  # Still provide a result in the terminal.

    def test_plausible_but_incorrect_measurement_fails_the_suite(self) -> None:
        for field, value in (("tight_missing", 6), ("forward", False)):  # Both changes remain valid data types.
            with self.subTest(field=field), patch.multiple(cli, **self.cached):
                demo = deepcopy(cli.carry_demo())  # Keep the actual supports, sample counts and companion pairs.
                row = demo["rows"][-1]  # This supported pair should lose seven rays and confirm Forward.
                self.assertNotEqual(row[field], value)  # Verify the intervention actually changes the evidence.
                row[field] = value  # Alter just one measurement in an otherwise plausible complete study.
                with patch.object(cli, "carry_demo", return_value=demo), redirect_stdout(io.StringIO()) as output:
                    self.assertEqual(cli.main([]), 1)  # Measurement failure differs from invalid command syntax.
                self.assertIn("3/4", output.getvalue())  # Pin the discrepancy to the affected pair.
                self.assertIn("2 of 3", output.getvalue())  # Preserve both unaffected software checks.

    def test_invalid_input_never_creates_a_partial_report_or_changes_existing_output(self) -> None:
        with TemporaryDirectory() as root, patch.multiple(cli, **self.cached):
            base = Path(root)  # Keep all protected files and new destinations inside this test.
            empty = base / "empty"  # Even an existing empty directory is off limits.
            empty.mkdir()
            marker = base / "index.html"  # Represent an earlier operator report.
            marker.write_text("original", encoding="utf-8")
            fresh = base / "new"  # Any failed validation must leave this path absent.
            missing = str(base / "missing.json")  # No attempt to contact a running simulator.
            for directory, options in (
                (base, []),  # A prior report must survive a repeat invocation.
                (empty, []),  # A previously created directory is protected even without any files.
                (fresh, ["--unknown"]),  # The command has a closed option set.
                (fresh, ["--study-validation", missing]),  # Missing completed eye study.
                (fresh, ["--carry-validation", missing]),  # Missing delivery evidence.
                (fresh, ["--split-validation", missing]),  # Missing measured timing and motion.
                (fresh, ["--split-validation", str(marker)]),  # An unrelated archive cannot qualify a preview.
                (fresh, ["--study-validation", str(marker)]),  # Existing file with invalid JSON.
            ):
                with self.subTest(options=options, path=directory), redirect_stderr(io.StringIO()):
                    with self.assertRaises(SystemExit) as error:  # Reject all malformed calls consistently.
                        cli.main(["--output-dir", str(directory), *options])
                    self.assertEqual(error.exception.code, 2)  # Distinguish usage from measured regressions.
                self.assertFalse(fresh.exists())  # No partial output before a validation error.
                self.assertEqual(list(empty.iterdir()), [])  # No overwriting an empty directory.
                self.assertEqual(set(base.iterdir()), {empty, marker})  # No new pages beside an older report.
                self.assertEqual(marker.read_text(encoding="utf-8"), "original")  # Preserve the original bytes.
