# SPDX-License-Identifier: Apache-2.0

"""Exercise carry-study CLI boundaries offline, with no XR, Kit or network service."""

import io  # Capture only the text printed by the user's CLI invocation.
import json  # Supply the same serialized summaries as the validator and the live read.
import sys  # Isolate the checkout import and replace the local Kit helper.
import unittest  # Use the repository's normal discovery pattern.
from contextlib import redirect_stderr, redirect_stdout  # Inspect both output channels for privacy leaks.
from pathlib import Path  # Give every invocation a real file boundary.
from tempfile import TemporaryDirectory  # Keep synthetic archives and generated pages out of the checkout.
from types import SimpleNamespace  # Replace the entire Kit connection module for each test.
from unittest.mock import Mock, patch  # Verify the fixed query without allowing a connection.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    import run_eye_study as cli  # Run the real argument parser, validation, renderer and safe writer.

_PRIVATE = "private-headset-4831"  # Place the same marker in filenames, extraneous metadata and helper errors.
_QUERY = "import json; print(json.dumps(EX.delivery_challenge_status().get('carry_eyes')))"  # Read-only.


def _study(number: int) -> dict:
    """Mirror the validator's two opposite dropout assignments at 25 Hz."""
    rows = []
    for support in ("free", "supported"):  # The free observation always precedes the lift.
        lost = support == ("supported" if number == 1 else "free")  # The scripted missing side reverses.
        rows.append(
            dict(
                support=support,  # The hand condition belongs to the corresponding measured window.
                baseline_samples=14,  # Thirteen 40 ms intervals span the required half second.
                baseline_missing=0,  # Neutral gaze is intact in both native checks.
                tight_samples=14,  # Cached physics polls supply no extra observations.
                tight_missing=14 if lost else 0,  # Simulate the complete scripted dropout.
                forward=True,  # Both clean squints produce only a Forward preview.
                turn=False,
                other=False,
                weights=_PRIVATE,  # Unrelated payload fields cannot enter a report.
            )
        )
    excluded = dict(short=0, coverage=0, support=0, baseline=0)  # A successful native replay loses no pair.
    return dict(mode="preview", complete=True, limited=False, rows=rows, excluded=excluded)


def _archive() -> dict:
    """Build the minimum two successful scripted deliveries with unrelated metadata."""
    return dict(
        passed=True,  # Overall success alone must never qualify an incomplete release check.
        check_release=True,
        check_eyes=True,
        release_checks=[{"round": i, "passed": True} for i in (1, 2)],  # One successful release per round.
        carry_eyes=[_study(1), _study(2)],  # Independent lists so one unselected round can be corrupted.
        carton_path=_PRIVATE,  # Never expose the archive's scene data.
    )


class TestCarryCLI(unittest.TestCase):
    """Enforce explicit sources, per-round validation and private local output."""

    def setUp(self) -> None:
        temporary = TemporaryDirectory()  # Each case has a clean output directory.
        self.addCleanup(temporary.cleanup)  # Also clean up expected parser failures.
        self.root = Path(temporary.name)  # Keep all read and write checks under this directory.
        self.source = self.root / f"{_PRIVATE}.json"  # The input filename itself is private.
        self.page = self.root / "result.html"  # Failed runs must never create a partial report.
        self.execute = Mock(side_effect=AssertionError("Unexpected live query"))  # Require an explicit mock response.
        fake = SimpleNamespace(execute=self.execute, DEFAULT_HOST="127.0.0.1", DEFAULT_PORT=8226)
        module = patch.dict(sys.modules, kit_exec=fake)  # No real Kit helper can be reached.
        module.start()
        self.addCleanup(module.stop)  # Keep other studies independent.

    def _run(self, *args: str, reject: bool = False) -> str:
        """Exercise main() and check output privacy on success and rejection."""
        out, err = io.StringIO(), io.StringIO()  # Avoid inheriting the runner's console.
        with redirect_stdout(out), redirect_stderr(err):
            if reject:
                with self.assertRaises(SystemExit) as exit_code:
                    cli.main(list(args))  # Require normal CLI rejection, never a traceback.
                self.assertEqual(exit_code.exception.code, 2)
                self.assertEqual(out.getvalue(), "")  # No synthetic fallback after a failed source.
            else:
                self.assertEqual(cli.main(list(args)), 0)  # Run the real renderer and file writer.
                self.assertEqual(err.getvalue(), "")  # Suppress incidental live helper diagnostics.
        self.assertNotIn(_PRIVATE, out.getvalue() + err.getvalue())  # Include the error path in this check.
        return err.getvalue() if reject else out.getvalue()  # Allow source-specific assertions below.

    def test_demo_and_counterbalanced_validation_rounds(self) -> None:
        self.source.write_text(json.dumps(_archive()), encoding="utf-8")  # Supply one valid two-round file.
        archive = ("--carry-validation", str(self.source))  # Default and explicit first round must agree.
        cases = (
            (("--carry-demo",), "Scripted demonstration", "+25.0 pp"),
            (archive, "Scripted Isaac Sim validation, round 1", "+100.0 pp"),
            ((*archive, "--round", "1"), "Scripted Isaac Sim validation, round 1", "+100.0 pp"),
            ((*archive, "--round", "2"), "Scripted Isaac Sim validation, round 2", "-100.0 pp"),
        )
        for index, (args, source, change) in enumerate(cases):
            page = self.root / "reports" / f"{index}.html"  # Test creation of a fresh nested report directory.
            console = self._run(*args, "--html", str(page))  # Only this explicit flag permits saving.
            for output in (console, page.read_text(encoding="utf-8")):
                self.assertIn(source, output)  # Keep demonstration, first and replay sources distinct.
                self.assertIn(f"Supported minus free was {change}", output)  # Never pool reversed dropouts.
                self.assertNotIn(_PRIVATE, output)  # Ignore scene paths and sample-level extras.
        self.execute.assert_not_called()  # Every source above is independent of a running simulator.

    def test_live_reads_only_the_summary_and_accepts_an_unfinished_delivery(self) -> None:
        partial = dict(_study(1), mode="move", complete=False)  # A live operator may still be carrying the box.
        partial["rows"].pop()  # Missing hands must stay unknown rather than turning into a zero rate.

        def respond(*_args: object) -> int:
            print(_PRIVATE, file=sys.stderr)  # Simulate a helper diagnostic outside its JSON response.
            print(json.dumps(partial))  # Provide only the requested summary.
            return 0

        self.execute.side_effect = respond  # The live path still executes the exact CLI call.
        console = self._run("--carry-live", "--html", str(self.page))
        self.execute.assert_called_once_with(_QUERY, "127.0.0.1", 8226, 5.0)  # No path interpolation or extra query.
        for output in (console, self.page.read_text(encoding="utf-8")):
            self.assertIn("Local Isaac Sim session", output)  # Never imply a validated replay.
            self.assertIn("Delivery incomplete", output)
            self.assertIn("Moving simulation", output)
            self.assertIn("Unobserved", output)  # Preserve the missing condition.
            self.assertNotIn(_PRIVATE, output)

    def test_live_failure_or_disabled_observer_cannot_create_a_report(self) -> None:
        for status, payload in ((1, _PRIVATE), (0, "null"), (0, _PRIVATE), (0, "{}")):

            def respond(*_args: object, body: str = payload, code: int = status) -> int:
                print(body)  # Disabled, failed, malformed and incomplete responses all stay private.
                return code

            self.execute.side_effect = respond  # Do not fall back to an example on any failure.
            self._run("--carry-live", "--html", str(self.page), reject=True)
            self.assertFalse(self.page.exists())  # Validate the entire source before opening the output.

    def test_refuse_missing_partial_and_corrupt_unselected_round(self) -> None:
        args = ("--carry-validation", str(self.source), "--html", str(self.page))  # Select the default first round.
        self._run(*args, reject=True)  # An absent archive cannot disclose its private path.
        self.source.write_text(_PRIVATE, encoding="utf-8")  # Also reject malformed JSON without echoing it.
        self._run(*args, reject=True)
        changes = (
            lambda d: d.update(passed=False),  # Overall replay failed.
            lambda d: d.update(check_eyes=1),  # Boolean flags must be explicit.
            lambda d: d.update(check_release=False),  # Missing the prerequisite contact checks.
            lambda d: d["carry_eyes"].pop(),  # Partial archive.
            lambda d: d["release_checks"].pop(),  # Missing the second independent release.
            lambda d: d["release_checks"][1].update(round=1),  # Duplicate release index.
            lambda d: d["release_checks"][1].update(passed=False),  # A failed control invalidates its mate.
            lambda d: d["carry_eyes"][1].update(mode="move"),  # A native scripted run is preview only.
            lambda d: d["carry_eyes"][1].update(complete=False),  # No interrupted native deliveries.
            lambda d: d["carry_eyes"][1].update(limited=True),  # No truncation.
            lambda d: d["carry_eyes"][1]["excluded"].update(coverage=1),  # Tracking interruption.
            lambda d: d["carry_eyes"][1]["rows"].reverse(),  # Carry cannot precede pickup.
            lambda d: d["carry_eyes"][1]["rows"][0].update(tight_missing=15),  # More missing than observed.
            lambda d: d["carry_eyes"][1]["rows"][0].update(tight_missing=0),  # Valid counts, wrong assigned loss.
            lambda d: d["carry_eyes"][1]["rows"][1].update(turn=True),  # Incompatible with the passing fixture.
            lambda d: d["carry_eyes"][1]["rows"][1].update(baseline_samples=1),  # Impossible 25 Hz baseline.
        )
        for change in changes:
            with self.subTest(line=change.__code__.co_firstlineno):
                data = _archive()  # Keep the selected first study intact on every independent corruption.
                change(data)  # Mutate only one aspect of a previously valid report.
                self.source.write_text(json.dumps(data), encoding="utf-8")
                self._run(*args, reject=True)  # Refuse the whole archive even when the chosen round looks valid.
                self.assertFalse(self.page.exists())
        self.execute.assert_not_called()  # An invalid archive can never trigger a live read.

    def test_invalid_options_and_existing_output_fail_before_any_live_read(self) -> None:
        self.page.write_text("preserve", encoding="utf-8")  # Existing reports must survive unchanged.
        conflicts = (
            ("--carry-live", "--html", str(self.page)),  # Existing filename.
            ("--carry-live", "--html", str(self.source)),  # Wrong extension.
            ("--carry-live", "--carry-demo"),  # Two sources.
            ("--carry-demo", "--round", "1"),  # Rounds belong to native files.
            ("--carry-live", "--round", "2"),
            ("--carry-validation", str(self.source), "--round", "3"),  # No third delivery.
            ("--carry-live", "--verify-turns"),  # A live result cannot change its controller.
            ("--carry-demo", "--follow-up"),  # The prompted follow-up protocol is separate.
            ("--carry-demo", "--profile", str(self.source)),  # Do not silently apply a saved profile.
        )
        for args in conflicts:
            self._run(*args, reject=True)  # Reject before any service call or output open.
        self.assertEqual(self.page.read_text(encoding="utf-8"), "preserve")
        self.assertFalse(self.source.exists())  # No accidental JSON file from --html.
        self.execute.assert_not_called()
