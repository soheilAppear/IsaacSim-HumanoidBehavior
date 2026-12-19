# SPDX-License-Identifier: Apache-2.0

"""Check the retry report's denominators, measured delays and interpretation."""

from __future__ import annotations

import re  # Normalize the fixed table markup before comparing row values.
import sys  # Import from the checkout during discovery.
import unittest  # Run without a simulator or browser.
from pathlib import Path  # Resolve tools relative to this test.
from unittest.mock import patch  # Restore the import path after loading the renderer.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from gesture_lab.retry_report import render_retry_report  # Exercise the real offline renderer.


def _trial(result: str, request: int | None, ready: int | None, retry: int | None) -> dict:
    """Build scored attempts with all timestamps measured from the first cue."""
    return {
        "case": "closure_spike",  # Group repeated attempts into one scenario.
        "prompt": "squint",  # The wearer is cued to go forward.
        "expected": "forward",  # Neither a turn nor silence matches this cue.
        "baseline": "turn_right",  # A closure spike initially resembles a wink.
        "guarded": "turn_right" if result == "unsafe_first" else "none",  # Only an unsafe turn passes here.
        "reason": "wink_conflict" if request is not None else "none",  # Test zero-time requests too.
        "result": result,  # Use the coach's verdict even when a failed attempt has a measured time.
        "retry_action": {"recovered": "forward", "wrong_retry": "turn_left"}.get(result, "none"),
        "request_ms": request,  # Feedback may appear immediately.
        "ready_ms": ready,  # No release means no second opportunity.
        "retry_ms": retry,  # Wrong attempts can also have a timestamp.
        "coverage_ok": result != "invalid",  # An input loss cannot earn a recovery.
        "armed": result != "unarmed",  # Keep the arming flag consistent with the outcome.
    }


def _render(*rows: dict, source: str = "synthetic") -> str:
    """Supply fixed metadata so only the outcomes vary between examples."""
    return render_retry_report(
        {"source": source, "profile": "starter", "seed": 12, "hz": 60, "repeats": 1, "trials": list(rows)}
    )


class TestGestureLabRetryReport(unittest.TestCase):
    """Keep the recovery study separate from ordinary first-command accuracy."""

    def test_requests_include_failures_before_neutral_and_exclude_unsafe_first(self) -> None:
        html = _render(
            _trial("recovered", 0, 200, 900),  # A genuine zero-time request must count.
            _trial("wrong_retry", 300, 600, 700),  # A quick wrong turn must not improve the median.
            _trial("no_release", 250, None, None),  # Never ready, but still requested.
            _trial("unsafe_first", None, None, None),  # An initial error is separate from failed requests.
        )
        self.assertIn("Requested</dt><dd>3", html)  # Use the explicit request timestamp.
        self.assertIn("Ready to retry</dt><dd>2", html)  # Only fresh neutral intervals open the window.
        self.assertIn('Failed requests</dt><dd class="loss">2', html)  # Include the lost opportunity.
        self.assertIn("33.3% of requests", html)  # Keep all three requests in the denominator.
        self.assertIn('Initial attempt</dt><dd class="loss">1', html)  # Include errors even without a request.
        self.assertIn('During a retry</dt><dd class="loss">1', html)  # Distinguish a failed correction.
        self.assertIn("From first cue</dt><dd>900.0 ms", html)  # Omit the 700 ms wrong retry.
        self.assertIn("Closure spike</th><td>Squint</td><td>4", html)  # Aggregate repeats by scenario.
        self.assertIn("scripted second gestures", html)  # Explain the synthetic evidence limit.
        self.assertIn("comparison is unavailable", html)  # Missing controls cannot imply zero guard successes.

    def test_identical_input_control_and_wrong_direction_after_initial_match(self) -> None:
        passed = dict(_trial("recovered", 300, 650, 1400), same_input_correct=True)  # The guard also succeeded.
        missed = dict(passed, same_input_correct=False)  # Only one of two recoveries passes the single-cue check.
        later = dict(missed, result="wrong_retry", retry_ms=800)  # First retry matched before a later wrong command.
        html = " ".join(_render(passed, missed, later).split())  # Ignore line breaks in the explanatory text.
        self.assertIn("also passed <b>1 of 2</b> recovered trials", html)  # Exclude the late failure.
        self.assertIn('During a retry</dt><dd class="loss">1', html)  # Use the full-window verdict.
        self.assertIn("even if the first retry command matched", html)  # Explain the late failure.
        self.assertIn("cannot establish that coaching caused", html)  # The control holds second attempts fixed.

    def test_latency_subtracts_within_each_recovery(self) -> None:
        html = _render(
            _trial("recovered", 100, 300, 600),  # Wait 500 ms after the request.
            _trial("recovered", 700, 750, 800),  # Wait 100 ms after the request.
            _trial("recovered", 1200, 1300, 1400),  # Wait 200 ms after the request.
        )
        self.assertIn("From first cue</dt><dd>800.0 ms", html)  # Absolute median from the original cue.
        self.assertIn("From request</dt><dd>200.0 ms", html)  # Median paired wait differs from 800 minus 700.

    def test_shared_case_separates_cues_and_first_attempt_tradeoff(self) -> None:
        squint = _trial("recovered", 350, 700, 1400)  # A mistaken baseline turn is withheld.
        wink = dict(squint, prompt="right_wink", expected="turn_right", retry_action="turn_right")  # Same first turn.
        quiet = _trial("unchanged", None, None, None)  # No retry request for an uneventful rest cue.
        quiet.update(prompt="rest", expected="none", baseline="none")  # Silence counts as a first match here.
        html = " ".join(_render(squint, wink, quiet).split())  # Ignore line breaks between numeric cells.
        self.assertIn("Squint</td><td>1</td> <td>0</td><td>0</td>", html)  # Both first attempts miss Forward.
        self.assertIn("Right wink</td><td>1</td> <td>1</td><td>0</td>", html)  # The guard loses the desired turn.
        self.assertIn("Rest</td><td>1</td> <td>1</td><td>1</td>", html)  # Separate rest from both movement cues.

    def test_visible_and_silent_conditions_have_separate_counts_and_clocks(self) -> None:
        attempts = [
            _trial("recovered", 100, 400, 900),  # Visible recovery time is 900 ms.
            _trial("wrong_retry", 200, 450, 600),  # Exclude this faster error from latency.
            _trial("unsafe_first", None, None, None),  # Count the initial error among all visible trials.
            _trial("recovered", 0, 200, 500),  # Even a silent request at cue onset counts.
            _trial("recovered", 200, 400, 800),  # Silent median is 650 ms.
            _trial("no_release", 300, None, None),  # Include this missed opportunity in the silent denominator.
        ]
        visible = [dict(row, case="hints_on") for row in attempts[:3]]  # Mark the first three movement attempts.
        silent = [dict(row, case="hints_off") for row in attempts[3:]]  # Separate the silent observations.
        silent[1]["retry_action"] = "turn_right"  # The second silent gesture recovers the right wink.
        for group in (visible, silent):  # Complete the five cues per condition.
            group[1].update(prompt="right_wink", expected="turn_right")  # The wrong left turn remains an error.
            group[2].update(prompt="left_wink", expected="turn_left")  # A right turn is unsafe for this cue.
            for prompt in ("blink", "rest"):  # Ordinary silence does not trigger a request.
                row = _trial("unchanged", None, None, None)
                group.append(dict(row, case=group[0]["case"], prompt=prompt, expected="none", baseline="none"))
        rows = [row for pair in zip(visible, silent) for row in pair]  # Interleave the two conditions.
        text = " ".join(re.sub("<[^>]+>", " ", _render(*rows, source="osc")).split())  # Read each row in order.
        self.assertIn("Visible hints 5 2 1 of 2 (50.0%) 1 1 900.0 ms", text)  # Both kinds of errors remain visible.
        self.assertIn("Silent observer 5 3 2 of 3 (66.7%) 0 0 650.0 ms", text)  # Include requests the wearer never saw.
        self.assertIn("logs requests without displaying hints", text)  # Distinguish a silent trigger from no trigger.
        self.assertIn("presentation order and learning", text)  # Explain repeated-measurement limitations.
        self.assertNotIn("Results by hint condition", _render(*rows))  # Synthetic inputs cannot measure wearer gains.

    def test_no_requests_and_private_osc_inputs(self) -> None:
        row = _trial("invalid", None, None, None)  # Loss of input cannot demonstrate a retry.
        row.update(case="live_<script>", weights={"secret": 0.2}, profile_path="wearer.json")  # Untrusted extras.
        html = _render(row, source="osc")  # Render without passing sensor data into markup.
        self.assertIn("No retries were requested", html)  # No empty-denominator percentage.
        self.assertIn("From request</dt><dd>—", html)  # Missing observations cannot appear instantaneous.
        self.assertIn("Live &lt;script&gt;", html)  # Escape the scenario label.
        self.assertNotRegex(html, r"secret|wearer\.json|<script\b|<link\b")  # No private fields or active content.
        self.assertIn("personal data", html)  # Derived metrics can be identifying.
        self.assertIn("never moves the robot", html)  # The coach only advises.
        self.assertIn("without proving", html)  # A cue cannot establish intent.
