# SPDX-License-Identifier: Apache-2.0

"""Check frozen denominators, choice of controls and failures during the optional follow-up."""

from __future__ import annotations

import sys  # Keep discovery independent of the working directory.
import unittest  # No device or Kit dependency.
from dataclasses import replace  # Opt in to both preview streams in a private config.
from itertools import product  # Cover all pairs of positive-cue outcomes across the two blocks.
from pathlib import Path  # Resolve the existing offline package under tools.
from types import SimpleNamespace  # Supply the few published command attributes the observer consumes.
from unittest.mock import patch  # Replace only the external stimulus for the adverse-response check.

with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1]), *sys.path]):
    from gesture_lab import study_replay  # Use the real gesture preview for noisy, clean and opposite responses.
    from gesture_lab.engine import STARTER  # Pin an ordinary launch without local settings.
    from gesture_lab.runtime.eye_follow_up import select_follow_up  # Compare the plan with independent expectations.
    from gesture_lab.runtime.eye_study import EyeStudy  # Exercise timeout and interruption paths directly.

_POSITIVE = ("squint", "wink_left", "wink_right")  # These prompts require a confirmed movement preview.
_CONFIG = replace(STARTER, verify_turns=True)  # Both controllers stay motionless throughout all cases.


def _primary(outcomes: tuple[str, ...]) -> list[dict]:
    """Produce two balanced blocks with known eligible and ineligible sources."""
    rows = []  # No trial here uses headset or calibration data.
    for index, prompt in enumerate((*_POSITIVE, "blink", "rest") * 2):
        outcome = outcomes[3 * (index // 5) + index % 5] if prompt in _POSITIVE else "matched"
        rows.append(
            dict(
                prompt=prompt,  # Positive prompts have 0, 1 or 2 independently successful originals.
                verdict="missed" if outcome == "unreleased" else outcome,  # The original miss has priority.
                released=outcome != "unreleased",  # A missed release must exclude just this attempt.
                unexpected="turn_left" if outcome == "unexpected" else None,  # Never retry wrong gestures.
            )
        )
    return rows  # The selector must never modify or rescore these inputs.


class TestFollowUp(unittest.TestCase):
    def test_all_primary_outcome_combinations_select_distinct_eligible_sources(self) -> None:
        """Prove the selection bound on 5^6 positive-cue combinations without simulating thousands of studies."""
        for outcomes in product(("matched", "missed", "brief", "unexpected", "unreleased"), repeat=6):
            rows = _primary(outcomes)  # Both blocks also contain their mandatory negative controls.
            plan = select_follow_up(rows)  # The live study shuffles only after selection.
            cues = [rows[index - 1]["prompt"] for index, _ in plan]  # Keep source numbering one-based.
            self.assertEqual(len(set(cues)), len(cues))  # No gesture plays both roles.
            eligible = {}  # Independent expected first eligible trials by gesture.
            stable = set()  # A stable control must have two full successes.
            for i, cue in enumerate(_POSITIVE):
                if outcomes[i] == outcomes[i + 3] == "matched":
                    stable.add(cue)
                for block in range(2):
                    if outcomes[3 * block + i] in ("missed", "brief"):
                        eligible[cue] = 5 * block + i + 1  # Take the earliest released miss.
                        break
            retries = {rows[i - 1]["prompt"]: i for i, role in plan if role == "retry"}
            controls = {rows[i - 1]["prompt"] for i, role in plan if role == "control"}
            self.assertEqual(retries, eligible)  # Never retry a wrong action or an unsuccessful release.
            self.assertTrue(controls <= stable)  # Exclude even one unstable observation.
            self.assertEqual(len(controls), min(len(stable), len(eligible)))  # No invented or unused controls.
            self.assertEqual(len(plan), len(retries) + len(controls))  # No other role is admissible.

    def test_vetoed_side_gets_first_choice_and_selection_waits_for_all_ten(self) -> None:
        """Match the competing side even if the other eye was seen first."""
        rows = _primary(("missed",) + ("matched",) * 5)  # Both winks qualified twice.
        rows[0]["withheld"] = "turn_right"  # Right appears later in the block.
        self.assertEqual(select_follow_up(rows), [(1, "retry"), (3, "control")])  # Prefer the relevant eye.
        with self.assertRaises(ValueError):
            select_follow_up(rows[:-1])  # A partial original block cannot seed a retest.
        with self.assertRaises(ValueError):
            EyeStudy(0.25, 0.25, follow_up=True)  # Never silently omit the paired reference.

    def test_only_repeats_change_when_the_follow_up_is_enabled(self) -> None:
        """Use actual preview decisions to verify selection, absence of leakage and role shuffling."""
        observed = set()  # Confirm each role can appear first.
        for seed in range(6):
            conditions = dict(hz=20, spike=True, hide_ray=True, seed=seed)  # Same packet and cue clocks.
            primary = study_replay.replay(_CONFIG, **conditions)  # Paired run without any extra prompts.
            extended = study_replay.replay(_CONFIG, **conditions, follow_up=True)
            extra = extended.pop("follow_up")  # Isolate the only permitted difference after completion.
            self.assertEqual(extended, primary)  # All ten original fields, timing and scores must match.
            observed.add(extra["results"][0]["role"])  # The first repeated cue must not always imply failure.
            self.assertEqual((extra["recovered"], extra["retained"], extra["unexpected"]), (1, 1, 0))
        self.assertEqual(observed, {"retry", "control"})  # Both possible orders occurred.
        clean = study_replay.replay(_CONFIG, 20, spike=False, hide_ray=True, follow_up=True)
        self.assertEqual((clean["follow_up"]["planned"], clean["follow_up"]["results"]), (0, []))

    def test_identical_retry_and_new_wrong_control_cannot_inflate_recovery(self) -> None:
        """Repeat the disputed squint unmodified, then give the wrong direction on the successful control."""
        normal = study_replay._pose  # Keep the full primary fixture intact.
        previous = None  # Identify cue boundaries from the external stimulus alone.
        counts = dict.fromkeys(_POSITIVE, 0)  # A third appearance can only occur in the optional block.

        def adverse(cue: str, elapsed: float, spike: bool) -> tuple[float, ...]:
            nonlocal previous  # A rest or release always separates two positive prompts.
            if cue != previous and cue in counts:
                counts[cue] += 1  # Count each cue once, independent of sample rate.
            previous = cue  # Hide all outcome labels from the controller.
            if counts.get(cue) == 3:
                return normal("wink_left" if cue == "wink_right" else cue, elapsed, True)  # Repeat the same pulse.
            return normal(cue, elapsed, spike)  # Never change an earlier trial.

        with patch.object(study_replay, "_pose", adverse):
            study = study_replay.replay(_CONFIG, 20, spike=True, hide_ray=True, follow_up=True)
        self.assertEqual((study["matched"], study["unexpected"]), (9, 0))  # The original remains unchanged.
        extra = study["follow_up"]  # A failed follow-up never causes another round.
        self.assertEqual((extra["planned"], extra["recovered"], extra["retained"], extra["unexpected"]), (2, 0, 0, 1))
        rows = {row["role"]: row for row in extra["results"]}  # Accept either shuffled presentation order.
        self.assertEqual(rows["retry"]["withheld"], "turn_right")  # Refusal does not become Forward.
        self.assertEqual(rows["control"]["unexpected"], "turn_left")  # Preserve the newly introduced error.

    def test_tracking_gap_during_retest_freezes_the_primary_and_drops_unfinished_work(self) -> None:
        """Drive a missing-response exercise through the public observer and interrupt after one repeat."""
        study = EyeStudy(0.25, 0.25, seed=6, compare_original=True, follow_up=True)  # No new timing overrides.
        idle = SimpleNamespace(state="idle", velocity=(0, 0, 0), neutral_ready=True)  # No gesture ever confirms.
        data = {"valid": True, "gesture": "neutral", "blocker": "none"}  # Only the two rest trials match.
        for tick in range(800):  # Adequate even if every reaction window runs to completion.
            study.observe(idle, data, tick / 10, tick, True, original=idle)  # Advance fresh neutral observations.
            state = study.status()  # External callers may freely inspect their own copies.
            if state["follow_up"]["results"]:  # Each distinct positive cue failed twice.
                break
        self.assertEqual(state["matched"], 2)  # Never credit a silent blink.
        self.assertEqual(state["follow_up"]["planned"], 3)  # No stable controls are available.
        state["results"][0].clear()  # A caller cannot change the original result.
        state["follow_up"]["results"][0].clear()  # The same isolation applies to repeats.
        study.observe(idle, data, tick / 10 + 0.30, tick + 1, True, original=idle)  # Miss the full freshness limit.
        frozen = study.status()  # A partial attempt contributes neither success nor failure.
        self.assertEqual((frozen["phase"], frozen["reason"]), ("interrupted", "packet_gap"))
        self.assertEqual((len(frozen["results"]), len(frozen["follow_up"]["results"])), (10, 1))
        self.assertTrue(frozen["results"][0] and frozen["follow_up"]["results"][0])  # No caller mutations.
        study.observe(idle, data, tick / 10 + 0.40, tick + 2, True, original=idle)  # Recovery requires a restart.
        self.assertEqual(study.status(), frozen)  # Never turn two activations into one study.
