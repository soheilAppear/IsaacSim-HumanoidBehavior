#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Validate facial locomotion in one owned, headless Isaac Sim process.

Run with Isaac Sim's python.bat and this checkout's entire policy extension::

    python.bat tools/validate_facial_walking.py --mode preview --output-dir OUTPUT \
        --ext-path POLICY_EXTENSION --enable isaacsim.robot.policy.examples-5.2.11 \
        --/app/vulkan=false --/metricsAssembler/changeListenerEnabled=false

Use a separate --mode move invocation for the physical GR00T scene. Real scene,
walking actor, smoothing, measured stopping guards and arm/finger updater methods
remain active. Receiver samples and XR session readiness are synthetic.
Forward defaults to bilateral squint, matching the facial launcher. Select
--forward-gesture jaw to replay the previous mouth-opening mapping.
Add --study-preview to verify ten anchored eye prompts, including one wrong
turn and missing gaze rays during squints. This mode supplies synthetic
camera-center rays to the FACE callback outside the squint prompts.
Add --verify-turns to that study to replace the wrong turn with a 100 ms
closure pulse. The first squint must remain unanswered and the second must
still produce Forward. Add --follow-up to this verified study to repeat
the disputed squint and a successful right wink in shuffled order.
Use --split-preview separately to delay only the final mouth packet by 20 ms
and check eye evidence at and just before each of three confirmation deadlines.
The facial input callback alone receives a monotonic clock advanced by physics dt.
This validates neither OSC transport timing nor a person's face/hand tracking or
box carrying. Captures and JSON preserve partial failures. Only this process's
SimulationApp is closed. A blocking native load cannot be preempted by Python.
"""

from __future__ import annotations

import argparse
import asyncio
import importlib
import math
import os
import sys
import time
import traceback
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

from validate_gaze_walking import _capture_camera, _require, _write_report

ROOT = Path(__file__).resolve().parents[1]
ACTIONS = ("back", "strafe_left", "strafe_right", "turn_left", "turn_right", "forward")
EXPRESSIONS = {
    "forward": {"JawDrop": 0.9},
    "back": {"LipPuckerL": 0.9, "LipPuckerR": 0.9},
    "strafe_left": {"MouthLeft": 0.9},
    "strafe_right": {"MouthRight": 0.9},
    "turn_left": {"EyesClosedL": 0.9},
    "turn_right": {"EyesClosedR": 0.32, "EyesClosedL": 0.10},
}


class _SplitReplay:
    """Feed a real OSC decoder at 100 Hz without a socket or a second controller."""

    def __init__(self, receiver: object, expression_names: tuple, report: dict) -> None:
        from gesture_lab.osc_packets import bundle, eye_packet, mouth_packet  # No offline runtime or Kit imports.

        self.receiver = receiver  # A fresh, unopened SteamLinkFaceInput with both eye tighteners required.
        self.mouth = mouth_packet(expression_names)  # Lower-face expressions remain relaxed.
        self.eyes, self.full = {}, {}  # Encode each immutable packet once.
        for name, (left, right, lid) in {
            "neutral": (0.05, 0.05, 0.04),  # Release both closures and tighteners.
            "forward": (0.12, 0.04, 0.42),  # Bilateral tightening without a wink.
            "turn_left": (0.75, 0.05, 0.04),  # Clean left closure.
            "turn_right": (0.05, 0.50, 0.04),  # Clean right closure.
        }.items():
            weights = dict(EyesClosedL=left, EyesClosedR=right, LidTightenerL=lid, LidTightenerR=lid)
            self.eyes[name] = eye_packet(weights)  # The upper confidence accompanies all four eye channels.
            self.full[name] = bundle(self.eyes[name], self.mouth)  # Nested full-face OSC bundle.
        delays = (("forward", 35), ("turn_left", 18), ("turn_right", 25))  # Independent deadlines in 10 ms ticks.
        self.cases = [(action, delay, early) for action, delay in delays for early in (1, 0)]
        self.index = self.activations = self.eye_count = self.full_count = 0  # No prior evidence.
        self.tick = -35  # Give each effort 350 ms of neutral input.
        self.rows = report["split_checks"] = []  # Preserve partial checks without storing packets.

    @property
    def done(self) -> bool:
        """Stop only after all six releases have also been checked."""
        return self.index == len(self.cases)

    def poll(self, now: float) -> object:
        """Supply a full-face snapshot even on the deliberately repeated poll."""
        packet = self.full["neutral"]  # Fresh neutral in the margins and after the final case.
        if not self.done:
            action, delay, early = self.cases[self.index]
            last = delay - early  # Eyes end exactly at the deadline or one tick short.
            if 0 <= self.tick < last:
                packet = self.full[action]  # Start the candidate on a complete packet.
            elif self.tick == last:
                packet = self.eyes[action]  # Only the eye counter advances.
            elif self.tick == last + 1:
                packet = None  # Neither counter may advance on a duplicate.
            elif self.tick == last + 2:
                packet = self.mouth  # Complete the face without any more eye evidence.
        if packet is not None:
            _require(self.receiver.ingest_packet(packet, now_s=now), "Rejected synthetic split OSC")
            self.eye_count += int(packet is not self.mouth)  # Count transmitted eye bundles independently.
            self.full_count += int(packet not in self.eyes.values())  # Include the late mouth completion.
        sample = self.receiver.snapshot(now_s=now)  # Preserve actual field ages and confidence.
        _require(sample.valid and not sample.eye_only, "Split fixture lost full-face coverage")
        _require((sample.eye_sequence, sample.sequence) == (self.eye_count, self.full_count), "Split counter error")
        return sample

    def observe(self, command: object, dt: float) -> None:
        """Verify the ordinary FACE dispatch on every callback, including release and duplicate polls."""
        _require(abs(dt - 0.01) < 1e-7, "Split preview needs 100 Hz anchored physics")
        action, delay, early = self.cases[self.index]
        mouth = delay - early + 2  # The last mouth arrives after the deadline in both cases.
        expected = action if self.tick == mouth and not early else None  # Exact coverage can commit once.
        _require(command.activated_action == expected, f"Unexpected {action} activation at tick {self.tick}")
        self.activations += int(expected is not None)  # Count each qualifying effort once.
        _require(command.activation_count == self.activations, "Incorrect cumulative split activation count")
        _require(not any(command.velocity) and command.state != "fault", "Split preview moved or faulted")
        if 0 <= self.tick <= mouth:
            state = "preview" if expected else "confirming"  # Cached eyes cannot earn confirmation.
            _require(command.state == state and command.target == action, f"Lost {action} at tick {self.tick}")
        elif self.tick >= -1:
            _require(command.neutral_ready and command.state == "idle", "Split trial did not arm or release")
        if self.tick == mouth:
            self.rows.append(
                {
                    "action": action,  # Intended fixture command.
                    "eye_ms": (delay - early) * 10,  # Last fresh pair relative to onset.
                    "completion_ms": mouth * 10,  # Time of the delayed mouth.
                    "observed": command.activated_action,  # Actual activation or none.
                    "eye_sequence": self.eye_count,  # Verified receiver eye counter.
                    "sequence": self.full_count,  # Verified full-face counter.
                }
            )
        self.tick += 1  # Advance only after checking this physics callback.
        if self.tick == mouth + 6:  # Allow five relaxed observations before the next case.
            self.index += 1
            self.tick = -35  # Fresh neutral between all attempts.


# Independent expectations for the anchored study. The protocol supplies the order at runtime.
_STUDY_ACTIONS = {
    "squint": "forward",  # The first squint receives a deliberately conflicting right closure.
    "wink_left": "turn_left",  # Reuse the existing synthetic held expressions.
    "wink_right": "turn_right",  # Preserve the right-eye starter threshold.
    "blink": None,  # An observed closure and reopening must produce no movement.
    "rest": None,  # Quiet eyes are distinct from the requested blink.
}
_STUDY_TEXT = {
    "relax": "RELAX BOTH EYES",  # Verify the neutral reference before each prompt.
    "squint": "HOLD A SQUINT",  # Read the actual headset panel instead of trusting the protocol alone.
    "wink_left": "HOLD LEFT WINK",  # Match the wearer's side.
    "wink_right": "HOLD RIGHT WINK",  # A swapped cue would invalidate the comparison.
    "blink": "BLINK ONCE",  # This is a single brief closure.
    "rest": "KEEP EYES OPEN",  # No closure during the quiet control.
    "release": "RELAX NOW",  # A new neutral interval must follow each attempt.
    "score_9": "9 OF 10 MATCHED",  # Exactly one deliberately unsuccessful trial.
    "wrong_0": "0 UNEXPECTED",  # The pulse must remain silent under turn verification.
    "wrong_1": "1 UNEXPECTED",  # Distinguish a wrong turn from a missed command.
    "recovered_1": "1 RECOVERED",  # Only the clean second effort at the disputed squint counts.
    "extra_wrong_0": "0 EXTRA WRONG",  # Include the control in the additional wrong-action count.
}


class _StudyReplay:
    """Respond to visible instructions on the next physics tick and verify every scored round."""

    def __init__(self, report: dict) -> None:
        self.report = report  # Preserve partial evidence if an assertion fails during the replay.
        self.verify_turns = report.get("verify_turns", False)  # Match the selected fixture to its expected score.
        self.follow_up = report.get("follow_up", False)  # Only this fixture expects two additional prompts.
        self.windows = 36 if self.follow_up else 30  # Three displayed phases per trial, including the controls.
        self.pages = ("score_9", "wrong_0" if self.verify_turns else "wrong_1")  # Keep the original denominator.
        if self.follow_up:  # These pages summarize just the additional retry and control.
            self.pages += ("recovered_1", "extra_wrong_0")  # Check all four labels in their displayed order.
        self.checks = report["study_checks"] = []  # Preserve each actual label transition and its physics time.
        self.prompts = []  # Observe the shuffled instructions without reading the hidden schedule.
        self.cue = None  # Supply neutral evidence before the first visible instruction.
        self.since = 0.0  # Measure reaction time against the last observed transition.
        self.last_poll = 0.0  # Bracket each summary deadline between successive real display updates.
        self.done = False  # Continue observing through the final required summary.

    def expression(self, now: float) -> str | dict | None:
        """Drive the existing receiver fixture without changing recognition or motion state."""
        elapsed = now - self.since  # The transition tick belonged to the preceding phase.
        if self.verify_turns:  # Keep both pulse edges on the intended ticks despite float32 physics steps.
            elapsed = round(elapsed, 6)  # A microsecond is much shorter than one sample at any supported rate.
        if elapsed < 0.50:  # Allow a short reaction interval on each prompt.
            return None
        if self.cue == "blink":  # Require the study to observe both closure and reopening.
            return {"EyesClosedL": 0.9, "EyesClosedR": 0.9} if elapsed < 0.70 else None
        if self.cue == "squint" and self.prompts.count("squint") == 1:  # Challenge only the first squint.
            if self.verify_turns:  # Sustain both lid signals after the brief right-eye closure.
                return {
                    "EyesClosedL": 0.13,  # Pass the opposite-eye gate.
                    "EyesClosedR": 0.32 if elapsed < 0.60 else 0.24,  # Activate for [0.50, 0.60), then ease.
                    "LidTightenerL": 0.43,  # Both lids exceed the starter squint thresholds.
                    "LidTightenerR": 0.41,  # Keep the same bilateral effort until the release cue.
                }
            # The original fixture still injects a clear wrong turn during this squint.
            return {"EyesClosedL": 0.04, "EyesClosedR": 0.80, "LidTightenerL": 0.43, "LidTightenerR": 0.41}
        return _STUDY_ACTIONS.get(self.cue)  # Use ordinary commands and relax in every other window.

    def observe(self, status: dict, panel: object, now: float) -> None:
        """Compare the protocol, selected USD text and visible mesh at each transition."""
        _require(status.get("verify_turns", False) is self.verify_turns, "Wrong turn verification mode")
        if self.verify_turns and self.cue == "squint" and self.prompts.count("squint") == 1:
            # A single confirmed action would fail even if the scorer later overlooked it.
            _require(status["state"] != "preview", "The closure pulse produced a command")
        study = status["practice_study"]  # Read one post-dispatch snapshot without polling the receiver.
        if study is None and not self.checks and now < 0.75:  # Let the controller become neutral initially.
            return
        _require(study is not None, "Missing anchored study status")  # Never silently fall back to ordinary FACE.
        _require(status["retry_coach"] is None, "Retry coach is active during a scored study")  # No extra hints.
        phase, cue = study["phase"], study["cue"]  # A stopped or incomplete run cannot earn a score.
        _require(phase != "interrupted", f"Study interrupted: {study.get('reason')}")  # Retain the actual cause.
        previous, self.last_poll = self.last_poll, now  # Keep the preceding timestamp even on unchanged labels.
        if cue == self.cue:  # Avoid stage reads on unchanged ticks.
            return
        step = len(self.checks)  # One transition per baseline, instruction and release.
        expected = ("relax", "prompt", "release")[step % 3] if step < self.windows else "complete"
        _require(phase == expected, f"Expected {expected} at transition {step}, saw {phase}")
        _require(len(study["results"]) == min(step // 3, 10), "Study committed results outside release")
        if self.follow_up and step >= 30:  # Read the additional schedule only after both original blocks end.
            extra = study.get("follow_up")  # Never mistake an ordinary ten-cue run for the requested variant.
            _require(extra and extra["planned"] == 2, "Expected exactly one retry and one control")
            completed = min((step - 30) // 3, 2)  # A release must finish before an additional row appears.
            _require(len(extra["results"]) == completed, "Follow-up committed results outside release")
            if step == 30:  # Store the original evidence before another effort can change it.
                self._check_results(study)  # Both blocks must already contain nine matches and no wrong turn.
            else:
                _require(study["results"] == self.report["study_results"], "Follow-up rewrote original trials")
        if phase == "prompt":  # Only the currently visible instruction can drive a response.
            _require(cue in _STUDY_ACTIONS, f"Unexpected study prompt {cue}")
            if step >= 30:  # Respond only to the two expected extra instructions in either order.
                _require(cue in {"squint", "wink_right"} - set(self.prompts[10:]), "Wrong follow-up cue")
            self.prompts.append(cue)  # Remember the displayed order for independent outcome checks.
        elif phase == "complete":  # The scripted fixture defines the answer independently of the scorer.
            page = step - self.windows  # Start with the original ten-trial score.
            _require(cue == self.pages[page], f"Unexpected score page {cue}")
            if self.follow_up and page:  # Each page should change at the first poll after its two-second deadline.
                deadline = self.checks[self.windows]["time_s"] + 2 * page  # Avoid accumulating rounding drift.
                _require(previous <= deadline + 1e-6 and now >= deadline - 1e-6, "Incorrect summary timing")
            self._check_results(study)  # Validate the original ten independently on every page.
            if self.follow_up:  # Require actual success in the two extra attempts.
                self._check_follow_up(study["follow_up"])  # Never add a recovered gesture to the original score.
        else:
            _require(cue == phase, f"Wrong instruction during {phase}")  # No lingering gesture instruction.
        key = f"study_{cue}"  # Study labels must be distinct from similarly named calibration states.
        text = panel._eye_label_attributes["Phase"].Get()  # Read the live USD metadata attribute.
        _require(panel._eye_label_selection["Phase"] == key and text == _STUDY_TEXT[cue], f"Wrong cue: {text}")
        visible = [  # Check that the selected material is opaque and the mesh remains in front of the camera.
            option
            for option, material in panel._eye_label_materials["Phase"].items()
            if panel._opacity_inputs[material].Get() >= 0.5 and panel._mask_transform_ops[material].Get()[2] == 0
        ]
        _require(visible == [key], f"Expected only {key} visible on the phase panel, saw {visible}")
        self.checks.append({"time_s": now, "phase": phase, "cue": cue, "label": text})  # Keep evidence per change.
        self.cue, self.since = cue, now  # Apply the new expression on subsequent physics samples only.
        self.done = len(self.checks) == self.windows + len(self.pages)  # Never exit before the last display check.

    def _check_results(self, study: dict) -> None:
        """Validate the answer key, held actions, early release and paired ray measurements independently."""
        if "packet_timing" in study:  # Native and older saved test fixtures may differ.
            self.report["study_packet_timing"] = dict(study["packet_timing"])  # Six scalar fields, no raw times.
        self.report["study_results"] = [dict(row) for row in study["results"]]  # Preserve the ten original rows.
        for start in (0, 5):  # Verify each block rather than just the totals.
            _require(set(self.prompts[start : start + 5]) == set(_STUDY_ACTIONS), "Unbalanced study block")
        totals = (9, int(not self.verify_turns))  # Both fixtures must still score the second squint correctly.
        _require((study["matched"], study["unexpected"]) == totals, f"Expected matched and unexpected {totals}")
        for i, row in enumerate(study["results"]):  # Match each result to the original displayed instruction.
            cue = self.prompts[i]  # The study cannot use its own recorded label as the answer key.
            challenge = i == self.prompts.index("squint")  # Identify the disputed cue by displayed order.
            self._check_trial(row, cue, challenge)  # The other nine ordinary responses should be clean.

    def _check_follow_up(self, extra: dict) -> None:
        """Check the retry and successful control independently of the original ten-trial score."""
        rows = extra["results"]  # Match each row to its own displayed prompt and source trial.
        _require(extra["planned"] == len(rows) == 2, "Expected two completed follow-up trials")
        _require(set(self.prompts[10:]) == {"squint", "wink_right"}, "Incorrect follow-up prompt pair")
        totals = (extra["recovered"], extra["retained"], extra["unexpected"])  # Include both extra attempts.
        _require(totals == (1, 1, 0), "Incorrect follow-up totals")  # Exactly one recovery and one control.
        for cue, row in zip(self.prompts[10:], rows, strict=True):  # Accept either presentation order.
            role = "retry" if cue == "squint" else "control"  # The original right turn was the disputed side.
            source = self.prompts[:10].index(cue) + 1  # One-based first squint or earliest successful right wink.
            _require((row["role"], row["source"]) == (role, source), f"Wrong follow-up source or role for {cue}")
            self._check_trial(row, cue, challenge=False)  # Require clean holds, paired timing, release and gaze.
            _require(not row.get("withheld"), f"Unexpected withheld follow-up for {cue}")  # No new dispute.
            _require(500 <= row["onset_ms"] < 2500, f"Invalid follow-up response time for {cue}")  # Reaction delay.
        self.report["study_follow_up"] = extra  # Save the separate counts, roles and paired observations together.

    def _check_trial(self, row: dict, cue: str, challenge: bool) -> None:
        """Validate one displayed cue using the expected response and the controlled ray outage."""
        expected = _STUDY_ACTIONS[cue]  # Silence is correct only for the two negative controls.
        error = "turn_right" if challenge and not self.verify_turns else None  # Only one ordinary error.
        verdict = "missed" if self.verify_turns else "unexpected"  # Suppression does not recover Forward.
        _require((row["prompt"], row["expected"]) == (cue, expected), f"Wrong scoring key for {cue}")
        _require(row["first"] == (error if challenge else expected), f"Wrong first action for {cue}")
        _require(row["unexpected"] == (error if challenge else None), f"Wrong turn evidence for {cue}")
        _require(row["verdict"] == (verdict if challenge else "matched"), f"Bad verdict for {cue}")
        _require(row["matched"] == (not challenge) and row["released"], f"Match or release failed for {cue}")
        if self.verify_turns:  # An undisplayed ordinary preview must see the exact same pulse on this tick.
            first = "turn_right" if challenge else expected  # The pulse would cause an ordinary right turn.
            _require(row["original_first"] == first, f"Original preview disagreed for {cue}")
            unexpected = "turn_right" if challenge else None  # No other prompt should produce a wrong action.
            _require(row["original_unexpected"] == unexpected, f"Wrong original error for {cue}")
            if challenge:  # A competing wink must never receive credit for a Forward response.
                _require(row["original_onset_ms"] is None and not row["original_longest_ms"], "False Forward")
            else:  # These ordinary poses should agree exactly on the common cue and observation clocks.
                _require(row["original_onset_ms"] == row["onset_ms"], f"Different onset for {cue}")
                _require(row["original_longest_ms"] == row["longest_ms"], f"Different hold for {cue}")
        if challenge and self.verify_turns:  # Reject a hidden or momentary Forward substitution.
            _require(row.get("withheld") == "turn_right", "Pulse lacked explicit right-turn rejection evidence")
            _require(row["onset_ms"] is None and row["longest_ms"] == 0, "Pulse earned Forward credit")
        if expected and not challenge:  # A single short preview flicker must not pass.
            _require(row["longest_ms"] >= 250 and row["onset_ms"] is not None, f"Missing hold for {cue}")
        _require(row["baseline_samples"] > 0 and row["baseline_ray_missing"] == 0, "Missing reference ray")
        missing = cue == "squint"  # Remove only the ray while eye packets remain valid throughout the cue.
        _require(  # An empty denominator cannot demonstrate successful facial coverage.
            row["samples"] > 0 and row["ray_missing"] == (row["samples"] if missing else 0),
            f"Wrong ray count for {cue}",
        )
        _require(row["ray_delta_pp"] == (100.0 if missing else 0.0), f"Wrong paired ray change for {cue}")


def _check_study_motion(report: dict) -> None:
    """Check physical root pose and velocity alongside the per-tick command checks."""
    samples = report["motion_samples"]  # Use the same measured physics snapshots as the six-action fixture.
    _require(len(samples) >= 2, "Insufficient native motion measurements during study")
    if report.get("follow_up"):  # Motion evidence must extend through both additional gestures.
        checks = report["study_checks"]  # Use the observed phase boundaries on the same physics clock.
        for index in (31, 34):  # Each follow-up prompt lies between its own baseline and release.
            start_s, end_s = checks[index]["time_s"], checks[index + 1]["time_s"]  # Do not count release frames.
            _require(  # A saved neutral pose alone cannot establish an anchored gesture.
                any(start_s < sample["control_sim_time_s"] < end_s for sample in samples),
                f"No measured motion during follow-up prompt {checks[index]['cue']}",
            )
    start = report["start"]  # Anchored pose following the initial neutral period.
    reference = start["quaternion_wxyz"]  # Include roll and pitch in addition to the ordinary yaw check.

    def orientation_delta(sample: dict) -> float:
        orientation = sample["quaternion_wxyz"]  # Native quaternions have already passed the nonzero check.
        dot = sum(a * b for a, b in zip(reference, orientation))  # Opposite signs represent the same rotation.
        cosine = abs(dot) / (math.hypot(*reference) * math.hypot(*orientation))  # Normalize both measurements.
        return 2 * math.acos(min(1.0, cosine))  # Clamp floating point roundoff at zero angular separation.

    maxima = report["study_motion"] = {  # Preserve each physical quantity in its own units.
        "position_delta_m": max(math.dist(s["position_m"], start["position_m"]) for s in samples),
        "orientation_delta_rad": max(orientation_delta(s) for s in samples),
        "linear_speed_m_s": max(math.hypot(*s["linear_velocity_m_s"]) for s in samples),
        "angular_speed_rad_s": max(math.hypot(*s["angular_velocity_rad_s"]) for s in samples),
    }
    _require(all(value <= 1e-4 for value in maxima.values()), f"Study preview moved the G1 root: {maxima}")


async def _validate(example: object, report: dict, output: Path, run_id: str) -> None:
    """Feed synthetic expressions through live body arbitration and inspect physics."""
    import numpy as np
    import omni.kit.app
    import omni.timeline
    from isaacsim.robot.policy.examples.interactive.humanoid.face_tracking_input import (
        EXPRESSION_NAMES,
        SQUINT_EXPRESSION_NAMES,
        FaceTrackingSample,
    )

    module = importlib.import_module(
        "isaacsim.robot.policy.examples.interactive.humanoid.facial_locomotion_integration"
    )
    app = omni.kit.app.get_app()
    timeline = omni.timeline.get_timeline_interface()
    await example.load_world_async()
    while not example._physics_ready:
        _require(not example._articulation_health_fault, str(example._articulation_health_fault))
        await app.next_update_async()
    report["test_started_wall_monotonic_s"] = time.perf_counter()
    report["phase"] = "installing_fixture"
    face = example._facial_input
    preview = report["mode"] == "preview"
    _require(face is not None, "Facial profile was not loaded")
    _require(face.controller.config.preview is preview, "Wrong preview configuration")
    _require(face.controller.config.control_mode == "hold", "This fixture validates held expressions")
    _require(face.controller.config.forward_gesture == report["forward_gesture"], "Wrong Forward gesture")
    squint_forward = face.controller.config.forward_gesture == "squint"
    study = _StudyReplay(report) if report["study_preview"] else None  # Ordinary runs retain their native gaze ray.
    split = None  # Ordinary fixture reads remain unchanged outside the bounded split replay.
    if study is not None:  # Validate the effective configuration as well as the command-line request.
        from pxr import Gf  # Project a synthetic center ray through the authored head camera.

        _require(preview and squint_forward and not report["retry_preview"], "Incompatible study configuration")
        report["phase"] = "study_preview"  # Retain failures that precede the initial camera capture.
    expressions = dict(EXPRESSIONS)
    if squint_forward:
        # Use weights just above the launcher's 0.30 starter threshold. This
        # fixture exercises measured motion with a light, uneven squint.
        expressions["forward"] = {
            "LidTightenerL": 0.32, "LidTightenerR": 0.31, "EyesClosedL": 0.12, "EyesClosedR": 0.04,
        }
    _require(example._g1_locomotion == ("stationary" if preview else "policy"), "Wrong base topology")
    _require(example._optical_hands_only, "Optical hand profile was not retained")
    _require(not example._pointing_navigation_enabled, "Pointing navigation unexpectedly owns body input")
    report["effective_heading"] = {
        "enabled": face.controller.config.heading_hold,
        "gain": face.controller.config.heading_gain,
        "max_yaw_speed": face.controller.config.heading_max_yaw_speed,
        "filter_s": face.controller.config.heading_filter_s,
    }
    report["expression_thresholds"] = face.status()["thresholds"]
    report["synthetic_forward"] = expressions["forward"]
    report["synthetic_right_wink"] = expressions["turn_right"]
    report["facial_command_attack_s"] = face.command_attack_s
    fixture = {"elapsed_s": 0.0, "expression": None, "valid": True, "stale": False, "sequence": 0}
    counts = {"facial_updates": 0, "arm_updates": 0, "finger_updates": 0}
    report["updater_calls"] = counts
    report["motion_samples"] = []
    report["state_transitions"] = []
    saved = []
    native_xr = example._xr_core
    real_time = module.time

    def selection_time() -> float:
        """Preserve the exact 10 ms eye boundary despite float32 physics interval rounding."""
        now = fixture["elapsed_s"]  # Only this dispatch uses the synthetic simulation clock.
        return round(now, 6) if split is not None else now  # Remove sub-microsecond drift during the six cases.

    selection_clock = SimpleNamespace(monotonic=selection_time)

    def install(owner: object, name: str, replacement: object) -> None:
        saved.append((owner, name, name in vars(owner), vars(owner).get(name)))
        setattr(owner, name, replacement)

    def vector(value: object, size: int) -> list[float]:
        values = np.asarray(example._first_pose_value(value), dtype=float).reshape(-1)
        _require(values.shape == (size,) and bool(np.isfinite(values).all()), "Invalid native physics vector")
        return values.tolist()

    def snapshot() -> dict:
        positions, quaternions = example.g1.robot.get_world_poses()
        linear, angular = example.g1.robot.get_velocities()
        p, q, v, w = vector(positions, 3), vector(quaternions, 4), vector(linear, 3), vector(angular, 3)
        norm = math.sqrt(sum(component * component for component in q))
        _require(norm > 1e-6, "Invalid measured root quaternion")
        qw, qx, qy, qz = (component / norm for component in q)
        return {
            "control_sim_time_s": fixture["elapsed_s"],
            "position_m": p,
            "yaw_rad": math.atan2(2 * (qw * qz + qx * qy), 1 - 2 * (qy * qy + qz * qz)),
            "quaternion_wxyz": q,
            "linear_velocity_m_s": v,
            "angular_velocity_rad_s": w,
            "status": example.facial_locomotion_status(),
            "filtered_command": [float(value) for value in example._base_command],
        }

    def poll(*, now_s: float | None = None) -> FaceTrackingSample:
        if split is not None:
            sample = split.poll(now_s)  # Feed the normal host path a real decoded OSC snapshot.
            if not split.done:  # The app can run additional ticks before control returns to the fixture.
                split_timing.observe(sample, now_s)  # Count the exact six interventions, including duplicate polls.
            return sample  # Never substitute a result based on the timing observation.
        fixture["sequence"] += 1
        values = dict.fromkeys(EXPRESSION_NAMES, 0.0)
        if squint_forward:
            values.update(dict.fromkeys(SQUINT_EXPRESSION_NAMES, 0.0))
        expression = fixture.pop("one_tick", fixture["expression"])  # Permit a one-sample closure peak at any FPS.
        if isinstance(expression, str):
            values.update(expressions[expression])
        elif expression is not None:
            values.update(expression)
        age = 0.5 if fixture["stale"] else 0.0
        return FaceTrackingSample(
            weights=values,
            valid=fixture["valid"],
            reason="Synthetic native-validation input",
            received_at=fixture["elapsed_s"] - age,
            age_s=age,
            confidence_upper=1.0,
            confidence_lower=1.0,
            sequence=fixture["sequence"],
            eye_sequence=fixture["sequence"] if study is not None else None,  # Guided input updates both together.
        )

    original_face = face.update
    original_arms = example._update_g1_arms_from_hand_tracking
    original_fingers = example._update_g1_fingers
    previous_state = None

    def update_face(dt: float, ray: tuple | None) -> bool:
        nonlocal previous_state
        fixture["elapsed_s"] += float(dt)
        counts["facial_updates"] += 1
        if study is not None and not study.done:  # Use the previous display tick to choose the next input.
            fixture["expression"] = study.expression(fixture["elapsed_s"])  # Feed the normal receiver fixture.
            if study.cue == "squint":  # Drop gaze alone while preserving the independent face stream.
                ray = None
            else:
                camera = Gf.Matrix4d(example._head_camera_transform_op.Get())  # Keep baseline rays off buttons.
                ray = (camera.ExtractTranslation(), camera.TransformDir(Gf.Vec3d(0, 0, -1)))  # Camera center.
        module.time = selection_clock
        try:
            owned = original_face(dt, ray)
        finally:
            module.time = real_time
        if split is not None and not split.done:
            _require(owned, "FACE lost ownership during split preview")
            split.observe(face.controller.command, float(dt))  # Check the actual dispatch, never a second preview.
        if study is not None and not study.done:  # Observe the scene only after the real controller has run.
            study.observe(example.facial_locomotion_status(), example._gaze_controls, fixture["elapsed_s"])
        state = face.controller.command.state
        if state != previous_state:
            report["state_transitions"].append(snapshot())
            previous_state = state
        if preview:
            _require(not any(face.controller.command.velocity), "Preview emitted physical face intent")
            _require(not any(float(value) for value in example._base_command), "Preview retained filtered intent")
        return owned

    def update_arms() -> None:
        counts["arm_updates"] += 1
        original_arms()

    def update_fingers() -> None:
        counts["finger_updates"] += 1
        original_fingers()

    def check_health() -> None:
        _require(example._xr_core is native_xr, "Native XR ownership changed")
        _require(not example._articulation_health_fault, str(example._articulation_health_fault))
        _require(not example.g1.locomotion_fault, str(example.g1.locomotion_fault))
        _require(
            not example._physics_step_error_logged,
            "Physics callback errors: " + str(example._physics_step_error_logged),
        )
        _require(example.g1.robot.is_physics_tensor_entity_valid(), "Native physics views became invalid")
        _require(timeline.is_playing(), "Timeline unexpectedly stopped or paused")

    async def advance() -> None:
        await app.next_update_async()
        check_health()
        samples = report["motion_samples"]
        if not samples or fixture["elapsed_s"] - samples[-1]["control_sim_time_s"] >= 0.1:
            samples.append(snapshot())

    async def wait_sim(seconds: float) -> None:
        end = fixture["elapsed_s"] + seconds
        while fixture["elapsed_s"] + 1e-9 < end:
            await advance()

    async def neutral(seconds: float = 0.35) -> None:
        fixture.update(expression=None, valid=True, stale=False)
        await wait_sim(seconds)
        _require(face.controller.command.neutral_ready, "Fresh neutral expression did not arm recognition")

    def preflight(action: str, start: dict, duration: float) -> None:
        if preview:
            return
        position, yaw = start["position_m"], start["yaw_rad"]
        if action.startswith("turn"):
            _require(example._navigation_scene.is_route_corner_clear(position), "Turn fixture lacks body clearance")
            return
        angle = yaw + (math.pi / 2 if action.startswith("strafe") else 0)
        sign = -1 if action in ("back", "strafe_right") else 1
        speed = {
            "forward": face.controller.config.forward_speed,
            "back": face.controller.config.backward_speed,
            "strafe_left": face.controller.config.lateral_speed,
            "strafe_right": face.controller.config.lateral_speed,
        }[action]
        distance = max(0.60, speed * (duration + face.controller.config.confirm_s) + 0.35)
        goal = (position[0] + sign * distance * math.cos(angle), position[1] + sign * distance * math.sin(angle), 0.0)
        _require(example._navigation_scene.floor_at(goal) is not None, "Translation lacks verified floor")
        _require(
            example._navigation_scene.is_path_clear(position, goal),
            "Translation corridor is blocked: " + str(example._navigation_scene.last_error),
        )

    try:
        install(face.receiver, "poll", poll)
        install(
            face,
            "_session_ready",
            lambda: bool(
                example._physics_ready and not example._timeline_stopped and example._articulation_health_fault is None
            ),
        )
        install(face, "update", update_face)
        install(example, "_update_g1_arms_from_hand_tracking", update_arms)
        install(example, "_update_g1_fingers", update_fingers)
        example.set_facial_locomotion_enabled(True)
        await neutral()
        report["start"] = snapshot()
        if report["split_preview"]:
            from isaacsim.robot.policy.examples.interactive.humanoid.eye_packet_timing import EyePacketTiming
            from isaacsim.robot.policy.examples.interactive.humanoid.face_tracking_input import SteamLinkFaceInput

            report["phase"] = "split_preview"  # Preserve the failed fixture identity in partial reports.
            face.controller.reset()  # Do not inherit the ordinary fixture's packet counter or arming time.
            decoder = SteamLinkFaceInput(require_squint=True)  # Never call start() or bind a socket.
            split_timing = EyePacketTiming()  # Exercise the same timing reader as the guided preview.
            split = _SplitReplay(decoder, EXPRESSION_NAMES, report)
            deadline = fixture["elapsed_s"] + 5.0  # The six 100 Hz cases consume exactly 411 callbacks.
            while not split.done:
                _require(fixture["elapsed_s"] < deadline, "Timed out during the split packet replay")
                await advance()  # Every intervening physics tick reaches the same ordinary FACE dispatch.
            _check_study_motion(report)  # Measure native translation, rotation and both speeds during the replay.
            split_timing.finish()  # Discard temporary pairing state before publishing the timing summary.
            timing = report["split_packet_timing"] = split_timing.status()  # Preserve the aggregate only.
            expected = dict(full=399, together=392, delayed=6, unknown=1, upper_only=0, max_delay_ms=20)
            _require(timing == expected, f"Unexpected regional timing counts: {timing}")  # Check every field.
            report["split_motion"] = report.pop("study_motion")  # Keep the protocol names distinct.
            split = None  # Resume the original synthetic sample generator on the next poll.
            face.controller.reset()  # Discard the separate decoder's sequence and all prior intent.
            await neutral()  # Require the ordinary stream to arm again before any subsequent checks.
            report["split_preview_passed"] = True
        if study is not None:  # Finish the full study before introducing unrelated gesture checks.
            limit_s = 80.0 if study.follow_up else 65.0  # Two extra five-second rounds and two more score pages.
            while not study.done:  # Native callbacks supply the signals and read the resulting scene labels.
                _require(fixture["elapsed_s"] < limit_s, "Timed out waiting for the study results")
                await advance()  # Keep the real physics loop and health checks running.
            _check_study_motion(report)  # A zero velocity request alone cannot prove a stationary body.
            report["study_preview_passed"] = True  # Every required score label and motion check passed.
            await neutral()  # Continue with the original preview validation after the study.
        report["captures"].append(await _capture_camera(example, output / f"{run_id}-ready.png"))
        if report["retry_preview"]:  # Explicit anchored test only, never part of a physical replay.
            report["phase"] = "retry_preview"  # Identify failures before the six direction checks.
            report["retry_checks"] = []  # Preserve partial evidence if a later assertion fails.

            def check_coach(state: str, label: str) -> None:
                """Read the actual USD text selection alongside the observer's status."""
                status = example.facial_locomotion_status()["retry_coach"]  # Reading status must not advance time.
                shown = example._gaze_controls._eye_label_attributes["Blocker"].Get()  # Live panel metadata.
                report["retry_checks"].append(  # Retain both observed values for later verification.
                    {
                        "time_s": fixture["elapsed_s"],  # Use simulation time for each observed transition.
                        "coach": status,  # Only a categorical observer snapshot.
                        "label": shown,  # Verify the selected text on the actual panel.
                        "target": face.controller.command.target,  # Preserve the independent controller decision.
                    }
                )
                # Check observer state.
                _require(status and status["state"] == state, f"Unexpected coaching phase {status}")
                # Verify the selected USD label.
                _require(shown == label, f"Expected {label} on the eye panel, saw {shown}")

            async def disputed_turn() -> None:
                """Reproduce one high closure reading followed by release-band evidence."""
                # Use a release-band right closure while both lid readings remain above activation.
                held = {"EyesClosedL": 0.13, "EyesClosedR": 0.24, "LidTightenerL": 0.43, "LidTightenerR": 0.41}
                fixture.update(expression=held, one_tick={**held, "EyesClosedR": 0.31})  # Exactly one strong sample.
                await wait_sim(0.45)  # Allow confirmation and the rate-limited HUD refresh.
                check_coach("relax", "RELAX BOTH EYES")  # The disputed gesture requires a fresh release.
                # The guarded score may differ from the preview, which must keep its original action.
                _require(face.controller.command.target == "turn_right", "Advisory hint changed the original turn")

            await disputed_turn()  # Begin the successful recovery scenario.
            await neutral(0.40)  # Let both the recognizer and the observer rearm.
            check_coach("retry", "REPEAT YOUR GESTURE")  # Verify that fresh release opened one opportunity.
            fixture["expression"] = "forward"  # The fresh second gesture independently qualifies as Forward.
            await wait_sim(0.55)  # Complete the 0.35 s confirmation and one HUD refresh.
            check_coach("accepted", "NEW GESTURE DETECTED")  # Recognition is independent of the cued intent.
            # Check the raw direction.
            _require(face.controller.command.target == "forward", "A valid retry was not recognized")
            await neutral(0.40)  # Release the second command before checking an independent interruption.
            await disputed_turn()  # Repeat the first conflict to test tracking loss instead.
            fixture["valid"] = False  # Tracking loss must cancel the pending invitation.
            await wait_sim(0.20)  # Let the controller process the interrupted input.
            # Clear stale advice.
            _require(face.status()["retry_coach"] is None, "Tracking loss retained retry evidence")
            # Check the panel as well as the internal status for stale text.
            _require(not example._gaze_controls._eye_label_selection["Blocker"].startswith("retry_"), "Stale HUD")
            await neutral(0.40)  # Resume normal preview with no carry-over.
            check_coach("idle", "SIGNAL READY")  # A fresh neutral restores the ordinary display.
            # Keep the right eye above activation long enough to pass both views.
            both = {"EyesClosedL": 0.13, "EyesClosedR": 0.32, "LidTightenerL": 0.43, "LidTightenerR": 0.41}
            fixture["expression"] = both  # Sustained closure qualifies as a real turn in both views.
            await wait_sim(0.40)  # Wait beyond the right confirmation threshold.
            fixture["expression"] = {**both, "EyesClosedR": 0.24}  # Continue the turn with weaker support.
            await wait_sim(0.40)  # Allow a persistent warning and one display refresh.
            check_coach("idle", "CHECK TURN DIRECTION")  # No retry is credited after a turn has passed.
            # Retain the active turn.
            _require(face.controller.command.target == "turn_right", "Turn warning changed the command")
            await neutral(0.40)  # Release before the ordinary directional checks.
            check_coach("idle", "SIGNAL READY")  # A relaxed face clears the warning.
            events = face.status()["practice_events"]  # Categorical history of the same scripted session.
            report["practice_events"] = events  # Keep bounded evidence in the local synthetic validator report.
            _require(0 < len(events) <= 24, "Expected a bounded preview history")  # Enforce the history bound.
            # The warning must be recorded on the same tick as a real turn.
            _require(any(e["hint"] == "retry_check_turn" and e["target"] == "turn_right" for e in events),
                     "No evidence of the warning during a held turn")
            # A lost signal clears the invitation immediately.
            _require(any(not e["sample_valid"] and e["hint"] is None for e in events),
                     "History missed the face tracking interruption")
            report["retry_preview_passed"] = True  # Position and yaw are checked again after all six actions.
        report["phase"] = "blink_rejection"
        count = face.controller.command.activation_count
        fixture["expression"] = "turn_left"
        await wait_sim(0.05)
        await neutral()
        _require(face.controller.command.activation_count == count, "Brief unilateral closure activated")
        fixture["expression"] = {"EyesClosedL": 0.9, "EyesClosedR": 0.9}
        await wait_sim(0.30)
        await neutral()
        _require(face.controller.command.activation_count == count, "Bilateral blink activated")
        report["blink_rejection_passed"] = True

        report["phase"] = "weak_wink_mouth_rejection"
        # This observed combination is a partial right-eye closure with strong
        # accompanying mouth motion. It must not be interpreted as a sidestep.
        fixture["expression"] = {"EyesClosedL": 0.110, "EyesClosedR": 0.223, "MouthRight": 0.908}
        await wait_sim(face.controller.config.confirm_s + 0.10)
        report["weak_wink_mouth"] = snapshot()
        _require(face.controller.command.activation_count == count, "Weak wink selected a mouth command")
        _require(not any(face.controller.command.velocity), "Weak wink emitted facial velocity")
        _require(not any(float(value) for value in example._base_command), "Weak wink retained filtered intent")
        fixture["expression"] = {"MouthRight": 0.908}
        await wait_sim(face.controller.config.confirm_s + 0.10)
        report["weak_wink_mouth_after_reopening"] = snapshot()
        _require(face.controller.command.activation_count == count, "Reopening promoted wink overlap to a sidestep")
        _require(not any(face.controller.command.velocity), "Wink mouth overlap moved after eye reopening")
        _require(not any(float(value) for value in example._base_command), "Reopening retained filtered intent")
        await neutral()
        report["weak_wink_mouth_rejection_passed"] = True

        report["phase"] = "post_blink_wink"
        # A brief uneven reopening remains a blink. The wearer may deliberately
        # hold one eye closed afterward for the longer configured confirmation.
        fixture["expression"] = {"EyesClosedL": 0.9, "EyesClosedR": 0.9}
        await wait_sim(0.30)
        _require(face.controller.command.activation_count == count, "Bilateral closure selected a turn")
        fixture["expression"] = "turn_left"
        post_blink_confirm = face.controller.config.post_blink_wink_confirm_s
        await wait_sim(post_blink_confirm / 2)
        report["post_blink_short_unilateral"] = snapshot()
        _require(face.controller.command.activation_count == count, "Brief post-blink closure selected a turn")
        _require(not any(face.controller.command.velocity), "Brief post-blink closure emitted velocity")
        _require(not any(float(value) for value in example._base_command), "Brief post-blink closure retained intent")
        await wait_sim(post_blink_confirm / 2 + 0.05)
        report["post_blink_wink_activated"] = snapshot()
        _require(face.controller.command.activation_count == count + 1, "Held post-blink wink did not activate once")
        _require(
            face.controller.command.busy and face.controller.command.target == "turn_left",
            "Held post-blink wink did not select the left turn",
        )
        if not preview:
            _require(face.controller.command.velocity[2] > 0, "Held post-blink wink selected the wrong turn direction")
        await wait_sim(0.10)
        _require(face.controller.command.activation_count == count + 1, "Held post-blink wink repeated activation")
        fixture["expression"] = None
        await wait_sim(0.02)
        _require(not any(face.controller.command.velocity), "Relaxing a post-blink wink retained facial velocity")
        await neutral(5.0 if not preview else 0.35)
        _require(
            max(abs(float(value)) for value in example._base_command) < 1e-5,
            "Post-blink turn did not clear filtered intent after relaxation",
        )
        report["post_blink_wink_stopped"] = snapshot()
        report["post_blink_wink_passed"] = True

        for action in ACTIONS:
            report["phase"] = action
            await neutral()
            duration = report["back_hold_s"] if action == "back" else report["hold_s"]
            entry = {"action": action, "passed": False, "start": snapshot(), "hold_s": duration}
            report["actions"].append(entry)
            preflight(action, entry["start"], duration + 0.40)
            counts_before = dict(counts)
            baseline = face.controller.command.activation_count
            fixture["expression"] = action
            if action == "turn_right":
                # One fresh activation-level sample starts confirmation. The
                # held eye can then settle below activation without being
                # released; the other eye must still pass the strict open gate.
                fixture["expression"] = {"EyesClosedR": 0.31, "EyesClosedL": 0.10, "MouthRight": 1.0}
                await wait_sim(0.05)
                _require(not any(face.controller.command.velocity), "Right wink moved before confirmation")
                fixture["expression"] = {"EyesClosedR": 0.28, "EyesClosedL": 0.10, "MouthRight": 1.0}
            await wait_sim(face.controller._confirmation_for(action) + 0.05)
            _require(
                face.controller.command.activation_count == baseline + 1, "Expression did not activate exactly once"
            )
            _require(face.controller.command.last_action == action, "Wrong facial action selected")
            entry["activated"] = snapshot()
            if action == "turn_right":
                entry["pending_wink_hysteresis_passed"] = True
                # Real Quest winks can move the mouth on the same side. This must
                # not cancel an already qualified turn or select a sidestep.
                fixture["expression"] = dict(expressions["turn_right"], MouthRight=1.0)
                await wait_sim(face.controller.config.confirm_s + 0.05)
                entry["mouth_overlap"] = snapshot()
                command = face.controller.command
                _require(command.busy and command.target == "turn_right", "Mouth overlap cancelled the right wink")
                _require(command.activation_count == baseline + 1, "Mouth overlap repeated the right-turn activation")
                if not preview:
                    _require(command.velocity[2] < 0, "Mouth overlap changed the right-turn direction")
                    _require(not any(command.velocity[:2]), "Mouth overlap added translation to a right turn")
                entry["mouth_overlap_passed"] = True
                # A confirmed calibrated wink tolerates small noise in the open
                # eye without repeating the activation interval.
                fixture["expression"] = {"EyesClosedL": 0.17, "EyesClosedR": 0.31, "MouthRight": 1.0}
                await wait_sim(0.10)
                command = face.controller.command
                _require(command.busy and command.target == "turn_right", "Opposite-eye noise interrupted right turn")
                _require(command.activation_count == baseline + 1, "Opposite-eye noise repeated turn activation")
                fixture["expression"] = dict(expressions["turn_right"], MouthRight=1.0)
                entry["right_wink_hysteresis_passed"] = True
            elif not action.startswith("turn"):
                # Keep the same already-qualified translation hold while both eye
                # channels fluctuate just above the strict starting gate. This
                # must preserve intent, heading, and the single activation.
                fixture["expression"] = dict(expressions[action], EyesClosedL=0.16, EyesClosedR=0.16)
                if action == "forward" and squint_forward:
                    # Carrying can tense the lips. A clear bilateral squint owns
                    # Forward even when these mouth channels become expressive.
                    fixture["expression"] = dict(
                        expressions["forward"], MouthRight=0.8, MouthLeft=0.4, LipPuckerL=0.5, LipPuckerR=0.5
                    )
            await wait_sim(duration)
            entry["held"] = snapshot()
            _require(face.controller.command.activation_count == baseline + 1, "Held expression repeated activation")
            _require(face.controller.command.busy, "Held expression stopped before release")
            if not action.startswith("turn"):
                if action == "forward" and squint_forward:
                    entry["held_squint_passed"] = True
                    entry["squint_mouth_overlap_passed"] = True
                else:
                    entry["held_mouth_eye_hysteresis_passed"] = True
            _require(counts["arm_updates"] > counts_before["arm_updates"], "Arm updater stopped during locomotion")
            _require(
                counts["finger_updates"] > counts_before["finger_updates"], "Finger updater stopped during locomotion"
            )
            # A briefly mixed signal must stop, then recover the already-held
            # command without requiring a different expression or full neutral.
            # The clean recovery samples deliberately stay below activation and
            # above release: they continue known intent, never start a new one.
            weak_hold = {
                "forward": {"JawDrop": 0.40},
                "back": {"LipPuckerL": 0.37, "LipPuckerR": 0.37},
                "strafe_left": {"MouthLeft": 0.40},
                "strafe_right": {"MouthRight": 0.40},
                "turn_left": {"EyesClosedL": 0.40},
                "turn_right": {"EyesClosedR": 0.26},
            }[action]
            if action == "forward" and squint_forward:
                weak_hold = {"LidTightenerL": 0.22, "LidTightenerR": 0.23}
            ambiguous = dict(weak_hold)
            if action.startswith("turn"):
                ambiguous["EyesClosedR" if action == "turn_left" else "EyesClosedL"] = (
                    0.25 if action == "turn_left" else 0.21
                )
            elif action == "forward" and squint_forward:
                # Reject an uneven partial eye closure that meets neither the
                # bilateral squint gate nor either unilateral wink predicate.
                ambiguous.update(EyesClosedL=0.54, EyesClosedR=0.24)
            else:
                ambiguous.update(EyesClosedL=0.20, EyesClosedR=0.20)
                ambiguous["LipPuckerL" if action.startswith("strafe") else "MouthRight"] = 0.36
            fixture["expression"] = ambiguous
            await wait_sim(0.05)
            entry["ambiguous_hold"] = snapshot()
            _require(not any(face.controller.command.velocity), "Ambiguous hold retained a movement request")
            _require(
                not any(float(value) for value in example._base_command), "Ambiguous hold retained filtered movement"
            )
            fixture["expression"] = weak_hold
            await wait_sim(0.05)
            _require(not any(face.controller.command.velocity), "Interrupted hold resumed before fresh confirmation")
            await wait_sim(face.controller._confirmation_for(action) + 0.05)
            entry["same_hold_recovered"] = snapshot()
            command = face.controller.command
            _require(command.busy and command.target == action, "Clean same expression remained locked out")
            _require(command.activation_count == baseline + 1, "Recovery incorrectly counted a new gesture")
            if not preview:
                _require(any(command.velocity), "Recovered hold did not restore physical intent")
            fixture["expression"] = action
            entry["same_hold_recovery_passed"] = True
            if action == "forward":
                # An ordinary blink pauses the request. Holding the same Forward
                # expression through reopening resumes it after confirmation,
                # without requiring full facial neutral or counting a new action.
                fixture["expression"] = dict(expressions["forward"], EyesClosedL=0.9, EyesClosedR=0.9)
                await wait_sim(0.05)
                entry["blink_paused"] = snapshot()
                command = face.controller.command
                _require(command.state == "blink_pause", "Held forward did not enter blink pause")
                _require(command.target == "forward", "Blink pause discarded the held Forward target")
                _require(not any(command.velocity), "Blink pause retained facial velocity")
                _require(
                    not any(float(value) for value in example._base_command), "Blink pause retained filtered intent"
                )
                _require(command.activation_count == baseline + 1, "Blink pause counted a new activation")
                await wait_sim(0.25)
                fixture["expression"] = "forward"
                await wait_sim(0.05)
                entry["blink_reconfirming"] = snapshot()
                command = face.controller.command
                _require(command.state == "confirming", "Open eyes did not reconfirm the held Forward expression")
                _require(not any(command.velocity), "Blink recovery moved before confirmation")
                await wait_sim(face.controller._confirmation_for("forward") + 0.05)
                entry["blink_resumed"] = snapshot()
                command = face.controller.command
                _require(command.busy and command.target == "forward", "Held forward did not resume after the blink")
                _require(command.activation_count == baseline + 1, "Blink recovery counted a new forward activation")
                if not preview:
                    _require(command.velocity[0] > 0, "Blink recovery did not restore forward intent")
                    before_heading = entry["held"]["status"]["heading"]["target_yaw_rad"]
                    resumed_heading = entry["blink_resumed"]["status"]["heading"]["target_yaw_rad"]
                    _require(
                        abs((resumed_heading - before_heading + math.pi) % (2 * math.pi) - math.pi) < 1e-6,
                        "Blink recovery changed the original forward heading",
                    )
                entry["blink_pause_resume_passed"] = True
            # The last translation exercises stale input while still holding.
            fixture["stale"] = action == "forward"
            if action != "forward":
                fixture["expression"] = None
            await wait_sim(0.02)
            entry["released"] = snapshot()
            _require(not any(face.controller.command.velocity), "Released/stale expression retained intent")
            if fixture["stale"]:
                _require(
                    not any(float(value) for value in example._base_command), "Stale input did not zero the filter"
                )
            await wait_sim(0.35)
            fixture.update(expression=None, valid=True, stale=False)
            await wait_sim(4.65 if not preview else 0.35)
            entry["end"] = snapshot()
            _require(not any(face.controller.command.velocity), "Stopped facial input retained intent")
            _require(
                max(abs(float(value)) for value in example._base_command) < 1e-5,
                "Filtered intent did not settle to zero",
            )
            start, held, end = entry["activated"], entry["held"], entry["end"]
            dx, dy = held["position_m"][0] - start["position_m"][0], held["position_m"][1] - start["position_m"][1]
            forward = dx * math.cos(start["yaw_rad"]) + dy * math.sin(start["yaw_rad"])
            lateral = -dx * math.sin(start["yaw_rad"]) + dy * math.cos(start["yaw_rad"])
            yaw_delta = (held["yaw_rad"] - start["yaw_rad"] + math.pi) % (2 * math.pi) - math.pi
            entry["held_forward_m"] = forward
            entry["held_lateral_m"] = lateral
            entry["held_yaw_rad"] = yaw_delta
            entry["signed_progress"] = {
                "forward": forward,
                "back": -forward,
                "strafe_left": lateral,
                "strafe_right": -lateral,
                "turn_left": yaw_delta,
                "turn_right": -yaw_delta,
            }[action]
            entry["held_duration_s"] = held["control_sim_time_s"] - start["control_sim_time_s"]
            entry["mean_signed_held_speed"] = entry["signed_progress"] / entry["held_duration_s"]
            entry["speed_units"] = "rad/s" if action.startswith("turn") else "m/s"
            if not preview:
                if action in ("forward", "back", "strafe_left", "strafe_right"):
                    active_samples = [
                        start,
                        held,
                        *[
                            sample
                            for sample in report["motion_samples"]
                            if start["control_sim_time_s"] <= sample["control_sim_time_s"] <= held["control_sim_time_s"]
                        ],
                    ]
                    entry["held_heading_error_degrees"] = math.degrees(yaw_delta)
                    entry["max_sampled_heading_error_degrees"] = max(
                        abs(math.degrees((s["yaw_rad"] - start["yaw_rad"] + math.pi) % (2 * math.pi) - math.pi))
                        for s in active_samples
                    )
                    direction = start["yaw_rad"] + (math.pi / 2 if action.startswith("strafe") else 0)
                    entry["max_sampled_cross_track_m"] = max(
                        abs(
                            -(s["position_m"][0] - start["position_m"][0]) * math.sin(direction)
                            + (s["position_m"][1] - start["position_m"][1]) * math.cos(direction)
                        )
                        for s in active_samples
                    )
                    _require(
                        abs(entry["held_heading_error_degrees"]) <= 3.0,
                        "Held translation ended more than 3 degrees off heading",
                    )
                    _require(
                        entry["max_sampled_heading_error_degrees"] <= 6.0,
                        "Held translation exceeded 6 degrees sampled yaw error",
                    )
                    _require(
                        entry["max_sampled_cross_track_m"] <= 0.05,
                        "Held translation veered more than 5 cm off its starting line",
                    )
                _require(
                    entry["signed_progress"] > 0.01,
                    "Physical movement did not make progress in the requested direction",
                )
                _require(
                    math.dist(start["position_m"][:2], end["position_m"][:2]) < report["speed_scale"],
                    "One action exceeded the scaled test corridor",
                )
                samples = [
                    sample
                    for sample in report["motion_samples"]
                    if sample["control_sim_time_s"] >= end["control_sim_time_s"] - 1.0
                ]
                _require(len(samples) >= 5, "Insufficient final stopping-window samples")
                entry["stop_window_net_drift_m"] = math.dist(samples[0]["position_m"][:2], end["position_m"][:2])
                entry["stop_window_yaw_drift_rad"] = abs(
                    (end["yaw_rad"] - samples[0]["yaw_rad"] + math.pi) % (2 * math.pi) - math.pi
                )
                _require(entry["stop_window_net_drift_m"] < 0.04, "Physical base kept drifting after relaxation")
                _require(entry["stop_window_yaw_drift_rad"] < 0.08, "Physical base kept turning after relaxation")
                _require(
                    math.hypot(*end["linear_velocity_m_s"][:2]) < 0.10, "Residual physical speed exceeded stop limit"
                )
            entry["passed"] = True
            print(f"Facial validation: {action} passed ({fixture['elapsed_s']:.2f} simulated seconds)", flush=True)

        report["phase"] = "reset_disarms"
        example._reset_gesture_locomotion()
        _require(not face.enabled, "Scene reset did not disarm facial locomotion")
        _require(not any(float(value) for value in example._base_command), "Reset retained base intent")
        report["reset_disarms_passed"] = True
        report["final"] = snapshot()
        report["captures"].append(await _capture_camera(example, output / f"{run_id}-final.png"))
        check_health()
        if preview:
            observed = [*report["motion_samples"], report["final"]]
            origin = report["start"]
            displacement = max(math.dist(sample["position_m"], origin["position_m"]) for sample in observed)
            rotation = max(
                abs((sample["yaw_rad"] - origin["yaw_rad"] + math.pi) % (2 * math.pi) - math.pi) for sample in observed
            )
            report["preview_max_sampled_position_delta_m"] = displacement
            report["preview_max_sampled_yaw_delta_rad"] = rotation
            _require(displacement <= 1e-4 and rotation <= 1e-4, "Anchored preview moved")
        report.update(passed=True, phase="complete")
    finally:
        module.time = real_time
        try:
            timeline.pause()
            example._reset_gesture_locomotion()
        finally:
            for owner, name, existed, value in reversed(saved):
                if existed:
                    setattr(owner, name, value)
                else:
                    vars(owner).pop(name, None)
            report["fixture_restored"] = module.time is real_time and example._xr_core is native_xr


def main() -> int:
    """Launch one isolated native check, preserve evidence, and close its process."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", choices=("preview", "move"), default="preview")
    parser.add_argument("--control-mode", choices=("hold",), default="hold")  # Only held actions are replayed.
    previews = parser.add_mutually_exclusive_group()  # Retry hints would change the guided study.
    previews.add_argument("--retry-preview", action="store_true", help="Verify the anchored squint retry HUD.")
    previews.add_argument("--study-preview", action="store_true", help="Verify ten anchored eye study trials.")
    previews.add_argument("--split-preview", action="store_true", help="Verify six delayed-mouth OSC cases.")
    # The verification variant uses the same study, pose checks and six additional movement previews.
    parser.add_argument("--verify-turns", action="store_true", help="Test a 100 ms turn pulse in --study-preview.")
    # The extended fixture requires the verified study with simultaneous ordinary-preview observations.
    parser.add_argument("--follow-up", action="store_true", help="Check a clean retry and a right-wink control.")
    parser.add_argument("--forward-gesture", choices=("squint", "jaw"), default="squint")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hold-s", type=float, default=1.5)
    parser.add_argument("--back-hold-s", type=float, default=2.5)
    parser.add_argument("--forward-speed", type=float, default=0.20)
    parser.add_argument("--backward-speed", type=float, default=0.15)
    parser.add_argument("--lateral-speed", type=float, default=0.15)
    parser.add_argument("--yaw-speed", type=float, default=0.25)
    parser.add_argument(
        "--speed-scale", type=float, default=1.0, help="Multiply base facial/gaze requests once, in [1,3]"
    )
    parser.add_argument("--load-timeout", type=float, default=240.0)
    parser.add_argument("--test-timeout", type=float, default=480.0)
    args, kit_args = parser.parse_known_args()
    # Reject incompatible modes before starting Kit.
    if args.retry_preview and (args.mode != "preview" or args.forward_gesture != "squint"):
        parser.error("--retry-preview requires --mode preview and --forward-gesture squint.")  # Keep errors actionable.
    if args.study_preview and (args.mode != "preview" or args.forward_gesture != "squint"):  # Reject before Kit.
        parser.error("--study-preview requires --mode preview --control-mode hold --forward-gesture squint.")
    if args.split_preview and (args.mode != "preview" or args.forward_gesture != "squint"):
        parser.error("--split-preview requires --mode preview --control-mode hold --forward-gesture squint.")
    if args.follow_up and not (args.study_preview and args.verify_turns):  # Never enable an implicit study.
        parser.error("--follow-up requires --study-preview --verify-turns.")
    if args.verify_turns and not args.study_preview:  # Inherit every anchored study restriction.
        parser.error("--verify-turns requires --study-preview.")
    if not math.isfinite(args.speed_scale) or not 1.0 <= args.speed_scale <= 3.0:
        parser.error("--speed-scale must be finite and in [1,3]")
    for name, upper in (
        ("hold_s", 10),
        ("back_hold_s", 10),
        ("forward_speed", 0.65),
        ("backward_speed", 0.45),
        ("lateral_speed", 0.45),
        ("yaw_speed", 0.75),
    ):
        value = getattr(args, name)
        effective = value * args.speed_scale if name.endswith("_speed") else value
        if not math.isfinite(value) or not 0 < effective <= upper:
            parser.error(f"--{name.replace('_', '-')} after speed scaling must be finite and in (0, {upper}]")
    for name in ("load_timeout", "test_timeout"):
        if not math.isfinite(getattr(args, name)) or getattr(args, name) <= 0:
            parser.error(f"--{name.replace('_', '-')} must be positive and finite")
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    run_id = f"face-{args.mode}-{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}-{uuid.uuid4().hex[:8]}"
    report_path = output / f"{run_id}.json"
    report = {
        "passed": False,
        "phase": "starting_application",
        "mode": args.mode,
        "control_mode": args.control_mode,  # Record the validated hold mode alongside the opt-in fixture.
        "retry_preview": args.retry_preview,  # Keep advisory and physical validation evidence separate.
        "study_preview": args.study_preview,  # Distinguish the paired ray experiment in saved evidence.
        "split_preview": args.split_preview,  # An isolated input fixture, never a runtime controller option.
        "verify_turns": args.verify_turns,  # Identify which conflicting signal was injected in the first squint.
        "follow_up": args.follow_up,  # Keep recovery evidence distinct from the original verified fixture.
        "forward_gesture": args.forward_gesture,
        "speed_scale": args.speed_scale,
        "requested_speeds": {
            "forward_m_s": args.forward_speed * args.speed_scale,
            "backward_m_s": args.backward_speed * args.speed_scale,
            "lateral_m_s": args.lateral_speed * args.speed_scale,
            "yaw_rad_s": args.yaw_speed * args.speed_scale,
        },
        "run_id": run_id,
        "hold_s": args.hold_s,
        "back_hold_s": args.back_hold_s,
        "fixture": "Real warehouse, gait and body arbitration; synthetic face samples and XR readiness",
        "clock": "Synthetic monotonic time advanced by physics dt inside facial input callback only",
        "hardware_tracking_tested": False,
        "osc_transport_tested": False,
        "payload_tested": False,
        "headset_visual_acceptance_tested": False,
        "rendered_image_content_reviewed": False,
        "actions": [],
        "captures": [],
    }
    _write_report(report_path, report)
    print(f"Facial validation report: {report_path}", flush=True)
    preview = "1" if args.mode == "preview" else "0"
    os.environ.update(
        {
            "G1_GESTURE_WALKING": "1",
            "G1_LOCOMOTION_INPUT": "gaze",
            "G1_TELEOP_SPEED_SCALE": str(args.speed_scale),
            "G1_POINTING_NAVIGATION": "0",
            "G1_OPTICAL_HANDS_ONLY": "1",
            "G1_WEBCAM_ENABLED": "0",
            "G1_GAZE_PREVIEW": preview,
            "G1_GAZE_MODE": "hold",
            "G1_GAZE_DWELL_S": "0",
            "G1_FACE_ENABLED": "1",
            "G1_FACE_PREVIEW": preview,
            "G1_FACE_RETRY_PREVIEW": "1" if args.retry_preview else "0",  # Ignore ambient host preferences.
            "G1_FACE_STUDY_PREVIEW": "1" if args.study_preview else "0",  # Explicitly disable on all other runs.
            "G1_FACE_VERIFY_TURNS": "1" if args.verify_turns else "0",  # Ignore any inherited experiment setting.
            "G1_FACE_FOLLOW_UP": "1" if args.follow_up else "0",  # Never inherit extra trials on other runs.
            "G1_FACE_MODE": args.control_mode,  # Keep the effective mode synchronized with the test report.
            "G1_FACE_FORWARD_GESTURE": args.forward_gesture,
            "G1_FACE_CALIBRATION_FILE": "",
            "G1_FACE_SQUINT_THRESHOLD": "0.30",
            "G1_FACE_SQUINT_RELEASE_THRESHOLD": "0.15",
            "G1_FACE_SQUINT_CONFIRM_S": "0.35",
            "G1_FACE_SQUINT_MAX_EYE_CLOSURE": "0.55",
            "G1_FACE_SQUINT_MAX_EYE_DIFFERENCE": "0.20",
            "G1_FACE_OSC_PORT": "0",
            "G1_FACE_FORWARD_SPEED": str(args.forward_speed),
            "G1_FACE_BACKWARD_SPEED": str(args.backward_speed),
            "G1_FACE_LATERAL_SPEED": str(args.lateral_speed),
            "G1_FACE_YAW_SPEED": str(args.yaw_speed),
            "G1_FACE_CONFIRM_S": "0.18",
            "G1_FACE_NEUTRAL_S": "0.25",
            "G1_FACE_ACTIVATION_THRESHOLD": "0.65",
            "G1_FACE_RELEASE_THRESHOLD": "0.35",
            "G1_FACE_WINK_THRESHOLD": "0.45",
            "G1_FACE_RIGHT_WINK_THRESHOLD": "0.30",
            "G1_FACE_RIGHT_WINK_RELEASE_THRESHOLD": "0.20",
            "G1_FACE_RIGHT_WINK_CONFIRM_S": "0.25",
            "G1_FACE_RIGHT_MOUTH_THRESHOLD": "0.55",
            "G1_FACE_JAW_THRESHOLD": "0.45",
            "G1_FACE_PUCKER_THRESHOLD": "0.40",
            "G1_FACE_MOUTH_SIDE_THRESHOLD": "0.45",
            "G1_FACE_EYE_OPEN_THRESHOLD": "0.15",
        }
    )
    sys.argv = [sys.argv[0], *kit_args]
    simulation_app = example = task = None
    started = time.perf_counter()
    try:
        from isaacsim import SimulationApp

        simulation_app = SimulationApp(
            {"headless": True, "width": 1280, "height": 960, "renderer": "RayTracedLighting"}
        )
        module = importlib.import_module("isaacsim.robot.policy.examples.interactive.humanoid.humanoid_example")
        expected = ROOT / "source/extensions/isaacsim.robot.policy.examples"
        _require(Path(module.__file__).resolve().is_relative_to(expected), "Isaac loaded a different policy extension")
        report["loaded_module"] = module.__file__
        example = module.HumanoidExample()
        example._behavioral_data_enabled = False
        report["phase"] = "loading_scene"
        task = asyncio.ensure_future(_validate(example, report, output, run_id))
        last_progress = 0.0
        while not task.done():
            now = time.perf_counter()
            test_start = report.get("test_started_wall_monotonic_s")
            deadline = test_start + args.test_timeout if test_start is not None else started + args.load_timeout
            if now > deadline:
                task.cancel()
                raise TimeoutError(f"Wall deadline exceeded during {report['phase']}")
            if now - last_progress >= 5:
                report["wall_elapsed_s"] = now - started
                _write_report(report_path, report)
                print(f"Facial validation: {report['phase']} ({now - started:.1f} wall seconds)", flush=True)
                last_progress = now
            simulation_app.update()
        task.result()
    except BaseException as error:
        report.update(passed=False, error=repr(error), traceback=traceback.format_exc())
    finally:
        if task is not None and not task.done():
            task.cancel()
            if simulation_app is not None:
                try:
                    for _ in range(3):
                        simulation_app.update()
                        if task.done():
                            break
                except Exception as error:
                    report.update(passed=False, cancellation_error=repr(error))
        if example is not None:
            try:
                example.physics_cleanup()
            except Exception as error:
                report.update(passed=False, cleanup_error=repr(error))
        report["wall_elapsed_s"] = time.perf_counter() - started
        _write_report(report_path, report)
        print(f"Facial validation {'passed' if report['passed'] else 'FAILED'}: {report_path}", flush=True)
        if simulation_app is not None:
            try:
                simulation_app.close(exit_code=0 if report["passed"] else 1)
            except Exception as error:
                report.update(passed=False, close_error=repr(error))
                _write_report(report_path, report)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
