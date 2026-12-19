# SPDX-License-Identifier: Apache-2.0

"""Observe one uninterrupted preview and score a possible second gesture without cue feedback."""

from __future__ import annotations

from collections import Counter  # Report the most common first-attempt gate without retaining any readings.

from gesture_lab.engine import STARTER, FacialLocomotionConfig, PreviewStream  # Reuse both clock and validation.
from gesture_lab.runtime.eye_retry import EyeRetryCoach  # Same observer as the optional anchored preview.
from gesture_lab.scoring import EXPECTED_ACTIONS, score_trial  # Reuse the original coverage and release checks.


class RecoveryTrial:
    """Retain derived actions and coach events only, without knowledge of the requested gesture."""

    def __init__(self, config: FacialLocomotionConfig = STARTER) -> None:
        self.stream = PreviewStream(config)  # One controller from initial arming through final release.
        self.coach = EyeRetryCoach(config.neutral_s, config.max_sample_age_s)  # Match current timing.
        self.rows = []  # Preserve ordered observations, never raw channel readings.
        self._armed = False  # Eligibility for a visible invitation is fixed when the arm window ends.

    def observe(self, frame: dict) -> dict:
        """Advance the real recognizer and the advisory observer exactly once per poll."""
        command, diagnostic, now, valid, fresh = self.stream.step(frame)  # Use the original eye sequence clock.
        status = self.coach.observe(command, diagnostic, now, frame["sequence"])  # No phase or label sent.
        action = command.target if command.state == "preview" else None  # A pending target is not an activation.
        previous = self.rows[-1]["coach"]["state"] if self.rows else "idle"  # Reject a pre-cue invitation.
        # A candidate or an outstanding invitation disqualifies the current arming sample.
        ready = command.neutral_ready and diagnostic["gesture"] == "neutral" and status["state"] == "idle"
        if frame["phase"] == "arm":  # Eligibility affects the study's invitations only, never recognition.
            self._armed = ready and valid  # A pre-cue expression must end before NOW.
        requested = self._armed and status["state"] == "relax" and previous != "relax"  # Count each onset once.
        self.rows.append(  # Append one observation regardless of tracking quality.
            {
                "t": frame["t"],  # The caller can shift a live clock to its actual prompt onset at scoring.
                "phase": frame["phase"],  # Only relevant to measurement.
                "valid": valid and not frame.get("tail_gap", False),  # Keep missing release data visible.
                "fresh": fresh,  # Count each complete packet at most once.
                "blocker": diagnostic["blocker"] if fresh else "none",  # Never let repeated polls inflate a gate.
                "ready": ready,  # Preserve pre-cue readiness for the independent scorer.
                "requested": requested,  # A silent condition records the exact same invitation.
                "baseline": action,  # Never alter the production preview.
                "action": None if status["suppressed"] else action,  # The original guard on this same timeline.
                "coach": status,  # Retain a separate snapshot through later neutral resets.
            }
        )
        return status  # The live interface can show the next instruction immediately.

    def score(self, case: str, prompt: str, origin: float = 0.0) -> dict:
        """Evaluate the first invitation only and audit every later action for errors."""
        expected = EXPECTED_ACTIONS[prompt]  # Introduce the answer only after recognition.
        phases = ("arm", "prompt", "retry", "release")  # Validate the optional retry phase before combining cues.
        order = [phases.index(row["phase"]) for row in self.rows]  # Unknown phases fail explicitly.
        if any(a > b for a, b in zip(order, order[1:])):  # A second prompt cannot retroactively become a retry.
            raise ValueError("Recovery phases must be chronological.")  # Never reorder a corrupted trace.
        paired = [  # Use the original metric over the full trace, including any second effort.
            {**r, "phase": "prompt" if r["phase"] == "retry" else r["phase"], "t": r["t"] - origin} for r in self.rows
        ]
        guard = score_trial(prompt, paired)  # Count late wrong turns, lost tracking and release failures.
        raw = score_trial(prompt, [{**r, "action": r["baseline"]} for r in paired])  # Include every actual turn.
        cue = [r for r in self.rows if r["phase"] == "prompt"]  # Exclude the instructed second effort.
        covered = guard["coverage_ok"] and any(r["fresh"] for r in cue)  # A retry cannot replace a missing cue.
        request = next((r for r in cue if r["requested"]), None)  # An invitation must begin during the cue.
        episode = []  # Keep an expired or cancelled attempt separate from any later event.
        if request:  # Only the first invitation starts a scored episode.
            for row in self.rows:  # Walk the original clock to retain gaps and late attempts.
                if row["t"] < request["t"]:  # Skip arming and the pre-request segment.
                    continue  # Exclude time before this request.
                episode.append(row)  # Preserve the first terminal result before it disappears from the HUD.
                if row["coach"]["state"] in ("accepted", "expired", "cancelled"):  # Use the first outcome.
                    break  # Later actions still enter the full-trace audit.
        ready = next((r for r in episode if r["coach"]["state"] == "retry"), None)  # Fresh neutral completed.
        accepted = next((r for r in episode if r["coach"]["state"] == "accepted"), None)  # Confirmed second action.
        stop = episode[-1]["coach"]["stop"] if episode else None  # An observed deadline takes precedence.
        boundary = ready["t"] if ready else float("inf")  # No legitimate second response before this point.
        first = [r for r in cue if r["t"] <= boundary]  # A quiet delay must not become a new invitation.
        warning = next((r for r in first if r["coach"]["hint"] == "retry_check_turn"), None)  # Post-onset only.
        # Exclude ordinary idle and confirmation time when ranking blocked starts.
        blockers = Counter(r["blocker"] for r in first if r["blocker"] not in ("none", "confirming", "neutral"))
        common = blockers.most_common(1)  # Resolve ties in first-observed order, without supplying a cue.
        baseline = next((r["baseline"] for r in first if r["baseline"]), "none")  # Raw first-attempt action.
        guarded = next((r["action"] for r in first if r["action"]), "none")  # After withholding disputed turns.
        retry_action = accepted["coach"]["action"] if accepted else "none"  # Never infer a command from the cue.
        wrong = [r for r in self.rows if r["action"] and r["action"] != expected]  # Include release and later errors.
        last_active = max((r["t"] for r in self.rows if r["action"]), default=-float("inf"))  # Last actual hold.
        cleared = any(  # A cached update alone cannot establish that the command stopped.
            r["phase"] == "release" and r["fresh"] and r["t"] > last_active for r in self.rows
        )
        if any(r["t"] <= boundary for r in wrong):  # Keep a visible initial error even if a retry later succeeds.
            result = "unsafe_first"  # Do not hide an initial error behind a successful retry.
        elif wrong:  # The first accepted retry can be followed by a different, unintended direction.
            result = "wrong_retry"  # Include drift after the first good response.
        elif not covered:  # A gap cannot earn a recovery even when the expected command appeared.
            result = "interrupted" if request else "invalid"  # Preserve the lost opportunity.
        elif not guard["armed"] or any(r["action"] for r in self.rows if r["phase"] == "arm"):  # Check neutral.
            result = "unarmed"  # Exclude commands leaked into the cue before readiness.
        elif not request:  # Silence without a request can still be a missed gesture.
            result = "unchanged" if guard["correct"] else guard["outcome"]  # Preserve misses, late starts and holds.
            if expected != "none" and guarded == "none" and guard["correct"]:  # Distinguish an unrequested late hit.
                result = "miss"  # An unsolicited second effort cannot repair a missed first attempt.
        elif stop:  # An explicit stop takes precedence over missing events.
            result = stop  # Distinguish repeated ambiguity, timeouts and premature repeats.
        elif not ready:  # The person never had an opportunity to repeat.
            result = "no_release"  # Recording ended without sufficient relaxation.
        elif guarded != "none" or any(r["action"] and r["t"] <= boundary for r in self.rows):  # Reject double credit.
            result = "early_retry"  # A first success cannot be credited again as a recovery.
        elif not accepted:  # The retry window opened but did not yield an action.
            result = "no_retry"  # The new signal never reached confirmation.
        # Check the phase, the entire trace, the accepted direction and a fresh release sample.
        elif accepted["phase"] != "retry" or not guard["correct"] or retry_action != expected or not cleared:
            result = "interrupted"  # Exclude late starts, silent cues and holds that never released.
        else:
            result = "recovered"  # A new, correct, released response with no wrong action anywhere.

        def elapsed(row: dict | None) -> float | None:
            return None if row is None else round(1000 * (row["t"] - origin), 3)  # Zero is a valid observation.

        return {  # Store categorical evidence and times only.
            "case": case,  # Stable scenario identity for repeated synthetic blocks.
            "prompt": prompt,  # Preserve the instruction without assuming actual intent.
            "expected": expected,  # The score key is explicit for independent analysis.
            "baseline": baseline,  # First production response.
            "baseline_wrong": bool(raw["unexpected"]),  # A good second attempt cannot erase a real first error.
            "guarded": guarded,  # Corresponding first guarded response.
            "first_blocker": common[0][0] if common else "none",  # Most frequent observed gate, not a diagnosis.
            "check_turn_ms": elapsed(warning),  # Warning time from the cue, never a prevented command.
            "reason": request["coach"]["reason"] if request else "none",  # The original cause only.
            "result": result,  # Exactly one primary outcome per trial.
            "retry_action": retry_action,  # The accepted response can itself be wrong.
            "request_ms": elapsed(request),  # Time until the coach requested relaxation.
            "ready_ms": elapsed(ready),  # Time until the retry window actually opened.
            "retry_ms": elapsed(accepted),  # End-to-end latency from the first cue, not the retry cue.
            "coverage_ok": covered,  # Failures remain visible alongside wrong directions.
            "armed": guard["armed"],  # Expose initial eligibility separately.
            "same_input_correct": covered and guard["correct"],  # Score the same effort as one long cue.
        }


def replay_recovery(case: str, prompt: str, frames: list[dict], config: FacialLocomotionConfig = STARTER) -> dict:
    """Score one scripted timeline without resetting between ambiguous and clear evidence."""
    trial = RecoveryTrial(config)  # Never carry the last participant response across cues.
    for frame in frames:  # Consume silence, partial updates and failed attempts too.
        trial.observe(frame)  # Only measurements enter the controller.
    return trial.score(case, prompt)  # Apply the cue once to the recorded responses.
