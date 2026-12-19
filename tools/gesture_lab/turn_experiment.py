# SPDX-License-Identifier: Apache-2.0

"""Compare three motionless previews on matched synthetic cues and a fixed right-closure pulse grid.

The pulse exercise uses the same input under two alternative instructions. Preventing
a right turn during an intended squint can lose a deliberate wink. Neither the fixed
nor the jittered clock can estimate how often either intention occurs in use.
"""

from __future__ import annotations  # Keep the experiment importable without the simulator.

from dataclasses import replace  # Change one recognition setting while preserving the caller's profile.
from math import ceil  # Locate the first eye sample at or after the verification deadline.
from random import Random  # Draw reproducible clock perturbations without changing the synthetic signal stream.
from statistics import median  # Pair latency differences before taking the median.

from gesture_lab.engine import STARTER, compare_trial  # Use the real preview and WinkGuard.
from gesture_lab.runtime import FacialLocomotionConfig  # Keep all per-side thresholds and preview checks.
from gesture_lab.scoring import summarize  # Include later wrong actions, invalid samples and early starts.
from gesture_lab.traces import synthetic_trials  # Share the exact noise, cue timing and release windows.

_RATES = (10, 12, 15, 20, 30, 60, 90, 120)  # Match the original duration sweep, including sparse packets.
_SEED = 0  # Fix both the independent trial noise and the reaction delay at each rate.
_JITTER = 0.20  # Move each timestamp by at most one fifth of its nominal sample period.


def _compare(
    case: str, prompt: str, frames: list[dict], baseline: FacialLocomotionConfig, verified: FacialLocomotionConfig
) -> dict:
    """Score the same input under all three alternatives using the lab's full-trial rules."""
    pair = compare_trial(case, prompt, frames, baseline)  # Advance one controller with and without the offline veto.
    third = compare_trial(case, prompt, frames, verified)  # Recreate the controller with turn verification enabled.
    return {  # Use the unmasked third output so the two experiments never stack.
        "case": case,  # Group related winks without retaining their signal traces.
        "baseline": pair["baseline"],  # Original motionless preview.
        "guarded": pair["guarded"],  # Original preview after the offline WinkGuard.
        "verified": third["baseline"],  # Actual controller with the longer overlap check.
    }


def _winks(trials: list[dict], method: str, cases: tuple[str, str], jitter: bool) -> dict:
    """Include misses in the counts and use only identical successful trials for delay comparisons."""
    rows = [trial for trial in trials if trial["case"] in cases]  # Separate isolated winks from bilateral tightening.
    hits = [row for row in rows if row[method]["correct"]]  # Require a complete, correctly directed trial.
    times = [row[method]["latency_ms"] for row in hits]  # Count successful cue-to-action responses only.
    delays = [  # Remove cue timing and sample rate as confounders within each pair.
        row[method]["latency_ms"] - row["baseline"]["latency_ms"]
        for row in hits
        if row["baseline"]["correct"]  # A missed baseline has no measurable delay.
    ]
    result = {  # Keep timing, sample count and opportunities together.
        "trials": len(rows),  # Keep both directions at every rate.
        "correct": len(hits),  # A veto or missed confirmation is a cost.
        "latency_median_ms": round(median(times), 3) if times else None,  # Use the lab's timing precision.
        "paired": len(delays),  # Show when successful subsets differ.
        "added_median_ms": round(median(delays), 3) if delays else None,  # Missing pairs never imply zero delay.
    }
    if jitter:  # Show the worst observed paired delay under the alternative clocks.
        result["added_max_ms"] = round(max(delays), 3) if delays else None  # Omit any estimate without pairs.
    return result  # Preserve the original fixed-rate schema.


def _counts(pairs: list[tuple[dict, dict]], method: str) -> dict:
    """Score both possible meanings of each identical pulse stream."""
    squints = summarize([s[method] for s, _ in pairs])  # Count turns anywhere, including after an initial Forward.
    return {
        "trials": len(pairs),  # One generated trace per pair of alternative labels.
        "squint_turns": squints["squint_turns"],  # Any unintended turn on the squint interpretation.
        "squint_correct": squints["correct"],  # Silence must never count as a successful Forward.
        "matched_wink_correct": sum(w[method]["correct"] for _, w in pairs),  # Count successful intentional turns.
    }


def _set_pulse(weights: dict, strong: bool) -> None:
    """Hold both tighteners constant and vary only the right closure, independent of the polling clock."""
    weights.update(EyesClosedL=0.13, EyesClosedR=0.32 if strong else 0.24, LidTightenerL=0.43, LidTightenerR=0.41)


def _standard(trials: list[dict], method: str, *, jitter: bool = False) -> dict:
    """Keep the 18-case experiment separate from the deliberately dense pulse grid."""
    scores = [trial[method] for trial in trials]  # One score per ordinary case and sampling rate.
    totals = summarize(scores)  # Preserve the ordinary accuracy denominator and independent tracking checks.
    squints = [score for score in scores if score["prompt"] == "squint"]  # Include interrupted and lost input.
    matched = [trial[method] for trial in trials if trial["case"] == "matched_right_wink"]  # Identical spike.
    return {
        "trials": totals["trials"],  # Never inflate this count with the separate width sweep.
        "correct": totals["correct"],  # Require correct direction, coverage and release.
        "invalid": totals["invalid"],  # Include signal loss even if a command appeared earlier.
        "unarmed": totals["unarmed"],  # Separate an inadequate neutral baseline from a missed response.
        "blink_false_starts": totals["blink_false_starts"],  # Check both clean and uneven blinks.
        "rest_false_starts": totals["rest_false_starts"],  # Check normal and offset resting lids.
        "squints": len(squints),  # Include all prompts labelled Forward.
        "squint_turns": totals["squint_turns"],  # Count even late wrong turns.
        "squint_correct": sum(row["correct"] for row in squints),  # Separate abstention from true recognition.
        "matched_wink_trials": len(matched),  # Use the same cue traces as squint_closure_spike.
        "matched_wink_correct": sum(row["correct"] for row in matched),  # Cost on deliberate matching winks.
        "clean_winks": _winks(trials, method, ("clean_left_wink", "clean_right_wink"), jitter),  # One tight lid.
        "tight_winks": _winks(trials, method, ("tight_left_wink", "tight_right_wink_dip"), jitter),  # Both lids.
    }


def _summary(trials: list[dict], pulses: dict, spikes: list, method: str) -> dict:
    """Attach the grid and endpoint challenges to the fixed-clock summary."""
    short = [pair for ms, pairs in pulses.items() if 10 <= ms <= 300 for pair in pairs]  # Exclude zero controls.
    return {
        **_standard(trials, method),  # Apply the same full-trial scoring rules under either clock.
        "short_pulses": _counts(short, method),  # Match the 240 positive rate/width pairs in the original sweep.
        "deadline_spikes": _counts(spikes, method),  # Only the first and confirmation samples cross the marker.
        "pulses": [{"duration_ms": ms, **_counts(pairs, method)} for ms, pairs in pulses.items()],  # Across rates.
    }


def compare_turns(config: FacialLocomotionConfig = STARTER) -> dict:
    """Return deterministic aggregate outcomes for a squint hold preview without retaining raw input."""
    baseline = replace(config, verify_turns=False)  # Always retain the original comparison, even on a verified input.
    verified = replace(config, verify_turns=True)  # The configuration rejects walking or step controls.
    trials = []  # Store only derived scores until all rates are represented.
    pulses = {ms: [] for ms in range(0, 451, 10)}  # Include a negative control and widths beyond confirmation.
    spikes = []  # Test two isolated closure peaks independently of continuous pulse width.
    deadline = max(config.squint_confirm_s, config.right_wink_confirm_s or config.confirm_s)  # Overlap timer.
    for hz in _RATES:  # Expose rate-dependent rounding of observed pulse widths.
        decision = ceil((deadline - 1e-12) * hz)  # Match the controller's tolerance at an exact tick boundary.
        for case, prompt, frames in synthetic_trials(_SEED, 1, hz):  # One complete block per rate.
            trials.append(_compare(case, prompt, frames, baseline, verified))  # Score before editing the template.
            if case != "squint_closure_spike":  # Use the original sweep's cue delay and neutral reference.
                continue
            effort = [f["weights"] for f in frames if f["weights"]["LidTightenerL"] >= 0.30]  # Skip neutral.
            for ms, pairs in (*pulses.items(), (None, spikes)):  # None selects the separate two-peak stress case.
                if ms is None and decision >= len(effort):  # A long custom timer may exceed this cue.
                    continue  # Do not count a missing second peak as a successful challenge.
                for index, weights in enumerate(effort):  # Place the pulse at the first observed effort.
                    # End each regular pulse before its endpoint. The two isolated peaks share the same weak tail.
                    strong = index in (0, decision) if ms is None else index * 1000 < ms * hz
                    _set_pulse(weights, strong)  # Keep amplitudes identical to the jittered comparison.
                squint = _compare(case, "squint", frames, baseline, verified)  # A turn is a directional error.
                wink = _compare(case, "right_wink", frames, baseline, verified)  # The same turn can be requested.
                pairs.append((squint, wink))  # No frames or thresholds survive the comparison.
    return {
        "source": "synthetic",  # Exclude any interpretation as wearer measurements.
        "seed": _SEED,  # Reproduce the original synthetic trial block.
        "rates_hz": list(_RATES),  # JSON-native ordered list.
        "cases": len(trials) // len(_RATES),  # Each standard scenario contributes once per rate.
        # Keep the method order stable when serializing or printing results.
        "methods": {name: _summary(trials, pulses, spikes, name) for name in ("baseline", "guarded", "verified")},
    }


def compare_timing(config: FacialLocomotionConfig = STARTER, *, repeats: int = 8) -> dict:
    """Replay fixed synthetic signals under jittered clocks and place pulse onset between polls.

    The 18 ordinary cases keep their sample order, phases, signals and duplicate indices.
    Each repetition perturbs their shared clock. Only the independent pulse challenge
    resamples a continuous closure interval at the shifted timestamps.
    """
    if type(repeats) is not int or repeats < 1:  # A boolean or fractional count cannot describe a clock ensemble.
        raise ValueError("Timing repeats must be a positive integer.")  # Reject before generating any traces.
    baseline = replace(config, verify_turns=False)  # Reset even when the caller already opted into verification.
    verified = replace(config, verify_turns=True)  # Reject any live movement configuration.
    trials = []  # Pool ordinary cue outcomes across rate and repeat.
    pulses = {ms: [] for ms in (10, 50, 100, 200, 300, 350, 360, 375, 400, 420, 450, 500)}  # Span the deadline.
    sampled = dict.fromkeys(pulses, 0)  # Count whether each physical pulse reached at least one poll.
    for hz in _RATES:  # Use all eight original rates, including the slower confirmation cases.
        for repeat in range(repeats):  # Reuse the same source noise and vary only observation timing.
            block = list(synthetic_trials(_SEED, 1, hz))  # Get unmodified copies for this clock.
            rng = Random(1000 * hz + repeat)  # The clock is independent of the synthetic noise generator.
            offsets = [rng.uniform(-_JITTER, _JITTER) / hz for _ in block[0][2]]  # One shared offset per poll.
            fraction = rng.random()  # Every pulse width on this clock starts at the same fractional position.
            for case, cue, frames in block:  # Match the two indistinguishable cues even after jitter.
                for frame, offset in zip(frames, offsets, strict=True):  # Require equal-length source signals.
                    frame["t"] += offset  # Keep original phases and eye packet sequence numbers intact.
                trials.append(_compare(case, cue, frames, baseline, verified))  # Score before editing the template.
                if case != "squint_closure_spike":  # Reuse the same effort window as the fixed pulse grid.
                    continue
                first = next(i for i, f in enumerate(frames) if f["weights"]["LidTightenerL"] >= 0.30)  # Effort.
                prior = frames[first - 1]["t"]  # Last idle observation before the synthetic gesture.
                onset = prior + fraction * (frames[first]["t"] - prior)  # Usually precedes the first effort poll.
                effort = [f for f in frames[first:] if f["phase"] == "prompt"]  # Preserve the entire release.
                for ms, pairs in pulses.items():  # Vary only pulse duration within this clock and onset.
                    sampled[ms] += int((effort[0]["t"] - onset) * 1000 < ms)  # A brief peak may go unseen.
                    for frame in effort:  # Use actual elapsed time, including the initial fractional interval.
                        _set_pulse(frame["weights"], (frame["t"] - onset) * 1000 < ms)  # Half-open interval.
                    squint = _compare(case, "squint", frames, baseline, verified)  # A turn is an error here.
                    wink = _compare(case, "right_wink", frames, baseline, verified)  # Charge the same wink cost.
                    pairs.append((squint, wink))  # Retain derived scores only.
    methods = {}  # Keep the same method names and order as the fixed comparison.
    for name in ("baseline", "guarded", "verified"):  # All three views see identical clocks and closures.
        methods[name] = _standard(trials, name, jitter=True)  # Include maximum paired delay among successes.
        methods[name]["pulses"] = [  # Separate unsampled peaks from successful suppression.
            {"duration_ms": ms, "sampled": sampled[ms], **_counts(pairs, name)} for ms, pairs in pulses.items()
        ]
    return {
        "source": "synthetic",  # Timing resamples are never independent wearer observations.
        "seed": _SEED,  # The signal seed is constant across all clock repetitions.
        "repeats": repeats,  # Number of observation clocks per rate.
        "rates_hz": list(_RATES),  # Nominal rates before perturbation.
        "cases": len(trials) // (len(_RATES) * repeats),  # Exclude separate pulse templates.
        "jitter_fraction": _JITTER,  # Maximum absolute timestamp shift in units of a nominal period.
        "methods": methods,  # No individual timestamps, profile values or original signals.
    }
