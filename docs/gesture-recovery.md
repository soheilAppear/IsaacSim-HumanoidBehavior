# Practicing a missed squint or wink

A squint and a right wink can produce the same four eye signals. The first
[gesture lab experiment](gesture-lab.md) showed the cost of withholding a
disputed turn. **Withholding a turn still left the Forward request unanswered.**

This experiment asks whether a fresh attempt can supply the missing evidence.
The person chooses what to repeat. The software never turns an uncertain
wink into Forward. The G1 panel gives advice only in anchored preview.
The retry observer leaves the recognized command, thresholds and physical
stop checks alone. The separate [turn verification experiment](turn-verification.md)
tests withholding a disputed turn in an anchored study. The study can also
[repeat selected cues after the ten trials](gesture-study.md#optional-follow-up).
Those extra cues carry no immediate retry hint.

## Choose a starting point

Run commands from the repository root.

| Goal | Command |
| --- | --- |
| Reproduce the experiment with Python 3.10+ and no headset | `python -B tools/run_gesture_lab.py --recovery` |
| Practice in Isaac Sim 6.1 on Windows | `.\tools\launch_gesture_practice.bat` |
| [Measure ten instructed gestures](gesture-study.md) in anchored preview without retry hints | `.\tools\launch_gesture_study.bat` |
| Compare terminal hints with silent observation after closing Isaac | `python -B tools/run_gesture_lab.py --recovery --source osc --repeats 1` |

The first command opens no socket. The two interactive paths share a
Steam Link receiver port and should run separately. The practice launcher
uses the project's existing Windows VR setup. Set `ISAAC_DIR` if the
standalone installation is elsewhere. See [the VR setup guide](../HUMANOID_VR_CONTROL.md#facial-expression-locomotion)
for Steam Link, Quest Pro and calibration.

## Inspect a missed gesture

1. Run `.\tools\launch_gesture_practice.bat` with no arguments. It selects
   hold for gaze and FACE, squint for Forward, a fixed base and no behavioral
   CSV or dataset camera. The option `G1_FACE_RETRY_PREVIEW=1` is scoped to
   that launch. The wrapper rejects `--move`.
2. Load the humanoid example and start the scene. For an older profile
   without paired hold evidence, run a full **CALIBRATE** in preview.
   Enable **FACE**, look away from the toggle and briefly relax both eyes.
3. Try a gentle squint. Check the selected direction separately from the
   instruction below it. If asked, relax both lids. Wait for **REPEAT YOUR
   GESTURE**, then make one fresh attempt at the action you intended.
   **NEW GESTURE DETECTED** confirms a recognized action. Verify its direction.
4. If the panel says **CHECK TURN DIRECTION**, the original turn is
   already active in preview. Release if the direction is wrong. A valid
   held wink can also produce this warning. A timeout or cancellation ends
   the current exercise. Return to neutral before trying again.

While the scene is still running, the existing local
[Kit helper](../tools/kit_exec.py) can print just the last 24 practice changes.

```powershell
python tools/kit_exec.py "print(*EX.facial_locomotion_status()['practice_events'], sep='\n')"
```

Look for the transition immediately before a missed gesture. `elapsed_ms`
starts at the first event in the exercise. A steady hold creates no new
rows. The history stays in memory and clears on a new FACE exercise,
calibration, timeline reset or scene closure. A stick takeover or toggle-off
remains visible until then. The history omits weights, thresholds, ray
coordinates, device names and wall time. Avoid printing or sharing the
**entire** FACE status dictionary, which includes raw values and local paths.

| Observed combination | Interpretation and useful check |
| --- | --- |
| `ray_present=False`, `session_ready=True`, `sample_valid=True` | The gaze buttons lost their ray. An armed facial gesture can still work. Look at `gesture`, `state` and `target`. |
| `session_ready=False` | Check the headset connection, timeline and scene health before interpreting a missed cue. |
| `sample_valid=False` | Check the face stream, age and upper-face confidence. A valid gaze ray cannot replace a missing expression. |
| `state=confirming`, `target=forward` | Keep the two lid bars above their activation markers until the command reaches `preview`. The launcher uses 350 ms for a new squint. |
| `gate=right_eye` while trying a left wink | The opposite eye blocked the turn. Check both closure bars in preview. The reverse case is `left_eye`. |
| `gate=eye_closure` or `release_lids` | Check for a deep closure or a lingering wink candidate. Relax both lids before the next squint. |
| `event=stick_override` or `toggle_off` | FACE gave up body control. Center the sticks and enable FACE again after inspecting the handoff. |
| `state=preview`, `target=turn_right`, `hint=retry_relax` | The controller recognized a right turn. The experiment disputed the evidence. Only the guarded score withholds it. |

The program records the existing controller gate before replacing its display
text with a hint. A missing ray says nothing about which button the wearer
intended to select. The history contains no measured walking velocities.

## How a retry works

The observer sees a command, its recognition diagnostics, time and eye
packet counter. It never receives the instructed gesture. It uses the
[existing experimental guard](gesture-lab.md#what-is-new-in-this-project)
on the same preview tick. The following timing values are experimental choices.

1. **Arm.** Require fresh, continuous neutral samples for the configured
   interval, normally 250 ms. A pending direction alone does not count.
2. **Request relaxation.** Invite one repeat when the guard disputes a
   confirmed wink with simultaneous tightening, or when the same opposite-eye
   or lid-release gate persists for 200 ms. Ignore ordinary blinks. A delayed
   full-face update can finish an eye candidate between eye packets. Preserve
   its veto only until the next fresh eye packet or an interruption.
3. **Wait up to 2.5 seconds for neutral.** A partial eye update can interrupt
   relaxation. It cannot finish the interval. Restarting a gesture before
   neutral completes cancels the attempt, even if it ramps up gradually.
4. **Allow 2 seconds from neutral for a new confirmation.** A new squint,
   left wink or right wink must independently pass its ordinary timer.
   The same gesture can be repeated. A second conflict ends the invitation.
   Loss of tracking, a clock restart, brake, handoff or fault clears advice.
5. **Score once after release.** In the lab, the first guarded response must
   be silent. Require a new confirmed response matching the cue in the retry
   window, complete tracking, no wrong guarded direction anywhere and a fresh
   observation after the hold stops. Preserve a later wrong turn even if the
   first retry was correct. An initial accepted wrong turn stays an error.

The [split-packet audit](split-timing.md) checks both sides of a timing boundary.
A qualified wink can publish when the full face arrives later. A short
one cannot pick up the extra time from that delay.
The underlying FACE recognizer also tracks the eyes separately from a
slower mouth stream. A complete eye pair can interrupt rest before the
next full face arrives. In full-face mode, finishing the rest still needs
a fresh full face. A reversal during a pending wink cancels its original
timer. Returning to that side requires a new crossing and confirmation.
The [split-packet checks](../tools/tests/test_gesture_turn_verification_controls.py#L202-L226)
reproduce both cases. If a new eye pair interrupts an active command while
the mouth packet is pending, FACE also [clears the old movement request](gaze-and-squint.md#4-decide-whether-a-squint-is-forward)
on that tick. The coach has no part in this decision.

A separate warning handles a different case. A supported turn can remain
active below its original start threshold because the release threshold is
lower. In the absence of a retry, if both lids stay tight while closure
remains below the turn's activation marker for 200 ms, the panel shows
**CHECK TURN DIRECTION**. The guard already passed the turn. This warning
cannot revoke it and gives no recovery credit.

## Compare visible and silent hints

Finish full preview calibration, then close Isaac so port 9015 is available.
Keep Steam Link face tracking on and the terminal visible in desktop view.
Use a saved profile explicitly to reproduce its thresholds. Omit `--profile`
to test the launcher starter settings instead.

```powershell
python -B tools/run_gesture_lab.py --recovery --source osc --repeats 1 --seed 42 --profile output/eye_calibration_profile.json
```

One randomized block has ten cues. Squint, left wink, right wink, blink and
rest each appear once with hints and once without. Both conditions start
with two seconds to relax, then **NOW** starts the 1.5-second response
window. Hold comfortably for about one second and release. If needed,
repeat once before **STOP**. When **RELAX** appears, wait for **AGAIN**.
The silent condition registers the same internal requests without printing
them. Both conditions observe a requested trial through the same maximum
release and retry allowance plus one poll, then watch one second after
**STOP**. The terminal logs the separate turn warning without displaying it.
Ctrl+C cancels and closes the receiver.

A first block checks that the setup works. For a wearer comparison, keep
the same profile for several shuffled blocks. Record headset fit changes
separately. Compare recoveries per request, wrong first directions, wrong
retries, tracking failures and time from **NOW**. Repeat after reseating
the headset. Learning, order and changes in the number of eligible requests
can affect the comparison. A zero-request condition has no recovery rate.

`--recovery` and `--sweep` use different protocols. Run them separately.
Each completed study writes three files in a new folder under
`output/gesture_lab/`. The CLI refuses to overwrite a previous session.
It reads the selected profile without editing it. Reports omit raw samples,
confidence values, fitted thresholds and profile paths. Keep wearer-derived
results private.

| Output | How to read it |
| --- | --- |
| `report.html` | Open locally. Compare all requests, successful retries, failure reasons, time costs and the visible versus silent conditions for OSC. |
| `trials.csv` | One row per cue includes both efforts and the final verdict. Filter `baseline_wrong` first to find original direction errors. Check `first_blocker` for misses, `reason` for requests and `check_turn_ms` for late warnings. |
| `scores.json` | Contains the same ordered trials, summary and live condition totals. Absent times are null. All timing fields end in `_ms` and start at **NOW**. |

`unchanged` means a successful control without a request. `miss` means
the expected first response was absent without an invitation. `first_blocker`
is the most frequent qualifying gate on distinct first-attempt packets,
excluding neutral, confirming and no gate. A tie selects the first observed
gate. It identifies a gate to inspect. It cannot prove what caused the miss.

## Results with scripted inputs

The default run contains 22 scenarios, ten repeats each, seed 42. The
same protocol was replayed at 10, 12, 15, 20, 30, 60, 90 and 120 Hz.
All eight rates gave the same counts. The scenario mix deliberately
includes hard failures and repeated controls. These are software checks.
No wearer participated.

| Measure | 60 Hz | Eight rates combined |
| --- | ---: | ---: |
| Trials | 220 | 1,760 |
| Requests to relax | 160 | 1,280 |
| Fresh neutral completed | 130 | 1,040 |
| Correct, released second response in the guarded view | 70 | 560 |
| Of those recoveries, original preview emitted a wrong direction | 30 | 240 |
| Wrong direction during a retry | 20 | 160 |
| Wrong first direction passed the guard | 10 | 80 |
| Warnings on a weakening accepted turn | 20 | 160 |

At 60 Hz **70 of 160 requests** met the full recovery rule. The median
time from the initial cue to a successful second confirmation was 1,983 ms.
At 10 Hz it was 2,100 ms. The 90 unsuccessful requests at 60 Hz consisted
of 30 without a timely second confirmation, 20 wrong retries and ten each
with no release, an early restart, repeated ambiguity or lost tracking.
A missing release stays in the denominator.

Two matched comparisons explain why the system asks the wearer to try again.

- `retry_squint` and `retry_right_wink` have the same observations until
  the second effort. A clean bilateral repeat produced Forward. An independent
  unilateral repeat produced a right turn. The prompt enters only at scoring.
- `sustained_spike_squint` and `sustained_spike_wink` have the same signals
  through final release. Both produced the same right turn and the same
  warning. The turn was an error for one cue and correct for the other.

**A guarded recovery can still contain an original direction error.** At
60 Hz the unmodified controller produced a wrong direction in 30 of the 70
guarded recoveries. All 70 passed the same guard when the entire signal was
scored as one long cue. This is required by the scoring rule. The synthetic
second effort was supplied by the script, so a wearer comparison is needed
to establish whether advice helps. The [original pulse experiment](gesture-lab.md#sampling-rate-and-pulse-duration)
remains a separate test of the guard's limits.

### Sensitivity to uneven polling

In a second pass over the same 1,760 scripted trials, each nonzero poll
time moved by up to 20% of one nominal period in either direction.
The sample values, sequence numbers and order stayed fixed. **Eight
verdicts changed, all at 12 Hz.** In four of ten matched pairs the
guard withheld the previously accepted right turn. That removed a
wrong turn on the squint cue and a correct turn on the wink cue. With
no scripted second effort, all eight ended in `no_retry`. The total
number of guarded recoveries stayed at 560.

This test perturbs poll timestamps only. It does not model an actual
headset's packet delays or resample a continuous eyelid movement.
At 12 Hz three nominal periods exactly span the 250 ms confirmation
window. Small timing changes can move the decision onto another sample.
To reproduce the changed cases, run this PowerShell block from the root.

```powershell
@'
import random, sys  # Use a separate deterministic clock for each pair.
sys.path.insert(0, "tools")  # Load the checkout's experiment.
from gesture_lab.retry_traces import retry_trials  # Generate a complete shuffled block.
from gesture_lab.recovery import replay_recovery  # Score on the same real preview.

hz = 12  # Three nominal periods span the starter right-wink confirmation time.
for i, (case, cue, frames) in enumerate(retry_trials(42, 10, hz)):  # Preserve block order.
    if case not in ("sustained_spike_wink", "sustained_spike_squint"):  # Select the matched pair.
        continue  # Other cases did not change in the eight-rate run.
    before = replay_recovery(case, cue, frames)  # Score the unmodified clock first.
    rng = random.Random(f"42/{hz}/{i // 22}/sustained_spike_squint")  # Share jitter across labels.
    for frame in frames:  # Move the observation time without changing the signal.
        if frame["t"] != 0:  # Anchor the first instruction.
            frame["t"] += rng.uniform(-0.20, 0.20) / hz  # Bound the shift to a fifth of a period.
    after = replay_recovery(case, cue, frames)  # Start a fresh controller for this replay.
    if before["result"] != after["result"]:  # Print only changes.
        print(i // 22 + 1, case, before["result"], after["result"])  # One row for each changed cue.
'@ | python -B -
```

## Follow the implementation

The source includes comments beside the decisions. Read the following in
order to trace a sample from the launcher or terminal to its final score.

| Source lines | Responsibility |
| --- | --- |
| [Practice launcher](../tools/launch_gesture_practice.bat) | Enable retry hints, disable scheduled cues and keep both modes in hold. Reject arguments and pass only `--preview --no-recording` to the existing wrappers. |
| [CLI 56–111](../tools/run_gesture_lab.py#L56-L111) | Select the protocol, validate the input options, create a new result folder and return after exporting one experiment. |
| [Traces 20–75](../tools/gesture_lab/retry_traces.py#L20-L75) | Define the gestures and both matched pairs. Keep eye closure and lid tightening distinct. |
| [Traces 78–125](../tools/gesture_lab/retry_traces.py#L78-L125) | Schedule cue, release, loss and retry on one clock. Reuse the seed for matched inputs. |
| [Acquisition 23–45](../tools/gesture_lab/acquisition.py#L23-L45) and [74–91](../tools/gesture_lab/acquisition.py#L74-L91) | Poll at measured times, skip missed deadlines, limit startup to ten seconds and release the receiver on cancellation. |
| [Profile 44–66](../tools/gesture_lab/engine.py#L44-L66) | Check the selected profile for a conflicting resting pose, including complete carrying measurements. The retry lab replays the stored markers. The ten-cue study can apply eligible legacy adjustments in memory. |
| [Preview 69–119](../tools/gesture_lab/engine.py#L69-L119) | Carry the packet clock and age into the real hold recognizer. Reject backwards time, a fault or nonzero velocity. |
| [Rest 1040–1076](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1040-L1076) and [turn timing 1162–1195](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1162-L1195) | Stop interrupted rest and reversed wink attempts on the eye clock. Preserve the immediate stop when an active expression changes before the mouth refreshes. Require fresh input to start another timer. |
| [Guard 13–87](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_retry.py#L13-L87) | Require fresh, sustained closure support when the two lid signals compete with a wink. The original lab imports this same class. |
| [Observer 90–172](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_retry.py#L90-L172) | Initialize the timers, expose a copied status, end a single retry and identify persistent blocked starts. |
| [Observer 174–190](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_retry.py#L174-L190) | Check support after an accepted turn. A short dip or duplicate eye packet cannot produce a warning by itself. |
| [Observer 192–278](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_retry.py#L192-L278) | Handle split eye and mouth updates, stale tracking, neutral timing, early attempts, expiry and independent confirmation. |
| [Integration 512–550](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L512-L550) and [597–698](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L597-L698) | Restrict advice to eligible preview. Save the original gate and defer to fault, session, tracking and brake messages. |
| [Dispatch 825–1015](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L825-L1015) | Use the host's ray and control readiness, handle handoffs, publish the existing command, then copy recent practice events on status reads. |
| [Labels 70–75](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_controls_scene.py#L70-L75) and [refresh 549–574](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_controls_scene.py#L549-L574) | Select existing scene text and clear obsolete advice immediately on an interruption. |
| [Live study 22–90](../tools/gesture_lab/retry_study.py#L22-L90) | Shuffle both conditions, align **NOW**, show only the assigned prompts and reject a missing start or release tail. |
| [Observer records 14–48](../tools/gesture_lab/recovery.py#L14-L48) | Retain the derived preview and guarded responses alongside timing evidence. No cue label reaches the recognizer. |
| [Scoring 50–145](../tools/gesture_lab/recovery.py#L50-L145) | Locate the first invitation, count all direction errors, verify a fresh release and calculate elapsed times. |
| [Export 93–145](../tools/gesture_lab/retry_study.py#L93-L145) and [report](../tools/gesture_lab/retry_report.py) | Count every request, separate the two live conditions and write categorical scores to local CSV, JSON and offline HTML. |
| [Native validation 629–698](../tools/validate_facial_walking.py#L629-L698) | Inject the scripted eye sequence, verify the selected USD text and actual target, interrupt tracking and check the bounded event history. |

## Repeat the validation

From the repository root, run the following standalone commands.

```powershell
# Discover every gesture lab regression with ordinary Python.
python -B -m unittest discover -s tools/tests -p "test_gesture_lab*_controls.py"

# Each rate gets an independent timestamped folder.
foreach ($hz in 10, 12, 15, 20, 30, 60, 90, 120) {
    python -B tools/run_gesture_lab.py --recovery --seed 42 --repeats 10 --hz $hz
}
```

With `ISAAC_DIR` pointing to Isaac Sim 6.1, the following runs the offline
humanoid suite and a separate headless anchored scene. Choose a fresh output
folder for each native run.

```powershell
# Run the CPU-side control, USD, policy and launcher regressions.
& "$env:ISAAC_DIR/python.bat" tools/run_humanoid_tests.py

# Use the checkout's complete extension alongside the standalone runtime.
$extension = Join-Path $PWD "source/extensions/isaacsim.robot.policy.examples"
& "$env:ISAAC_DIR/python.bat" tools/validate_facial_walking.py `
    --mode preview --retry-preview --hold-s 1 --back-hold-s 2.5 `
    --output-dir output/gesture_lab/native-practice-check `
    --ext-path $extension --enable isaacsim.robot.policy.examples-5.2.11 `
    --/app/vulkan=false --/metricsAssembler/changeListenerEnabled=false `
    --/app/extensions/fsWatcherEnabled=0
```

The native replay selected the expected scene text for relaxation,
repeat, detection and the weakening-turn warning. The tracking interruption
cleared the hint. All six directions passed with zero sampled change in
base position and yaw. A separate moving simulation passed all six facial
directions at 3× with a one-second hold and 2.5-second first reverse hold.
None of its 465 sampled statuses contained a coaching hint or practice event.
A separate headless gaze session passed Back, both turns and Forward at
the same scale and hold durations. All three validators restored their
fixtures. The input was scripted in each case.

The Windows verification run after the review fixes passed 1,562 offline
humanoid tests, including 86 standalone gesture lab tests, and 119 separate
EEG tests. See the [failure and recovery checks](humanoid-control.md#failure-recovery-and-placement-checks).
The original 180-trial paired study produced an identical scores file
before and after the shared preview and receiver refactor.

The ten-cue localhost OSC check used scripted packets. It produced two
requests and two guarded recoveries with one visible instruction pair.
The corresponding direct preview made an initial wrong turn in both trials.
A live headset test is still needed to check comfort, display legibility,
tracking reliability and whether prompting improves real outcomes.
