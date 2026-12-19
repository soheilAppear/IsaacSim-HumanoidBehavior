# Is gaze dropping out, or is FACE reading a turn?

Use the **ten-cue eye check** to separate three questions.

1. Did FACE actually preview the requested command?
2. Did the gaze ray disappear more often than when the eyes were relaxed?
3. Could the wearer release the expression and return to neutral?

The exercise is an optional part of the G1 simulator. By default it uses
the original FACE recognizer and the gaze ray already supplied by the control loop. A
missing ray can make a button hard to select while facial input still works.
A lost XR session or stale face stream interrupts the exercise.

## Try it

| Goal | Command from the repository root |
| --- | --- |
| Run a scripted example on Python 3.10+ without Isaac or a headset | `python -B tools/run_eye_study.py --demo --html output/eye_study/demo.html` |
| See both previews on identical scripted inputs | `python -B tools/run_eye_study.py --demo --verify-turns --html output/eye_study/paired.html` |
| Test pulse duration, timing and intentional wink loss | `python -B tools/run_eye_study.py --compare-turns --html output/eye_study/turns.html` |
| [Change one eye at a time](turn-verification.md#change-one-eye-at-a-time) | `python -B tools/run_eye_study.py --map-closures --html output/eye_study/closures.html` |
| Compare those scripted signals with a local profile | `python -B tools/run_eye_study.py --demo --profile output/eye_calibration_profile.json` |
| Start the anchored headset check on Windows | `.\tools\launch_gesture_study.bat` |
| Show the time check and compare the original on the same packets | `.\tools\launch_gesture_study.bat --verify-turns` |
| Inspect the finished check while the local scene is still loaded | `python -B tools/run_eye_study.py --live --html output/eye_study/check-01.html` |
| Read a successful native validation run | `python -B tools/run_eye_study.py --validation PATH_TO_VALIDATION.json` |

The report prints to the terminal. Adding `--html` creates a **new** local
file, with no scripts, downloads or external resources. Use another filename
for the next run. Only `--live` contacts the existing local Kit helper. The
offline demo needs no socket, hardware, simulator or extra Python packages.

### In the headset

1. Follow [the Steam Link and Isaac setup](../README.md#start-the-humanoid-in-preview).
   Close any other receiver using port 9015. Choose one of the two launch
   commands above. Each sets **both** previews to hold mode, anchors the base and
   passes `--no-recording`. There is no `--move` option.
2. Load the humanoid example, press **Play** and start XR. For an older or
   poorly fitting eye profile, select [CALIBRATE](../README.md#calibrate-eyes-in-the-headset)
   while FACE is off. Calibration is a separate operation that can save a
   profile. The exercise itself changes no markers.
3. Enable **FACE**, look away from the toggle, center both sticks and follow
   the phase row on the existing eye panel. The gesture and blocker rows
   continue to describe what the controller sees. The separate
   [retry coach](gesture-recovery.md) stays off during a scored check.
4. Relax for a full second, then follow each instruction until **RELAX NOW**.
   Allow about a minute. The score alternates every two seconds between
   **N OF 10 MATCHED** and **N UNEXPECTED**. The second number counts trials
   with an out-of-place command, including a wrong command followed by a
   correction.
5. Switch FACE off to inspect a completed result. Run `--live` before the
   next FACE activation, a reset or closing the scene. If the panel shows
   **RESTART FACE**, resolve the interruption and toggle FACE off and on.
   An interrupted run cannot be exported as a complete score.
6. With `--verify-turns`, **TURN BLOCKED RELAX** means that closure did not
   support a turn through the longer confirmation interval. Relax fully.
   If the prompt is still visible you can try it again. A blocked action
   remains visible in the report even if a retry succeeds.

| Instruction | Evidence needed |
| --- | --- |
| HOLD A SQUINT | Preview Forward continuously for at least 250 ms after the ordinary confirmation period. |
| HOLD LEFT WINK or HOLD RIGHT WINK | Preview the corresponding turn for at least 250 ms. The opposite eye needs to stay sufficiently open. |
| BLINK ONCE | Observe one bilateral closure and a return to neutral within 600 ms, without a command. |
| KEEP EYES OPEN | Remain neutral throughout, with no previewed action. |
| RELAX NOW | Finish the 1.5 s window with a continuous neutral interval of at least 250 ms, or the profile's longer neutral time. A new command during release counts as unexpected. |

The score describes agreement with instructions. An accidental wrong
expression and a classifier error can produce the same result. For a
disputed turn, compare the closure bars and lid-tightening bars with the
[recognition walkthrough](gaze-and-squint.md) in anchored preview.

## How to interpret a result

- **First action** includes an early or incorrect preview. Pending candidates
  never count. **Onset** measures time from the displayed prompt to the first
  correct preview. It includes reaction and confirmation. **Hold** uses
  distinct fresh eye samples. Two short fragments do not form one long hold.
- **Top gate** is the most frequent nonempty blocker during the cue. Seeing
  `Confirming` during a correct hold is normal. If a left wink is repeatedly
  missed with `Open the right eye`, inspect the right closure bar during
  left winks before changing anything.
- **Rest lost** and **Cue lost** count absent rays per distinct valid eye
  packet. Subtract the immediately preceding relaxed fraction from the cue
  fraction and multiply by 100 to get the reported change in percentage
  points. For example, 0/61 followed by 150/150 is +100 points. A change of
  zero can also mean **both** windows lost every ray. Check the counts.
- A command can be retained through the beginning of release while the
  operator reacts. A newly activated command, a wrong direction at any time,
  or a command before the cue is a separate failure. If a trial has several
  problems, its unexpected action takes precedence over a missed hold.

### Compare the same expression under two rules

With `--verify-turns`, the panel shows the [experimental time check](turn-verification.md).
After dispatch, a separate ordinary preview receives the very same validated
sample, timestamp and physics step. It has its own confirmation history and
no path to the robot or HUD. Only the visible result controls the schedule.
Both streams use a single receiver poll. An absent, faulted or moving
reference interrupts the comparison.

The **Same signals, two previews** table shows original / displayed responses.
Read first and unexpected actions together because a later correction can
hide a wrong turn. Each of the six motion cues can contribute a target onset,
even for a short hold. Onset change subtracts the original time from the
displayed time only when both occurred. A positive value indicates a delay.
The other four cues test blink and rest. Only the displayed preview receives a
release grade. This comparison describes the two decisions on one input
stream. People may respond differently if they see different feedback.

### What the project adds

The schedule shuffles five instructions, then rotates that order by two or
three places. Each gesture appears once per block in different positions.
The wearer cannot receive the same instruction twice across the block
boundary. The paired measurements provide a short diagnostic check. A study of
wearer accuracy would need a larger sample and a separate design.

The controller publishes first. Only the observer knows the instruction.
The observation that changes a label belongs to the previous phase. A cue
lasts 2.5 seconds. Each reference needs a new continuous second of relaxation
and times out after eight seconds. Repeated reads cannot complete a hold,
fill a missing baseline or inflate a denominator. A real preview appearing
on a delayed mouth update still counts. A packet gap longer than the smaller
of 250 ms and the configured freshness limit ends the run.

The study keeps at most ten aggregate rows in memory. Each row includes
decisions, counts and relative times. It retains no eye weights, gaze
coordinates, wall time or profile path. The existing full FACE status
contains more information. The report asks only for `practice_study`.
Keep personal reports local, even when they contain only derived results.

## Reproducible comparison

The demo changes one expression and one independent gaze condition. The
first squint in the pulse condition has a 100 ms right closure of 0.31,
then 0.24 while both lid tighteners remain high. This can start a right
wink at 0.30 and sustain it above the 0.20 release gate. The second squint
stays clean. The missing-ray condition removes the ray throughout both
squints while fresh face packets continue. The simulated response starts
400 ms after the cue. These are controlled signal values.

| Starter settings, ten trials per run | Ray available | Ray missing during squints |
| --- | --- | --- |
| Clean | 10 matched, 0 unexpected | 10 matched, 0 unexpected |
| First squint includes the closure pulse | 9 matched, 1 unexpected right turn | 9 matched, 1 unexpected right turn |

The same result held at **10, 12, 15, 20, 30, 60, 90 and 120 Hz**. Each
of 32 runs used ten instructions, for **320 synthetic observations**.
The code compares all paired output fields. Only the two gaze-loss fields
on squint trials may change when the ray is removed. This checks separation
of the data paths by construction. It cannot establish that headset fit,
facial effort and gaze loss are independent in people.

Running the same matrix with `--demo --verify-turns` keeps all ten clean
matches. In the pulse condition the ordinary reference still turns right,
while the displayed preview scores **9 matched, 0 unexpected, 1 missed**.
The time check withheld the right turn without supplying a Forward command.
Both results hold with and without the ray at all eight rates.

The optional `--profile` uses the same in-memory legacy adjustments as
the simulator with starter settings. The previous [gesture lab](gesture-lab.md)
keeps its as-stored profile semantics for reproducibility. Neither offline
tool writes the profile. Environment-specific launcher overrides can still
change the real scene. Synthetic results with personal markers describe how
those settings respond to a fixed stimulus. They do not measure the wearer.

## Other fixes in this revision

- **Split eye and mouth updates.** A complete blink can arrive while the
  previous mouth values remain valid. The controller now observes the blink
  on the independent eye counter. A short, uneven reopening must clear the
  longer 500 ms post-blink confirmation. A cached mouth refresh cannot
  count the same blink again. A fresh reversal before the mouth refreshes
  cancels the earlier turn timer. A fresh non-neutral eye pair also restarts
  recovery, even when the last full-face snapshot is still current.
- **Calibration between fit samples.** Threshold statistics retain their
  original 30 Hz cadence, or 120 Hz for blinks. The turn-conflict and
  sustained-squint checks now use every fresh, complete observation received
  in the window, including a final delayed poll. Short dips and explicit
  tracking loss break a hold. The limit is 2,048 observations per phase.
  Overflow fails the fit. The temporary rows are discarded after the session.
  A packet never observed by the poller cannot be recovered.
- **Older carrying measurements.** Before lowering a saved right-wink
  marker, the loader checks the highest available right-closure 95th
  percentile in ordinary squints and any recorded carrying rest or squint.
  It leaves a 0.02 margin. A carrying rest with no carrying squint, or invalid
  recorded closure evidence, preserves the existing marker. A stored
  aggregate cannot reconstruct a historical spike.
- **Relaxation after profile migration.** A squint refit respects the higher
  resting and lower intentional lid levels across complete raw and fitted
  carrying blocks. Incomplete carrying pairs prevent automatic refitting.
  A completed neutral capture that contradicts already-saved markers disables
  squint Forward until recalibration. This includes three-prompt refreshes.
  Eligible winks remain usable. The offline profile replay rejects such a
  profile instead of scoring the unavailable gesture.

## Verification

```powershell
python -B -m unittest discover -s tools/tests -p "test_gesture_study*_controls.py"
python -B -m unittest discover -s tools/tests -p "test_gesture_turn*_controls.py"
& "$env:ISAAC_DIR\python.bat" tools/run_humanoid_tests.py
& "$env:ISAAC_DIR\python.bat" tools/validate_facial_walking.py `
    --mode preview --study-preview --control-mode hold --forward-gesture squint `
    --output-dir output/study-native --ext-path "$PWD/source/extensions/isaacsim.robot.policy.examples" `
    --enable isaacsim.robot.policy.examples-5.2.11 --/app/vulkan=false
```

The native validator uses a **different** wrong-response fixture. It
deliberately supplies a strong right wink in place of the first requested
squint. Both squint trials lose the ray. The validator checks the selected
text and visible USD geometry for 32 panel states, the paired counts, one
intentional error and zero change in robot position or orientation.
It then tests the usual six anchored previews. To exercise the time check,
add `--verify-turns` to the native command and use a fresh output directory.
That fixture sends a 100 ms right closure of 0.32, then 0.24. It requires a
right turn in the ordinary reference, no command on the displayed preview,
an explicit withheld right turn, and a successful second squint.
In Isaac Sim 6.1 the paired fixture passed all 32 display states with
**9 matched, 0 unexpected, 1 missed**. Neither squint had a ray during
the cue. The same packets produced one unexpected turn in the reference.
Headset readability, the live connection to a
wearer's session and physical input quality still need direct checks.

## Code walkthrough

The code includes comments at the individual decisions. The table follows
one observation from input to the local report.

| Source lines | What happens |
| --- | --- |
| [Study launcher](../tools/launch_gesture_study.bat) | Keep flags local, accept only the optional verification choice, fix both previews and disable dataset recording. |
| [Carrying evidence 774–882](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L774-L882) and [startup 238–313](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L238-L313) | Validate both carrying prompts, test saved neutral levels before and after migration and preserve compatible turns when Forward requires recalibration. |
| [Wink clearance 688–771](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L688-L771) and [shared loader 885–909](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L885-L909) | Validate carrying evidence and keep the runtime turn adjustment out of the persisted profile. |
| [Capture 1128–1225](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L1128-L1225) | Split duplicate reads, invalid coverage, full-rate observations and samples used in quantiles. |
| [Blink 1361–1408](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1361-L1408) | Use the eye clock for blink evidence and the selected coverage clock for ordinary confirmation. |
| [Dispatch 773–940](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L773-L940) | Consume the original face and gaze inputs, apply ownership and publish a command before updating the panel. |
| [Observer 494–649](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L494-L649) | Gate the exercise on anchored preview, isolate it from the coach and protect fault and tracking messages. |
| [Trial 21–114](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_study.py#L21-L114) | Count confirmed actions, continuous holds, closure episodes, release and both gaze denominators. |
| [Schedule 117–208](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_study.py#L117-L208) | Order cues, gather the paired baseline, time each response and commit a bounded result. |
| [Observation 210–262](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_study.py#L210-L262) | Separate actual command transitions from fresh eye evidence, stop on gaps and rotate scores. |
| [Display 494–679](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_controls_scene.py#L494-L679) | Select existing USD labels and show the new instruction without waiting for the next bar refresh. |
| [Scripted replay 25–95](../tools/gesture_lab/study_replay.py#L25-L95) | Change the input conditions independently and compare paired results at every rate. |
| [Report 60–273](../tools/gesture_lab/study_report.py#L60-L273) and [CLI 16–118](../tools/run_eye_study.py#L16-L118) | Check balanced blocks and privacy, format fixed fields and create a file only on request. |
| [Native checks 80–193](../tools/validate_facial_walking.py#L80-L193) | Respond to the visible panel and reject missing, invisible or wrongly scored transitions. |
