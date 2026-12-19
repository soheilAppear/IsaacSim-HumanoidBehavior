# Is gaze dropping out, or is FACE reading a turn?

Use the **ten-cue eye check** to separate three questions.

1. Did FACE actually preview the requested command?
2. Did the gaze ray disappear more often than when the eyes were relaxed?
3. Could the wearer release the expression and return to neutral?

The exercise is an optional part of the G1 simulator. By default it uses
the original FACE recognizer and the gaze ray already supplied by the control loop. A
missing ray can make a button hard to select while facial input still works.
A lost XR session or stale face stream interrupts the exercise.

To check timing independently of the prompts, run the [split-packet audit](split-timing.md).
For gaze availability during free hands and after pickup, use the separate
[delivery observer](carry-eye-study.md). It supplies no gesture labels or prompts.

## One offline report

Run the following from the repository root in standard Python 3.10 or later.
Omit `--output-dir` for a console summary alone. The destination must be a
new folder. The command checks all inputs in memory before creating reports.

```powershell
python -B tools/check_eye_pipeline.py --output-dir output/eye-checks
```

Open `output/eye-checks/index.html`. If you move the report, keep its files
together so the relative links still work. The index separates three questions.

| Page | What a passing check means |
| --- | --- |
| [Eye and mouth timing](split-timing.md) | All 768 input schedules produced the expected confirmation, action timing, direction and zero preview velocity. |
| [Calibration and holds](hold-audit.md) | All 96 acceptance or rejection decisions agreed with an ordinary preview on the same inputs. A correctly rejected capture counts as agreement. |
| [Gaze during tightening](carry-eye-study.md) | All four matched pairs had the programmed hand label, sample counts, gaze losses and Forward response, without a competing action. |

The checks are deliberately separate. Combining the numerators would let
the much larger timing grid obscure a failed hand condition. A failed check
returns exit code 1 and keeps the detailed report for investigation. An invalid
file, an existing folder or an output error returns 2. A successful check
returns 0. No local profile search, socket, browser launch or Isaac startup
is part of this command.

### Include existing simulator results

You can add any of these optional inputs. Replace the example filenames with
the JSON files from the respective validators. The command never picks the
newest file automatically. A guided exercise may intentionally contain a
miss, so these native observations stay outside the three software scores.

```powershell
python -B tools/check_eye_pipeline.py --output-dir output/eye-checks-with-sim `
    --study-validation output/guided/face-preview-example.json `
    --split-validation output/split/face-preview-example.json `
    --carry-validation output/carry/delivery.json
```

The guided page keeps the original ten prompts separate from repeat trials.
The [native timing page](split-timing.md#check-in-isaac-sim) checks the six
planned eye intervals and the measured movement of the anchored base.
The [two delivery pages](carry-eye-study.md#reproduce-the-two-simulated-deliveries)
retain the opposite gaze loss assignments. No raw archive or workstation
path is copied into the report.

Read the [scripted expectations](../tools/check_eye_pipeline.py#L22-L39),
[page assembly](../tools/check_eye_pipeline.py#L42-L114) and
[command handling](../tools/check_eye_pipeline.py#L117-L143) in order.
The [regression tests](../tools/tests/test_gesture_pipeline_controls.py) perturb
the missing-ray count and Forward result independently, guard against socket
use and confirm that existing directories survive an invalid request.
The [native renderer](../tools/gesture_lab/native_split_report.py) selects
only the verified timing, motion and decision fields. Its [tests](../tools/tests/test_gesture_native_split_report_controls.py)
reject a missing command, mislabeled controls, inconsistent counts or a root movement
above the native tolerance.

## Try it

| Goal | Command from the repository root |
| --- | --- |
| Run a scripted example on Python 3.10+ without Isaac or a headset | `python -B tools/run_eye_study.py --demo --html output/eye_study/demo.html` |
| See both previews on identical scripted inputs | `python -B tools/run_eye_study.py --demo --verify-turns --html output/eye_study/paired.html` |
| Rehearse a selected retry and control | `python -B tools/run_eye_study.py --demo --verify-turns --follow-up --html output/eye_study/retest.html` |
| Test pulse duration, timing and intentional wink loss | `python -B tools/run_eye_study.py --compare-turns --html output/eye_study/turns.html` |
| [Change one eye at a time](turn-verification.md#change-one-eye-at-a-time) | `python -B tools/run_eye_study.py --map-closures --html output/eye_study/closures.html` |
| Compare those scripted signals with a local profile | `python -B tools/run_eye_study.py --demo --profile output/eye_calibration_profile.json` |
| Start the anchored headset check on Windows | `.\tools\launch_gesture_study.bat` |
| Show the time check and compare the original on the same packets | `.\tools\launch_gesture_study.bat --verify-turns` |
| Add up to three [follow-up cues](#optional-follow-up) after the ten originals | `.\tools\launch_gesture_study.bat --verify-turns --follow-up` |
| Inspect the finished check while the local scene is still loaded | `python -B tools/run_eye_study.py --live --html output/eye_study/check-01.html` |
| Read a successful native validation run | `python -B tools/run_eye_study.py --validation PATH_TO_VALIDATION.json` |

The report prints to the terminal. Adding `--html` creates a **new** local
file, with no scripts, downloads or external resources. Use another filename
for the next run. Only `--live` contacts the existing local Kit helper. The
offline demo needs no socket, hardware, simulator or extra Python packages.
Pass `--verify-turns` before `--follow-up` on the Windows launcher. For
`--live` and `--validation`, the session already chose its settings. Omit
both flags when reading those results.

### When the eye and mouth packets arrive separately

The optional [packet timing section](split-timing.md#read-the-same-measurements-in-a-headset-session)
counts complete face updates observed together with new eyes, completed later or
lacking comparable timing. It reports eyes-only coverage separately. A mouth
update can publish an eye command only if the latest matching complete eye pair
reached its deadline. Reports from before this instrument omit the section.
The first ten scores and follow-up selection are independent of these counts.

### In the headset

The study keeps G1 stationary even when a gaze button registers. For walking
and turning, [start a separate LIVE WALK session](gaze-and-squint.md#a-button-lights-up-but-the-robot-stays-still).

1. Follow [the Steam Link and Isaac setup](../README.md#start-the-humanoid-in-preview).
   Close any other receiver using port 9015. Choose a launch command above.
   Each sets **both** previews to hold mode, anchors the base and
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
   Allow about a minute plus roughly five seconds per extra cue. After the
   last release, the panel rotates through results every two seconds, starting
   with **N OF 10 MATCHED** and **N UNEXPECTED**. The second number counts trials
   with an out-of-place command, including a wrong command followed by a
   correction.
5. Switch FACE off to inspect a completed result. Run `--live` before the
   next FACE activation, a reset or closing the scene. If the panel shows
   **RESTART FACE** during a follow-up, read the partial result first.
   Resolve the interruption and toggle FACE off and on for a new run.
6. With `--verify-turns`, **TURN BLOCKED RELAX** means that closure did not
   support a turn through the longer confirmation interval. Relax fully.
   If the prompt is still visible you can try it again. A blocked action
   remains visible in the report even if you succeed within the same cue.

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

### Optional follow-up

With `--verify-turns --follow-up`, the study locks the ten-cue score after
the last release. It can then ask for **up to three** fresh attempts.
Each gets a new relaxed reference, the same instruction and a full release
window. The panel shuffles the order and hides each attempt's role.

- **Retry** repeats the earliest eligible miss or brief hold for each of
  squint, left wink and right wink. The original must have ended relaxed
  with no unexpected command. Blink and rest never qualify.
- **Control** repeats a gesture that matched on both original attempts.
  A disputed squint favors the wink on the blocked side. A missed wink
  favors a squint. Otherwise the earliest available stable gesture is used.
  Earlier misses get first choice. Each control can appear once.
  A retry can proceed without a control.

If nothing qualifies, the exercise ends after ten. Otherwise the two extra
score pages show **N RECOVERED** for matched retries and **N EXTRA WRONG**
for repeats with an unexpected command across both roles. The **Selected
follow-up** report also counts controls that stayed matched. **Source**
links each repeat to its one-based original trial number. **Reference error**
shows an unexpected action from the hidden ordinary preview.

If tracking stops before ten completed trials, restart the study. If it
stops during a planned follow-up, run `--live` before restarting FACE or
resetting the scene. The report preserves the first ten and any completed
repeats, marks the follow-up interrupted and omits a final recovery rate.
The selected groups have different histories. Their counts cannot establish
wearer accuracy or show that the extra attempt caused improvement.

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

The study keeps ten primary rows and up to three extra rows in memory. Each includes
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

Adding `--follow-up` to that verified demo schedules no extra cues in the
16 clean runs. Each of the 16 pulse runs keeps **9/10** and then supplies
a clean squint and a right wink. All 16 retries and all 16 controls matched,
with zero extra wrong actions. The missing-ray setting also applies to the
repeated squint. The matrix shows the primary scores. The detailed 60 Hz
example shows the right-wink control from trial 3 and the squint retry from
trial 5. These second efforts are scripted.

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
  A delayed mouth completion can publish a qualified eye action. The last eye
  sample itself must reach the confirmation deadline. The ordinary and verified
  previews both use this check.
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

For the extended native check use `--study-preview --verify-turns --follow-up`
in the same command and choose `--output-dir output/study-native-follow-up`.
The validator checks the original ten, then a clean squint and right wink in
either order. It verifies their source trials, paired actions, timing, holds,
releases, ray counts and measured motion. The native run passed all 40 display
states, recorded **9/10, 0 unexpected, 1 recovered, 1 control retained, 0 extra
wrong**, and passed the six subsequent previews. Measured root displacement,
rotation and speeds were zero. The JSON keeps `study_results` and
`study_follow_up` separate. Use `--validation` with the successful JSON file
to inspect both. Headset readability and real tracking still need direct checks.

## Code walkthrough

The code includes comments at the individual decisions. The table follows
one observation from input to the local report.

| Source lines | What happens |
| --- | --- |
| [Study launcher 3–31](../tools/launch_gesture_study.bat#L3-L31) and [argument tests 139–172](../tools/tests/test_facial_launcher_controls.py#L139-L172) | Require explicit flags in order, isolate inherited settings and keep both previews anchored. |
| [Carrying evidence 965–1091](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L965-L1091) and [startup 249–324](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L249-L324) | Validate carrying prompts, check neutral levels and preserve compatible turns when Forward requires recalibration. |
| [Wink clearance 897–962](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L897-L962) and [shared loader 1094–1118](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L1094-L1118) | Keep the runtime turn adjustment out of the persisted profile. |
| [Capture 1365–1465](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L1365-L1465) | Separate duplicate reads, invalid coverage, full-rate observations and samples used in quantiles. |
| [Blink 1400–1446](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1400-L1446) | Use the eye clock for blink and hold evidence. Gate publication on the selected coverage clock. |
| [Dispatch 825–994](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L825-L994) and [observer 512–698](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L512-L698) | Publish the command first. Gate the study on anchored preview, isolate it from the coach and preserve fault messages. |
| [Trial 26–116](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_study.py#L26-L116) and [schedule 127–172](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_study.py#L127-L172) | Count holds, closures, release and gaze samples. Report the two primary blocks separately from any repeats. |
| [Selection 10–38](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_follow_up.py#L10-L38) and [completion 174–215](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_study.py#L174-L215) | Select eligible sources after trial ten, shuffle once, link repeat outcomes and preserve the first score on interruption. |
| [Observation 217–309](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_study.py#L217-L309) and [panel 198–207](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_controls_scene.py#L198-L207), [500–685](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_controls_scene.py#L500-L685) | Score fresh packets, stop on gaps and rotate the prebuilt labels without waiting for the next bar update. |
| [Scripted replay 25–109](../tools/gesture_lab/study_replay.py#L25-L109) and [CLI 16–193](../tools/run_eye_study.py#L16-L193) | Compare paired gaze conditions, select one source and create an HTML file only on request. |
| [Primary report 60–203](../tools/gesture_lab/study_report.py#L60-L203), [follow-up 206–330](../tools/gesture_lab/study_report.py#L206-L330) and [rendering 333–453](../tools/gesture_lab/study_report.py#L333-L453) | Rebuild the selection, check source numbers and totals, then show completed repeats in their own table. |
| [Native checks 173–358](../tools/validate_facial_walking.py#L173-L358), [timing 620–627](../tools/validate_facial_walking.py#L620-L627) and [flags 1051–1160](../tools/validate_facial_walking.py#L1051-L1160) | Check the panel against independent responses, paired measurements and motion samples during both extra prompts. |
| [Report tests 259–392](../tools/tests/test_gesture_study_report_controls.py#L259-L392) and [validator tests 37–127](../tools/tests/test_gesture_study_validator_controls.py#L37-L127), [193–261](../tools/tests/test_gesture_study_validator_controls.py#L193-L261) | Exercise shuffled order, wrong actions, interrupted repeats, missing measurements and incompatible flags. |
