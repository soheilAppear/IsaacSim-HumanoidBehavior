# Can a squint trigger an unintended turn?

The original controller turned during **24 of 72 squint cues** in the fixed-rate starter replay.
The optional time check withheld all 24 turns. Successful Forward commands stayed at 26 of 72.
It also missed all eight deliberate winks with the same eye signals and one other deliberate wink.
The synthetic cases deliberately stress ambiguity. They cannot predict how often either error will occur in use.

## Reproduce the comparison

Run from the repository root on Python 3.10 or newer. The offline experiment needs no headset, receiver or simulator.

```powershell
python -B tools/run_eye_study.py --compare-turns --html output/eye_study/turns.html
python -B -m unittest discover -s tools/tests -p "test_gesture_turn*_controls.py"
```

Open the new HTML file locally and expand the pulse table for exact counts. Use a new filename on subsequent runs
or omit `--html` for terminal output only.

For the separate [ten-cue headset study](gesture-study.md), start one of these Windows launchers.

| Command | FACE behavior |
| --- | --- |
| `.\tools\launch_gesture_study.bat` | Use the original recognizer, even if an earlier session enabled verification. |
| `.\tools\launch_gesture_study.bat --verify-turns` | Enable the time check for this anchored study session. |
| `.\tools\launch_gesture_study.bat --verify-turns --follow-up` | Keep the verified score and repeat up to three selected gestures after trial ten. |

All modes keep FACE and gaze in hold preview, select squint for Forward and disable retry coaching and recording.
The study launcher accepts no movement option. The extra time check is disabled for walking.

### Compare a single attempt

Run `python -B tools/run_eye_study.py --demo --verify-turns` for an example. On the first
scripted squint the ordinary preview turns right and the displayed preview stays silent.
Both detect Forward on the second squint. This time the same gesture supplies both decisions
in one run. The wearer does not have to reproduce a particular closure.

In a verified headset study, the ordinary preview runs in memory after the displayed command.
It cannot select a prompt, move the robot or update the panel. After the score appears use
`python -B tools/run_eye_study.py --live --html output/eye_study/paired-01.html` before
resetting the scene. Read [the paired table](gesture-study.md#compare-the-same-expression-under-two-rules)
for onset changes, requested holds and unexpected actions on the same packets. A comparison
on these packets cannot tell us how a wearer would have reacted to different feedback.

### Check a later attempt

Run `python -B tools/run_eye_study.py --demo --verify-turns --follow-up` to see a new attempt after the
blocked turn. The starter example keeps **9/10 matched, 0 unexpected**. A fresh squint produces Forward
and a right wink still turns right. The report counts **1/1 retries recovered, 1/1 controls retained**
and **0 extra wrong actions**. The earlier pulse remains a miss. Both later gestures were scripted.

The [follow-up rules](gesture-study.md#optional-follow-up) use the earliest eligible miss or short hold per
gesture, require a clean release and pair it with a twice-matched gesture when available. The order is
shuffled and the roles stay hidden during the cues. A repeat requires a new expression. The controller
never substitutes another command. This selected sample cannot compare human accuracy between methods.
If a follow-up stops early, read `--live` before restarting to preserve the ten-cue result and completed repeats.

## What changes during a wink?

![Starter replay of a right closure falling from 0.31 to 0.24 after 100 ms. Only the ordinary preview turns.](readme/g1-squint-timing.svg)

The figure uses the last reference in the [closure map](#change-one-eye-at-a-time).
At 60 Hz, six observations span five strong intervals, about 83 ms.
At 350 ms the comparison needs at least 175 ms of support plus a strong final
reading. This example fails both checks. Times start at the first effort sample.

The diagram uses a right closure of 0.31. The duration experiment below uses 0.32.
Both cross the starter activation marker of 0.30. When the signal settles at 0.24,
it still exceeds the 0.20 release marker. That lower threshold helps sustain a deliberate wink.
It can also let a brief peak during a squint start a turn. The replay compares three decisions on identical packets.

| Report column | How the decision works |
| --- | --- |
| Original | A qualifying wink takes priority. Once started, it can finish confirmation above the lower release marker. Ordinary turns take at least 180 ms on the left and 250 ms on the right. |
| Prior veto | The offline [WinkGuard](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_retry.py#L38-L87) can mask a turn if both lids tightened. It requires at least two strong readings, a strict majority of fresh readings and a strong reading in the latter half of confirmation. It adds no waiting time. |
| Time check | When both lid tighteners cross their markers together during a pending wink, wait for the longer of wink and squint confirmation. The starter squint interval is 350 ms. A longer post-blink requirement still applies. |

The time check counts elapsed time between consecutive fresh readings of the same eye that **both** meet
its activation marker. At least half the interval from candidate start to the last eye observation must qualify.
A fresh eye pair at or after the deadline and the current reading must still support the turn. A delayed
mouth update cannot extend the observed eye interval. Isolated peaks separated by weak readings add no duration.
The [ordinary timing rule](split-timing.md) now also applies to clean turns and
Forward in both control modes. The extra overlap test remains opt-in.
If evidence fails, the controller withholds the turn and requires a fresh neutral interval. It never substitutes Forward.

## Starter results

Seed 0 supplies [18 synthetic cases](../tools/gesture_lab/traces.py#L26-L46) at 10, 12, 15, 20, 30, 60, 90 and 120 Hz.
Each method sees the same inputs. The cue labels affect scoring only. “Identical wink” reuses the entire right-closure
spike trace with the requested gesture changed from squint to right wink. Clean winks tighten one lid.
The other deliberate winks tighten both lids, including a right wink that weakens near confirmation.

| Fixed polling | Original | Prior veto | Time check |
| --- | ---: | ---: | ---: |
| Correct across all cases | 90/144 | 82/144 | 81/144 |
| Squints with any turn | 24/72 | 0/72 | 0/72 |
| Squints with correct Forward | 26/72 | 26/72 | 26/72 |
| Identical wink accepted | 8/8 | 0/8 | 0/8 |
| Clean winks accepted | 16/16 | 16/16 | 16/16 |
| Both lids tight, wink accepted | 16/16 | 16/16 | 15/16 |
| Both lids tight, median added delay | 0 ms | 0 ms | +150.0 ms |

The time check missed the weakened right wink at 12 Hz. **Added delay** is the median of individual
cue-to-preview latency differences on trials both methods got right, here 15 pairs for the time check.
Clean winks had zero added delay. These times describe recognition in preview. They exclude robot response time.

The comparison runs the two controllers once per input. The original veto observes the first controller.
The scorer assigns one or both cue labels only after the decisions are available. This keeps the action
sequence identical when a pulse is scored as an intended squint and then as an intended wink.

The [offline scorer](../tools/gesture_lab/scoring.py#L36-L96) counts a wrong direction anywhere in the trial,
even after a correct first response. Premature starts, new actions during release, failure to stop, gaps and
failure to arm also prevent a pass. A brief correct activation can earn credit here. The headset study
separately requires a continuous 250 ms hold. Treat their scores as different measures.

### Uneven polling

Repeat the same signals eight times per rate. For repeat indices 0–7, seed a separate random generator
with `1000 * hz + repeat`. Shift each timestamp independently by a uniform offset within ±20% of one nominal
period. Share the offsets across cases and methods. Keep phases, duplicate indices and amplitudes fixed.

| Uneven polling | Original | Prior veto | Time check |
| --- | ---: | ---: | ---: |
| Correct across all cases | 712/1152 | 645/1152 | 636/1152 |
| Squints with any turn | 192/576 | 0/576 | 0/576 |
| Squints with correct Forward | 200/576 | 200/576 | 200/576 |
| Identical wink accepted | 64/64 | 0/64 | 0/64 |
| Clean winks accepted | 128/128 | 128/128 | 128/128 |
| Both lids tight, wink accepted | 128/128 | 125/128 | 116/128 |
| Both lids tight, median added delay | 0 ms | 0 ms | +148.7 ms |

The time check added up to 233.359 ms across 116 successful pairs. Clean winks again had zero added delay.
All 12 missed tight winks were weakened right winks at 10 or 12 Hz. These repeats reuse the same synthetic inputs.

### How long can a closure last before a turn slips through?

In a separate challenge, hold the lid tighteners at 0.43 and 0.41 and left closure at 0.13.
Set right closure to 0.32 until the pulse ends, then 0.24. Exclude the exact endpoint.
The fixed grid starts on the first effort sample and tests 0–450 ms in 10 ms increments.
Each positive width through 300 ms contributes one trial per rate. Score the same stream under both cues.

| Aligned challenge | Original | Prior veto | Time check |
| --- | ---: | ---: | ---: |
| 10–300 ms, squint with a turn | 240/240 | 125/240 | 0/240 |
| 10–300 ms, correct Forward | 0/240 | 0/240 | 0/240 |
| 10–300 ms, requested right wink accepted | 240/240 | 125/240 | 0/240 |
| Peaks only at onset and the confirmation deadline, squint with a turn | 8/8 | 0/8 | 0/8 |

With zero pulse width all three returned Forward at every rate. The time check first allowed
turns at 360 ms on 4/8 rates, rising to 5/8 at 370 ms, 7/8 at 410 ms and 8/8 at 420 ms.

For the uneven clocks, draw one uniform onset between the previous poll and the first effort poll.
Reuse that onset across widths. Each row below covers 64 clocks. **Sampled** counts clocks that saw the peak.
Every other number counts turns. For a 10 ms pulse, all three returned Forward on the 34 trials that missed the peak.
Those 34 trials give no evidence of a blocked turn.

| Pulse | Sampled | Original | Prior veto | Time check |
| ---: | ---: | ---: | ---: | ---: |
| 10 ms | 30 | 30 | 0 | 0 |
| 50 ms | 56 | 56 | 0 | 0 |
| 100 ms | 64 | 64 | 0 | 0 |
| 200 ms | 64 | 64 | 43 | 0 |
| 300 ms | 64 | 64 | 63 | 0 |
| 350 ms | 64 | 64 | 64 | 0 |
| 360 ms | 64 | 64 | 64 | 12 |
| 375 ms | 64 | 64 | 64 | 28 |
| 400 ms | 64 | 64 | 64 | 37 |
| 420 ms | 64 | 64 | 64 | 42 |
| 450 ms | 64 | 64 | 64 | 54 |
| 500 ms | 64 | 64 | 64 | 62 |

The pulse grid models simultaneous lid tightening and closure. If both lids tighten only after an ordinary
turn confirms, the time check cannot undo it. Long closures can also satisfy the rule. In anchored preview,
compare both missed deliberate winks and unwanted turns before considering any change to walking.

## Change one eye at a time

Use the closure map to isolate the effect of one channel. The first command uses starter settings.
The second reads the selected profile locally and applies the startup adjustments in memory.
Use fresh filenames. A saved-profile map can reveal decision boundaries, so keep it private.

```powershell
python -B tools/run_eye_study.py --map-closures --html output/eye_study/closures.html
python -B tools/run_eye_study.py --map-closures --profile output/eye_calibration_profile.json `
    --html output/eye_study/local-closures.html
python -B -m unittest discover -s tools/tests -p "test_gesture_closure_map_controls.py"
```

For a missed left wink, read the first chart. A triangle marks the scripted example.
The left closure stays at 0.68 and both lid tighteners stay constant. Only the right closure changes.
If the triangle is in **Silent** while lower values give **Left**, repeat full calibration and watch
the opposite eye in anchored preview. Check that both winks work after an ordinary blink.
Leave the stored thresholds alone until there is evidence from a fresh wearer session.

Each of six conditions uses 61 inputs in steps of 0.01 through 0.60. Two independent previews
give **732 outcomes**. Each starts from a new controller and gets 30 relaxed packets, 60 effort
packets and 30 release packets at 60 Hz. Open **Exact intervals** below a chart to read the
individual ranges. They include both endpoints. The table below uses starter settings.

| Test | Observations from the two previews |
| --- | --- |
| Left wink, vary right closure | Left through 0.20. Silent from 0.21. |
| Right wink, vary left closure | Right through 0.15. Silent from 0.16. |
| Squint, vary sustained left closure | Forward through 0.30. Silent at 0.31–0.44. Left from 0.45. |
| Squint, vary sustained right closure | Forward through 0.29. Right from 0.30. |
| Squint, vary left closure for 100 ms, then hold 0.38 | Silent through 0.44. From 0.45 the original turns left and the time check withholds it. |
| Squint, vary right closure for 100 ms, then hold 0.24 | Forward through 0.29. From 0.30 the original turns right and the time check withholds it. |

**Silent** means no confirmed action and no explicit refusal. **Withheld** means the time check
blocked a turn. **Unarmed** and **Conflict** flag trials that cannot be read as a single decision.
These are observed responses on an input grid. They neither estimate real error rates nor identify
an optimal threshold. The sustained tests illustrate why long, strong closures can still cause a turn.

## Code walkthrough

| Source lines | What to inspect |
| --- | --- |
| [Probe definitions 15–41](../tools/gesture_lab/closure_map.py#L15-L41), [packets 44–55](../tools/gesture_lab/closure_map.py#L44-L55) and [responses 58–104](../tools/gesture_lab/closure_map.py#L58-L104) | Choose the one closure to vary, preserve every other channel, check release and run both preview modes on identical packets. |
| [Bands 24–49](../tools/gesture_lab/closure_report.py#L24-L49), [charts 52–114](../tools/gesture_lab/closure_report.py#L52-L114) and [tests 26–127](../tools/tests/test_gesture_closure_map_controls.py#L26-L127) | Group only consecutive equal outcomes, align the example marker and check each starter boundary, the diagram times and the read-only profile export. |
| [Shared responses 122–161](../tools/gesture_lab/engine.py#L122-L161) | Collect actions once. Apply the original veto only to the ordinary stream, then score the same observations for each instruction. |
| [Dispatch 552–595](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L552-L595), [scoring 224–309](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_study.py#L224-L309) and [report 134–203](../tools/gesture_lab/study_report.py#L134-L203) | Run the original after dispatch. Count its responses on the displayed schedule, retain four scalar fields per cue and render each pair with its own delay. |
| [Selection 10–38](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_follow_up.py#L10-L38), [schedule 174–209](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_study.py#L174-L209) and [repeat report 206–330](../tools/gesture_lab/study_report.py#L206-L330) | Choose retries and controls once, preserve their source numbers through shuffling and report recoveries separately. |
| [facial_locomotion.py 144–157](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L144-L157) and [361–388](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L361-L388) | Default off, reject incompatible modes and clear per-turn evidence on reset. |
| [937–961](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L937-L961) and [1019–1038](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1019-L1038) | Apply start and release markers, remember competing lid tension and accumulate time between strong readings. |
| [1440–1446](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1440-L1446) and [1162–1214](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1162-L1214) | Separate eye freshness from full-face confirmation, test the deadline and rearm after a withheld turn. |
| [turn_experiment.py 27–63](../tools/gesture_lab/turn_experiment.py#L27-L63) and [66–113](../tools/gesture_lab/turn_experiment.py#L66-L113) | Score the verified controller independently of the prior veto. Pair successful latencies and keep pulse totals separate. |
| [116–147](../tools/gesture_lab/turn_experiment.py#L116-L147) and [150–200](../tools/gesture_lab/turn_experiment.py#L150-L200) | Build the fixed grid and deadline peaks, then perturb the shared clock and count sampled pulses. |
| [turn_report.py 14–76](../tools/gesture_lab/turn_report.py#L14-L76), [78–120](../tools/gesture_lab/turn_report.py#L78-L120) and [123–168](../tools/gesture_lab/turn_report.py#L123-L168) | Format paired delays, draw the fixed grid with exact counts, and render both timing tables in the terminal and HTML. |
| [test_gesture_turn_verification_controls.py 20–121](../tools/tests/test_gesture_turn_verification_controls.py#L20-L121), [123–171](../tools/tests/test_gesture_turn_verification_controls.py#L123-L171) and [173–251](../tools/tests/test_gesture_turn_verification_controls.py#L173-L251) | Drive both sides through preview, check the exact half-duration boundary, then split eye and mouth updates and reverse direction. |
| [test_gesture_turn_experiment_controls.py 25–93](../tools/tests/test_gesture_turn_experiment_controls.py#L25-L93), [95–132](../tools/tests/test_gesture_turn_experiment_controls.py#L95-L132) and [134–181](../tools/tests/test_gesture_turn_experiment_controls.py#L134-L181) | Verify export, denominators, paired timing, pulse limits, a late turn, jitter and configuration isolation. |
