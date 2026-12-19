# Can a late mouth update turn a short squint into Forward?

**Yes, in the earlier controller.** A complete eye pair could arrive before
the end of the required hold. A later mouth update could finish the full face
and supply the missing time. The same ordering could confirm either wink.
This happens with valid tracking and an unchanged gaze ray.

For example, with starter settings, the first tight pair arrives at 0 ms,
the last at 300 ms, and the mouth at 350 ms. The full face is ready at 350 ms.
The eyes have demonstrated only 300 ms. The earlier moving hold controller
requested 0.20 m/s Forward at the base speed setting in a simulated input
test. The updated controller stays in confirmation. Relaxing cancels the
attempt. A fresh qualifying pair at 350 ms can still complete the hold.

## What changed

The controller keeps the action and time of the latest complete eye pair.
When the selected coverage first permits a candidate, it uses the matching
pair in that face as the start. It checks the same clock at the other end.
If eyes arrive at 0 and 350 ms and their mouth updates at 25 and 375 ms,
the evidence spans exactly 350 ms. Forward can publish at 375 ms. Starting
the timer at 25 ms would lose a valid effort. Earlier unmatched pairs do
not extend the start back through an arbitrary backlog.

A full-face command still needs a fresh full face. When only the upper
region is valid, the existing eyes-only rules apply. A true mouth gesture
uses full-face timing. Sources without a regional counter retain legacy
timing. The fix protects squint-mode Forward and both wink directions.

In step mode an observed blink or reversal now interrupts a pending eye
gesture even before the mouth catches up. A confirmed wink still waits for
reopening. A conflicting opposite closure cancels the turn. A new complete
face must finish arming after an interruption. The ordinary hold controller
continues to brake a direction change immediately.

## Run the timing audit

From the repository root with standard Python, run the following. Use a new
HTML filename, or omit `--html` for the console alone.

```powershell
python -B tools/run_eye_study.py --audit-split --html output/eye_study/split.html
```

The test encodes local synthetic OSC bundles. It passes them through
`SteamLinkFaceInput` and the production recognizer without opening a
socket, loading a personal profile or starting Isaac. It checks both the
first confirmed decision and the action time, including the reopening for
step winks. Every preview velocity must be zero. A protocol mismatch returns
exit code 1 and retains the report. An invalid request or output error returns 2.

### Measured comparison

We used the same scripted inputs and scorer with the controller at
[`63719391`](https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/commit/63719391d2861dc6db8ee00d6b1a4140feb6ccf1)
and with the updated code on 18 December 2026. The CLI itself checks the
current checkout. It never downloads a revision.

| Effort | Expected result | Earlier controller correct | Updated controller correct |
| --- | --- | ---: | ---: |
| Release immediately after the first qualifying eye tick | One correct action | 216/216 | 216/216 |
| Sustain for at least 500 ms | One correct action | 216/216 | 216/216 |
| Stop one tick short, fixed phase difference | No action | 216/216 | 216/216 |
| Stop one tick short, delay only the final mouth packet | No action | 76/120 | 120/120 |
| **All cases** | | **724/768** | **768/768** |

There were 12 premature Forwards, 20 left turns and 12 right turns before
the change. Each mode contributed 22 errors. The 432 intended actions
retained their expected timing. The additional tests cover a fitted squint
pulse before a right wink, rest interrupted before arming, partial updates
and eye-only conflicts during an ongoing step.

Each fixed-phase row covers two modes, three gestures, four rates (20, 30,
60 and 90 Hz) and nine offsets. Mouth arrival relative to the eyes is −90,
−50, −10, 0, +10, +25, +50, +75 or +90 percent of a sample period. The
final-mouth control uses only the five positive offsets on the last tick.
The target times are calculated independently from configured durations and
the packet schedule. This deliberately small set of clean signals cannot
estimate the frequency of these failures on a headset.

## Check in Isaac Sim

Set `ISAAC_DIR` to the installed Isaac Sim 6.1 directory. Run from the checkout
with a fresh output directory. This anchored check must run separately from
the guided study and retry coach.

```powershell
& "$env:ISAAC_DIR\python.bat" tools/validate_facial_walking.py `
    --mode preview --control-mode hold --forward-gesture squint --split-preview `
    --hold-s 1 --back-hold-s 2.5 --output-dir output/split-validation `
    --ext-path "$PWD/source/extensions/isaacsim.robot.policy.examples" `
    --enable isaacsim.robot.policy.examples-5.2.11 --/app/vulkan=false `
    --/metricsAssembler/changeListenerEnabled=false --/app/extensions/fsWatcherEnabled=0
```

The fixture injects in-memory bundles into the ordinary host dispatch at
100 Hz. A complete eye pair is followed by one cached poll and a mouth
completion 20 ms later. Times below are relative to the first deliberate
eye observation. The test checks neutral and release in each case.

| Gesture | Short pair span | Full face ready | Observed | Qualifying span | Full face ready | Observed |
| --- | ---: | ---: | --- | ---: | ---: | --- |
| Squint | 340 ms | 360 ms | None | 350 ms | 370 ms | Forward |
| Left wink | 170 ms | 190 ms | None | 180 ms | 200 ms | Left |
| Right wink | 240 ms | 260 ms | None | 250 ms | 270 ms | Right |

All six cases passed. Maximum measured change in root position and
orientation was zero, as were linear and angular speed. Of 411 polls,
399 showed a new full face. Of those, 392 advanced both counters together,
six completed after the eye pair, and the initial one had unknown order.
The maximum observed delay was 20 ms. The extra 12 polls were six eye
updates preceding the full face and six cached polls. The validator then
reset the controller and ran the ordinary direction checks.

To review a completed run alongside the offline audit, supply this JSON to
[the combined report](gesture-study.md#include-existing-simulator-results)
with `--split-validation`. The reader checks the six timings and the four
motion maxima before presenting the results.

## Read the same measurements in a headset session

Run the [guided stationary exercise](gesture-study.md#in-the-headset). The
terminal and optional local report include **When did the full face update?**
The instrument reads the already dispatched FACE sample once. Neither the
comparison preview nor a report read creates another observation.

- **Together** means the eye and full-face counters both advanced on the same poll.
- **Delayed** means a newer eye pair was already observable and the full face
  advanced on a later poll without another pair. When several pairs were
  visible, the gap starts at the latest one.
- **Unknown** includes first contact, legacy sources without a second clock,
  and updates where a valid earlier observation cannot be established.
- **Eye-only** counts fresh upper-face updates during fallback separately.
  They never establish mouth timing. A missing maximum means no measurable
  delayed completion. A measured value may round to 0 ms.

No raw timestamps, weights, vectors or sequence identifiers appear in this
summary. Reset clears the counters. The published values describe when the
local application observed the inputs. Packets that arrive between polls
can appear simultaneous. These numbers cannot identify network latency,
establish wearer intent or diagnose a missed gesture on their own.

If the gaze ray disappears, compare the cue with its immediate rest in the
[guided report](gesture-study.md). If one eye closes more strongly, inspect
the [closure map](turn-verification.md#change-one-eye-at-a-time).
[Calibration timing](hold-audit.md) tests the hold-mode continuation gate.
Step-mode winks have their own sustained activation, reopening and timeout
rules, so a good hold fit cannot certify a short step gesture.

## Follow the code

| Source | What happens |
| --- | --- |
| [OSC fields 270–350](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/face_tracking_input.py#L270-L350) | Complete independent upper and full-face generations and reject stale inputs. |
| [Evidence clock 775–789](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L775-L789) | Resolve which timestamp applies and bound elapsed progress by the matching pair. |
| [Step 791–879](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L791-L879) and [input events 1400–1471](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1400-L1471) | Keep the wall-clock timeout, reject intervening closure and require actual reopening. |
| [Hold 1162–1237](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1162-L1237) | Start on the selected coverage, use its paired evidence and check ordinary, post-blink and optional turn delays. |
| [OSC encoder 12–32](../tools/gesture_lab/osc_packets.py#L12-L32), [schedule 34–51](../tools/gesture_lab/split_audit.py#L34-L51) and [audit 52–148](../tools/gesture_lab/split_audit.py#L52-L148) | Encode the regional fields, order them in integer fractions of a tick, then score each published command independently. |
| [Timing report](../tools/gesture_lab/split_report.py) and [CLI](../tools/run_eye_study.py) | Preserve error cases and present the timing matrix locally. |
| [Native fixture 62–143](../tools/validate_facial_walking.py#L62-L143) and [dispatch 597–619](../tools/validate_facial_walking.py#L597-L619) | Check the six interventions on actual host callbacks and verify physics before ordinary validation resumes. |
| [Poll observer](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_packet_timing.py) and [study integration 552–595](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L552-L595) | Read generations once per eligible tick, discard temporary state at completion and store only aggregate counts. |
| [Regression tests](../tools/tests/test_facial_split_deadline_controls.py), [matrix tests](../tools/tests/test_gesture_split_audit_controls.py) and [native tests](../tools/tests/test_gesture_split_validator_controls.py) | Reproduce short cases and enforce positive controls, timing, direction and zero preview velocity. |
| [Clock tests](../tools/tests/test_gesture_eye_packet_timing_controls.py) and [export tests](../tools/tests/test_gesture_packet_report_controls.py) | Exercise interrupted coverage, first observations, cached samples, private fields and older reports. |
