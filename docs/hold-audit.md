# Calibration timing with identical eye samples

A steady wink and several short winks can have the same distribution of
eye closures. A long burst of lid tightening during a blink can also look
like harmless noise when summarized over six seconds. This experiment
changes sample order while keeping every left and right measurement paired.

Run it from the repository root with Python 3.10 or newer. Use a new filename
for each export. No headset, local profile, Isaac Sim or network is needed.

```powershell
python -B tools/run_eye_study.py --audit-holds --html output/eye_study/holds.html
```

Open the HTML file to inspect individual packets at 20 Hz. The terminal and
the report also show the commands at 10, 15, 20, 25, 30, 60, 90 and 120 Hz.
The audit uses the ordinary FACE hold controller. The separate
[turn verification rule](turn-verification.md) stays off.

## What changed

At 20 Hz each new packet adds 50 ms to a continuing hold. Four consecutive
packets span only **150 ms**. In each deliberate gesture below, 64 of 80
samples qualify in both arrangements. In each interference case, ten samples
show a competing two-lid tightening. The graphs mark only the manipulated
samples. A later correct turn cannot undo an early Forward.

| Cue at 20 Hz | Longest grouped interval | Grouped preview | Longest scattered interval | Scattered preview |
| --- | ---: | --- | ---: | --- |
| Left wink | 3,100 ms | Turn left | 150 ms | No action |
| Right wink | 3,100 ms | Turn right | 150 ms | No action |
| Squint | 3,100 ms | Forward | 150 ms | No action |
| Blink with early tightening | 450 ms | Forward | 150 ms | No action |
| Tightening before left wink | 450 ms | Forward then left | 150 ms | Turn left |
| Tightening before right wink | 450 ms | Forward then right | 150 ms | Turn right |

Across **48 paired comparisons**, 45 produced different command sequences.
The unchanged pairs were the two winks at 10 Hz and the left wink at 15 Hz.
At those rates four packets span 300 ms or 200 ms. These pass the respective
180 ms left or 250 ms right confirmation windows when long enough. The
scattered stimulus deliberately uses one interruption every five packets.
Its duration therefore varies by rate. Treat each comparison within a rate.

| Result on the same 96 captures | [Earlier fitter](https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/commit/73a510ac924d5fbedce1498a9c3ad30785c8ecb3) | Updated fitter |
| --- | ---: | ---: |
| Accepted with the intended preview only | 51 | 51 |
| Accepted even though the requested wink never confirmed | 13 | 0 |
| Accepted despite Forward on a blink or before a wink | 24 | 0 |
| Rejected with missing or unintended actions | 8 | 45 |
| Fit decision agrees with the preview | 59/96 | 96/96 |

The historical column comes from running that commit's `fit_eye_calibration`
on the same synthetic inputs. The accepted markers matched the current
reference in every previously accepted case. The command above runs the
current code only. Agreement here means the fitter accepts a capture with
exactly the intended action or rejects one with missing or additional actions.
Blink requires silence. This checks consistency on deliberately constructed
inputs. It does not measure real-world accuracy or guarantee a safe walk.

## How to read the experiment

1. Construct all five labeled calibration phases on a uniform sampling clock.
   Split one prompt into two orders of the same complete four-channel pairs.
   The other four prompts remain identical.
2. For a deliberate hold, group its strong observations together or interrupt
   every five packets. Keep the first and last packet strong so fitting trims
   neither edge. For interference, move two neutral samples from the end of
   the initial tightening into its middle. The rest of the cue starts on the
   same packet in both arrangements.
3. Check equality of complete sample counts and fitted amplitude statistics.
   Fit both orders independently. At least one fit must qualify. When both
   qualify their thresholds must agree.
4. Apply that accepted set of thresholds to two **fresh** ordinary previews.
   Supply one second of quiet eyes before the cue and one second of release.
   The recognizer receives weights, times and validity only. Compare all
   distinct actions in order of first appearance with the expected sequence.
   A rejected order never supplies its own unapproved settings.

The experiment directly supplies complete uniformly sampled rows to the
offline fitter. Live calibration also checks coverage, validity, duplicate
sequences and tracking interruptions. Its amplitude sampling limits remain
30 Hz for steady holds and 120 Hz for blinks. It checks continuous timing on
the full stream of fresh eye pairs. Raw samples are discarded at the end.
Only new successful captures can supply measured `wink_hold_s`. A separate
wink fit stores its own evidence under `wink_fit` when an older squint is
retained. Historical quantiles alone cannot reconstruct a hold.

## Code walkthrough

| Source | What to inspect |
| --- | --- |
| [Fixtures and pairs, lines 14–55](../tools/gesture_lab/hold_audit.py#L14-L55) | Define the four paired channels, timing, rest packets and perturbed cue. |
| [Fit and replay, lines 58–85](../tools/gesture_lab/hold_audit.py#L58-L85) | Preserve failed-fit evidence without installing rejected markers. Check arming, freshness and every resulting action. |
| [Pair checks, lines 88–112](../tools/gesture_lab/hold_audit.py#L88-L112) | Reject unequal inputs or ambiguous reference settings and keep each run independent. |
| [Wink timing, lines 442–562](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L442-L562) | Split interrupted intervals and distinguish starting, pending, active and paused winks. Allow sustained relaxation after a blink. |
| [Forward timing, lines 565–647](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L565-L647) | Test positive squint holds and check whether the other prompts could confirm Forward. A wink disarms Forward until both lids relax. |
| [Full fit, lines 730–791](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L730-L791) and [refresh, lines 851–894](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L851-L894) | Check each proposed combination of settings. Require sustained evidence for both new winks before offering a separate pair. |
| [Profile update, lines 324–360](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L324-L360) | Keep the latest independent wink evidence separate from a retained squint fit. |
| [Report, lines 30–211](../tools/gesture_lab/hold_report.py#L30-L211) | Validate categories, draw the packet marks and count agreement across both orders. |
| [Tests, lines 23–85](../tools/tests/test_gesture_hold_audit_controls.py#L23-L85) | Predict the low-rate exceptions independently, tamper with one packet and reject unsupported input types. |

For a headset check, follow [the stationary protocol](gesture-study.md#in-the-headset).
Use [the optional follow-up](gesture-study.md#optional-follow-up) to measure
a second attempt without editing the first score.
