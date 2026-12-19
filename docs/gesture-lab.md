# Measuring squint and wink interference

A single closure spike can start a wink while someone is tightening both lids
to request Forward. The G1 gesture lab measures two costs separately. How many
squints trigger a turn? How many deliberate winks disappear if the controller
withholds a disputed turn?

**The experiment stays in preview.** It uses the original FACE hold recognizer
and checks that every velocity is zero. The opt-in [practice launcher](gesture-recovery.md)
uses the experimental rule to display advice. The rule never edits a movement
command. The four expression channels
come from face tracking. The XR gaze ray, gaze buttons, mouth, hands, body
motion and obstacle checks are outside this experiment. For input ownership
see [the gaze and squint walkthrough](gaze-and-squint.md).

## Run the experiment

To measure what happens after the first attempt, run `python -B tools/run_gesture_lab.py --recovery`
separately. The [retry protocol and results](gesture-recovery.md) include
identical initial signals followed by different gestures, failed releases
and a hold warning. The paired study below measures the original attempt.

Start in the repository root with Python 3.10 or newer. No package install,
Isaac Sim process, OSC sender or headset is required for the default study.

```powershell
python -B tools/run_gesture_lab.py --seed 42 --repeats 10 --hz 60 --sweep
```

Open the printed paths in a browser. Each run creates a new directory under
`output/gesture_lab/`. Use `--output-dir` to name a **new** directory.
The runner refuses to overwrite an existing experiment.

| File | What to check |
| --- | --- |
| `report.html` | Compare turns, misses, sustained use, timing, first responses and the cases that changed. |
| `trials.csv` | Each row pairs the two outcomes on one input. Filter on `case`, `baseline_outcome`, `guarded_outcome` or `cue_blockers`. |
| `scores.json` | Read the typed scores, joint trial order, timing distributions, confusion counts, rule version and status of the saved hold evidence. |
| `sensitivity.html` | With `--sweep`, change the intended gesture, sample rate and pulse duration. Select a cell or use the keyboard controls. The table remains available without scripts. |
| `sensitivity.csv` | Inspect all 248 measured cells. The sweep always uses the starter profile and its own eight rates. |

For a second sampling rate and a different random sequence, run the following.
The seed changes the generated trials and order. The separate pulse grid
always uses the same phase alignment and seed.

```powershell
python -B tools/run_gesture_lab.py --seed 319 --repeats 20 --hz 37
```

## What is new in this project

**One preview and two scored outputs.** Each trial starts with a new instance
of the original controller. Every poll updates that instance exactly once.
The baseline records its output. The guarded view can either pass the same
action or suppress it. It cannot invent Forward, choose the other direction,
or activate sooner. The prompt and case name enter scoring only. This design
compares the two outputs on identical noise, timing and tracking losses.

**A confirmation check for simultaneous lid tightening.** The production
controller starts a right wink at 0.30 with the starter settings. Once a
candidate exists, closure above 0.20 can keep it alive for the 0.25 s
confirmation. Thus 0.31 once followed by 0.24 can become a turn. This
behavior also helps a wearer sustain a deliberate wink with fluctuating effort.

When both lid tighteners have crossed their own activation markers on the
same fresh sample during wink confirmation, the experiment checks the closing
eye again at the first previewed turn. All three criteria must hold.

1. At least two distinct samples reach the closing eye's wink start marker.
2. **More than half** of the fresh confirmation samples reach that marker.
3. At least one qualifying sample occurs at or after the midpoint of the
   observed confirmation window, including any longer post-blink interval.

If the evidence fails, the guarded output stays silent through changes of
direction until the controller sees a new continuous neutral interval
(0.25 s by default). Accepted turns retain normal release behavior. A
duplicate poll adds no evidence. A partial OSC update can end an active hold
without granting a new turn the previous hold's approval.

**A test with deliberately conflicting labels.** The `squint_closure_spike`
and `matched_right_wink` cases use exactly the same samples in each block.
A classifier restricted to these signals must give them the same response.
Counting the missed intentional wink prevents an apparent improvement from
hiding the cost of silence. This is an engineering contribution to this
repository. Research priority or effectiveness with wearers has not been established.

## Results with the starter settings

The 60 Hz run used ten shuffled blocks of 18 cases, seed 42. The inputs are
constructed stress cases. Their frequencies do not estimate wearer error rates.

| Measure at 60 Hz | Original preview | Guarded view |
| --- | ---: | ---: |
| Correct trials, including successful rest and blink | 115 / 180 | 105 / 180 |
| Squint cues with any turn | 30 / 90 | 0 / 90 |
| Squint cues with Forward as the first response | 45 / 90 | 45 / 90 |
| Intended right winks recognized | 30 / 30 | 20 / 30 |
| Intended left winks recognized | 20 / 20 | 20 / 20 |
| Misses with valid tracking and arming | 15 | 55 |
| Coverage failures | 10 | 10 |
| Unarmed trials | 10 | 10 |
| Blink or rest cues with any command | 0 / 40 | 0 / 40 |
| Expected action active on final cue tick | 85 / 130 | 75 / 130 |
| Successful action latency, median / 95th percentile | 416.7 / 550 ms | 416.7 / 550 ms |

Every prevented turn became a missed Forward request. The other ten
additional misses were intended right winks. The guard preserved the strong
left wink with both lids tight and the deliberate right wink that weakened
at confirmation. It also left the fragmented squint, insufficient effort and
tracking failures unresolved. **Keep this rule experimental.**

First-response and hold measurements answer different questions. One
`blink_during_squint` trial activated Forward 516.7 ms after the cue, briefly
paused and resumed. It met the activation criteria. Only 200 ms of the
remaining 683.3 ms had active Forward output, or 29.3% continuity. A zero
release delay means the first release poll already showed no action.
Physical stopping distance requires the [walking replays](humanoid-control.md#automated-validation).

### Sampling rate and pulse duration

The same 18 cases ran ten times at each of 10, 12, 15, 20, 30, 60, 90 and
120 Hz. An initial rule allowing exactly half of fresh samples to qualify
left 20 squint turns at 10 and 12 Hz. In the double-spike case two high
samples tied two low ones. The revised strict majority rule withheld those
ties. Across **1,440 paired trials**, the original preview had 240 turns on
720 squints. The revision had zero on these fixtures and lost 80 intended
winks. Total correct fell from 925 to 845. The same cases informed the rule,
so these are regression checks. At 37 Hz with seed 319, 20 more blocks gave
60 versus zero squint turns and 229 versus 209 correct out of 360. These
additional blocks still use the same family of generated signals.

A second experiment varies the initial right closure pulse from 0 to 300 ms
in 10 ms steps. It starts exactly on a sample. Left closure stays at 0.13.
Right closure starts at 0.32 and falls to 0.24. Left and right tightening
remain at 0.43 and 0.41. The sample exactly at the pulse endpoint is low.

| Poll rate in Hz | 10 | 12 | 15 | 20 | 30 | 60 | 90 | 120 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| First tested duration still producing a guarded turn in ms | 210 | 170 | 140 | 160 | 140 | 140 | 140 | 130 |

At zero duration both views requested Forward at all eight rates. Among the
240 positive pulses the baseline always turned right. The guard withheld 115
and **still turned on 125**. Switch intent in the chart to see the same 115
as lost right winks. The table gives tested bins for one sample alignment.
Different onset phases, jitter and real packet timing can change the boundary.

## Try it with Steam Link

1. Run `.\tools\launch_facial_walking.bat --preview --no-recording` and use
   the [full eye calibration](../HUMANOID_VR_CONTROL.md#facial-expression-locomotion).
   Check the headset fit. Keep the movement mode in hold.
2. Exit Isaac Sim to free its OSC port. Leave Steam Link face tracking on.
   Make the terminal visible in the headset through the desktop view. The
   prompts are visual. The tool does not send commands to Isaac.
3. Start with one practice block. Omit `--profile` for starter thresholds.
   Use `--port` if Steam Link sends to a different local port.

```powershell
python -B tools/run_gesture_lab.py --source osc --repeats 1 --profile output/eye_calibration_profile.json
```

4. Wait for **NOW** with eyes open. A block presents gentle squint, left
   wink, right wink, one blink and rest once each in shuffled order. The
   windows are 2 s to prepare, 1.5 s to respond and 1 s to relax after
   **STOP**. One block takes about 23 seconds. Ctrl+C cancels the session.
   An absent valid eye stream times out after ten seconds at startup.
5. For a comparison, collect ten blocks, reseat the headset and repeat with
   the same stored profile and seed. Keep the two reports separate. Check
   cue failures, tracking gaps, the opposite eye during winks and continuity.
   A prompt describes the requested gesture. The tool cannot verify intent.
6. If trials indicate a problem, repeat the full calibration in anchored
   preview and test again. Check gaze switching and hand override separately
   inside Isaac. Avoid promoting the filter until the wearer data show that
   fewer wrong directions justify the lost commands.

The receiver binds exclusively to `127.0.0.1`, default UDP 9015. A separate
synthetic loopback check passed all five guided cues on both views with no
coverage gaps. That verifies packet handling and cue timing on the test
machine. Headset and wearer performance remain unmeasured.

### Profiles and privacy

The separate [ten-cue headset check](gesture-study.md) includes a replay
that calculates the launcher's legacy adjustments in memory. Use it to
test a profile as the VR scene would load it with starter settings.
The [three-way comparison](turn-verification.md) adds a time-based check
to this lab's ordinary preview and original veto. It repeats both the
standard cases and the closure challenge with uneven polling.

The original lab runner reads an explicit schema 1 profile once and applies its stored
eye settings without fitting, migrating or writing it. It rejects incomplete
overrides, flagged recalibration, contradictory completed neutral evidence
and wink-only profiles. The launcher can adjust some legacy fits on startup.
The lab ignores environment overrides. Compare effective settings before
attributing a discrepancy to the guard.

The report classifies a stored `squint_hold_s` as sufficient, short or unknown.
A missing duration is common with aggregate-only profiles. Independent
percentiles cannot prove that both lids held together continuously. A
sufficient historical value still cannot verify the current headset fit.

Raw readings stay in memory. No raw OSC packets, individual eye values,
profile filenames or fitted thresholds are written to reports. Derived
gestures, cue order, gate counts and response times can still be personal.
Keep OSC and personal-profile reports local. Only the starter-profile
synthetic results are summarized here.

### Read a failed trial

| Evidence | Interpretation and next check |
| --- | --- |
| `right_eye` during a left wink or `left_eye` during a right wink | The opposite eye exceeded its start limit. Check the opposite closure bar during a deliberate wink. |
| `confirming` followed by `release_lids` in preview | A brief wink can disarm Forward even if no turn completes. Relax both lids before trying again. The exported counts alone do not preserve event order. |
| `left_squint_strength` or `right_squint_strength` | Check whether the named lid reaches the start marker for the whole confirmation interval. |
| `asymmetry` or `eye_closure` | Inspect unequal closure or a blink. Avoid raising the allowed closure automatically. |
| `neutral` or `unarmed` | Start with relaxed eyes. Pre-cue effort can give a misleadingly short activation time. |
| `invalid`, few fresh readings or a gap | Check confidence, OSC delivery and poll timing before judging gesture recognition. |
| `vetoes` above zero | Compare the two outcomes. A withheld turn can also be a lost intentional command. |

`cue_blockers` counts named FACE diagnostics on fresh prompt samples. A
frequent label can be an intermediate state. A sample repeated at many polls
still counts once. The scenario table summarizes blockers on baseline failures.

## Follow the implementation

The new source files have line-by-line comments. This reading order follows
one cue from the command line to its measured outcome.

| Lines | What happens |
| --- | --- |
| [Runner 56–146](../tools/run_gesture_lab.py#L56-L146) | Validate source, rate, port and profile options. Reserve a new result folder, dispatch the selected protocol, close the receiver on errors and print results. |
| [Runtime loader 9–26](../tools/gesture_lab/runtime/__init__.py#L9-L26) | Resolve the original extension modules outside Kit. Remove the temporary gaze dependency binding immediately after import. |
| [Engine 23–66](../tools/gesture_lab/engine.py#L23-L66) | Pin the launcher's eye settings, validate an explicit profile and check its historical hold evidence. |
| [Generated inputs 20–82](../tools/gesture_lab/traces.py#L20-L82) | Specify the 18 signals. Keep eyelid closure and tightening independent. |
| [Generated clock 84–143](../tools/gesture_lab/traces.py#L84-L143) | Add jitter, repeats, interruptions and missing sequences. Reuse one random stream for the conflicting labels. |
| [Guided acquisition 23–101](../tools/gesture_lab/acquisition.py#L23-L101) | Poll the project's receiver, preserve age and sequence, and detect a missing release tail. |
| [Preview 69–119](../tools/gesture_lab/engine.py#L69-L119) | Map timestamps, use only validated upper-face fields, advance the real controller and enforce zero velocity. |
| [Guard 20–50](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_retry.py#L20-L50) | Start a fresh evidence window and require continuous neutral recovery after a veto. |
| [Guard 52–74](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_retry.py#L52-L74) | Keep pending evidence across partial OSC packets. Count both-lid overlap and fresh closure support per direction. |
| [Guard 75–87](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_retry.py#L75-L87) | At the first confirmed turn check majority and midpoint, then accept the hold or suppress it in the experiment. |
| [Paired observations 122 onward](../tools/gesture_lab/engine.py#L122) | Count diagnostic labels, record both views, then pass the prompt to the scorer. |
| [Scoring 25–126](../tools/gesture_lab/scoring.py#L25-L126) | Require valid coverage, a fresh observation in every phase and no gap over 250 ms. Check arming, actions and hold duration. |
| [Aggregation 127 onward](../tools/gesture_lab/scoring.py#L127) | Include failures in accuracy. Compute nearest-rank p95 and median timing on successful movement trials only. |
| [Export 22–53](../tools/run_gesture_lab.py#L22-L53) and [report](../tools/gesture_lab/report.py) | Write paired CSV rows, typed JSON and offline HTML. Separate first responses from later wrong actions. |
| [Pulse grid](../tools/gesture_lab/sweep.py#L25), [export](../tools/gesture_lab/sensitivity.py#L16) and [chart controls](../tools/gesture_lab/pulse_chart.html#L106-L147) | Measure the grid in Python. The chart reads those decisions and changes their interpretation when the selected intent changes. |

The first action during a cue supplies the confusion matrix. The primary
outcome checks the **whole** trial, in order of precedence, for a wrong
action, premature start, late start, stuck command, invalid coverage,
failure to arm, miss or success. A tracking fault cannot erase an observed
wrong action. A successful activation can be brief. Hold time integrates
the expected action until the next poll, capped at the first release poll.
Continuity divides that time by the time from the first hit to that boundary.

Run all lab regressions without Kit using the command below. The
[full offline runner](../tools/run_humanoid_tests.py) discovers the same tests.

```powershell
python -B -m unittest discover -s tools/tests -p "test_gesture_lab*_controls.py"
```
