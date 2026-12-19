# Does gaze disappear during a squint when the hands are occupied?

The delivery observer compares two things you can see in a single simulation.
One is whether a valid gaze ray was available when each new eye packet reached FACE.
The other is which action FACE actually published when both lid tighteners were above
their markers. The observer never chooses a direction or edits a calibration.

## Start with a known answer

From the repository root, run the standard Python demo. It uses the real preview
recognizer with simulated eye packets and scripted hand labels. It opens no port
and loads no personal profile. Omit `--html` for terminal output alone.

```powershell
python -B tools/run_eye_study.py --carry-demo --html output/eye_study/carry-demo.html
```

All four efforts use the same lid pattern. They have 1.2 seconds of rest, 0.8 seconds
of tightening and 0.4 seconds of release. The 100 Hz polling loop sees only 25 new
eye samples per second. At that rate the first sample and 13 intervals span 520 ms.

| Hand condition | Pair | Rays missing at rest | Rays missing while tight | Change | Preview |
| --- | ---: | ---: | ---: | ---: | --- |
| Free | 1 | 0/14 | 0/14 | 0 pp | Forward |
| Free | 2 | 7/14 | 7/14 | 0 pp | Forward |
| Supported | 3 | 0/14 | 0/14 | 0 pp | Forward |
| Supported | 4 | 0/14 | 7/14 | +50 pp | Forward |

Both conditions lose **25% of rays while tight** on average. A comparison of
those two numbers alone misses that pair 2 already had the same problem at rest.
Subtracting the preceding rest from each effort gives an average change of
**0 percentage points free and +25 supported**. This difference was built into the
input. Its purpose is to check whether the measurement can recover a known pattern.

## Observe a local simulation

1. Set up [G1 in VR](../README.md#start-the-humanoid-in-preview). Close prior Kit sessions before
   relaunching. Use `.\tools\launch_carry_check.bat` for the anchored check. The launcher
   disables behavior recording and guided exercises. FACE starts disarmed.
2. Load the humanoid and enable FACE with the usual gaze toggle. Check the
   [gentle squint bars](../README.md#check-a-gentle-squint-in-preview). Finish calibration
   first if Forward is unavailable. Keep hands clear of contacts, relax after arming for
   at least half a second and briefly hold both bars above their markers. Return to rest.
3. While the scene is open and the project's local Kit helper is available, run
   `python -B tools/run_eye_study.py --carry-live` in another terminal. A partial result
   is explicitly labeled. An absent hand condition reads **Unobserved**.
   The reader requests only `EX.delivery_challenge_status().get('carry_eyes')` once.
   The [ordinary headset study](gesture-study.md) remains the better place to practice
   specified gestures and compare them with their intended labels.
4. The anchored base starts away from the pickup shelf. A comparison with both hands
   supporting the carton generally requires a separate simulated walking session. Only after checking
   the controls in preview, relaunch with `.\tools\launch_carry_check.bat --move`.
   This enables movement commands in the simulation. One squint can move G1.
   Repeat the free-hand observations **in that same walking session** before pickup.
   Do not combine figures from the anchored preview with movement results.
5. Follow the [warehouse route](../README.md#warehouse-delivery-challenge).
   The observer looks for qualifying intervals during ordinary operation. It supplies no
   prompts. A single loaded palm, the wrong box, loss of the contact feed or incomplete
   face data cannot establish two-hand support. A delivery can succeed without a
   complete eye comparison.
6. Before resetting or stopping, save a report if wanted. Use a new filename each time.

```powershell
python -B tools/run_eye_study.py --carry-live --html output/eye_study/carry-session.html
```

The live path needs an already running local delivery. It never starts a tracker
or substitutes the demo when Kit is unavailable. Keep reports private. Completion
freezes the summary. A new delivery clears it. Changing the FACE controller or
motion mode starts a fresh comparison on the next eligible input.

## What counts as a pair

- **Free** requires the pickup phase, usable hand evidence and empty contact lists
  for both hands. Contact with a different object also excludes this reference.
- **Supported** requires the carry phase and the physical grasp monitor reporting
  opposing contacts from both hands on the designated task carton. Palms or
  fingers can qualify. A [two-index-finger test](../tools/tests/test_gesture_carry_integration_controls.py#L227-L241)
  checks this distinction. A scripted joint or a single hand around the box
  is insufficient.
- The neutral reference needs at least 500 ms of fresh, idle, armed FACE readings
  classified as neutral. The observer retains the closest sample spanning that
  boundary. A continuous rise through partial squint may last up to 250 ms.
  Relaxing again after a partial effort restarts the reference.
- The effort starts when both lid bars reach their own activation markers.
  A classified blink interrupts it. The effort must last at least 500 ms.
  It can include a turn, another command or no command. Requiring Forward to
  select observations would hide missed commands.
- Any support change breaks the pair, including one 5 ms physics tick. No
  missing FACE tick, reversed clock or eye gap over 250 ms can fill a window.
  Repeated reads of the same eye sequence never count as fresh samples.
  A delayed mouth update can still publish a command during that window.
- The first full window consumes the reference. A long effort is counted once.
  A new pair needs a new rest. The 64-pair cap, incomplete deliveries and
  counts of short, interrupted, changed-support and missing-reference efforts
  are visible. These exclusions do not become zero-loss observations.
- For each pair, subtract the percentage missing during rest from the percentage
  missing during tightening. Average these differences with equal weight per pair.
  Subtract the free mean from the supported mean before rounding. A difference
  between two changes can range from −200 to +200 percentage points.
  Forward, turn and other command counts may overlap.

A missing ray measures availability on a FACE poll. It says nothing about where
someone looked, tracker accuracy or intention. It does not imply that eye expression
data stopped. Changes in head pose, lighting, task order or hand tracking can affect
the comparison. The free period always precedes the supported one in this task.
There is no random assignment of human behavior. Repeated pairs within a run are
related. A causal claim about carrying would require a separate controlled study.

## Reproduce the two simulated deliveries

Use the same Isaac Sim 6.1 installation and setup as the
[release check](humanoid-control.md#checking-the-carton-release). Choose a new
output directory. The two flags are required together for the scripted crossover.

```powershell
& "$env:ISAAC_DIR\python.bat" tools/validate_warehouse_delivery.py --output-dir output/carry-validation --profile-recording off --check-release --check-eyes
python -B tools/run_eye_study.py --carry-validation output/carry-validation/delivery.json --round 1 --html output/eye_study/carry-first.html
python -B tools/run_eye_study.py --carry-validation output/carry-validation/delivery.json --round 2 --html output/eye_study/carry-second.html
```

The validator drives the carton with scripted velocities. It supplies synthetic
palm contacts to the production monitor. PhysX resolves the landing. A separate
FACE preview receives scripted eye data. It has no connection to the base command
buffer. Both deliveries must also pass the loaded-palm, interrupted clearance,
sensor-failure, fresh settling, reset and route checks.

| Isaac Sim 6.1, 18 December 2026 | Free loss at rest → tight | Supported loss at rest → tight | Supported minus free | FACE |
| --- | --- | --- | ---: | --- |
| Round 1 | 0/14 → 0/14 | 0/14 → 14/14 | +100 pp | 2 Forward |
| Round 2 | 0/14 → 14/14 | 0/14 → 0/14 | −100 pp | 2 Forward |

All four Forward previews had zero requested velocity. There were no turns or
excluded efforts. The opposite signs verify the two hand labels, one fresh vote per
eye packet and isolation across reset. The offline reader rechecks both rounds,
including the programmed direction of loss, before displaying either one. Omitting
`--round` selects round 1. This test cannot validate live tracking or a wearer grasp.

## Follow the implementation

New code is commented at the statements that read, retain, exclude and release
evidence. These links follow the order of a single observation.

| Source | What to inspect |
| --- | --- |
| [Launcher 1–49](../tools/launch_carry_check.bat#L1-L49) and [host 736–737](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L736-L737) | Scope the opt-in to one launch and select anchored preview unless movement is explicit. |
| [FACE 611–698](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L611-L698) and [dispatch 974–994](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L974-L994) | Publish the real command first, then offer the existing diagnosis, eye sequence and ray-presence bit. |
| [Reset and offer 27–87](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/carry_eye_study.py#L27-L87) | Isolate runs, reject missing evidence, compare each bar with its marker and retain one pending observation. |
| [Hand evidence 106–159](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/warehouse_delivery.py#L106-L159) and [update 195–259](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/warehouse_delivery.py#L195-L259) | Join with current hand state before scoring. Disable an observer that fails without changing a command or score. |
| [Pairing 89–172](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/carry_eye_study.py#L89-L172) and [export 174–188](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/carry_eye_study.py#L174-L188) | Time rest and effort, consume one pair, keep separate denominators and copy counts for readers. |
| [Demo 9–43](../tools/gesture_lab/carry_replay.py#L9-L43) and [Kit preview 40–97](../tools/validate_warehouse_delivery.py#L40-L97) | The demo scripts the hand label. The native check uses the current result of the grasp monitor. |
| [Archive checks 34–54](../tools/run_eye_study.py#L34-L54) and [protocol 37–81](../tools/gesture_lab/carry_report.py#L37-L81) | Check every round before producing a labeled report. |
| [Calculations and charts 84–249](../tools/gesture_lab/carry_report.py#L84-L249) | Use independent fractions, retain the sign, show every pair and keep unknown groups distinct from zero. |
| [Timing tests](../tools/tests/test_gesture_carry_study_controls.py), [integration](../tools/tests/test_gesture_carry_integration_controls.py), [simulation](../tools/tests/test_warehouse_release_validator_controls.py) | Test the observer alone, repeat with host callbacks and verify contact and delivery scores. |
| [Demo tests](../tools/tests/test_gesture_carry_replay_controls.py), [report tests](../tools/tests/test_gesture_carry_report_controls.py), [CLI tests](../tools/tests/test_gesture_carry_cli_controls.py) | Check an intentionally late response, unbalanced denominators, reversed rounds, private fields and overwrite protection. |
