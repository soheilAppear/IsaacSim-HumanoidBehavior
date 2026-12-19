# G1 gaze walking, turning and stopping

The original headset session registered **Forward** in anchored preview. A
selection increments the count in either mode. Only a free walking base can
respond with a step or a turn. All images on this page come from Isaac Sim
6.1 with synthetic tracked eye input, an unloaded G1 and the warehouse scene.
No headset video, camera recording or personal calibration was used.

[Revision file map](g1-revision-files.md) · [Gaze and squint walkthrough](gaze-and-squint.md) · [Repeated trials](g1-motion-trials.md)

## Check a stationary robot

From the repository root, run `python -B tools/check_gaze_session.py` in a
second terminal while Isaac is open. The [checker](../tools/check_gaze_session.py)
makes one read-only request to the local project Kit server on port 8226.
Use `--json` for the same observation in structured form. A successful
exit means the status was readable. A single pose cannot establish travel.

| Display or diagnosis | Next action |
| --- | --- |
| PREVIEW ONLY / BASE LOCKED | Save and close Isaac. Run `.\tools\launch_facial_walking.bat --move --no-recording`. Put `--move` first. The study launcher always anchors G1. |
| START XR | Load the example, press Play, enable the XR profile and click Start XR. Check the headset display and viewport. |
| NO EYE | Verify that the headset is tracking the eyes. A visible fallback ray alone cannot select a button. |
| FACE or stick ownership | Switch FACE off and center both sticks. Wait for control to return to gaze. |
| Waiting for release | Look into empty space between buttons. An occluded button cannot rearm selection. |
| READY | Hold a direction with your gaze. In hold mode, look away to end the request. |
| REQUESTED | The controller accepted the input. Compare two root poses in the same session or watch the robot to verify physical follow-through. |
| LAST INPUT or LAST TEST | This field is history. Use the upper-right card for the current request. |

**Forward selected in two launch modes**

| Anchored practice | Moving base |
| --- | --- |
| ![Forward in preview with an amber ring and BASE LOCKED](images/g1-motion/preview.png) | ![Forward selected on a live walking base](images/g1-motion/live.png) |

The amber and green labels also use different words. Straight arrows indicate
translation. Bent arrows indicate yaw. The panel centers and selectable
rectangles are unchanged. The optical-only validation scene omits the optional
FACE switch. The facial launcher adds it to the lower right.

### Recover from inactive XR

In an isolated walking simulation the test disabled the XR session, display
and viewport while the timeline stayed active. The camera shows **LIVE WALK**
and **START XR** together. The last selection still reads **FORWARD**, but the
controller reported `unavailable`, no current target and zero filtered velocity.

![G1 with a live walking base and the START XR instruction while the display is off](images/g1-motion/start-xr.png)

Restoring the simulated session directly on Forward kept the activation count
at four. The controller waited for a look away, then returned to READY. This
check runs at the [end of the camera exercise](../tools/validate_gaze_walking.py#L689-L708)
without changing any real headset settings.

## Four movement captures

| Back | Turn left |
| --- | --- |
| ![G1 during the backward hold](images/g1-motion/back.png) | ![G1 turning left](images/g1-motion/turn-left.png) |
| **Turn right** | **Forward** |
| ![G1 turning right with the gaze ray visible](images/g1-motion/turn-right.png) | ![G1 stepping forward in the warehouse](images/g1-motion/forward.png) |

The validator first backs away from the shelf to create space for the turns.
For each action it verifies the target before and after both captures, records
the exposure interval and restores the original viewport. The side view uses
a temporary camera in the session layer. Its view can include the reverse
side of the gaze cards and the red ray. These views show different instants
during a hold. Extra render updates make the capture runs unsuitable for
timing comparisons.

## What changed in the controller

### Early stop damping

A walking policy can carry the pelvis forward after the requested velocity
reaches zero. The existing regulator establishes a reference stance after one
second. The new optional phase uses the interval before that reference exists.
The default remains off.

1. Save the last filtered forward or backward command from a gaze hold. Ignore
   pure turns, lateral requests, ownership changes and a reversal that has not
   crossed zero. Let the normal command tail finish.
2. Wait for 0.4 seconds of measured foot-centroid motion. Project that velocity
   onto the direction the robot was traveling. Ignore lateral sway and small
   residual steps. A reversal or a fall below the 0.10 m/s threshold disarms
   this correction for the remainder of the stop.
3. Apply damping only to the longitudinal input of the walking policy. Limit
   it to the smaller of 0.20 m/s and the previous filtered request. Fade the
   correction over the last 0.15 seconds before the reference stance is taken.
4. Keep the original operator command at zero. The independent motion guard
   continues measuring the stop. The normal support feedback then takes over.

A lost gaze sample still clears the hold and its command filter immediately.
The walking policy can receive a separate bounded balance correction after the
foot window is complete. Neither experiment writes robot poses or joints.

### Switching directly between a turn and a walk

A direct change can keep the same `active` state across two different button
targets. The pivot option clears the departing drive or yaw component once, at
the new activation. It leaves repeated samples, step mode, ordinary release,
same-axis reversals, subsequent heading correction, FACE and sticks alone.
The physical body can still carry momentum across the switch.

### Try one option at a time

Use a fresh PowerShell terminal for each experiment. Each setting lasts only
in that terminal and its child processes. Save and close any running Isaac
instance before launching a new walking session.

```powershell
# Test measured foot damping after releasing a held forward or backward request.
$env:G1_GAZE_EARLY_STOP = "1"
.\tools\launch_facial_walking.bat --move --no-recording
```

```powershell
# Test immediate changes between a straight arrow and a turn.
$env:G1_GAZE_PIVOT_TURNS = "1"
.\tools\launch_facial_walking.bat --move --no-recording
```

Set either flag to `"0"` to restore its default. Early damping also needs the
ordinary `G1_GAZE_STOP_FEEDBACK=1` setting. Use FACE OFF for both checks.

## Measured results

The anchored validation selected all four buttons. Maximum sampled translation
and rotation were both zero. In the separate live screenshot run, the final
measured changes were **2.42 m back, 38.8° left, 44.0° right and 0.92 m forward**.
These include motion after release. The holds lasted 2.5 seconds for Back and
one second for the other actions, at the launcher's 3× speed scale.

- **Backward travel after release.** Across three completed runs per setting,
  median peak travel after looking away fell from 71.34 to 63.76 cm with damping.
  Median progress during the hold also fell from 178.93 to 176.15 cm.
- **Forward tracking loss.** Median peak travel fell from 43.99 to 42.53 cm, but
  net travel after release increased from 39.99 to 41.99 cm. A smaller peak can
  hide a worse final position. The left turn covered less angle while held.
  The brake applies only to translation. Results also depend on the stance
  left by earlier actions. These mixed results support keeping it optional.
- **One failed baseline.** The third of four ordinary attempts reached **5.47 cm**
  lateral deviation 0.59 seconds into Back, beyond the 5 cm limit. The absolute
  offset at release was under 1 mm. The validator correctly failed the trial
  and stopped before the other directions. A fresh fourth run passed. The
  limit is unchanged. Follow up by comparing first-step pelvis sway with the
  center of both feet before changing heading gain.

### Timing control

The motion filter normally uses the time between input updates, with a cap
for slow rendering. The scripted dwell clock already uses simulation time.
A separate pair of runs passed `--sim-input-clock` to use the physics interval
for the filter as well. This changes the fixture only. The normal controller
still handles live input on its original clock.

All 22 sampled pelvis positions and timestamps during the first Back hold
matched exactly between these two runs. Both covered **146.46 cm** by the
last held pose. Peak additional travel was **65.14 cm** with damping off and
**57.54 cm** with damping on. That 7.60 cm difference followed identical
sampled starting movement. Both runs reached a maximum sideways offset of
3.42 cm during Back. This one pair does not resolve the separate 5.47 cm
excursion under real-time filtering.

The first stop changes the starting conditions for each later action.
Forward peak travel after simulated tracking loss was 37.16 cm off and
32.32 cm on. The next controlled comparison should start each direction
from the same settled stance and repeat with a carried box.

### Direct-switch evidence

Two additional runs held left turn for 0.75 s, Back for 0.85 s and right turn
for 0.75 s with no neutral gaze in between. Both passed their input, health and
settling checks. The table separates the outgoing filtered command at the instant
of the switch from motion measured during the incoming hold.

| Switch | Blended command | Pivot command | Measured follow-through in the blended run | Measured follow-through in the pivot run |
| --- | ---: | ---: | ---: | ---: |
| Left turn to Back | +0.905 rad/s | 0 rad/s | +2.85° yaw | +1.21° yaw |
| Back to right turn | −0.844 m/s | 0 m/s | 26.9 cm planar displacement | 25.8 cm planar displacement |

These are individual observations. The two runs establish that the previous
command was cleared on the intended callback. More repetitions with different
starting stances and payloads are needed to compare actual cornering.

[The six completed release trials](g1-motion-trials.md) give the individual values and
median ranges. The plot below shows the first matched pair only. The vertical
line marks the last held pose. The shaded region shows the next five simulation
seconds. Forward uses simulated tracking loss. The other actions use look-away.

![One baseline and one early damping run, showing position and yaw before and after release](images/g1-motion/release-comparison.png)

## Reproduce the checks

Set `ISAAC_SIM_DIR` to the installed Isaac Sim 6.1 directory. Use a fresh
output folder for each run. The validator owns its headless simulation and
checks the source path, corridor, actuator health and pose before accepting
measurements. It leaves existing headset sessions alone.

```powershell
$isaacPython = Join-Path $env:ISAAC_SIM_DIR "python.bat"
$extension = (Resolve-Path "source/extensions/isaacsim.robot.policy.examples").Path
$kit = @("--ext-path", $extension, "--enable", "isaacsim.robot.policy.examples-5.2.11",
         "--/app/vulkan=false", "--/metricsAssembler/changeListenerEnabled=false",
         "--/app/extensions/fsWatcherEnabled=0", "--/app/settings/persistent=false")
$trial = @("tools/validate_gaze_walking.py", "--control-mode", "hold", "--speed-scale", "3",
           "--hold-s", "1", "--test-timeout", "270")
$env:G1_RECORD_BEHAVIOR = "0"
$env:G1_FACE_ENABLED = "0"
$env:G1_GAZE_HUD_DISTANCE_M = "0.45"

# Select each button on the anchored base, then on the walking base with an observer camera.
& $isaacPython @trial --mode preview --capture-actions --output-dir output/demo-preview @kit
& $isaacPython @trial --mode move --capture-actions --early-stop-damping --output-dir output/demo-live @kit

# Record two ordinary holds with the same speed and dwell settings.
& $isaacPython @trial --mode move --output-dir output/off-1 @kit
& $isaacPython @trial --mode move --early-stop-damping --output-dir output/on-1 @kit

# Test consecutive arrows with no neutral gaze between the actions.
& $isaacPython @trial --mode move --check-switches blended --output-dir output/blended @kit
& $isaacPython @trial --mode move --check-switches pivot --output-dir output/pivot @kit
```

Gaze selection uses simulation time for these fixtures. The input filter normally
uses bounded wall time. Add `--sim-input-clock` to both matching runs to test
a ramp driven by the physics interval. The analysis rejects mixed clocks,
capture sessions, extra switch exercises and incomplete trials.

```powershell
$before = (Get-ChildItem output/off-1 -Filter "gaze-move-*.json").FullName
$after = (Get-ChildItem output/on-1 -Filter "gaze-move-*.json").FullName
python -B tools/compare_gaze_motion.py $before $after --html output/motion.html --json output/motion.json

# Repeat the two ordinary holds into off-2 and on-2 before running this group comparison.
$logs = Get-ChildItem output/off-1,output/on-1,output/off-2,output/on-2 -Filter "gaze-move-*.json" -File |
    Select-Object -ExpandProperty FullName
python -B tools/summarize_gaze_trials.py --output output/trials.md @logs
& $isaacPython -B tools/run_humanoid_tests.py
```

## Follow the code

| Source | What to inspect |
| --- | --- |
| [Gaze panel](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_controls_scene.py#L205-L317) and [feedback](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_controls_scene.py#L427-L504) | Draw the mode, action and history separately. Show START XR before falling back to NO EYE. |
| [XR readiness](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_locomotion.py#L634-L673) | Require physics and tracking readiness, stop an interrupted hold and require a valid look-away. |
| [Host input](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L8452-L8543) | Check visibility, preserve ownership and clear only the departing axis on an opted-in direct switch. |
| [Foot window and damping](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/walking_stop.py#L200-L241) | Interpolate the start of the support window, unwrap yaw and bound the signed braking correction. |
| [Actor and guard separation](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/walking_stop.py#L242-L338) | Give fresh movement priority. Wait for the tail, damp coast if eligible and retain the delayed stance anchor. |
| [Session check](../tools/check_gaze_session.py#L16-L143) | Read one snapshot and report the first actionable blocker. |
| [Camera](../tools/validate_gaze_walking.py#L117-L149) and [switch sequence](../tools/validate_gaze_walking.py#L367-L410) | Frame a real step and observe the filter at the exact callback where the target changes. |
| [Paired analysis](../tools/compare_gaze_motion.py#L51-L196) | Reconstruct progress in the initial body frame, align by release, check both endpoints and reject incompatible comparisons. |
| [Repeated trials](../tools/summarize_gaze_trials.py#L30-L179) | Validate matching profiles and independent logs, then summarize each direction with its original units. |
