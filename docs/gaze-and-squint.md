# Why a squint can turn the G1 or leave it standing still

The first question is **which input owns the body?** With FACE off, looking at a
movement button can start walking immediately. With FACE on, a squint requests
Forward even if the gaze ray disappears. The headset sends gaze direction and
facial expression through separate interfaces. Both can be affected by a change
in headset fit.

| What you see | First thing to check |
| --- | --- |
| Looking at Forward works but squinting does nothing | Enable FACE, look away from the toggle and relax for 0.25 s. Check `sample_valid`, `calibration_required` and the two lid bars. |
| Squinting starts a turn | Look for one **closure** bar crossing its wink threshold while the opposite eye stays open. A wink takes priority, even with high values on both **tightening** bars. |
| SQUINT appears briefly but Forward never starts | A single qualifying pair can change the label. A new hold needs fresh pairs for the full confirmation time, 0.35 s with the launcher. |
| A wink works when the gaze button disappears | Check `eye_valid` separately from `sample_valid`. A fresh, confident upper face can still drive eye gestures while the XR session remains ready. |
| A squint works until a wink, then stops responding | Release both lid tighteners once. This prevents cheek tension during a turn from becoming a new Forward request. |
| FACE drops out when you touch the sticks | A tracked stick outside the dead zone deliberately ends FACE ownership. Center the sticks and re-enable FACE to resume expressions. |
| An older calibration says CALIBRATED but feels wrong | A saved profile supplies amplitudes. Older summaries cannot demonstrate a continuous two-lid hold. Run the full preview calibration after adjusting the headset. |

Use [the preview instructions](../README.md#start-the-humanoid-in-preview) before enabling movement.
The [system walkthrough](humanoid-system-walkthrough.md) follows the resulting velocity through
the G1 policy, arms, fingers, recording and delivery scorer.

The [paired gesture experiment](gesture-lab.md) replays one set of eye
samples through the FACE preview, measures what a turn veto would change and
reports how long Forward actually stays active. Run `python tools/run_gesture_lab.py --sweep`
to explore the effect of closure duration and polling frequency offline.

For a live diagnosis, start `.\tools\launch_gesture_practice.bat`. The
[practice event history](gesture-recovery.md#inspect-a-missed-gesture) keeps
the original gate and the advisory text separate. It distinguishes a missing
gaze ray, an invalid expression sample, a lost XR session and a stick takeover.
The [retry study](gesture-recovery.md) checks a second effort after neutral
without guessing the direction of the original gesture.

## What changed in this review

The examples below use synthetic samples. They identify ways the software could produce
a reported symptom. A wearer trial is still needed to identify which occurred during a session.

| Reproduction | Previous behavior | Current behavior |
| --- | --- | --- |
| A physics query throws, then a new query sees no obstruction. | The warning flag kept the ray blocked for the life of the tracker. | Discard the failed query, including partial results. The next successful query supplies its own distance. Look away and back to rearm after an interruption. |
| The FACE toggle's scene handle expires as the timeline stops or a walking fault fires. | A display exception could skip command clearing and prevent the fault handler from pausing. | Clear the movement buffers first. Log a secondary FACE reset error and continue the original cleanup or pause. |
| A blink starts with a 250 ms left or right wink before both eyes close. | A valid squint could let a full calibration accept the unintended turn. | Check the untrimmed blink, neutral, squint and opposite-wink samples before accepting the turn settings. The refresh path checks its three new prompts too. |
| Start from the [five-phase fixture][fit-tests]. During the squint set left closure to 0.02 and right closure to 0.28 once, then 0.24. | The fit accepted one wink-like row among 80. The first row crossed the 0.2525 right-wink threshold. Later rows stayed above the 0.1625 release threshold and could complete a **right turn**. | A wink onset anywhere in the captured squint rejects that fit. This conservative choice can require a retry after an isolated bad sample. |
| Drop the right lid tightener to 0.05 every sixth row at 20 Hz. | 67 of 80 pairs qualified, yet no uninterrupted run lasted longer than 0.20 s. The fit passed and the controller never started Forward. | Both full and refresh fits check uninterrupted elapsed time on the original samples. |
| Let a new wink calibration succeed while the new squint fails. The new right wink overlaps the previous squint. | Combining sessions could make a formerly working squint command a turn. | Keep the previous active profile if either new turn could overlap its recorded squint range or the summary lacks evidence. Report WINKS READY only after installation. |
| Keep just one lid above its release marker throughout the completed relaxed phase. | Ending Forward needed only one released lid, but rearming required both. FACE could stay stuck waiting for neutral. | Disable squint Forward on the contradictory baseline. The operator can re-enable FACE and use winks while waiting to refit. |
| Switch from valid gaze to FACE, then lose the gaze ray while the upper face remains tracked. | The combined status could report an old valid ray, gaze counts and gaze heading alongside the facial command. | Read and publish ray availability before dispatch. Report the active controller's history, velocity, progress, heading and stopping evidence together. |

## Walk one control tick line by line

Line numbers refer to [the reviewed source at `3c39c537`](https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/tree/3c39c5373f1b7bbcbeb05c23174db4e728430df5).
Follow [the launcher][launcher] into the
[gaze wrapper][wrapper]. The launcher sets `G1_FACE_FORWARD_GESTURE=squint`,
the starter markers to 0.30 and 0.15, and confirmation to 0.35 s unless overridden.
Constructing the Python controller directly defaults to jaw Forward and a 0.50 s
squint timer. Check the resolved runtime settings when comparing scripts.

### 1. Decide who can move

Start at [`HumanoidExample._update_controller_command`][dispatch]. This function
runs inside a physics callback. A return here ends body input selection. Hand
and finger updates occur later in the caller.

| Line | Effect |
| --- | --- |
| 8599–8605 | Accept the simulation time step `dt` and describe the separation between locomotion and manipulation. |
| 8606 | Check whether the controller command buffer exists. |
| 8607 | Exit during initialization if the buffer is absent. |
| 8609–8610 | Start this tick with the keyboard brake state. Other input paths can set the brake again. |
| 8611 | Enter the shared gaze, FACE and optional stick path. |
| 8612 | Update the head-motion record without using a head bob to request a step. |
| 8613 | Start the fault boundary around input selection. |
| 8614–8616 | Take a reference to the eye tracker for this tick. |
| 8617 | Read one tracked control ray. Missing tracking produces `None`. |
| 8618 | Publish validity immediately, including ticks that end during FACE or calibration. |
| 8619 | Pass that exact ray to the facial integration. Its Boolean return tells the host whether this tick is already handled. |
| 8620 | End selection if FACE, calibration or a handoff owns the tick. |
| 8621 | Check whether joystick override is configured. |
| 8622 | Let the hybrid selector decide between gaze, sticks and a stopped handoff. |
| 8623–8624 | Otherwise pass the same ray directly to the gaze controller. |
| 8625–8627 | Capture any input exception as a health fault and log the failing operation. |
| 8628–8629 | Reset the gesture inputs and mark active calibration as interrupted. |
| 8630–8631 | Record a second failure if the reset itself throws. |
| 8632 | Pause the faulted articulation. |
| 8633 | End the gaze path before any other locomotion profile can run. |
| 8634–8637 | In the separate joystick profile, update the head-motion record and read sticks directly. |

### 2. Follow the gaze path

| File and lines | Decision |
| --- | --- |
| [`eye_gaze_tracker.py` 158–201][ray] | Require active XR, display and viewport. Iterate unified eye poses with `tracked_only=True`. The head-forward ray used for visualization cannot select a movement button. The XR descriptor gives no capture timestamp. |
| [`gaze_controls_scene.py` 319–425][panel] | Position the panels relative to the displayed camera, transform the ray to panel coordinates and test the button bounds. |
| [`humanoid_example.py` 8429–8449][gaze-host] | Repeat a candidate hit with the nearest non-robot collider as a distance limit. A blocked hit becomes `occluded`. It cannot count as a deliberate look away. |
| [`humanoid_example.py` 8450–8505][gaze-host] | Measure base pose and speed, check readiness, and update selection. Only the owning input writes the command. Ordinary release can be smoothed. Loss of tracked eyes clears the hold command immediately. |
| [`gaze_locomotion.py` 629–678][gaze] | Check clocks, pose, readiness and interruption. Stop a held action on loss or release. A different valid button can replace it immediately. |
| [`gaze_locomotion.py` 679–752][gaze] | Clear incomplete dwell after a gap or invalid input. A valid outside sample rearms selection. Zero dwell activates immediately. Positive dwell waits for the same target over time. |
| [`hybrid_locomotion.py` 62–139][hybrid] | A tracked, armed stick can claim the body. Conflicting metadata stops it. Ending that claim inserts a stopped handoff and requires a fresh gaze selection. |

### 3. Follow a face sample

[The OSC receiver][receiver] assembles expression weights from Steam Link.
A channel value of 0.30 is a normalized signal weight. It does not mean the
eye is physically 30% closed.

| Lines | Decision |
| --- | --- |
| 69–143 | Decode bounded OSC packets and bundles. Reject malformed fields before updating the cache. |
| 191–269 | Configure and own the loopback UDP socket. The launcher selects port 9015. |
| 270–324 | Validate incoming fields. Increment the full-face and independent eye counters only when their respective field sets have refreshed. |
| 325–350 | Check freshness and confidence across the full face. |
| 351–382 | Evaluate the four eye channels and upper-face confidence separately. |
| 383–416 | If the lower face is missing or stale, offer a validated eyes-only sample for the squint profile. Omit mouth weights. |
| 417–481 | Poll the socket with a bounded amount of work and expose receiver diagnostics. |

Now read [`FacialLocomotionIntegration.update`][integration]. It owns the host
buffers only when it returns `True`.

| Lines | Decision |
| --- | --- |
| 651–663 | Read the monotonic clock, poll once, consider the eyes-only fallback and check XR readiness. |
| 664–671 | Only FACE OFF can start calibration. Require an unobstructed button hit. |
| 672–682 | During calibration, handle gaze cancellation or take the next fresh eye sample. Check the completed resting baseline. |
| 683–689 | Clear all three movement buffers, brake and reset the FACE toggle. |
| 690–698 | Install a successful fit or consider the independently qualified wink pair. Update the panel and finish the tick. |
| 699–716 | A completed calibration-button dwell starts the five prompts. The internal `forward` token is a selection event in a preview-only button timer. |
| 717–742 | Apply the same visibility rule to the FACE toggle. A completed dwell changes mode and consumes the tick. |
| 743–748 | FACE OFF updates the diagnostic panel and returns control to gaze or sticks. |
| 750–764 | A deliberate tracked stick deflection disables FACE. [The switch][switch] resets previous selections and command buffers while retaining physical supervision. |
| 766–787 | In movement mode read measured pose and speeds. Pass the face sample, wall time, physics interval and brake state to the recognizer. |
| 788–807 | Copy the selected velocity to the host, clear smoothing on immediate stop or preview, update the HUD and pause on a controller fault. |

### 4. Decide whether a squint is Forward

In [`facial_locomotion.py`][face], lines 1253–1341 check receipt age, readiness,
sample counters and changes between full-face and eye-only coverage. Lines 981–1015
then require a fresh neutral interval before the first command. A confirmation
cannot be earned by polling one unchanged packet repeatedly.

| Line in [the squint test][squint] | Meaning |
| --- | --- |
| 583 | Read left and right **closure**. These are distinct from lid tightening. |
| 584–588 | Reject a closure above the configured ceiling, even when both tightening bars are high. |
| 589–590 | Accept two released eyes with small natural offsets. Otherwise check the maximum difference between closures. |
| 592–603 | The caller tells the predicate whether Forward has already been confirmed. |
| 604 | Check whether squint Forward is usable and whether the closure pair passed. |
| 605 | Return false if either check failed. |
| 606 | Choose the established-hold rule when Forward is active or paused. |
| 607 | Require each lid to remain strictly above its own release threshold. Equality ends the hold. |
| 608 | For a new command, require both lids to reach or exceed their own activation thresholds. |

[The hold state machine][hold] also considers competing gestures.

| Lines | Decision |
| --- | --- |
| 878–898 | A bilateral closure latches the longer wink delay. Clear eyes or a sustained calibrated rest clears the latch. |
| 899–923 | Start a wink at activation. A candidate can continue above release while meeting the opposite-eye and direction checks. |
| 1017–1036 | Evaluate held intent, wink, squint and mouth candidates. A qualifying wink wins and disarms the next squint until the lids relax. |
| 1037–1046 | Otherwise select an armed squint, a continuing lip command, a new lip command or no action. |
| 1048–1074 | Continue a matching active command. On conflict, preserve eligible paused intent, stop the previous request and clear an abandoned candidate. |
| 1075–1102 | Explain pauses and wait for fresh data. A candidate label alone carries no authority to walk. |
| 1103–1122 | On a new candidate start the clock. Apply its own delay and any longer post-blink wink delay. Publish progress until confirmed. |
| 1123–1137 | Commit the action, restore a paused heading when appropriate and count the activation once. |
| 1139–1233 | Reuse the gaze motion engine. Rotate the reference for sidesteps, restore the body axes on output and distinguish preview from movement. |

**Example with the launcher's starter settings.** After arming, suppose closure
is 0.12 and 0.04, and lid tightening is 0.32 and 0.31. Both lids exceed 0.30.
At 20 Hz, eight successive qualifying observations span 0.35 s because the
first one starts the clock. Once confirmed, 0.22 and 0.23 can sustain Forward.
A drop to 0.15 on either side releases it. At the default scale of three the
facial Forward request is 0.60 m/s. Gaze Forward requests 1.80 m/s. These are
different configured commands. Compare measured travel separately.

## How calibration checks the same decision

[The fitter][fit] receives four values per accepted observation. The headset
guide captures rest, blinking, left wink, right wink and a gentle squint.
Each prompt gives five seconds to prepare, then four seconds to hold or six to
blink. The full sequence lasts about 47 seconds. The three-phase refresh is
a lower-level helper. The headset always starts a full run.

The [current calibration check](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L321)
also checks turn activation on each original sample outside that direction's
own wink prompt. This includes readings filtered out of the amplitude fit.
The older line map below describes the reviewed revision. A profile saved
before this change contains aggregate statistics, so a fresh calibration in
preview is the way to check a suspected blink conflict.

| Lines | How the thresholds are built |
| --- | --- |
| 18–71 | Specify the allowed profile fields, phase lengths, sample limits and signal margins. |
| 74–121 | Exclude invalid numbers and interpolate quantiles. Put wink release 25% of the way from relaxed high to deliberate low. |
| 123–193 | For each lid use the relaxed 95th percentile and deliberate 20th percentile. The ordinary gap must reach 0.06. A repeatable weaker lid can corroborate a strong opposite lid if its gap reaches 0.025 and covers the upper neutral spread while the opposite gap reaches 0.12. |
| 196–250 | Build counts and quantiles, validate each capture and allow short relaxed edges around an otherwise sustained hold. |
| 251–303 | Require a measured bilateral blink and reopening. Exclude brief blink peaks from amplitude fitting while keeping the original sequence for timing. |
| 306–403 | Fit closure and opposite-eye gates. The left wink starts at 60% of its measured gap and the right at 45%, subject to cross-eye limits. Check each on its labeled samples. |
| 452–494 | Require a squint separated from blinks and a stable proportion of paired lid readings. Fit a maximum closure and asymmetry. |
| 497–640 | Verify the ordered samples for full and refreshed fits. Only separately qualified winks can be offered after a failed squint. |
| 641–782 | Use saved quantiles to ease eligible older thresholds. A migration cannot reconstruct discarded sample timing. |
| 783–858 | Check a completed neutral phase against the current profile. Both medians at activation risk spontaneous Forward. One lid persistently above release can prevent a neutral arm. |
| 861–1015 | Start, cancel or fail a bounded collection. Accept only distinct, recent, finite samples. Keep diagnostics and discard raw rows at termination. |
| 1016–1059 | Reject timing gaps and session loss. Require at least 24 samples spanning 60% of each window. Pass the actual squint receipt times and configured delay into the final fit. |
| 1060–1078 | Sample blinks up to 120 Hz and other phases up to 30 Hz. Keep each row paired with its receipt time. |
| 1080 onward | Report the current instruction, countdown, outcome and last interruption to the panel. |

For a numerical example, suppose a lid's relaxed high is 0.05 and deliberate
low is 0.55. The gap is 0.50. Its start marker is
`0.05 + max(0.04, 0.15 × 0.50) = 0.125`. Its release marker is
`0.05 + max(0.015, 0.06 × 0.50) = 0.080`. A value of 0.10 can sustain
a confirmed hold but cannot start one. That difference is intentional.

### The new timing check line by line

| Line in [`_check_squint_hold`][time-check] | Why it matters |
| --- | --- |
| 406–409 | Take the unfiltered sample pairs, receipt times, confirmation delay and candidate thresholds. Return a duration in seconds. |
| 410–411 | Reject a nonfinite or unsupported delay before computing an interval. |
| 412–415 | For offline fixtures without timestamps, assume a uniformly sampled four-second prompt. The guide supplies measured times. |
| 416–417 | Refuse a missing or nonfinite time for any row. |
| 418 | Begin with no run and no previous timestamp. |
| 419 | Initialize the longest qualifying interval to zero. |
| 420 | Process each row with its own time in capture order. |
| 421–424 | Reject either wink onset even if a long clean squint occurred earlier. A turn can continue below its start marker. |
| 425–426 | Break the run on repeated or reversed time or a gap above 0.25 s. |
| 427 | Retain the timestamp for the next gap check. |
| 428–430 | A failed lid or closure gate ends the run. Continue with the next sample. |
| 431–432 | The first qualifying pair starts a clock at zero elapsed time. |
| 433 | Retain the longest uninterrupted interval. |
| 434–437 | Reject a short interval with a small tolerance for floating-point rounding at equality. |
| 438 | Return the duration for the aggregate `squint_hold_s` field. |
| 441–449 | Check each lid against its own start marker and both closures against the fitted ceiling and difference. |

The timing check uses a conservative closure envelope. Runtime also tolerates
small offsets when both eyes are released. A successful fit shows at least one
qualifying captured interval. It cannot predict packet loss between samples or
a later shift in headset fit.

[The integration][profiles] validates the profile schema and fields, checks
old squint ranges before combining sessions, and writes a temporary file before
replacing the saved profile. The separate [recovery helper][recovery] can
reconstruct candidate thresholds from certain older rejected summaries. Its
`aggregate_recovery` marker identifies a profile with no original paired timing
evidence. The launcher reads the configured local file. It does not run that
recovery helper automatically.

## What is distinctive in this fork

* **Independent hand and body input.** The same contact-aware manipulation loop
  can run while fixation, a sustained expression or a stick owns body movement.
  This allows a comparison with both hands occupied.
* **Regional tracking recovery.** A shared eye sequence lets an eye gesture
  survive loss of lower-face confidence. Mouth commands need renewed evidence
  and neutral input. A separate XR ray protects deliberate button selection.
* **Individual calibration and explicit feedback.** The fitter can use a smaller
  paired rise on one lid, checks competing wink signs and now measures continuous
  confirmation. The [panel][hud] distinguishes signal strength, a pending
  candidate and an accepted action.
* **A shared physical test task.** The same shelf transfer can be scored across
  input modes. [The stop regulator][stop] uses measured support motion and
  the [host][smoothing] separates a request, smoothing and corrective feedback.

These are engineering contributions relative to the fork's starting point.
NVIDIA supplies the simulator and pretrained movement actors. A claim of
research priority or higher success rates would require external comparison
and repeatable wearer data.

## Verification and remaining work

On 18 December 2026, the [offline suite][tests] passed 1,457 tests using the
Isaac Sim 6.1 Python environment on Windows. The [calibration tests][fit-tests]
and [integration tests][integration-tests] include the failure traces above.
The headless runs below used the simulated G1, synthetic input, no payload
and the 3× request profile. The facial replay used starter settings with the
profile file disabled.

| Check | Observed result |
| --- | --- |
| [Gaze hold][gaze-test] | All four directions passed. Forward averaged 0.448 m/s over a 1.025 s measured hold. Loss of gaze cleared the movement request. |
| [Facial hold][face-test] | All six directions passed. Squint advanced 0.297 m over 1.015 s. The replay also checked competing mouth signals, blink pause and re-confirmation, and a right wink with fluctuating opposite-eye closure. |
| Longer test requests | With a 1.5 s hold at 3×, the clearance checks stopped the gaze Forward test at a shelf and the facial left sidestep at a packing table. Neither requested action began. Keep those clearance checks enabled. |

The commands below reproduce the shorter runs from PowerShell with `ISAAC_DIR`
pointing to the Isaac Sim 6.1 installation. Each invocation opens its own
headless process. The 2.5 s backward hold first creates space for turns.

```powershell
& "$env:ISAAC_DIR\python.bat" tools/run_humanoid_tests.py
$checks = @(
    '--mode', 'move', '--speed-scale', '3', '--hold-s', '1', '--back-hold-s', '2.5',
    '--ext-path', "$PWD\source\extensions\isaacsim.robot.policy.examples",
    '--enable', 'isaacsim.robot.policy.examples-5.2.11',
    '--/app/vulkan=false', '--/metricsAssembler/changeListenerEnabled=false',
    '--/app/extensions/fsWatcherEnabled=0'
)
& "$env:ISAAC_DIR\python.bat" tools/validate_gaze_walking.py --control-mode hold --output-dir output/gaze @checks
& "$env:ISAAC_DIR\python.bat" tools/validate_facial_walking.py --output-dir output/face @checks
```

### Next experiment

1. Start `.\tools\launch_facial_walking.bat --preview --no-recording`.
   Run a fresh full calibration. Keep both control modes in `hold` for this trial.
   [Stop feedback][stop-config] is currently chosen from gaze mode at startup,
   so mixing `step` and `hold` needs a separate braking test.
2. Close Isaac to release its OSC port. Follow the [guided experiment](gesture-lab.md#try-it-with-steam-link)
   for ten shuffled blocks with one of each cue. Repeat after reseating
   the headset with the same profile. Compare wrong turns, misses, gate
   counts, hold continuity and response times before refitting.
3. Return to anchored practice to check the gaze ray, FACE ownership, mouth
   input and stick override together. Inspect the in-memory transitions after
   a missed cue. The standalone tool isolates the upper face. Neither the
   preview history nor the five existing recording CSVs can establish which
   expression caused a measured walking velocity.
4. Resolve unintended movement in preview first. Then test unloaded walking,
   followed by a real hand-tracked carton transfer. Match requested speeds
   across gaze and FACE before comparing task time, drops and placement error.
   The launcher defaults give gaze a higher requested speed.

[fit-tests]: ../tools/tests/test_eye_calibration_controls.py#L24-L213
[integration-tests]: ../tools/tests/test_facial_integration_controls.py
[tests]: ../tools/run_humanoid_tests.py
[gaze-test]: ../tools/validate_gaze_walking.py
[face-test]: ../tools/validate_facial_walking.py
[launcher]: ../tools/launch_facial_walking.bat
[wrapper]: ../tools/launch_gaze_walking.bat
[dispatch]: https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/blob/3c39c5373f1b7bbcbeb05c23174db4e728430df5/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L8599-L8637
[ray]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_gaze_tracker.py#L158-L210
[panel]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_controls_scene.py#L319-L425
[gaze-host]: https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/blob/3c39c5373f1b7bbcbeb05c23174db4e728430df5/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L8429-L8505
[gaze]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_locomotion.py#L600-L752
[hybrid]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/hybrid_locomotion.py#L62-L139
[receiver]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/face_tracking_input.py
[integration]: https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/blob/3c39c5373f1b7bbcbeb05c23174db4e728430df5/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L642-L806
[switch]: https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/blob/3c39c5373f1b7bbcbeb05c23174db4e728430df5/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L568-L595
[face]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py
[squint]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L581-L608
[hold]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L878-L1233
[fit]: https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/blob/3c39c5373f1b7bbcbeb05c23174db4e728430df5/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py
[time-check]: https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/blob/3c39c5373f1b7bbcbeb05c23174db4e728430df5/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L406-L449
[profiles]: https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/blob/3c39c5373f1b7bbcbeb05c23174db4e728430df5/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L200-L431
[recovery]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_profile_recovery.py
[hud]: https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/blob/3c39c5373f1b7bbcbeb05c23174db4e728430df5/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_controls_scene.py#L462-L632
[stop]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/walking_stop.py#L202-L282
[smoothing]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L4194-L4297
[stop-config]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L274-L283
