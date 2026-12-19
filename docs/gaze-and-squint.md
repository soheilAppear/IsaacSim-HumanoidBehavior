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
If a left wink repeatedly fails with **Open the right eye**, try the
[single-eye closure map](turn-verification.md#change-one-eye-at-a-time)
to see how the opposite eye affects the decision with the same left-side
effort. A synthetic boundary does not establish what the headset observes.
The [ten-cue headset check](gesture-study.md) compares a relaxed gaze reference
with each expression and counts unexpected commands even after a correction.
The optional [turn verification experiment](turn-verification.md) compares the
ordinary decision with a longer check on the same samples. A withheld turn
can prevent a wrong direction, but it can also suppress an intentional wink.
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
| [A blink arrives before the mouth packet](../tools/tests/test_facial_locomotion_controls.py#L986-L1035). One eye then reopens first. | The cached full face could hide the blink, allowing a turn after the normal right-wink delay of 250 ms. | A fresh eye pair alone can set the longer 500 ms blink delay. Repeated polls or a mouth refresh alone cannot prove reopening. |
| [Reverse a wink or interrupt rest](../tools/tests/test_gesture_turn_verification_controls.py#L202-L226) while the mouth stream lags. | An earlier turn timer or the preceding 240 ms of rest could count toward the next attempt. | A fresh eye pair can interrupt either timer. A returning wink must cross activation again. In full-face mode only a fresh complete face can finish arming. |
| Start from the [five-phase fixture][fit-tests]. During the squint set left closure to 0.02 and right closure to 0.28 once, then 0.24. | The fit accepted one wink-like row among 80. The first row crossed the 0.2525 right-wink threshold. Later rows stayed above the 0.1625 release threshold and could complete a **right turn**. | A wink onset anywhere in the captured squint rejects that fit. This conservative choice can require a retry after an isolated bad sample. |
| Drop the right lid tightener to 0.05 every sixth row at 20 Hz. | 67 of 80 pairs qualified, yet no uninterrupted run lasted longer than 0.20 s. The fit passed and the controller never started Forward. | Both full and refresh fits check uninterrupted elapsed time on the original samples. |
| Let a new wink calibration succeed while the new squint fails. The new right wink overlaps the previous squint. | Combining sessions could make a formerly working squint command a turn. | Keep the previous active profile if either new turn could overlap its recorded squint range or the summary lacks evidence. Report WINKS READY only after installation. |
| Keep just one lid above its release marker throughout the completed relaxed phase. | Ending Forward needed only one released lid, but rearming required both. FACE could stay stuck waiting for neutral. | Disable squint Forward on the contradictory baseline. The operator can re-enable FACE and use winks while waiting to refit. |
| [Carry a box at rest](../tools/tests/test_facial_integration_controls.py#L1250-L1283) with lid tightening of 0.17 and 0.15. Only the raw summary records this pose. | Easing an old fit from the five ordinary prompts alone lowered the two Forward markers to 0.1475 and 0.125. | The synthetic carrying measurements keep the markers at 0.2495 and 0.21. If existing markers already conflict with measured rest, startup disables squint Forward and preserves the file. |
| [Carry a box with right closure of 0.28](../tools/tests/test_facial_integration_controls.py#L1433-L1473) while the left eye remains open. | Easing an old right wink from 0.32 to 0.2525 turned the resting pose into a right turn. | The higher carrying rest keeps the marker at 0.30 in this example. A separate wink fit must also clear both recorded closures. |
| Switch from valid gaze to FACE, then lose the gaze ray while the upper face remains tracked. | The combined status could report an old valid ray, gaze counts and gaze heading alongside the facial command. | Read and publish ray availability before dispatch. Report the active controller's history, velocity, progress, heading and stopping evidence together. |

## Walk one control tick line by line

Line numbers refer to the source files in this checkout.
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
| 8602–8608 | Accept the simulation time step `dt` and describe the separation between locomotion and manipulation. |
| 8609 | Check whether the controller command buffer exists. |
| 8610 | Exit during initialization if the buffer is absent. |
| 8612–8613 | Start this tick with the keyboard brake state. Other input paths can set the brake again. |
| 8614 | Enter the shared gaze, FACE and optional stick path. |
| 8615 | Update the head-motion record without using a head bob to request a step. |
| 8616 | Start the fault boundary around input selection. |
| 8617–8619 | Take a reference to the eye tracker for this tick. |
| 8620 | Read one tracked control ray. Missing tracking produces `None`. |
| 8621 | Publish validity immediately, including ticks that end during FACE or calibration. |
| 8622 | Pass that exact ray to the facial integration. Its Boolean return tells the host whether this tick is already handled. |
| 8623 | End selection if FACE, calibration or a handoff owns the tick. |
| 8624 | Check whether joystick override is configured. |
| 8625 | Let the hybrid selector decide between gaze, sticks and a stopped handoff. |
| 8626–8627 | Otherwise pass the same ray directly to the gaze controller. |
| 8628–8630 | Capture any input exception as a health fault and log the failing operation. |
| 8631–8632 | Reset the gesture inputs and mark active calibration as interrupted. |
| 8633–8634 | Record a second failure if the reset itself throws. |
| 8635 | Pause the faulted articulation. |
| 8636 | End the gaze path before any other locomotion profile can run. |
| 8637–8640 | In the separate joystick profile, update the head-motion record and read sticks directly. |

### 2. Follow the gaze path

| File and lines | Decision |
| --- | --- |
| [`eye_gaze_tracker.py` 158–201][ray] | Require active XR, display and viewport. Iterate unified eye poses with `tracked_only=True`. The head-forward ray used for visualization cannot select a movement button. The XR descriptor gives no capture timestamp. |
| [`gaze_controls_scene.py` 319–425][panel] | Position the panels relative to the displayed camera, transform the ray to panel coordinates and test the button bounds. |
| [`humanoid_example.py` 8432–8452][gaze-host] | Repeat a candidate hit with the nearest non-robot collider as a distance limit. A blocked hit becomes `occluded`. It cannot count as a deliberate look away. |
| [`humanoid_example.py` 8453–8508][gaze-host] | Measure base pose and speed, check readiness, and update selection. Only the owning input writes the command. Ordinary release can be smoothed. Loss of tracked eyes clears the hold command immediately. |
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
| 782–795 | Read the monotonic clock, poll once, consider the eyes-only fallback and check XR readiness. |
| 796–804 | Only FACE OFF can start calibration. Require an unobstructed button hit. |
| 805–815 | During calibration, handle gaze cancellation or take the next fresh eye sample. Check the completed resting baseline. |
| 816–822 | Clear all three movement buffers, brake and reset the FACE toggle. |
| 823–831 | Install a successful fit or consider the independently qualified wink pair. Update the panel and finish the tick. |
| 832–849 | A completed calibration-button dwell starts the five prompts. The internal `forward` token is a selection event in a preview-only button timer. |
| 850–876 | Apply the same visibility rule to the FACE toggle. A completed dwell changes mode and consumes the tick. |
| 877–882 | FACE OFF updates the diagnostic panel and returns control to gaze or sticks. |
| 884–898 | A deliberate tracked stick deflection disables FACE. [The switch][switch] resets previous selections and command buffers while retaining physical supervision. |
| 900–921 | In movement mode read measured pose and speeds. Pass the face sample, wall time, physics interval and brake state to the recognizer. |
| 922–940 | Copy the selected velocity to the host, clear smoothing on immediate stop or preview, update the HUD and pause on a controller fault. |

### 4. Decide whether a squint is Forward

In [`facial_locomotion.py`][face], lines 1315–1401 check receipt age, readiness,
sample counters and changes between full-face and eye-only coverage. Lines 1402–1408
update the blink latch once per fresh eye packet, even if the mouth updates later.
Lines 1018–1054 in `_update_hold` require a fresh neutral interval before the
first command. Polling one unchanged packet repeatedly cannot earn confirmation.

| Line in [the squint test][squint] | Meaning |
| --- | --- |
| 597 | Read left and right **closure**. These are distinct from lid tightening. |
| 598–602 | Reject a closure above the configured ceiling, even when both tightening bars are high. |
| 603–604 | Accept two released eyes with small natural offsets. Otherwise check the maximum difference between closures. |
| 606–617 | The caller tells the predicate whether Forward has already been confirmed. |
| 618 | Check whether squint Forward is usable and whether the closure pair passed. |
| 619 | Return false if either check failed. |
| 620 | Choose the established-hold rule when Forward is active or paused. |
| 621 | Require each lid to remain strictly above its own release threshold. Equality ends the hold. |
| 622 | For a new command, require both lids to reach or exceed their own activation thresholds. |

[The hold state machine][hold] also considers competing gestures.

| Lines | Decision |
| --- | --- |
| 894–913 | A bilateral closure latches the longer wink delay. Clear eyes or a sustained calibrated rest clears the latch. |
| 915–939 | Start a wink at activation. A candidate can continue above release while meeting the opposite-eye and direction checks. |
| 997–1016 | During turn verification, track the side that also showed tightening on both lids. Count only intervals between adjacent fresh readings at or above turn activation. |
| 1018–1054 | Check the resting face. If a complete eye pair breaks neutral before the mouth updates, restart the clock. Finishing the interval requires a fresh snapshot in the selected coverage mode. |
| 1056–1077 | Evaluate held intent, wink, squint and mouth candidates. A qualifying wink wins and disarms the next squint until the lids relax. |
| 1078–1085 | Otherwise select an armed squint, a continuing lip command, a new lip command or no action. |
| 1087–1113 | Continue a matching active command. On conflict, preserve eligible paused intent, stop the previous request and clear an abandoned candidate. |
| 1114–1139 | Explain why the current expression is paused or unresolved. A candidate label alone carries no authority to walk. |
| 1140–1146 | A fresh reversal of the eyes cancels the old timer and its lower release threshold even when the mouth lags. Start the new candidate on a fresh snapshot. |
| 1147–1156 | Track eye evidence separately from full-face confirmation. Apply the selected delay and preserve the longer post-blink wait. |
| 1157–1172 | In the optional study, wait through the longer of the wink and squint delays when both lids tighten. Require strong closure at confirmation and support for at least half the elapsed eye interval. A withheld turn requires a new neutral interval. |
| 1173–1184 | Publish progress while confirmation is pending. |
| 1185–1198 | Commit the action, restore a paused heading when appropriate and count the activation once. |
| 1200–1295 | Reuse the gaze motion engine. Rotate the reference for sidesteps, restore the body axes on output and distinguish preview from movement. |
| 1297–1313 | After eyes-only input, require a fresh full-face neutral interval before restoring mouth commands. |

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

The [turn conflict check][conflicts] tests both directions on every fresh
eye pair observed during capture, including blink transitions and packets
between the observations used to estimate amplitudes. It skips only the
intended turn in its own wink prompt. Saved profiles contain aggregate
statistics, so a fresh preview calibration is the way to check a suspected
blink conflict.

| Lines | How the thresholds are built |
| --- | --- |
| 19–73 | Specify the allowed profile fields, phase lengths, sample limits and signal margins. |
| 76–122 | Exclude invalid numbers and interpolate quantiles. Put wink release 25% of the way from relaxed high to deliberate low. |
| 125–195 | For each lid use the relaxed 95th percentile and deliberate 20th percentile. The ordinary gap must reach 0.06. A repeatable weaker lid can corroborate a strong opposite lid if its gap reaches 0.025 and covers the upper neutral spread while the opposite gap reaches 0.12. |
| 198–250 | Build counts and quantiles, validate each capture and allow short relaxed edges around an otherwise sustained hold. |
| 253–305 | Require a measured bilateral blink and reopening. Exclude brief blink peaks from amplitude fitting while keeping the original sequence for timing. |
| 308–343 | Compare each eye pair against both turn predicates. Report the first conflicting prompt and direction. |
| 346–428 | Fit closure and opposite-eye gates. The left wink starts at 60% of its measured gap and the right at 45%, subject to cross-eye limits. Check each on its labeled samples. |
| 474–516 | Require a squint separated from blinks and a stable proportion of paired lid readings. Fit a maximum closure and asymmetry. |
| 519–589 | Check all five prompts for unintended turns and verify the uninterrupted squint hold. Only independently qualified winks can be offered after a failed squint. |
| 592–685 | Validate the retained profile, then check the saved turns and refreshed hold against the three new prompts. |
| 688–753 | Ease a recognized legacy right-wink threshold only when the new marker can stay 0.02 above the recorded 95th percentile of right closure during squint and any carrying poses. |
| 756–771 | Collect `neutral_box` and `squint_box` from raw and fitted summaries, including prompts split between sources. A carrying squint alone can constrain a turn. A carrying rest alone cannot justify easing one. |
| 774–806 | Require adequate counts and ordered, finite quantiles for all four channels. Keep incomplete carrying pairs visible so automatic squint refitting can decline them. |
| 809–882 | For an older squint fit, use the highest relaxed and lowest deliberate lid readings across the measured ranges. Require blink separation. Neither activation nor release may increase. |
| 885–909 | Resolve the effective settings for the simulator and optional offline replay. Only the simulator may save a squint migration. The right-wink adjustment stays in memory. |
| 912–964 | Check completed neutral evidence against the saved markers. Honor explicit completion records. Without one, a full fit has five prompts and a squint refresh has three. Check each complete carrying block independently. |
| 967–987 | Flag a resting pose if both lid medians reach activation or one lid's fifth percentile exceeds release. The first can start Forward. The second can prevent rearming. |
| 990–1126 | Start, cancel or fail a bounded collection. Keep diagnostics and discard raw rows at termination. |
| 1128–1152 | Separate a valid repeat poll from invalid, stale or out-of-order input. Copy each fresh eye pair only once. |
| 1154–1184 | Check session and timing, mark interruptions and keep every fresh pair received inside the capture window. Fail if a prompt would exceed 2,048 pairs. |
| 1185–1215 | Require at least 24 fitting samples spanning 60% of the window. Pass the full evidence, squint receipt times, interruptions and configured delay into the final fit. |
| 1216–1225 | Limit the amplitude fit to 120 Hz for blinks and 30 Hz for other phases. Keep each fitting sample paired with its receipt time. |
| 1227–1258 | Report the current instruction, countdown, outcome and last interruption to the panel. |

For a numerical example, suppose a lid's relaxed high is 0.05 and deliberate
low is 0.55. The gap is 0.50. Its start marker is
`0.05 + max(0.04, 0.15 × 0.50) = 0.125`. Its release marker is
`0.05 + max(0.015, 0.06 × 0.50) = 0.080`. A value of 0.10 can sustain
a confirmed hold but cannot start one. That difference is intentional.

### The new timing check line by line

| Line in [`_check_squint_hold`][time-check] | Why it matters |
| --- | --- |
| 431–434 | Take the unfiltered sample pairs, receipt times, confirmation delay, thresholds and any tracking interruptions. Return a duration in seconds. |
| 435–436 | Reject a nonfinite or unsupported delay before computing an interval. |
| 437–440 | For offline fixtures without timestamps, assume a uniformly sampled four-second prompt. The guide supplies measured times. |
| 441–442 | Refuse a missing or nonfinite time for any row. |
| 443 | Begin with no run and no previous timestamp. |
| 444 | Initialize the longest qualifying interval to zero. |
| 445 | Process each row with its own time in capture order. |
| 446 | Look for a tracking interruption between this observation and the preceding one, even if their timestamps are close. |
| 447–448 | Restart after an interruption, a repeated or reversed timestamp or a gap above 0.25 s. |
| 449 | Retain the timestamp for the next gap check. |
| 450–452 | A failed lid or closure gate ends the run. Continue with the next sample. |
| 453–454 | The first qualifying pair starts a clock at zero elapsed time. |
| 455 | Retain the longest uninterrupted interval. |
| 456–459 | Reject a short interval with a small tolerance for floating-point rounding at equality. |
| 460 | Return the duration for the aggregate `squint_hold_s` field. |
| 463–471 | Check each lid against its own start marker and both closures against the fitted ceiling and difference. |

The timing check uses a conservative closure envelope. Runtime also tolerates
small offsets when both eyes are released. A successful fit shows at least one
qualifying captured interval. It cannot predict packet loss between samples or
a later shift in headset fit.

[The integration][profiles] validates the profile before enabling squint Forward.
Lines 214–279 check for a contradictory rest measurement before and after any
proposed refit. Lines 282–347 let a new pair of winks coexist with an enabled
saved squint only if they clear the measured squint and carrying closures.
Lines 349–440 install successful settings, flag later contradictions and
write a temporary file before replacing the saved profile.
The separate [recovery helper][recovery] can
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

The [offline suite][tests] includes [calibration tests][fit-tests] and
[integration tests][integration-tests] for the failure traces above. See the
[README](../README.md) for the latest test totals. The headless runs below
used the simulated G1, synthetic input, no payload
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

[fit-tests]: ../tools/tests/test_eye_calibration_controls.py
[integration-tests]: ../tools/tests/test_facial_integration_controls.py
[tests]: ../tools/run_humanoid_tests.py
[gaze-test]: ../tools/validate_gaze_walking.py
[face-test]: ../tools/validate_facial_walking.py
[launcher]: ../tools/launch_facial_walking.bat
[wrapper]: ../tools/launch_gaze_walking.bat
[dispatch]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L8602-L8640
[ray]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_gaze_tracker.py#L158-L210
[panel]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_controls_scene.py#L319-L425
[gaze-host]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L8432-L8508
[gaze]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_locomotion.py#L600-L752
[hybrid]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/hybrid_locomotion.py#L62-L139
[receiver]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/face_tracking_input.py
[integration]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L773-L940
[switch]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L690-L726
[face]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1315-L1408
[squint]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L595-L622
[hold]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L894-L1313
[fit]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py
[conflicts]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L308-L343
[time-check]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L431-L471
[profiles]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L214-L440
[recovery]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_profile_recovery.py
[hud]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_controls_scene.py#L494-L679
[stop]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/walking_stop.py#L202-L282
[smoothing]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L4194-L4297
[stop-config]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L274-L283
