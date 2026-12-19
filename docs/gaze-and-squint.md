# Why a squint can turn the G1 or leave it standing still

Check the panel title first. **PREVIEW ONLY** keeps the base anchored.
In **LIVE WALK** with FACE off, looking at a
movement button can start walking immediately. With FACE on, a squint requests
Forward even if the gaze ray disappears. The headset sends gaze direction and
facial expression through separate interfaces. Both can be affected by a change
in headset fit.

| What you see | First thing to check |
| --- | --- |
| A button registers but G1 neither walks nor turns | [Check the launch mode](#a-button-lights-up-but-the-robot-stays-still) before adjusting your eye profile. |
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

## A button lights up but the robot stays still

Run `python -B tools/check_gaze_session.py` from a second terminal for a
read-only check. It reports the launch mode, the current input owner, XR readiness
and the most recent selection. **START XR** means the session, display or viewport
is unavailable. **REQUESTED** describes a command. The [camera views and
movement traces](g1-motion.md) show how to check travel separately.

The [study launcher](../tools/launch_gesture_study.bat) always anchors the base.
In **PREVIEW ONLY**, a valid eye ray can select Forward or a turn and increase
`activation_count`. The [selection code](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_locomotion.py#L356-L394)
records `last_action` while the [published velocity](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_locomotion.py#L275-L289)
stays zero. Recalibrating the eyes cannot change the launch mode.

1. Save any work, exit Isaac and run this command from the repository root.
   Place `--move` first. The separate `--no-recording` option disables the
   behavioral CSV and recording camera.

   ```powershell
   .\tools\launch_facial_walking.bat --move --no-recording
   ```

2. Load the Humanoid example, press **Play** and start XR. Check for **LIVE WALK**
   on the gaze panel. Leave **FACE OFF** for the arrows. Turning FACE on gives
   control to facial gestures and hides the arrows.
3. Center both sticks and look at empty space between the buttons to rearm.
   Hold your gaze on **Forward** or a turn button. Look away to stop, then try
   the next direction.

If **LIVE WALK** still shows no motion, check `eye_valid`, `state` and `detail`
while holding the button. A ray drawn in the scene can outlast a valid tracking
sample. An obstacle between the eye and a button can also block selection.
The [host input checks][gaze-host] run before a command reaches the base.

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
| [Switch from Forward or a left turn to a right wink](../tools/tests/test_facial_locomotion_controls.py#L2252-L2279) before the mouth updates. | The controller could publish zero velocity but lose the immediate stop signal, allowing residual movement to decay slowly. | Preserve the stop signal on the first conflicting eye pair. The new turn still needs its full confirmation. |
| [Interrupt every fifth wink sample](../tools/tests/test_eye_calibration_controls.py#L267-L322) at 20 Hz. | 80% of rows could qualify even though each stretch lasted only 150 ms. | Require each wink to last through its own confirmation delay before accepting a full fit or either fallback turn. |
| [Tighten both lids for eight samples](../tools/tests/test_eye_calibration_controls.py#L324-L402) at 20 Hz during a blink or before a wink. | A fit could accept the intended gestures while the same recording also supported Forward. | Reject the fit at a 350 ms delay. The same 350 ms stretch falls short of a 500 ms delay. |
| [Repeat that blink while a new squint fit fails](../tools/tests/test_eye_calibration_controls.py#L404-L421). | New turns could be combined with saved Forward settings that admit an unintended command. | Check the proposed combination against the fresh prompts before offering fallback winks. |
| [Reverse gaze or FACE direction](../tools/tests/test_command_reversal_controls.py#L33-L110) with a tiny residual command. | The fast release rate could also drive acceleration in the new direction for a whole tick. | [Split the tick at zero](humanoid-system-walkthrough.md#what-happens-on-a-reversal) and use the owner's start rate for the remaining time. |
| Start from the [five-phase fixture][fit-tests]. During the squint set left closure to 0.02 and right closure to 0.28 once, then 0.24. | The fit accepted one wink-like row among 80. The first row crossed the 0.2525 right-wink threshold. Later rows stayed above the 0.1625 release threshold and could complete a **right turn**. | A wink onset anywhere in the captured squint rejects that fit. This conservative choice can require a retry after an isolated bad sample. |
| Drop the right lid tightener to 0.05 every sixth row at 20 Hz. | 67 of 80 pairs qualified, yet no uninterrupted run lasted longer than 0.20 s. The fit passed and the controller never started Forward. | Both full and refresh fits check uninterrupted elapsed time on the original samples. |
| Let a new wink calibration succeed while the new squint fails. The new right wink overlaps the previous squint. | Combining sessions could make a formerly working squint command a turn. | Keep the previous active profile if either new turn could overlap its recorded squint range or the summary lacks evidence. Report WINKS READY only after installation. |
| Keep just one lid above its release marker throughout the completed relaxed phase. | Ending Forward needed only one released lid, but rearming required both. FACE could stay stuck waiting for neutral. | Disable squint Forward on the contradictory baseline. The operator can re-enable FACE and use winks while waiting to refit. |
| [Carry a box at rest](../tools/tests/test_facial_integration_controls.py#L1253-L1285) with lid tightening of 0.17 and 0.15. Only the raw summary records this pose. | Easing an old fit from the five ordinary prompts alone lowered the two Forward markers to 0.1475 and 0.125. | The synthetic carrying measurements keep the markers at 0.2495 and 0.21. If existing markers already conflict with measured rest, startup disables squint Forward and preserves the file. |
| [Carry a box with right closure of 0.28](../tools/tests/test_facial_integration_controls.py#L1436-L1475) while the left eye remains open. | Easing an old right wink from 0.32 to 0.2525 turned the resting pose into a right turn. | The higher carrying rest keeps the marker at 0.30 in this example. A separate wink fit must also clear both recorded closures. |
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
| 8637–8643 | Accept the simulation time step `dt` and describe the separation between locomotion and manipulation. |
| 8644 | Check whether the controller command buffer exists. |
| 8645 | Exit during initialization if the buffer is absent. |
| 8647–8648 | Start this tick with the keyboard brake state. Other input paths can set the brake again. |
| 8649 | Enter the shared gaze, FACE and optional stick path. |
| 8650 | Update the head-motion record without using a head bob to request a step. |
| 8651 | Start the fault boundary around input selection. |
| 8652–8654 | Take a reference to the eye tracker for this tick. |
| 8655 | Read one tracked control ray. Missing tracking produces `None`. |
| 8656 | Publish validity immediately, including ticks that end during FACE or calibration. |
| 8657 | Pass that exact ray to the facial integration. Its Boolean return tells the host whether this tick is already handled. |
| 8658 | End selection if FACE, calibration or a handoff owns the tick. |
| 8659 | Check whether joystick override is configured. |
| 8660 | Let the hybrid selector decide between gaze, sticks and a stopped handoff. |
| 8661–8662 | Otherwise pass the same ray directly to the gaze controller. |
| 8663–8665 | Capture any input exception as a health fault and log the failing operation. |
| 8666–8667 | Reset the gesture inputs and mark active calibration as interrupted. |
| 8668–8669 | Record a second failure if the reset itself throws. |
| 8670 | Pause the faulted articulation. |
| 8671 | End the gaze path before any other locomotion profile can run. |
| 8672–8675 | In the separate joystick profile, update the head-motion record and read sticks directly. |

### 2. Follow the gaze path

| File and lines | Decision |
| --- | --- |
| [`eye_gaze_tracker.py` 158–201][ray] | Require active XR, display and viewport. Iterate unified eye poses with `tracked_only=True`. The head-forward ray used for visualization cannot select a movement button. The XR descriptor gives no capture timestamp. |
| [`gaze_controls_scene.py` 320–425][panel] | Position the panels relative to the displayed camera, transform the ray to panel coordinates and test the button bounds. |
| [`humanoid_example.py` 8452–8472][gaze-host] | Repeat a candidate hit with the nearest non-robot collider as a distance limit. A blocked hit becomes `occluded`. It cannot count as a deliberate look away. |
| [`humanoid_example.py` 8473–8543][gaze-host] | Measure base pose and speed, check readiness, and update selection. Only the owning input writes the command. Ordinary release can be smoothed. Loss of tracked eyes clears the hold command immediately. |
| [`gaze_locomotion.py` 634–688][gaze] | Check clocks, pose, readiness and interruption. Stop a held action on loss or release. A different valid button can replace it immediately. |
| [`gaze_locomotion.py` 689–762][gaze] | Clear incomplete dwell after a gap or invalid input. A valid outside sample rearms selection. Zero dwell activates immediately. Positive dwell waits for the same target over time. |
| [`hybrid_locomotion.py` 62–139][hybrid] | A tracked, armed stick can claim the body. Conflicting metadata stops it. Ending that claim inserts a stopped handoff and requires a fresh gaze selection. |

[The command filter][smoothing] handles ordinary gaze and FACE reversals after
selection. On a sign change it brakes to zero and applies the owner's start
rate to any time left in the tick. The [filter walkthrough](humanoid-system-walkthrough.md#what-happens-on-a-reversal)
separates this command from measured travel.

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
| 834–847 | Read the monotonic clock, poll once, consider the eyes-only fallback and check XR readiness. |
| 848–856 | Only FACE OFF can start calibration. Require an unobstructed button hit. |
| 857–867 | During calibration, handle gaze cancellation or take the next fresh eye sample. Check the completed resting baseline. |
| 868–874 | Clear all three movement buffers, brake and reset the FACE toggle. |
| 875–883 | Install a successful fit or consider the independently qualified wink pair. Update the panel and finish the tick. |
| 884–901 | A completed calibration-button dwell starts the five prompts. The internal `forward` token is a selection event in a preview-only button timer. |
| 902–928 | Apply the same visibility rule to the FACE toggle. A completed dwell changes mode and consumes the tick. |
| 929–934 | FACE OFF updates the diagnostic panel and returns control to gaze or sticks. |
| 936–950 | A deliberate tracked stick deflection disables FACE. [The switch][switch] resets previous selections and command buffers while retaining physical supervision. |
| 952–973 | In movement mode read measured pose and speeds. Pass the face sample, wall time, physics interval and brake state to the recognizer. |
| 974–994 | Copy the selected velocity to the host. Lines 978–979 clear the filtered command on immediate stop or preview. Update the HUD and pause on a controller fault. |

### 4. Decide whether a squint is Forward

In [`facial_locomotion.py`][face], lines 1354–1439 check receipt age, readiness,
sample counters and changes between full-face and eye-only coverage. Lines 1440–1446
update the blink latch once per fresh eye packet, even if the mouth updates later.
Lines 1040–1076 in `_update_hold` require a fresh neutral interval before the
first command. Polling one unchanged packet repeatedly cannot earn confirmation.

| Line in [the squint test][squint] | Meaning |
| --- | --- |
| 597 | Read left and right **closure**. These are distinct from lid tightening. |
| 600–604 | Reject a closure above the configured ceiling, even when both tightening bars are high. |
| 605–606 | Accept two released eyes with small natural offsets. Otherwise check the maximum difference between closures. |
| 608–619 | The caller tells the predicate whether Forward has already been confirmed. |
| 620 | Check whether squint Forward is usable and whether the closure pair passed. |
| 621 | Return false if either check failed. |
| 622 | Choose the established-hold rule when Forward is active or paused. |
| 623 | Require each lid to remain strictly above its own release threshold. Equality ends the hold. |
| 624 | For a new command, require both lids to reach or exceed their own activation thresholds. |

[The hold state machine][hold] also considers competing gestures.

| Lines | Decision |
| --- | --- |
| 916–935 | A bilateral closure latches the longer wink delay. Clear eyes or a sustained calibrated rest clears the latch. |
| 937–961 | Start a wink at activation. A candidate can continue above release while meeting the opposite-eye and direction checks. |
| 1019–1038 | During turn verification, track the side that also showed tightening on both lids. Count only intervals between adjacent fresh readings at or above turn activation. |
| 1040–1076 | Check the resting face. If a complete eye pair breaks neutral before the mouth updates, restart the clock. Finishing the interval requires a fresh snapshot in the selected coverage mode. |
| 1078–1099 | Evaluate held intent, wink, squint and mouth candidates. A qualifying wink wins and disarms the next squint until the lids relax. |
| 1100–1107 | Otherwise select an armed squint, a continuing lip command, a new lip command or no action. |
| 1109–1135 | Continue a matching active command. On conflict, preserve eligible paused intent, stop the previous request and clear an abandoned candidate. |
| 1136–1161 | Explain why the current expression is paused or unresolved. A candidate label alone carries no authority to walk. |
| 1162–1179 | A fresh reversal of the eyes cancels the old timer and its lower release threshold even when the mouth lags. Start the new candidate on a fresh snapshot. |
| 1180–1190 | Track fresh eye evidence separately. A change during an active hold carries `stop_immediately` into the waiting state even if the mouth packet is late. A complete face may later start a new candidate using the time of its own latest matching eye pair. |
| 1191–1195 | Compute elapsed time and apply the longer post-blink wait when required. |
| 1196–1211 | In the optional study, wait through the longer of the wink and squint delays when both lids tighten. Require strong closure at confirmation and support for at least half the elapsed eye interval. A withheld turn requires a new neutral interval. |
| 1212–1223 | Publish progress while confirmation is pending. |
| 1224–1237 | Commit the action, restore a paused heading when appropriate and count the activation once. |
| 1240–1334 | Reuse the gaze motion engine. Rotate the reference for sidesteps, restore the body axes on output and distinguish preview from movement. |
| 1336–1352 | After eyes-only input, require a fresh full-face neutral interval before restoring mouth commands. |

**Example with the launcher's starter settings.** After arming, suppose closure
is 0.12 and 0.04, and lid tightening is 0.32 and 0.31. Both lids exceed 0.30.
At 20 Hz, eight successive qualifying observations span 0.35 s because the
first one starts the clock. Once confirmed, 0.22 and 0.23 can sustain Forward.
A drop to 0.15 on either side releases it. At the default scale of three the
facial Forward request is 0.60 m/s. Gaze Forward requests 1.80 m/s. These are
different configured commands. Compare measured travel separately.

The [packet timing experiment](split-timing.md) follows these decisions through
the actual OSC decoder. The [delivery eye check](carry-eye-study.md) pairs the
same published actions with fresh eye counts and hand evidence at each physics tick.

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
| 20–75 | Specify the allowed profile fields, phase lengths, sample limits and signal margins. |
| 78–124 | Exclude invalid numbers and interpolate quantiles. Put wink release 25% of the way from relaxed high to deliberate low. |
| 127–197 | For each lid use the relaxed 95th percentile and deliberate 20th percentile. The ordinary gap must reach 0.06. A repeatable weaker lid can corroborate a strong opposite lid if its gap reaches 0.025 and covers the upper neutral spread while the opposite gap reaches 0.12. |
| 200–252 | Build counts and quantiles, validate each capture and allow short relaxed edges around an otherwise sustained hold. |
| 255–307 | Require a measured bilateral blink and reopening. Exclude brief blink peaks from amplitude fitting while keeping the original sequence for timing. |
| 310–354 | Compare each eye pair against both turn predicates. Report the first conflicting prompt and direction. |
| 357–439 | Fit the wink markers and check the fraction of matching samples. The left wink starts at 60% of its measured gap and the right at 45%, subject to cross-eye limits. |
| 442–647 | Check uninterrupted wink and squint holds. Look for an unintended Forward during rest, blinks or either wink. [Follow these checks below](#the-timing-checks-line-by-line). |
| 650–692 | Require a squint separated from blinks and a stable proportion of paired lid readings. Fit a maximum closure and asymmetry. |
| 695–791 | Check all five prompts. Combine timing and amplitude tests, qualify any fallback winks and report the accepted settings and summary. |
| 794–894 | Validate the retained profile, then check the saved turns and refreshed Forward against the three new prompts. |
| 897–962 | Ease a recognized legacy right-wink threshold only when the new marker can stay 0.02 above the recorded 95th percentile of right closure during squint and any carrying poses. |
| 965–980 | Collect `neutral_box` and `squint_box` from raw and fitted summaries, including prompts split between sources. A carrying squint alone can constrain a turn. A carrying rest alone cannot justify easing one. |
| 983–1015 | Require adequate counts and ordered, finite quantiles for all four channels. Keep incomplete carrying pairs visible so automatic squint refitting can decline them. |
| 1018–1091 | For an older squint fit, use the highest relaxed and lowest deliberate lid readings across the measured ranges. Require blink separation. Neither activation nor release may increase. |
| 1094–1118 | Resolve the effective settings for the simulator and optional offline replay. Only the simulator may save a squint migration. The right-wink adjustment stays in memory. |
| 1121–1173 | Check completed neutral evidence against the saved markers. Honor explicit completion records. Without one, a full fit has five prompts and a squint refresh has three. Check each complete carrying block independently. |
| 1176–1196 | Flag a resting pose if both lid medians reach activation or one lid's fifth percentile exceeds release. The first can start Forward. The second can prevent rearming. |
| 1199–1363 | Start, cancel or fail a bounded collection. Keep diagnostics and discard raw rows at termination. |
| 1365–1389 | Separate a valid repeat poll from invalid, stale or out-of-order input. Copy each fresh eye pair only once. |
| 1391–1420 | Check session and timing, mark interruptions and keep every fresh pair received inside the capture window. Fail if a prompt would exceed 2,048 pairs. |
| 1421–1457 | Require at least 24 fitting samples spanning 60% of the window. Pass the full evidence, receipt times for all prompts, interruptions and configured delays into the final fit. |
| 1458–1465 | Limit the amplitude fit to 120 Hz for blinks and 30 Hz for other phases. Keep each fitting sample paired with its receipt time. |
| 1467–1498 | Report the current instruction, countdown, outcome and last interruption to the panel. |

For a numerical example, suppose a lid's relaxed high is 0.05 and deliberate
low is 0.55. The gap is 0.50. Its start marker is
`0.05 + max(0.04, 0.15 × 0.50) = 0.125`. Its release marker is
`0.05 + max(0.015, 0.06 × 0.50) = 0.080`. A value of 0.10 can sustain
a confirmed hold but cannot start one. That difference is intentional.

### The timing checks line by line

The [live settings][live-timing] supply the neutral interval and four confirmation delays. The launcher uses 180 ms
for a left wink, 250 ms for a right wink, 500 ms after a blink and 350 ms
for a squint unless overridden. The neutral interval defaults to 250 ms.
A full run needs a qualifying interval on
**each** side. A successful fit records the longest confirmed hold per side in
`wink_hold_s` and the longest qualifying squint in `squint_hold_s`.

| Lines in [the timing checks][time-check] | Why they matter |
| --- | --- |
| 442–450 | Match one finite receipt time to each row. Offline fixtures without times assume uniform sampling over the prompt length. |
| 451–456 | Mark a restart after interrupted tracking, a duplicate or reversed timestamp or a gap over 250 ms. |
| 459–470 | Accept small offsets from open eyes only within the release markers and the closure ceiling. |
| 473–496 | Validate the neutral, left, right and post-blink delays and start with no pending or confirmed turn. |
| 497–508 | Clear timing history at an interruption. A bilateral closure sets the longer wait. Clearly open eyes clear it. |
| 509–520 | With a squint profile, a full neutral interval with both lids relaxed and both eyes released also clears the longer wait. |
| 521–534 | Start at the activation marker. A pending or held wink may continue above release. Only a continuing confirmed turn gets the wider allowance for the other eye. |
| 535–545 | Restart the timer on loss or change of side. Compare elapsed time to the applicable delay, including equality at the deadline. |
| 548–562 | Require both intended winks to confirm before offering either as a fallback. |
| 565–586 | Restart the squint timer at each interruption or failed pair. Compare the longest interval with the selected delay. |
| 589–597 | Require both lids at activation, closures under the ceiling and the difference within the fitted limit. |
| 600–608 | When checking for unwanted Forward, include the open-eye exception that FACE allows for unequal sensor offsets. |
| 611–631 | Start each available non-squint prompt armed. Reset the Forward timer at a break in tracking. |
| 632–638 | Give a wink priority. Require both lids to release before another Forward attempt. |
| 639–647 | Reject the fit if a continuous run can confirm Forward. A brief tightening alone is insufficient. |

The positive squint test deliberately uses a stricter closure range than
the test for accidental Forward. Neither check can observe packets lost before
capture or predict a later shift in headset fit. The three-prompt refresh
has no new wink holds to measure.

[The integration][profiles] checks the saved baseline before and after any
refit at lines 225–290. At [calibration start][fit-start], it supplies the
retained settings only if Forward is still eligible. If the new squint fails,
[lines 762–774][fallback-fit] test the proposed winks with those retained
Forward settings against the new recordings. A conflict blocks the fallback.
Integration lines 293–362 also require the new turns to clear the saved
squint and carrying measurements when keeping Forward. Without a usable
prior fit, a qualified wink pair can operate with Forward disabled.
The saved `wink_fit.wink_hold_s` records its timing separately.
Lines 364–455 install successful settings, flag later contradictions and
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
[dispatch]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L8637-L8675
[ray]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_gaze_tracker.py#L158-L210
[panel]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_controls_scene.py#L320-L425
[gaze-host]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L8452-L8543
[gaze]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_locomotion.py#L604-L762
[hybrid]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/hybrid_locomotion.py#L62-L139
[receiver]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/face_tracking_input.py
[integration]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L825-L994
[switch]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L740-L778
[face]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L1354-L1446
[squint]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L597-L624
[hold]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py#L916-L1352
[fit]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py
[conflicts]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L310-L354
[time-check]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L442-L647
[live-timing]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L173-L181
[fit-start]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L457-L502
[fallback-fit]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py#L762-L774
[profiles]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py#L225-L455
[recovery]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_profile_recovery.py
[hud]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_controls_scene.py#L500-L685
[stop]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/walking_stop.py#L198-L335
[smoothing]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L4197-L4310
[stop-config]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L274-L283
