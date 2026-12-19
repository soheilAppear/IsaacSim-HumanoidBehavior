# Humanoid VR Control — Unitree G1

This fork of [NVIDIA Isaac Sim](https://github.com/isaac-sim/IsaacSim) provides stationary
VR manipulation with a Unitree G1, Inspire five-finger hands, Quest Pro eye tracking,
and timestamped behavioral recordings.

This is the operator guide: installation, launch profiles, controls, recording files,
and troubleshooting. The [developer guide](docs/humanoid-control.md) explains the
implementation and test entry points; the [validation record](docs/validation/isaac-sim-6.1.md)
preserves dated results and their limitations. The custom application runs inside the
modified policy-examples extension, using the installed Isaac Sim runtime.

**Current default:** the pelvis is fixed to the world. Arms and fingers remain articulated.
The stabilized robot view uses the G1's optical-sensor height, smooths robot travel
and heading, and removes torso roll/pitch and gait bob. Turning or tilting the headset
rotates the view and its eye offset around the measured neck in the stabilized robot
frame. Walking, leaning, and crouching in the room do not translate it. The cosmetic
head transform still turns; physical neck joints and collision shapes remain unchanged.
Optical hands control individual fingers and thumb opposition; Touch controllers
use grip for arm movement and the index trigger for whole-hand closure. The default
grasp mode is now experimental physical contact, without a hand-to-object fixed joint.
Gaze retains the working implementation.

The current [walking profile](#controller-walking-and-optical-manipulation) uses
the left controller stick for forward/backward and sideways movement, and the
right stick for turning. Controller grips move the arms and index triggers close
the fingers; optical tracking takes over when valid bare-hand input returns.
Controller face buttons and stick clicks remain unused in this profile. NVIDIA decoupled policies
control the legs and waist. Twelve handle-free shelf cartons join the six table
objects and four floor cartons. Blue pointing navigation remains implemented but
disabled. Earlier pointing and physical-walking results are historical evidence,
not acceptance of the new controller layout, shelf pickups or bimanual transport.
Eye tracking and its red ray remain unchanged.

The separate [gaze-button profile](#gaze-buttons-with-both-hands-free) keeps both
optical hands free. Its default preview anchors the base; a fresh `--move` launch
enables physical walking/turning immediately on a tracked button hit, continuing while
the same button remains fixated and stopping when the operator looks away.

The experimental [facial-expression profile](#facial-expression-locomotion) builds on
that EEG-branch setup. Quest Pro squint, wink, and mouth signals select body movement while
both hands remain available. Hold a deliberate expression to move and relax to stop.
An in-headset **FACE ON/OFF** control selects facial or existing gaze locomotion.
It starts with facial control off and anchored preview enabled.

The following September 2026 observations describe specific historical tests and
operator reports. They do not establish acceptance of every subsequent revision.

**An open hand should be tracked immediately when valid optical data arrives.** A fist is
not an activation requirement or a guarantee of pickup. On 12 September the user confirmed
that starting SteamVR independently restored eye and bare-hand tracking. The subsequent
working recording contains continuous optical-hand and eye-tracker samples over its last
recorded minute. The user subsequently accepted the palm/arm response changes.
The table-contact repair uses finite compliant finger couplings, limits inward arm
commands against external obstacles, and holds the arm pose on input loss or grip
release. Right-open, right-curled, and left-open fixed-pose contact/withdrawal tests
passed in the same scene, including the corrected handoff. Later finger close/open
motion against the table exposed another instability. A small artificial joint-inertia
floor now stabilizes that reproduced case: all 20 close/open cycles passed, followed
by clean withdrawal, with no joint-health fault or base movement. The guard stays enabled.
A separate path reconstructed from recorded robot motion also passed; this was not
an exact replay of the original optical hand landmarks.

The current table contains six objects: the **6 cm cube** and **6 cm diameter,
10 cm cylinder**, plus a green sphere, purple tall thin cylinder, yellow flat block,
and red cone. See [Scene and pickup behavior](#scene-and-pickup-behavior) for dimensions
and masses. The four new shapes have no validated pickup results. Earlier pickup
results used a 4 cm cube and 4 cm diameter, 8 cm cylinder; those remain historical.
The enlarged cylinder has now passed lift, hold, and release with an explicit higher
approach. Both the high and lower enlarged-cube pinches failed to produce opposing
support; the robot stayed stable during these failures. Cube pickup remains unresolved.

**Cube pickup remains unreliable.** The revised thumb pose passed one retry but
slipped again in the final fresh-scene test. The cylinder passed, but the combined
pickup check failed.
These earlier smaller-object results show remaining contact-path/pose sensitivity.
See [the validation record](docs/validation/isaac-sim-6.1.md) for the passing and
failing configurations. Live headset handling remains an operator check.

[Screenshots and videos](#screenshots-and-videos) ·
[Installation](#installation) · [Running](#running) · [Controls](#controls) ·
[Validation](#validation) · [Recordings](#behavioral-data-collection) ·
[Quest Pro gaze](#quest-pro-eye-tracking-optional) · [Troubleshooting](#troubleshooting)

For implementation details, coordinate frames, lifecycle behavior, and test coverage, see
[the developer guide](docs/humanoid-control.md).

## Screenshots and videos

### Recording gaze and facial locomotion

A short showcase can demonstrate the intended use while keeping the active input
visible to the viewer. Use the facial launcher's `--move` mode for physical walking.
The following clips exercise complementary parts of the same scene.

| Clip | Action to capture | Feedback to keep visible |
| --- | --- | --- |
| Gaze locomotion | With FACE OFF, look at Forward, look away to stop, then select a turn | Direction buttons and movement status |
| Facial locomotion | With FACE ON, use a gentle squint, each wink, and relaxation | Eye bars, recognized expression, and movement status |
| Box handling during locomotion | Pick up a box with optical hands, move and turn while holding it, then place it | Robot hands, box, and active control mode |

An uninterrupted pickup-to-placement attempt shows simultaneous manipulation and
locomotion. A brief view of the calibration prompts can explain personalized eye
thresholds. Caption the active input mode and playback speed, and identify cuts
when editing a reel. Keep the original capture for timing comparisons.

When publishing, identify the recorded code revision and any local modifications,
the headset and runtime, and the selected grasp mode. Describe the observed trial
and its outcome. The feature and validation sections record the implementation
and the broader checks still pending.

### 20 September — webcam and robot demonstration

The [current README gallery](README.md#20-september--robot-and-operator-views) uses
selected excerpts from the operator's **20 September 2026** OBS recording,
`2026-09-20 19-40-28.mp4`. The source is **2048×864 at 60 fps**, with a total duration
of **743.667 seconds**. The original recording is not included in the repository.
The [43.5-second highlights reel](docs/readme/g1-quest-webcam-highlights.mp4?raw=true)
joins the four excerpts in the table's order. Each excerpt preserves **1× wall-clock
playback**; the cuts do not depict one continuous carry-and-place task.

All listed files are under `docs/readme/`. Each clip has a matching PNG poster basename.
Times are offsets into the original recording, not simulation timestamps; clip end
times are exclusive.

| Clip | Source start → end | Duration | Poster source time |
|---|---|---:|---:|
| [`g1-carton-lift-webcam.mp4`](docs/readme/g1-carton-lift-webcam.mp4?raw=true) | 141.0 → 150.0 s (02:21 → 02:30) | 9 s | 147 s |
| [`g1-hand-tracking-webcam.mp4`](docs/readme/g1-hand-tracking-webcam.mp4?raw=true) | 60.0 → 72.0 s (01:00 → 01:12) | 12 s | 68 s |
| [`g1-factory-walking-webcam.mp4`](docs/readme/g1-factory-walking-webcam.mp4?raw=true) | 440.0 → 449.5 s (07:20 → 07:29.5) | 9.5 s | 445 s |
| [`g1-small-object-webcam.mp4`](docs/readme/g1-small-object-webcam.mp4?raw=true) | 679.0 → 692.0 s (11:19 → 11:32) | 13 s | 686 s |

Videos use **1600×900, silent H.264, 30 fps**. The composed layout takes the recorded
right VR-eye crop at **x=734, y=68, width=464, height=454** and webcam crop at
**x=1468, y=118, width=512, height=384**. Both views are scaled with their aspect ratios
preserved and placed beside captions; the PNG posters use the same layout. These are
cropped and composed views of recorded frames, not unmodified full-screen screenshots.
No source audio, generated imagery or interpolated motion frames are included.
The export changes neither the robot, camera controls nor gaze implementation.

The timing recipe for each clip is `duration = end - start` and
`output_time = source_time - start`. In FFmpeg terms, trim to the source interval,
reset timestamps with `setpts=PTS-STARTPTS`, select recorded frames at `fps=30`, crop
the two views, scale with aspect ratio preserved and composite the captions. There is
no speed multiplier. The reel concatenates clips at offsets **0, 9, 21 and 30.5 s**,
ending at **43.5 s**. `g1-quest-webcam-preview.gif` selects source **144–149 s**
(carton-clip offsets **3–8 s**), resized to **640×360 at 8 fps** for a five-second,
40-frame loop.

The clips show selected visible actions, not a measured success rate or a complete
successful placement. Webcam hand landmarks are visible, but footage alone does not
identify which input source drove the robot at every moment or establish tracking
accuracy, grip pressure or autonomous operation. The longer recording contains other
attempts; these excerpts should not be presented as an uninterrupted pickup/carry/place
run. Implementation and validation limits remain in the
[validation record](docs/validation/isaac-sim-6.1.md).

### 7 September — historical assisted grasping

![Both G1 Inspire hands with cyan and orange hand-target markers](docs/readme/g1-inspire-hands.png)

Both Inspire hands in the historical robot-camera recording. The colored spheres
are debug target markers; the current version hides them by default so the fingers
remain visible. This still does not demonstrate independent finger motion.

| Recorded action | Video | Preview |
|---|---|---|
| Bottle pickup, lift, hand transfer, and release | [Silent MP4, 4.1 s](docs/readme/g1-bottle-pickup.mp4?raw=true) | [Animated GIF](docs/readme/g1-bottle-preview.gif) |
| Package pickup, lift, and release | [Silent MP4, 3.1 s](docs/readme/g1-package-pickup.mp4?raw=true) | [Animated GIF](docs/readme/g1-package-preview.gif) |

The [historical README gallery](README.md#7-september--historical-assisted-grasping)
preserves both animated previews and the bottle/package screenshots. These older assets come from local recording
`session_2026-09-07_02-40-23`, captured on **7 September 2026**. Its metadata identifies
Isaac Sim 6.0.0, G1, Inspire hands, stationary locomotion, a world-fixed base, and
`distance_gated_fixed_joint` grasp assistance. Raw session data is not included here.

| Published asset | Original `eye_camera` frames | Simulation time |
|---|---|---|
| `g1-bottle-pickup.mp4` / `g1-bottle-preview.gif` | 150–190 inclusive | 15.2–19.2 s |
| `g1-package-pickup.mp4` / `g1-package-preview.gif` | 265–295 inclusive | 26.7–29.7 s |
| `g1-bottle-lift.png` | 180 | 18.2 s |
| `g1-package-lift.png` | 280 | 28.2 s |
| `g1-inspire-hands.png` | 292 | 29.4 s |

Screenshots are unmodified PNG frames. Videos preserve the native **256×256** frame
size, use silent H.264 with browser-compatible pixel format, and play at **10 fps in
simulation time**. The final frame is displayed for another 0.1 s, giving durations
of 4.1 s and 3.1 s. The original first-to-last wall-clock spans were approximately
17.46 s and 13.79 s; these clips are not real-time performance measurements.

The session metadata does not distinguish operator input from injected replay input.
These clips demonstrate visible manipulation, not verified Quest tracking accuracy,
per-finger independence, or camera invariance. Refer to [Validation](#validation) for
measured results and outstanding hardware checks. Existing gaze markers and highlights
are preserved in the source images; exporting this media does not change gaze code or
settings. The July H1 clip in the README remains labeled as historical footage.

To export the same excerpts from a local copy of this recording, install FFmpeg and
run from the repository root. Set `$sessionDir` to the folder containing `metadata.json`:

```powershell
$sessionDir = "C:/path/to/raw_sessions/session_2026-09-07_02-40-23"
$frames = Join-Path $sessionDir "frames/eye_camera/frame_%06d.png"
ffmpeg -y -framerate 10 -start_number 150 -i $frames -frames:v 41 -an -c:v libx264 -crf 18 -preset slow -pix_fmt yuv420p -movflags +faststart docs/readme/g1-bottle-pickup.mp4
ffmpeg -y -framerate 10 -start_number 265 -i $frames -frames:v 31 -an -c:v libx264 -crf 18 -preset slow -pix_fmt yuv420p -movflags +faststart docs/readme/g1-package-pickup.mp4

foreach ($clip in "bottle", "package") {
    ffmpeg -y -i "docs/readme/g1-$clip-pickup.mp4" -filter_complex '[0:v]split[a][b];[a]palettegen[p];[b][p]paletteuse=dither=sierra2_4a' -loop 0 "docs/readme/g1-$clip-preview.gif"
}
```

For other sessions, check `frame_timestamps.csv` before choosing a playback rate;
missing frames or changed recording settings can invalidate a fixed 10 fps export.
PNGs and MP4s use this repository's Git LFS rules, so contributors need `git lfs pull`.
The small GIF previews are stored directly in Git and linked to the MP4 files for
GitHub readers.

## Installation

### Prerequisites

- Isaac Sim Standalone **6.1.0** and a compatible NVIDIA GPU/driver. The Windows launcher
  now defaults to 6.1. The recorded 7 September live validation used 6.0.0; see the
  [11 September 6.1 results](docs/validation/isaac-sim-6.1.md) for current software
  checks and the later tracking recovery. Linux launch syntax is included below but has
  not been validated for this project's Quest setup.
- Isaac Sim's bundled Python 3.12 for the offline test runner and standalone simulation.
  The TCP utility commands use ordinary host Python.
- For VR, a working OpenXR headset connection. Keep an already-working gaze runtime and
  streaming configuration; the [verified Quest Pro setup](#quest-pro-eye-tracking-optional)
  uses SteamVR and Steam Link.
- Access to the NVIDIA robot, warehouse, and YCB assets used by the example.

Load the **complete** `isaacsim.robot.policy.examples` extension from this checkout.
Copying only `humanoid_example.py` omits the robot wrapper, helpers, registration, and
startup settings. Isaac Sim 6.1 bundles a newer policy-extension API, so merging individual
project files into that installed package can also cause import errors.

### Windows launcher

The repository launcher loads this extension directly with `--ext-path` and selects
its version, `isaacsim.robot.policy.examples-5.2.11`. The standalone installation's
bundled files remain intact; no copy or junction is needed.

The launcher also sets `--/metricsAssembler/changeListenerEnabled=false` after a
native Clear/Load crash entered NVIDIA's stage-edit listener. Initial asset
conversion stays enabled; in-place asset variant/reference changes require a
fresh load. A fresh load and subsequent Clear/Load passed with the workaround,
followed by successful XR startup. This validates that reproduced reload path.

The Windows VR launchers select **Direct3D12** with `--/app/vulkan=false` for this
process, overriding the installed app's Vulkan default without changing installed
files or global settings. This local workaround passed two native XR off/on cycles
that crashed under Vulkan, plus camera-pose and backward/settle checks. Restart Isaac
through the launcher to apply it. For a deliberate Vulkan diagnostic only, append
`--/app/vulkan=true`; forwarded arguments take precedence. Renderer performance and
live hand/eye tracking quality were not established by those checks.

Its default installation directory is:

```text
C:\Users\Soheil\Downloads\isaac-sim-standalone-6.1.0-windows-x86_64
```

For another installation, set an environment override before launching from the
repository root. It applies to this PowerShell session and does not edit the launcher:

```powershell
$env:ISAAC_DIR = "C:\path\to\isaac-sim-standalone-6.1.0-windows-x86_64"
.\tools\launch_isaac_vr.bat
```

Restart Isaac Sim after Python changes; rebuilding the scene alone does not reload
imported modules. Save any stage changes and close the previous session first.

### Manual extension selection

For manual launch, use the extension's exact directory and version. From the Isaac Sim
installation directory, this desktop example loads the same custom package:

```powershell
.\isaac-sim.bat `
  --ext-path "C:/path/to/IsaacSim-HumanoidBehavior/source/extensions/isaacsim.robot.policy.examples" `
  --enable isaacsim.robot.policy.examples-5.2.11
```

Linux desktop syntax:

```bash
./isaac-sim.sh \
  --ext-path /path/to/IsaacSim-HumanoidBehavior/source/extensions/isaacsim.robot.policy.examples \
  --enable isaacsim.robot.policy.examples-5.2.11
```

Adding the entire source extension search folder without selecting a version can choose
the newer bundled policy extension. Confirm that the Humanoid panel says **Unitree G1**.
The VR commands below add the Python server and the hand-tracking startup request.

## Running

### Full stationary example

Run [`tools/launch_isaac_vr.bat`](tools/launch_isaac_vr.bat) from the repository root.
It defaults to the extracted 6.1 installation above; use the `ISAAC_DIR` environment
override only if your installation is elsewhere:

```powershell
.\tools\launch_isaac_vr.bat
```

Start the headset's existing streaming connection first. This launcher opens Isaac Sim XR VR
with the complete repository policy extension, enables the Python server at `127.0.0.1:8226`,
and requests the native OpenXR hand-tracking component before XR starts. It preserves the
selected runtime and gaze configuration.
Do not launch a second Kit process when one is already open.

Manual Windows launch from the installation directory:

```powershell
.\isaac-sim.xr.vr.bat `
  --ext-path "C:/path/to/IsaacSim-HumanoidBehavior/source/extensions/isaacsim.robot.policy.examples" `
  --enable isaacsim.robot.policy.examples-5.2.11 `
  --enable isaacsim.code_editor.python_server `
  --/xr/openxr/components/omni.kit.xr.openxr.ext.hand_tracking/enabled=true
```

Linux equivalent:

```bash
./isaac-sim.xr.vr.sh \
  --ext-path /path/to/IsaacSim-HumanoidBehavior/source/extensions/isaacsim.robot.policy.examples \
  --enable isaacsim.robot.policy.examples-5.2.11 \
  --enable isaacsim.code_editor.python_server \
  --/xr/openxr/components/omni.kit.xr.openxr.ext.hand_tracking/enabled=true
```

In the application:

1. Open **Window → Examples → Robotics Examples**, then **Policy → Humanoid** (Unitree G1).
2. Click **LOAD**, then **Play**.
3. Start with objects on the centered practice table in front of the robot.

The full example provides the camera, manipulation, gaze visualization, and session recorder.
For desktop inspection, launch `isaac-sim.bat` instead; keyboard locomotion is still disabled
in the stationary example.

### Controller walking and optical manipulation

Save the stage, close Isaac, keep SteamVR running and launch from this checkout:

```powershell
Set-Location 'C:\Users\Soheil\Documents\GitHub\IsaacSim-HumanoidBehavior'
.\tools\launch_controller_walking.bat
```

Open **Policy → Humanoid**, click **LOAD**, then **Play**. The former
`launch_gesture_walking.bat` is now a compatibility alias for this same profile.
The normal `launch_isaac_vr.bat` still selects stationary manipulation unless
walking is explicitly enabled in its environment. Restart and reload when
changing profiles; an already loaded articulation cannot switch anchors safely.

| Input | Walking profile behavior |
|---|---|
| Center both sticks | Enable walking after startup, Stop/Pause/Reset, controller loss, or a long input interruption |
| Left stick forward/back | Request forward/reverse walking |
| Left stick left/right | Request sidestepping |
| Right stick left/right | Request turning |
| Release sticks | Clear movement requests; allow the physical robot to brake |
| Controller loss | Stop and require centered sticks on reconnect |
| Tracked optical palm/fingers | Move the corresponding arm and individual fingers without a clutch |
| Each controller grip | Hold to move/rotate that arm; release holds its measured pose |
| Each controller index trigger | Proportionally close that hand's fingers; release opens, independently of grip |
| A/B/X/Y and stick clicks | Unused in this walking profile |
| Keyboard B | Recenter the horizontal view heading |

Small stick movements request slower travel; larger movements request faster travel.
The first **15%** is a noise deadzone, and the remaining travel scales linearly to
**0.65 m/s forward, 0.35 m/s reverse, 0.30 m/s sideways and 0.40 rad/s turning**.
At 57.5% total deflection the request is half the corresponding cap. Diagonal
translation is bounded. Neutral clears the request immediately; physical braking
still takes time. The learned actor's configured limits have not been increased.

The blue ray and selector are disabled, not deleted. Gaze/red-ray behavior is
unchanged. While this profile owns XR, Kit's built-in teleport/fly/rotate and
object grab/move/select/menu tools are unbound, preventing duplicate actions from
the same controls. Raw tracking and GUI layers remain enabled. Leaving XR, changing
its profile, or cleaning up the example restores the prior tools layout.
The controller layout uses the existing learned gait and health/contact
guards. All six directions, neutral rearming, release and tracking loss passed
physical input replays; these do not establish live hardware quality or loaded walking.
The residual-motion guard checks foot-centroid travel and mean sole heading, allowing
small stance corrections. After braking, matching root/support motion must also
exceed 15 cm or 0.35 rad from a fixed stationary reference before this guard trips.
Those are minimum excursions with speed/dwell prerequisites, not hard travel limits;
slow or intermittent drift can remain below the prerequisites. Fast-runaway and fall
guards remain active. The current controller/camera revision passed **888 offline
tests**. The preceding stance/contact revision also passed a fresh physical approach
plus carton press/withdrawal check without a fault.
The contact replay used synthetic optical input; complete real-hand package placement
remains an operator acceptance test. See
the [validation record](docs/validation/isaac-sim-6.1.md#balance-sway-and-remaining-pause-limitation).

**VR restart validation:** native XR off/on reproduced a Vulkan/OpenXR rendering crash
despite camera/profile and viewport-readiness guards. The default Direct3D12 launch
then passed that cycle twice. Brief native transition errors still occurred, so this
is a bounded local workaround rather than an extended-session reliability guarantee.
The user reported **Stop → Humanoid Reset**, without requesting an XR restart.
A controlled call to the registered Reset handler and a subsequent test of the existing
built Reset button both passed under Direct3D12 while XR stayed enabled. The latter
invoked `Button.call_clicked_fn()` with the normal UI subscriptions active; it was
not a physical mouse click. The precise cause of the earlier reported crash remains
unresolved. See the
[renderer validation](docs/validation/isaac-sim-6.1.md#direct3d12-process-workaround).

**The user's current Quest/SteamVR runtime switches between controllers and
optical tracking instead of providing both together.** Use controller grip for arm
movement and trigger for closure while the controllers are active. Releasing grip
holds the arm pose; a held trigger retains closure while the sticks remain available.
Stop before switching to bare hands: valid optical palms and fingers then take over,
and retained stick values are invalidated. Center both sticks again when returning
to controllers. Trigger closure is a control command, not optical finger measurement.
The webcam is display-only and never replaces missing Quest/controller input in the
current setup. Only Quest optical hands or controllers control robot arms and fingers.

The walking launcher defaults `G1_OPTICAL_HANDS_ONLY=0`. An explicit environment
override is preserved: set it to `1` before launch to disable controller manipulation
and retain the former optical-only profile. This does not change stick locomotion.

The fourteen arm joints receive a model-based gravity compensation term in this
controller walking profile. It helps support the robot's arm weight while following
or holding a pose, using the existing motor effort limits. It does not compensate
for a carried object's weight, infer finger pressure, or alter the learned leg/waist
controller. Stationary manipulation and the retained pointing profile leave this
option off. Physical contacts, command limits and health guards remain active;
successful shelf pickup and carrying still require separate validation.

Three **1.60 m wide** open racks hold **12 handle-free boxes**: two decks with two boxes per rack.
The deck tops are **0.68/0.94 m**, **0.74/1.02 m**, and **0.78/1.06 m** high.
Cartons range from **16–24 cm deep, 20–28 cm wide and 12–22 cm tall**, at
**100–250 g**. The existing six table objects and four floor cartons remain.
These represent light empty practice cartons with real box colliders and gravity,
not loaded warehouse packages.

For a two-hand attempt, stop close enough to reach without fully locking the elbows.
Raise the open hands to the box's height **in front of the shelf**, then move around
its opposite side faces. Reaching diagonally upward beneath a shelf makes the
contact guard stop against its underside. Bring the open palms together gently
against opposite side faces, then curl the fingers while holding that position.
Lift only after both sides maintain contact. Open and separate both hands to release.
The diagnostic recognizes sustained
opposing contacts **across hands**, even if neither hand independently forms a
pinch. It reports normal forces and an estimated vertical friction capacity using
the material coefficient. That estimate is not fingertip pressure, measured slip,
successful pickup or a load-carrying guarantee. No attachment joint, adhesive
force or automatic closing is added.
Shelf pickup remains experimental: the latest synthetic replay cleared the open
approach but its fingers caught the rear face and failed to hold the box. The new
palm-first validator checks opposing palm contact before curl and opposing side
contact before lift. A live grip-only trial of that sequence failed the palm-contact
gate and stopped before finger closure or lift; successful pickup remains unverified.

### Gaze buttons with both hands free

This experimental profile uses genuine tracked eye gaze for four controls:
**Forward**, **Back**, **Turn left**, and **Turn right**. The panels follow the
camera on either side, leaving the central box/manipulation view free. Each hand
prefers optical input and can fall back to its current controller: grip controls
arm motion, and trigger controls finger closure independently. Controller sticks
can override gaze movement. Head direction can still serve the existing
gaze visualization/recording fallback, but it cannot select a locomotion button.

1. Enable and calibrate eye tracking in the headset, allow the streaming/runtime
   eye-tracking permissions, and connect the supported XR runtime. Extension
   availability or a visible red ray alone does not establish actual eye input.
2. Save your work and close Isaac. From this repository's root directory, launch
   the anchored preview:

   ```powershell
   $env:G1_GAZE_MODE = 'hold'
   $env:G1_GAZE_DWELL_S = '0'
   $env:G1_OPTICAL_HANDS_ONLY = '0'
   $env:G1_GAZE_CONTROLLER_OVERRIDE = '1'
   .\tools\launch_gaze_walking.bat
   ```

3. Open **Window → Examples → Robotics Examples → Policy → Humanoid** (panel title
   **Humanoid: Unitree G1**), click **LOAD**, then **Play**.
   If the headset view is not already active, open **Window → Rendering → XR**.
   Under **Experience → Select Experience Type**, use **Virtual Reality Experience**;
   under **General → Selected Output Plugin**, use **OpenXR**, if these are not
   already selected. Preserve the working OpenXR runtime settings and click
   **Start XR**.
4. Use bare optical hands or controllers for manipulation. Look between the
   buttons first to arm selection. Look at one button to activate it **immediately**,
   then keep looking to sustain the request. **Even a quick glance activates it.**
   The default zero delay has no dwell ring. Look away to end the request.
   Preview reports the interaction while the base remains anchored, even for sticks.
   In hold mode, look directly at another valid button to change direction; no
   glance outside the buttons is needed between uninterrupted valid selections.
   **NO EYE** means Isaac is not receiving a currently tracked eye pose. Check
   headset calibration, eye-tracking permission and runtime transport before
   continuing; a visible head-direction ray cannot substitute for eye input.
5. After verifying tracking and comfortable panel placement, exit Isaac and run:

   ```powershell
   $env:G1_GAZE_MODE = 'hold'
   $env:G1_GAZE_DWELL_S = '0'
   $env:G1_OPTICAL_HANDS_ONLY = '0'
   $env:G1_GAZE_CONTROLLER_OVERRIDE = '1'
   .\tools\launch_gaze_walking.bat --move
   ```

   Repeat LOAD, Play, and Start XR if needed. The new scene uses the physical GR00T
   balance/walk actor. Try a brief **Back** hold first, then look away to stop and
   make room for turning beside the front shelf. Check the surrounding space;
   gaze controls do not automatically reject turns near obstacles.
   Preview and movement share the shelf/carton layout, but the preview's fixed
   anchor changes the robot topology: do not try to turn preview into movement
   by toggling an attribute in a running scene.

The side panels sit **0.45 m forward of the camera**, reduced from the previous
1 m. Their geometry is uniformly scaled with depth to preserve the angular button
size, spacing, and clear center from the center eye. This reduces obstruction by
boxes farther from the eyes than the panels. It does not make the controls visible
through objects: depth testing and gaze-ray occlusion remain active. An object
in front of a panel can still hide it and block selection. After that happens,
look outside all buttons and return to an unobstructed button to rearm movement.
Set `$env:G1_GAZE_HUD_DISTANCE_M='0.45'` before launching to change the depth; it must
be a finite value in **0.35–2 m**. The facial launcher uses the same setting.

When gaze owns movement, the default **hold** mode starts on the first valid button sample after arming,
without a fixation timer, and continues only while
you keep looking at the selected button. Looking directly at another valid,
unoccluded button requests its direction in the same update. With a positive
dwell override, the new button starts a fresh dwell instead of inheriting progress.
**Look away to stop**, including when looking back at the box; lost/invalid eye
tracking also requests a stop. The launcher's experimental speed scale of **3**
requests **1.80 m/s forward**, **1.05 m/s backward**, or **1.20 rad/s yaw** in hold
mode; turning continues while the turn button is held. These multiply baseline
requests once, not physics time or motor gains, and do not establish three times
the measured speed. Physical braking and
contacts determine actual travel and stopping distance. A stop request is not an
instant physical stop or direction reversal. Startup/reset and recovery from
tracking loss, button occlusion, session loss or a callback interruption still
require a valid look outside all buttons before gaze can activate again.
Hold mode has no four-second gaze settling timer. Existing balance, fall and
unintended-motion guards can still pause a detected fault. XR shutdown, Pause/Stop, Reset and recentering
cancel selection/movement and require rearming. Use the example's **Reset** after
a latched simulation fault; Play alone does not clear it.

To use the controller override, center both sticks while both controllers are
tracked. **Left-stick up/down** requests forward/backward movement at the unscaled
gaze speeds (hold defaults **0.60/0.35 m/s**); **left-stick left/right** requests
sidestepping up to **0.30 m/s**; **right-stick left/right** requests turning (hold
default **0.40 rad/s**). Diagonal translation input is normalized before applying
directional speed limits. `launch_controller_walking.bat` retains its existing
speeds and layout. Sticks
take priority and cancel the gaze action, including an accepted step. Releasing
the sticks or losing their tracking requests zero. Gaze then requires a fresh
valid look outside every button before another selection; a held button cannot
restart movement automatically. The HUD shows **STICKS**, **STICK PREVIEW**, or
**CENTER STICKS** as appropriate. Neutral mixed optical/controller input does not
block gaze; both tracked controllers are required only for stick movement.

Optical/controller hand selection is independent per hand. With a controller,
hold grip to move/rotate its arm; releasing grip holds the arm's measured pose.
The index trigger closes the fingers independently of grip, so it can remain held
while the arm is stationary. A partial or lost optical skeleton does not make stale
controller values valid; fallback requires a current controller input. The existing
stopping feedback and motion/fall guards remain active and unchanged.

An earlier automatic pause came from the duplicate four-second pelvis-settling
check during arm movement, with a near-zero movement command and an upright robot.
Removing that hold-mode check leaves the existing support-aware motion guard active.

Forward and Back capture the robot's heading at activation and use bounded yaw
feedback to reduce turning away from that heading. This applies to both hold and
step translations; Turn left/right keep their existing behavior. In hold mode,
looking away or losing eye tracking ends the correction with the movement request.
Heading control sends commands through the existing walking controller; it does
not pin or teleport the robot or alter the camera to conceal drift. It does not
correct sideways displacement or guarantee a straight path.

A stopping-feedback candidate applies only in physical **hold** mode. After one
simulation second of normal braking, it fixes a reference from the foot centroid
and sole heading. Deadbands and smoothing limit corrections for sustained support
travel; the walking actor receives at most **0.20 m/s** of planar correction and
**0.30 rad/s** of yaw correction. This does not set the root pose or apply external
forces, change the operator-command buffers, or change hand control. Motion guards
still evaluate the raw movement request. It passed the recorded-input replay
described under [walking pauses near a box](#walking-pauses-after-looking-away-near-a-box);
that replay did not reproduce the original late-contact fault or establish
sustained loaded carrying.

To retain the previous bounded interaction, set `$env:G1_GAZE_MODE='step'` and
`$env:G1_GAZE_DWELL_S='0.7'` before launching, replacing the zero delay above.
The **0.7-second dwell** requests one **0.20 m** forward/backward move
or **10°** left/right turn. That accepted step continues to its measured stop after
looking away or losing eye tracking; tracking loss still cancels unfinished dwell.
A controller-stick override cancels the accepted step.
Holding a button cannot repeat a step. New selections are ignored while busy, and
look-away is required before another dwell. Set `$env:G1_GAZE_MODE='hold'` and
`$env:G1_GAZE_DWELL_S='0'` to return to immediate continuous movement in the next launch.

Every launcher invocation resets preview to on, including when an old terminal
contains `G1_GAZE_PREVIEW=0`. Only a **first** `--move` enables motion; a first
`--preview` explicitly selects the default. Remaining arguments pass to the base
Isaac launcher, for example `--move --xr-verbose`. The launcher fixes
`G1_LOCOMOTION_INPUT=gaze` and `G1_POINTING_NAVIGATION=0`; webcam robot input stays
off. It defaults `G1_OPTICAL_HANDS_ONLY=0` and `G1_GAZE_CONTROLLER_OVERRIDE=1` only
when unset, preserving independent optical-only or eye-only opt-outs.
The launcher defaults `G1_GAZE_MODE` to `hold` only when it is unset; it preserves
an explicit `step` override. Supply settings in the environment before starting Isaac:

| Environment variable | Default | Meaning |
|---|---:|---|
| `G1_GAZE_MODE` | `hold` | Continue while looking; `step` selects one bounded movement |
| `G1_GAZE_CONTROLLER_OVERRIDE` | `1` | Allow tracked controller sticks to override gaze; `0` keeps eye-only locomotion |
| `G1_OPTICAL_HANDS_ONLY` | `0` | Allow controller grip/trigger fallback for manipulation; `1` requires optical hands |
| `G1_GAZE_DWELL_S` | `0` in hold; `0.7` in step | Activation delay in wall seconds; zero activates on the first valid button hit |
| `G1_GAZE_HUD_DISTANCE_M` | `0.45` | Panel depth forward of the camera, in meters; finite range 0.35–2; angular layout scales with depth |
| `G1_GAZE_DISTANCE_M` | `0.20` | Step mode only: requested forward/backward distance, in meters |
| `G1_GAZE_TURN_DEG` | `10` | Step mode only: requested turn angle, in degrees |
| `G1_TELEOP_SPEED_SCALE` | `3` in gaze/facial launchers | Multiply face/gaze baseline speeds once; range 1–3; direct code default is 1 |
| `G1_GAZE_FORWARD_SPEED` | `0.60` in hold; `0.20` in step | Baseline forward request before scaling, in m/s |
| `G1_GAZE_BACKWARD_SPEED` | `0.35` in hold; `0.15` in step | Baseline backward request before scaling, in m/s |
| `G1_GAZE_YAW_SPEED` | `0.40` in hold; `0.25` in step | Baseline turn request before scaling, in rad/s |
| `G1_GAZE_HEADING_HOLD` | `1` | Enable heading feedback during gaze Forward/Back and facial translations; `0` disables it |
| `G1_GAZE_HEADING_GAIN` | `3.0` | Baseline heading gain in 0–5; scaled up to a maximum of 9.0 in 1/s |
| `G1_GAZE_HEADING_MAX_YAW_SPEED` | `0.15` | Baseline heading-correction cap; scaled up to 0.40 rad/s |
| `G1_GAZE_STOP_FEEDBACK` | `1` | Enable the stopping-feedback candidate in physical hold mode; `0` disables it for diagnostics |

Set `G1_GAZE_BACKWARD_SPEED=0` to disable backward selection. The default enables
it. A positive override such as `$env:G1_GAZE_DWELL_S='0.7'` restores a fixation
delay and progress ring; explicit overrides are preserved in either mode.
The launch examples explicitly select zero delay and hybrid input to clear older
terminal overrides. Set `G1_GAZE_CONTROLLER_OVERRIDE=0` for eye-only locomotion;
set `G1_OPTICAL_HANDS_ONLY=1` independently for optical-only manipulation.
Set `$env:G1_TELEOP_SPEED_SCALE='1'` before launching to restore the baseline request
profile. At scale 3, gaze translation and deliberate turn command attack time
is **0.90 seconds** instead of 0.30, preserving initial acceleration as the requested
peak increases. Facial commands have a separate **0.30-second** attack by default,
configured with `G1_FACE_COMMAND_ATTACK_S`; changing it does not change gaze speeds
or response. Gaze Forward/Back and facial forward/back/sideways heading corrections
use a **0.30 / scale** yaw response (**0.10 seconds** at scale 3) so the slower
translation ramp does not delay drift correction. This
exception applies only while the owning input has an active translation with heading
hold enabled. Explicit gaze/facial turns and controller ownership cannot inherit it
from an old translation target. Joystick peaks and its **0.30-second** attack
stay unchanged; release remains **0.06 seconds** for all sources.
Physics rate, learned actors, motor limits and contact behavior are unchanged.
The higher profile has a bounded runaway envelope; zero-intent support/drift and fall
guards still apply. Heading gain and correction authority also scale within their
bounded limits, reaching **9.0/s** and **0.40 rad/s** at scale 3. The shared
heading-error filter is **0.15 / scale** simulation seconds (**0.05** at
scale 3), reducing correction delay while retaining the baseline filter at scale 1.
Dwell uses wall time; requested speeds and settling use simulation time, so
slow simulation changes actual movement per wall second. Explicit speed overrides
are preserved in both modes and multiplied exactly once by the selected scale.

**Native validation passed all four gaze directions at the experimental 3× request
profile**, with heading gain 9, error filter 0.05 seconds, correction-only attack
0.10 seconds and the unchanged 0.40 rad/s correction cap. Forward ended its held
interval **1.63°** from the starting heading and backward **1.70°**, passing the
**3-degree end-of-hold criterion**. Peak sampled errors were **3.30° forward / 3.14°
backward**, within the **6-degree** sampled envelope; the criterion does not mean
heading stays within 3° throughout a hold. Peak sideways deviation was **3.49 cm
forward / 4.64 cm backward**, passing the **5 cm** cross-track limit. Mean held
speeds were **0.463/0.690 m/s forward/backward** and **0.567/0.693 rad/s left/right**,
below their respective requests.
The backward hold was 2.5 simulation seconds and the others 1.0 second. Requested
speed scaling is not proof of three times achieved speed.

Release and simulated eye-loss stopping passed, with final sampled planar speeds
below **0.0074 m/s** and yaw speeds below **0.0031 rad/s**. Forward advanced **0.477 m
while held**, and **0.870 m including braking**; physical stopping takes distance.
Gaze, arm and finger updater methods each ran **5,674 times**. The run used synthetic
gaze, neutral arms, no payload and real simulation physics; updater execution does
not establish live optical-hand quality or successful box handling. The local report
is `output/gaze_heading_response_fix_validation/gaze-move-20261112T044352Z-58f092ee.json`.
Use scale 1 to restore the previous request profile. This native check can be repeated
with the installed Isaac Python wrapper; it uses a separate process and closes its
owned simulator:

```powershell
& 'C:/Users/Soheil/Downloads/isaac-sim-standalone-6.1.0-windows-x86_64/python.bat' tools/validate_gaze_walking.py --mode move --control-mode hold --speed-scale 3 --hold-s 1 --back-hold-s 2.5 --output-dir output/gaze_heading_validation --ext-path source/extensions/isaacsim.robot.policy.examples --enable isaacsim.robot.policy.examples-5.2.11 --/app/vulkan=false --/app/extensions/fsWatcherEnabled=0 --/metricsAssembler/changeListenerEnabled=false
```

The following recorded gaze measurements use the baseline profile.

**Direct hold switching passed 1,068 offline tests in 15.973 seconds.** With the
Isaac scene stopped, all four panel hit regions and 24 isolated direction-pair
checks passed (12 movement-selector and 12 preview checks). The checks used
synthetic pose/input without applying commands to the robot; they do not validate
dynamic gait or real-headset switching. **Before that change, the new speeds and
hybrid sidestepping passed 1,062 offline regressions in
13.613 seconds and hybrid preview/movement checks.** Preview had zero sampled root
translation/rotation with **1,348** normal input, arm and finger updates. Movement
ran **18.40 simulation seconds / 3,680 callbacks**: 0.30 m/s left/right requests
produced **17.11/18.64 cm** in 1.215 seconds, diagonals progressed along both expected
axes, and normalized caps plus neutral/tracking-loss interlocks passed. The final
two-second root-position envelope was **1.44 mm**, peak planar speed **0.00370 m/s**;
final raw/filtered requests were zero and native speed **0.000718 m/s**.
Production controller-grip arm IK and trigger-driven fingers ran with synthetic XR
devices and real simulation physics.

The separate faster gaze check passed all four directions with **5,967** normal
input/arm/finger callbacks. Mean held forward/backward speeds were **0.355/0.275 m/s**
against **0.60/0.35 m/s** requests; left/right means were **0.310/0.358 rad/s** against
**0.40 rad/s** requests. Back held for 2.530 simulation seconds and the other actions
for 1.525–1.530 seconds. Every release was observed for five simulation seconds,
with maximum final planar speed **0.003395 m/s**. Forward's simulated eye loss
cleared requested and filtered commands; the other actions ended on look-away.
The run used synthetic eyes, neutral arms and no payload. Forward's cross-track
offset at the end of its hold was **4.70 cm** despite heading feedback, so this
does not establish perfectly straight travel. These checks do not validate hardware
or optical tracking, real wall-time input gaps or loaded grasping.
**The following results predate hybrid input.**

The faster defaults initially passed **1,001 offline regressions**. With the
stopping-feedback update, all four physical directions passed two-second holds
and five-second release observations at the requested **0.40/0.25 m/s** and
**0.40 rad/s** settings, without faults. Mean held speeds were **0.252 m/s forward**,
**0.178 m/s backward**, **0.320 rad/s left** and **0.374 rad/s right**; final native
planar speed was at most **0.0011 m/s** in each case. This used the real gaze
geometry with synthetic eyes and neutral arms; Forward's simulated eye loss
cleared intent. Hardware gaze and higher-speed loaded carrying remain unvalidated.

The unscaled gaze settings remain bounded by baseline caps of 0.65 m/s forward,
0.35 m/s backward and 0.40 rad/s yaw. Selected-profile physical caps multiply with
the scale: at 3 they are 1.95 m/s forward, 1.05 m/s backward and 1.20 rad/s yaw.
These are experimental limits, not a verified trained-policy envelope. The source supports
backward walking. **Before heading feedback, 990 offline regressions passed**, and the actual-scene
preview and physical runs passed all four controls with synthetic eyes. Physical
movement continued during a three-second hold beyond the old step/turn limits.
Each release was observed for five simulation seconds without a fault, including
immediate command clearing on Forward's simulated eye loss. Arm/finger updates
continued. A subsequent paired run with heading feedback at gain 3.0/s passed
all four physical actions without faults. Forward's heading error decreased from
3.20° to 1.31° right; Back's decreased from 2.31° to 0.47° right, while Back's
sideways drift remained about 3.6 cm. These synthetic-eye, neutral-arm checks do
not establish hardware eye tracking, active-arm performance or loaded grasping.
The gain-3.0 configuration passed **999 offline regressions** before the hold-speed
increase. Those physical checks used the earlier speed defaults.
Preview checks selection and
hand availability, not balance,
gait, braking, shelf pickup or loaded transport. A displayed selection is an
explicit interface action, not a claim that gaze reveals general mental intent.
Live eye-tracker calibration, in-headset readability, and picking up/carrying a
box while walking remain operator acceptance checks. See the
[validation details](docs/humanoid-control.md#gaze-buttons-and-optical-hands).

### Facial-expression locomotion

The warehouse branch retains the BrainBit tools, gaze buttons, joystick override,
optical hands, grasping and recordings. Facial input uses Quest Pro tracking
through **Steam Link's OSC output**.
The receiver runs inside this project's humanoid sample and needs no VRCFaceTracking
installation. The [Steam Link module's documented protocol](https://github.com/danwillm/VRCFT-SteamLink)
identifies the `/sl/xrfb/facew/` expression and `/sl/xrfb/facec/` confidence messages.
Head direction and the gaze ray do not substitute for these signals.

#### Check a missed squint or an unexpected turn

For an offline demonstration, run `python tools/run_gesture_lab.py --sweep`.
To test your own input, complete the full FACE calibration in preview and exit
Isaac Sim so that it releases UDP port 9015. Keep Steam Link face tracking on
and make the terminal visible through the desktop view. From the repository
root, try one five-cue block with a saved profile.

```powershell
python tools/run_gesture_lab.py --source osc --repeats 1 --profile output/eye_calibration_profile.json
```

Stay relaxed through **Ready**, follow **NOW**, then release at **STOP**.
Use Ctrl+C to cancel. The tool checks the four eye channels only. It has no
gaze button input, robot connection or movement option. It saves cue results
and timings locally under `output/gesture_lab/`. Keep personal reports private.

In `trials.csv`, `right_eye` during a left wink refers to the opposite eye.
`release_lids` during a squint can follow a brief wink candidate even when no
turn completes. Relax **both** lids and try again. See the
[measurement protocol and results](docs/gesture-lab.md) before changing thresholds.

#### Check an unintended turn

Use `.\tools\launch_gesture_study.bat` for a [ten-cue check](docs/gesture-study.md)
with the robot anchored. After loading the scene, start XR, enable FACE and
follow the instructions on the eye panel. The score separates unexpected
commands from missed requests. Once it appears, run `python -B tools/run_eye_study.py --live`
while the scene is open. A normal check requires no file export.

For a [comparison on the same expression](docs/turn-verification.md#compare-a-single-attempt),
launch a new session with `.\tools\launch_gesture_study.bat --verify-turns`.
**TURN BLOCKED RELAX** means the experimental rule withheld a turn.
Release both lids. Check for missed intentional winks as well as unwanted
turns in the report. The walking launcher does not enable this experiment.

To [repeat selected misses](docs/gesture-study.md#optional-follow-up), use
`.\tools\launch_gesture_study.bat --verify-turns --follow-up`. Keep following
the same prompts until the score appears. The panel can add up to three more
holds. **RECOVERED** counts successful retries. **EXTRA WRONG** counts new
wrong actions, including mistakes on control prompts. The first score always
uses the original ten cues. Save the report before enabling FACE again.

#### Practice a second attempt

Use `.\tools\launch_gesture_practice.bat` without arguments. It starts the
anchored, recording-disabled launch path and keeps the saved thresholds.
After loading the example, enable **FACE**, look away from the toggle and
relax. Watch the original action and the advice below it separately.

| Panel message | What to do |
| --- | --- |
| RELAX BOTH EYES | Release both lids and keep them relaxed. |
| REPEAT YOUR GESTURE | Make one fresh attempt at the action you intended. |
| NEW GESTURE DETECTED | Check which direction the action label shows. Release again. |
| CHECK TURN DIRECTION | A turn is still active with weaker closure. Relax if the direction is wrong. |
| RETRY TIMED OUT or RETRY CANCELLED | Return to neutral before starting a new attempt. |

The optional prompts do not suppress a turn or select Forward. For a missed
gesture, inspect the [recent gaze and face events](docs/gesture-recovery.md#inspect-a-missed-gesture)
before resetting the scene. To compare hints in the separate terminal study,
exit Isaac first and follow the [ten-cue protocol](docs/gesture-recovery.md#compare-visible-and-silent-hints).

#### Connect Quest Pro face tracking

1. Enable **Eye Tracking** and **Natural Facial Expressions** on Quest Pro. Allow
   Steam Link to use them in the headset's app permissions.
2. Connect through the headset's **Steam Link** app to SteamVR on this PC.
3. Open **SteamVR Settings**, show **Advanced Settings**, and select **Steam Link**.
   Enable **Enable OSC**, **Share eye tracking data to other apps on this PC**, and
   **Share face tracking data to other apps on this PC via OSC**.
4. Set Steam Link's **OSC output port** to **9015 (ALT)**. This must match
   `G1_FACE_OSC_PORT`, whose default is `9015`.
5. Close other receivers using that port, including a running Steam Link module in
   VRCFaceTracking. Only one copy of the Isaac facial receiver or standalone probe
   can own the port at a time. The receiver listens on this PC's loopback interface.

These instructions apply to **Steam Link**, the connection already used for this
project. Meta Quest Link/Air Link and Virtual Desktop have different transports.
Working eye gaze alone does not establish that face expressions are being sent.

The existing connection probe can optionally inspect wink and mouth signals before
launching Isaac. It uses the original expression set. To run that probe, wear the headset and use

```powershell
python tools/face_tracking_probe.py --seconds 15 --port 9015
```

The probe prints `valid`, confidence, and expression weights, then exits and releases
the port. Move each expression during the observation and check that the corresponding
weight changes. `valid: true` means the receiver has recent required expression and
confidence messages. It does not prove that the headset is capturing new frames or
that gestures can be distinguished reliably. Do not run this probe while Isaac's
facial receiver is open.

#### Preview, then enable movement

Save your scene and exit the previous Isaac instance. In PowerShell at the
repository root, start the anchored preview:

```powershell
cd C:/Users/Soheil/Documents/GitHub/IsaacSim-HumanoidBehavior
.\tools\launch_facial_walking.bat --preview --no-recording
```

Open **Window → Examples → Robotics Examples → Policy → Humanoid**, click **LOAD**,
then **Play**. Enable **Start XR** in the XR panel if it is not already active,
using the same OpenXR/Virtual Reality Experience setup as the gaze profile.

The four gaze buttons are visible while facial control is off. Find **FACE OFF**
beside the controls and
look at it for **0.7 seconds** to switch facial control on. Look away after selection
before using the toggle again. Relax your face and open both eyes briefly to arm
recognition. The status should show usable tracking before expressions can select
movement. In preview, expressions report commands while the robot's base stays
anchored. Hands and arms remain usable.

**EYES ONLY. LIPS OFF** means Steam Link is delivering usable eye signals
while mouth signals are unavailable. With the default squint mapping, both winks
and squint Forward remain usable. Sidesteps and pucker Back resume after valid
mouth tracking returns and you relax for 0.25 seconds. The five calibration
prompts measure eyes. Test lip movements separately in preview.

Forward uses a **two-eye squint** with starter thresholds or a saved local eye
profile. You can try either in preview without collecting a new calibration.
Hold a gentle squint for **0.35 seconds**, watch for **RUNNING**, then relax to
stop. The practice flag skips dataset recording. To fit new personal thresholds,
select **CALIBRATE** explicitly.
The squint thresholds are initial values whose comfort and recognition need a
wearer check in preview. To use the previous jaw-opening Forward mapping, set
`$env:G1_FACE_FORWARD_GESTURE='jaw'` before launching. Set it to `squint` for the new
default mapping.

The eye panel in the headset shows four bars for **left closure**, **right closure**,
**left squint**, and **right squint**. Read each value as normalized tracker signal
strength on a **0–1** scale. Gold markers indicate activation and blue markers
indicate release. A red marker on a closure bar shows the allowed closure of that
eye during a wink of the other eye. The panel reports the current wink, blink,
squint, or neutral observation and the gate currently blocking recognition.
**DEFAULT** or **CALIBRATED** identifies the active threshold source. The bars
remain available while facial movement is off.
The panel and left-side calibration button sit **1.8 m** forward of the camera.
The button sits beside the readout in the vertical gap between Forward and Back.
Looking at the eye bars or central prompts cannot select it.
Set `$env:G1_FACE_EYE_HUD_DISTANCE_M='1.8'` before launch to choose a depth from
**0.35–2.0 m**. Physical width and height stay fixed, so moving the panel farther
away makes it smaller in the view.
Gaze movement buttons and FACE keep their separate `G1_GAZE_HUD_DISTANCE_M` setting.

Switch FACE off to make the left-side **CALIBRATE** button available. Look
away and then at the button for **0.7 seconds**. During FACE ON, the eye
panel stays visible and the calibration button is hidden. Selecting the button
in FACE OFF starts the **47-second** guided sequence. Each capture has
a **5-second preparation countdown**, followed by **4 seconds** of measurement,
with **6 seconds** for ordinary blinks. Follow the prompts in order.

1. Relax both eyes.
2. Blink normally several times when prompted.
3. Hold a left wink.
4. Hold a right wink.
5. Hold the smallest comfortable bilateral squint you want to use, keeping the eyes partly open.

Every run includes all five steps and measures a fresh relaxed-eye baseline,
including when a saved profile is loaded. Leave the box on the table. Settle into
each gesture and hold it comfortably, allowing both eyes to stay partly open for
the squint. After the wearer explicitly agrees to a fresh
collection, a desktop operator can also start it with
`python tools/kit_exec.py "EX.start_facial_eye_calibration()"` from the repository root.
Calibration uses the four eye channels and upper-face confidence. Missing or stale
mouth channels alone can therefore coexist with a valid eye-calibration sample.
Wink and squint controls can also use the valid eye stream by itself. Lip and
jaw commands require fresh mouth tracking.

Each preparation and measurement phase has an automatic spoken cue, followed by
completion, cancellation, or failure feedback. Audio uses the existing offline
Windows speech backend through **Speakers (Steam Streaming Speakers)**. Set
`G1_FACE_CALIBRATION_AUDIO_DEVICE` to another exact output name or ID if needed.
The speech worker keeps simulator updates responsive and replaces queued stale
cues. A short utterance already playing can finish after cancellation.
**CHECK HEADSET AUDIO** reports an output failure during calibration. The visual
sequence continues, so follow the displayed prompts if audio becomes unavailable.

Calibration clears locomotion requests throughout the sequence while hand and arm
tracking continues. To cancel in the headset, look away from the calibration
button for **0.3 seconds**, then fixate on **CANCEL** for **1.5 seconds**. Losing
valid gaze during that fixation restarts the cancel timer. Completion, cancellation, or a
tracking interruption leaves **FACE OFF**, requiring deliberate re-enabling before
facial locomotion resumes.
Simulation pause/stop, Reset, recentering, control faults, headset loss, and a
deliberate CANCEL selection have specific panel and spoken explanations. The last
cancellation retains its reason, phase, elapsed time, and aggregates from completed
phases for diagnosis. Raw capture rows are discarded.

A successful full fit learns each eye's closure and squint activation/release thresholds,
the opposite-eye limits for winks, and permitted squint closure/asymmetry. It checks
neutral and deliberate signal separation. Right-wink and gentle-squint fitting
allow time to settle into the hold or relax at the end. A squint must include
one uninterrupted interval above both markers for the configured confirmation
time, normally 0.35 seconds. The fit checks every original sample for a
left or right turn outside its corresponding wink prompt. This includes
blink transitions, relaxed readings, squints and the opposite wink.
A single crossing can start a turn that continues at the lower release
threshold. If the guide flags **BLINK**, relax both eyes and retry with
ordinary bilateral blinks. Older saved summaries cannot establish whether
these checks would have passed. A clean right wink starts at a smaller
fraction of its measured range than a left wink. Eligible saved profiles use
their existing aggregate measurements to ease the fit on load.
Successful thresholds and aggregate quantiles/counts are saved locally to
`output/eye_calibration_profile.json`. `G1_FACE_CALIBRATION_FILE` selects that file.
The launcher loads the saved profile on subsequent starts and uses its eye values
in place of the corresponding starter settings. Current-session capture
rows are discarded when the sequence ends. If squint alone fails, the system
can keep newly measured winks that passed every other gesture check. Combining
them with an active saved squint also requires clearance from its measured
closure range. **WINKS READY** confirms that both new turn settings were applied.
If the saved profile came from aggregate recovery, repeat the full check in
preview to measure simultaneous lid timing.
The panel and spoken failure cue identify the gesture whose fit failed, including
an earlier wink phase rejected after the final squint capture. The last failure's
aggregate statistics remain in memory through retries and cancellation for diagnosis.
Captured rows are discarded.
When both median lid-tightener values in a completed neutral phase reach their
respective activation markers, relaxed eyes can trigger Forward. If even the
5th percentile of one lid stays above its release marker, the controller may
never see both lids relaxed enough to arm. Two elevated lids can also sustain
an existing hold. These conditions disable squint Forward. The panel shows
**CALIBRATE FWD**. Enable FACE to use wink turns and, when the lower face is tracked,
lip sidesteps and pucker Back. A new full calibration restores squint Forward. An existing
profile file retains its thresholds together with
`requires_recalibration=true`, so restarting preserves the requirement. A new
successful full fit clears it. Partial measurements support this validity check,
and new movement thresholds require a completed fit.
Read the displayed blocker, adjust headset fit if needed, look away, and select
the calibration button again to retry.

After checking the mappings in preview, exit Isaac and relaunch with:

```powershell
.\tools\launch_facial_walking.bat --move
```

Repeat **LOAD → Play → Start XR** if needed, then enable **FACE ON** in the headset.
Facial control begins off on each new scene. The `--move` scene also enables the
existing gaze and joystick movement paths. Preview and movement use different base
topology, so switch them by exiting and relaunching.

| Deliberate expression | Movement while held | Input signal |
|---|---|---|
| Close only the left eye, keep the right eye open | Turn left | `EyesClosedL` |
| Wink the right eye; the left may soften within its measured range | Turn right | `EyesClosedR` and `EyesClosedL` |
| Move the mouth/lips toward your left | Sidestep left | `MouthLeft` |
| Move the mouth/lips toward your right | Sidestep right | `MouthRight` |
| Squint both eyes while keeping them partly open | Walk forward | `LidTightenerL` and `LidTightenerR` |
| Pucker both sides of the lips | Walk backward | `LipPuckerL` and `LipPuckerR` |
| Relax the face and open both eyes | Request zero movement | Neutral expression |
| Close both eyes | Request zero movement | Bilateral closure |

The default **hold** mode confirms a clean left wink or lip gesture in **0.18
seconds**, a clean right wink in **0.25 seconds**, and a gentle two-eye squint in
**0.35 seconds**. Keep holding to continue. Relaxing requests a stop.
Switching directly to another clear expression stops the old request and confirms
the new one for its configured interval. Intermediate or ambiguous signals also
stop the request. If the original expression is still held above its release
threshold, making that same expression clear again restarts confirmation and
resumes it without switching expressions or relaxing the whole face. This preserves
the existing activation count and, for translation, its original heading target.
Actually releasing the expression cancels that retained intent. Hold mode has no
fixed movement-duration limit. Initial arming and recovery after
invalid/stale tracking still require a neutral face with both eyes open for
**0.25 seconds**. A physical robot needs time to brake; a zero request is not an
instantaneous halt.

A deliberate unilateral wink takes priority over squint and accompanying mouth movement.
After wink resolution, a clear bilateral squint takes priority over mouth movement.
This removes the earlier gate that cancelled squint Forward when incidental lip
tension crossed the mouth-release threshold while holding a box.
The remaining mouth movement cannot become a sidestep or other mouth command after
the wink until the mouth returns to neutral. Closing both eyes requests zero movement.
Afterward, clearly holding only one eye closed can select its turn after **0.5 seconds**
of continuous confirmation, without first reopening both eyes. Brief asymmetric
reopening sends no command. Opening both eyes clears the blink state; a later clean
left wink uses **0.18 seconds** and a clean right wink uses **0.25 seconds**.
Tracking loss still requires the
initial neutral recovery sequence.

This accepts deliberate winks that begin with a two-eye closure, as requested for
this wearer. A prolonged uneven blink can produce the same signal as a deliberate
held wink and may therefore select a turn. Test both ordinary blinking and intended
turns in preview before relying on this setting.

If a mouth command is already active, blinking pauses its movement request. Keep
holding the same mouth expression and reopen both eyes to resume after the
**0.18-second confirmation**,
without a new activation. Relaxing the mouth during this pause cancels the held
command. The original translation heading survives same-command blink pauses instead
of resetting to the robot's yaw after each blink. A long uneven blink or squint may still resemble a deliberate wink, so
recognition needs testing with the individual wearer.

Starting, switching, or resuming backward/sideways mouth commands, and Forward in
the optional `jaw` profile, requires both eye-closure weights
at or below **0.15** with the launcher defaults. Once the same mouth command is
active, small eyelid fluctuations up to **0.20** can continue it without stopping
and reconfirming. The continuation band uses the more conservative eye-release
threshold, capped by each eye's own release limit, and never tightens the configured
start gate. With this headset's calibration, both eyes therefore have the same
**0.20** continuation limit. Larger closure pauses movement; resuming again requires
both eyes at or below **0.15** and the usual confirmation. A different or conflicting
mouth expression cannot inherit the wider active-command band. Clear winks take
priority, both-eye blinks request zero movement, and invalid tracking still stops
motion and requires neutral recovery.

A partial eye closure with a new mouth movement blocks new mouth commands until
the mouth relaxes; reopening the eyes while keeping the mouth displaced does not
select a sidestep. This catches weak winks whose mouth motion is stronger than their
eye signal. It does not turn a weak wink into a recognized turn. An already active
mouth command retains the blink pause/resume behavior described above. The strict
clear-eye threshold also applies to blink recovery. With a saved eye calibration,
the controller can arm with relaxed lids at slightly unequal closure readings.
Each eye must be within its wink release range, the higher reading must be within
the squint closure limit, and their difference can be up to three quarters of
the calibrated wink difference. This leaves a margin for a developing wink.
The same tolerance applies while confirming a squint.

With the starter profile, two-eye squint starts when both `LidTightenerL` and
`LidTightenerR` stay at or above **0.30** for **0.35 seconds** across fresh
samples. If either falls below its activation marker before confirmation, the
timer starts over. A confirmed hold
continues while both remain above **0.15**. Each eye-closure weight must be at most
**0.55**. When either eye leaves its clearly open range, the difference between
left and right closure must also be at most **0.20** with the starter settings.
These limits distinguish a bilateral squint from full closure and strongly uneven
eye closure. The confirmation interval filters brief squints during ordinary blinks.
Releasing either lid-tightener signal stops and cancels the held request. A bilateral
blink pauses an already active squint command. If both lid-tightener signals remain
held, returning eye closure to the permitted squint range reconfirms the same
Forward command for **0.35 seconds** before resuming. A wink takes priority over
simultaneous lid tightening. After the wink, relax both eyelids before a fresh
squint can select Forward, clearing the tightening that accompanied the turn.
Fresh tracking and the
normal initial neutral interval are required. A saved eye profile supplies separate
left/right thresholds learned by the guided sequence. Steam Link provides both
lid-tightener channels in its face-weight
messages. [Steam Link expression protocol](https://github.com/danwillm/VRCFT-SteamLink#about-osc-data-from-steamlink).

Before loading a saved eye profile, the launcher uses individual activation
thresholds of **0.45 for the left wink,
0.30 for the right wink, 0.40 for puckering, 0.45 for left lips, and 0.55 for right
lips**. The optional `jaw` Forward mapping uses **0.45 for jaw opening**. The
general release threshold is **0.35**; the right eye has its own **0.20** release.
Clean right winks confirm for **0.25 seconds**. These starter values
come from this headset's preview observations and need rechecking after fit changes.
Once a fresh wink crosses its activation threshold and begins confirmation, its
own eye can remain above the release threshold without restarting that interval.
For the right eye, a **0.30** crossing may therefore continue confirming at a value
above **0.20**. A release at or below 0.20, conflicting opposite-eye closure or
invalid tracking cancels that confirmation. Each new wink must cross the
activation threshold and complete its confirmation interval.
The lowered independent right-wink threshold requires the left eye clearly open
(closure at or below **0.15** by default) to start a turn. Once the turn is active,
left-eye closure up to **0.20** with the launcher defaults is allowed as continuation hysteresis, avoiding
interruptions from small threshold fluctuations. This margin cannot start a turn;
ambiguous partial closure of both eyes still cannot select one. Genuine eye reopening,
invalid tracking and loss of the unilateral wink still stop the turn.
Resuming a retained right wink after a conflicting signal again requires the left
eye clearly open and the **0.25-second** confirmation with the launcher defaults.
With a saved profile, opposite-eye start limits are learned independently. Their
continuation limit adds at most **0.05**, bounded below the opposite eye's activation
threshold. The fitted closure-difference requirement also keeps the wink unilateral.

Calibration now [checks actual hold time](docs/hold-audit.md) on each side
and tests whether a blink or wink could sustain a Forward request. Brief
interruptions can break a hold even if most samples look good. If one wink
fails, relax, check its opposite-eye bar and try the full five prompts again.
When a squint fit fails, new winks must also clear any retained Forward settings.

During a direction change, a conflicting eye update clears the active FACE
request immediately, even when a mouth update lags. The new direction must
still confirm. Opposite gaze or FACE requests brake to zero before building
speed in the new direction. The simulated body takes time to respond.

The in-headset status identifies what recognition needs:

- **RELAX FACE**: open both eyes and relax your mouth for the initial or recovery
  neutral interval.
- **HOLD L/R WINK**, **HOLD SQUINT**, **HOLD MOUTH** (optional jaw profile),
  **HOLD PUCKER**, or **HOLD L/R LIPS**: a specific
  command is being confirmed; this label alone does not mean movement has started.
  The usual interval is **0.18 seconds**. Allow **0.25 seconds** for a clean
  right wink, **0.35 seconds** for a two-eye squint, and **0.50 seconds** for a
  wink that follows closure of both eyes.
- **RUNNING**: the controller is actively requesting movement; physical rotation
  still depends on the walking actor and simulation advancing.
- **LAST TURN RIGHT** (or another **LAST** command): the previous accepted command,
  not proof that it is still active. This history can remain after tracking loss.
- **OPEN L EYE** / **OPEN R EYE**: the opposite eye is blocking a retained right /
  left wink. Clear that conflict to reconfirm the held wink.
- **OPEN EYES**: eye closure blocks recognition. Reopen both eyes; if a mouth
  command was already active, keeping that expression resumes it after confirmation.
- **NO FACE DATA**: usable face data is missing. The movement request is cleared; after tracking
  recovers, relax your face to rearm. Stronger expressions cannot repair a missing
  or low-confidence tracking stream.

While **FACE ON** owns locomotion, all four gaze movement buttons disappear,
including their labels and progress rings, and their hidden gaze targets are disabled.
The FACE toggle, status and command feedback remain visible so you can switch back.
The gaze data and hand/arm control continue independently. Switch **FACE OFF** to
restore the four buttons and gaze-button movement. A deliberate controller-stick
override cancels/disarms facial control and uses the existing joystick handling.
Facial movement itself does not use the gaze ray's hit position or distance to a
box; gaze still selects the visible FACE toggle. An occluded toggle cannot switch
facial control off. The reported **FACE ON** pause while looking at a nearby box
has not been isolated with the wearer. The eye-noise change above fixes a synthetic
threshold-crossing reproduction; it does not establish that the same cause explains
that report. No new face-data recording was collected for this report because the
wearer declined.
Pause, Stop, Reset, or an interrupted tracking/session requires the appropriate
rearming sequence. Existing articulation, fall, and unintended-motion guards remain
active.

**Switch FACE OFF before speaking.** Mouth tracking measures movement, not intent,
and cannot reliably distinguish a spoken word from a locomotion gesture. Sideways
lip movement or puckering during speech can match a command. The explicit toggle
lets you talk while using the usual gaze controls instead.

The desktop TCP utility exposes the same arm/disarm action and status:

```powershell
python tools/kit_exec.py "print(EX.facial_locomotion_status())"
python tools/kit_exec.py "EX.set_facial_locomotion_enabled(True)"
python tools/kit_exec.py "EX.set_facial_locomotion_enabled(False)"
```

#### Facial tuning and checks

Set overrides in PowerShell **before launching**. Face speeds are independent of
gaze baseline speeds, but both share `G1_TELEOP_SPEED_SCALE`. The gaze/facial launcher
chain defaults that scale to **3** and multiplies each configured baseline speed
once. It does not change the simulation rate or motor limits. At scale 3 the facial
requests are **0.60 m/s forward, 0.45 m/s back/sideways, and 0.75 rad/s turning**.
Facial translation and deliberate turns use a **0.30-second command attack** after
recognition, independent of the speed scale. `G1_FACE_COMMAND_ATTACK_S` adjusts that
ramp within **0.10–1.0 seconds**; lower values make the requested velocity rise sooner.
This is an onset change, not evidence of higher achieved walking speed. The gaze
profile keeps its existing speeds and **0.90-second** attack at scale 3. Release
stays **0.06 seconds**; joystick peaks and its 0.30-second attack remain unchanged. Use
`$env:G1_TELEOP_SPEED_SCALE='1'` before launch to restore the baseline profile.
Facial translations now inherit the effective gaze heading-hold setting, gain and
yaw cap. Their heading-error filter is **0.15 / scale** seconds and only their
corrective yaw uses the faster **0.30 / scale** response. Deliberate facial turns
use the facial command attack instead. `EX.facial_locomotion_status()['heading']`
exposes the heading target, measured error and requested correction;
`EX.facial_locomotion_status()['command_attack_s']` reports the facial attack setting.

| Environment setting | Default | Meaning |
|---|---:|---|
| `G1_FACE_OSC_PORT` | `9015` | Local Steam Link face-data destination |
| `G1_FACE_CALIBRATION_FILE` | `output/eye_calibration_profile.json` in the launcher | Local eye thresholds and aggregate calibration statistics; successful fits persist here and load on later starts |
| `G1_FACE_CALIBRATION_AUDIO_DEVICE` | `Speakers (Steam Streaming Speakers)` | Exact Windows speech output name or token ID for automatic calibration cues |
| `G1_FACE_EYE_HUD_DISTANCE_M` | `1.8` | Eye diagnostics and calibration-button depth in meters, finite range 0.35–2.0; fixed physical dimensions make greater depth appear smaller |
| `G1_FACE_MODE` | `hold` | Move while the expression remains deliberate |
| `G1_FACE_FORWARD_GESTURE` | `squint` in the launcher | Both-eye squint selects Forward; `jaw` selects the previous mouth-opening mapping |
| `G1_FACE_SQUINT_THRESHOLD` | `0.30` | Starter weight on both lid tighteners to start Forward before a saved eye profile applies |
| `G1_FACE_SQUINT_RELEASE_THRESHOLD` | `0.15` | Starter release weight before a saved eye profile applies |
| `G1_FACE_SQUINT_CONFIRM_S` | `0.35` | Sustained bilateral-squint confirmation in seconds |
| `G1_FACE_SQUINT_MAX_EYE_CLOSURE` | `0.55` | Maximum closure on each eye during a squint command |
| `G1_FACE_SQUINT_MAX_EYE_DIFFERENCE` | `0.20` | Maximum difference between left/right eye closure during a squint command |
| `G1_FACE_DISTANCE_M` | `0.15` | Requested translation in optional `step` mode |
| `G1_FACE_TURN_DEG` | `10` | Requested yaw change in optional `step` mode |
| `G1_TELEOP_SPEED_SCALE` | `3` in the launcher | Multiply facial/gaze baseline speeds once; range 1–3 |
| `G1_FACE_FORWARD_SPEED` | `0.20` | Forward baseline request before scaling, in m/s |
| `G1_FACE_BACKWARD_SPEED` | `0.15` | Reverse baseline request before scaling, in m/s |
| `G1_FACE_LATERAL_SPEED` | `0.15` | Sidestep baseline request before scaling, in m/s |
| `G1_FACE_YAW_SPEED` | `0.25` | Turn baseline request before scaling, in rad/s |
| `G1_FACE_COMMAND_ATTACK_S` | `0.30` | Facial translation/turn command ramp after recognition, in seconds; finite range 0.10–1.0; gaze and joystick timing are independent |
| `G1_FACE_ACTIVATION_THRESHOLD` | `0.65` | Shared activation threshold for every expression without its own override |
| `G1_FACE_WINK_THRESHOLD` | `0.45` | Eye-closure threshold without a per-right override |
| `G1_FACE_RIGHT_WINK_THRESHOLD` | `0.30` | Calibrated right-eye activation |
| `G1_FACE_RIGHT_WINK_RELEASE_THRESHOLD` | `0.20` | Right-eye release hysteresis, below its activation threshold |
| `G1_FACE_RIGHT_WINK_CONFIRM_S` | `0.25` | Clean right-wink confirmation duration in seconds |
| `G1_FACE_RIGHT_MOUTH_THRESHOLD` | `0.55` | Calibrated right-lip sidestep activation |
| `G1_FACE_JAW_THRESHOLD` | `0.45` | Forward mouth opening when `G1_FACE_FORWARD_GESTURE=jaw` |
| `G1_FACE_PUCKER_THRESHOLD` | `0.40` | Backward bilateral lip puckering |
| `G1_FACE_MOUTH_SIDE_THRESHOLD` | `0.45` | Left/right mouth movement |
| `G1_FACE_RELEASE_THRESHOLD` | `0.35` | Shared release threshold; right-eye closure uses its separate override |
| `G1_FACE_EYE_OPEN_THRESHOLD` | `0.15` | Maximum closure per eye for arming and starting/switching/resuming mouth commands; active same-mouth holds use bounded release-band tolerance |
| `G1_FACE_CONFIRM_S` | `0.18` | Required deliberate-expression confirmation time in seconds |
| `G1_FACE_POST_BLINK_WINK_CONFIRM_S` | `0.5` | Continuous unilateral wink confirmation after both eyes closed; hold mode only |
| `G1_FACE_NEUTRAL_S` | `0.25` | Neutral interval for initial arming/tracking recovery; also required between gestures in optional step mode |

For example, `$env:G1_FACE_FORWARD_SPEED = '0.18'` requests **0.54 m/s** with scale 3
on the next launch. Effective facial requests are bounded at **0.65 m/s forward**,
**0.45 m/s reverse/lateral**, and **0.75 rad/s yaw**. These are experimental bounds,
not a verified trained-policy envelope. The launcher defaults to preview even
if an earlier terminal session set a movement environment variable. Only its first
`--move` argument enables physical motion.

The guided sequence supplies independent eye thresholds from the wearer's samples.
The launcher supplies the starter values above before a saved profile is loaded.
When constructing the controller directly, an expression threshold
of `None` falls back to `G1_FACE_ACTIVATION_THRESHOLD`. Do not put the literal string
`None` in an environment variable. Mouth activation values accept **0.40 to 1.0**,
above their release threshold. Eye-closure and squint activation values accept
**0.05 to 1.0**, above each eye's own release threshold.
The separate right-wink activation must exceed its own release threshold.
Right release accepts **0 to 0.50**. Right-wink confirmation accepts
**0.08 to 1.0 seconds**. Right-mouth activation accepts **0.40 to 1.0**, above the
shared release threshold. These overrides avoid lowering the other side's threshold.
`G1_FACE_EYE_OPEN_THRESHOLD` is a separate clear-eye limit with an allowed range of
**0.0 to 0.35**; it does not follow those activation-threshold bounds. Raising it
can allow partial eye closures to qualify as open eyes, weakening weak-wink rejection.
`G1_FACE_POST_BLINK_WINK_CONFIRM_S` accepts **0.08 to 5.0 seconds** and must be at
least `G1_FACE_CONFIRM_S`. Shortening it makes uneven blinking more likely to select
a turn; increasing it makes deliberate turns after a blink slower to start.
With `G1_FACE_FORWARD_GESTURE=jaw`, `$env:G1_FACE_JAW_THRESHOLD = '0.50'` changes
mouth-opening activation for the next launch. To restore the launcher's starter value, use
`Remove-Item Env:G1_FACE_JAW_THRESHOLD -ErrorAction SilentlyContinue`.

Choose a threshold between the measured neutral range and the sustained deliberate
expression range from the probe, then check it in anchored preview. Lowering a value
can improve detection and also increase accidental activation. It cannot separate
two expressions whose measured channels overlap. These examples illustrate the
settings and are not a calibrated profile for this wearer; launcher defaults remain
unchanged.

An optional `$env:G1_FACE_MODE = 'step'` selects one bounded command per gesture.
In that mode a deliberate wink fires only after the closed eye reopens. Squint
and mouth gestures fire after their confirmation intervals. The robot then completes the requested
distance or angle while you relax, ignores extra gestures during the move, and
requires neutral before another. Set `G1_FACE_MODE` back to `hold` for the requested
relax-to-stop interaction. Disabling facial input, tracking loss, and control faults
still interrupt a step.

Acceptance checks for the wearer are a neutral face, ordinary blinks, deliberate
left/right winks, bilateral squint, each mouth gesture, direct direction changes, relaxation, and
speaking with facial control off. Confirm that a wink still selects the intended
turn when the mouth moves with it, ordinary blinks send zero movement, and blinking
during a held mouth command pauses and then resumes that same command. Relaxation
must stop the request. If a still-held expression becomes ambiguous, confirm that
making it clear again resumes after confirmation without switching to another
gesture. Invalid tracking must still stop and require neutral recovery. Then verify simultaneous optical hand
motion and a box-handling attempt during short movements. Software tests and
simulated inputs do not establish the wearer's tracking quality, comfort, or successful
pickup/carry/place performance. Live facial tracking acceptance remains pending.

**18 November 2026 relaxed-eye and calibration-stream correction.** The saved
report `output/eye_calibration_tracking_failure_existing.json` records lost fresh
tracking during the blink phase at **18.672 seconds**. Its completed neutral phase
contains **71 qualifying samples**, with median lid-tightener values of about
**0.1117 left / 0.094 right**. Both exceeded the old profile's activation thresholds
of **0.05000 / 0.05054**, allowing relaxed eyes to meet the squint threshold.
XR was observed disabled later. These observations establish the threshold
mismatch and reported interruption. The cause of the headset tracking loss still
needs live verification.

The integration now latches a recalibration requirement from a qualifying neutral
capture and persists it with the old threshold file. It clears after a successful
new full fit. Calibration accepts fresh eye channels with upper-face confidence
independently of mouth-channel validity. That revision required full-face
validity for all movement. Cancellation feedback identifies the actual event and retains its phase
and elapsed time. Baseline and eye-stream validation passed 1,373 offline tests in 38.250 seconds. In that revision the scene showed RECALIBRATE/CALIBRATE EYES with FACE OFF after detecting the saved neutral mismatch. The interrupted capture did not produce replacement thresholds.

**Earlier 18 November 2026 calibration correction.** Every run included neutral,
blinks, left wink, right wink, and gentle squint over approximately 47 seconds.
A saved profile is kept as a fallback; its old eye-open limit does not constrain
new baseline measurements. Adding five ordinary blink observations to 80 otherwise
valid synthetic observations reproduced false neutral, wink, and squint rejections.
The fitter now excludes a bounded set of bilateral blink outliers when fitting
held phases, and preserves aggregate diagnostics plus the last failed outcome
across retries and cancellation.

That earlier saved wearer profile contained squint activation **0.05000 left /
0.05054 right** and release **0.01502 / 0.02554**. Its held-squint 20th percentiles
were **0.23363 / 0.23149**. The later completed neutral capture contradicted those
activation values. This earlier revision passed **1,353 offline tests in 39.621
seconds**, followed by **59 focused tests** for calibration feedback. Both wink
steps and fresh neutral fitting were verified with simulated input.

**Historical 16 November 2026 eye diagnostics and guided calibration.** The complete offline
suite passed **1,332 tests in 30.090 seconds**, covering independent eye fitting,
blink rejection, incomplete/stale calibration data, atomic profile persistence,
body-input inhibition with hand control available, and live diagnostic rendering
attributes. Native physics validation passed all six directions at speed scale 3
over **55.28 simulated seconds**. Squint Forward remained active with simultaneous
mouth-side and lip-pucker signals. Arm and finger updaters each ran **11,120 times**.
The local native report is
`output/eye_diagnostics_native/face-move-20261116T061556Z-44e4e47d.json`.

The latest panel check verified its 1.8 m camera-forward depth and fixed 0.70 m
width in the running scene, with calibration-button hits from both eye offsets.
The five eye-only calibration phases total 47 seconds and are loaded for explicit
start. Movement controls retain their 0.45 m depth. Regression checks cover
world-distance occlusion and saved profiles containing older aggregate summaries.
The revised left-side CALIBRATE/CANCEL geometry was checked in both-eye hit tests
and a native rendered view at `output/left_calibration_panel.png`. The operator
confirmed hearing the Steam Streaming Speakers audio check. An earlier wearer
attempt ended with overlapping left-squint/neutral ranges. After the starter
thresholds were lowered to 0.30/0.15 and gentler fitting was installed, a local
five-stage profile was saved on **16 November 2026 at 02:30 EST**. Its summary
records **47.016 seconds** and squint activation/release values of approximately
**0.206/0.088 left** and **0.223/0.096 right**, using the **35%/15%** fit fractions.
This confirms a completed fit and local persistence. Recognition repeatability
and successful loaded manipulation still require the live task checks.

Six historical native rendered views under `output/eye_panel_render/` were visually
reviewed with synthetic signals and paused physics. They cover neutral bars, a blocked
right wink, accepted bilateral squint, preparation and box-holding prompts, and
calibration completion. These captures preceded the 1.8 m fixed-size panel and
five-stage calibration revision. The GUI scene was restored with XR enabled and FACE OFF.
Those rendered checks used synthetic inputs. Comfort, recognition repeatability,
and successful pickup/carry/place while squinting still need live task checks.

**15 November 2026 — historical starter-threshold squint validation.** The complete offline suite passed
**1,265 tests in 16.717 seconds**, including the required lid-tightener transport
fields, ordinary-blink rejection, wink priority, release/recovery, preview and step
behavior, and the `HOLD SQUINT` headset label. The native physical replay passed all
six actions at speed scale 3 using one-second holds and a 2.5-second backward hold.
Squint Forward measured **0.290 m** progress with **1.83° held-end / 2.36° sampled
peak / 3.55 cm cross-track** deviation. A full blink paused the held squint, which
resumed after a new confirmation with its original heading. Arm and finger
updaters each ran **11,117 times**. The owned simulator closed after validation.
These results cover synthetic signals through the real controller and physics.
Actual wearer recognition, squint comfort, and simultaneous box carrying await a
live check. Squint thresholds use the fixed defaults described above.

The following recorded checks used the previous **jaw-opening Forward** mapping.

**11 November 2026 connection check:** an eight-second Quest Pro/Steam Link
observation returned valid, recent face data on **755 of 758 receiver polls**, with
reported upper- and lower-face confidence of **1.0**. Polls are receiver observations,
not a count of independent captured headset frames. This confirms the local
connection for that interval. The guided six-expression recognition check and
native robot-movement validation are separate from that connection check.

Guided hardware recordings recognized **jaw-opening/forward**, **puckering/backward**,
and **mouth-right/sidestep-right**. Mouth-left required a stronger expression or
lower threshold; a later preview recognized it with the **0.45** threshold.
The wink trials supplied valid tracking but began with bilateral closure followed
by unilateral closure, which the previous rule rejected. The wearer then selected
acceptance of a clearly held unilateral wink after **0.5 seconds**. A later live
observation showed **active left turn**, activation count **2**, both tracking
confidence values at **1.0**, and no reported control fault. This confirms an observed
left-turn activation with the revised recognizer; it is not a repeatability or
false-activation measurement. Repeatable left/right wink operation and end-to-end
right-wink headset acceptance remain unverified.
These observations are not a six-command hardware acceptance pass or a measured
false-activation rate.

The separately approved **30-second right-side calibration** is stored locally as
`output/right_face_calibration_20261112T034543Z.json`. It informed the right-eye
0.30 activation / 0.20 release / 0.50-second confirmation and right-lip 0.55 activation.
A replay of the complete recording recognized right-lip sidestepping, but two invalid
samples from one OSC backlog episode cancelled right-wink confirmation and required
neutral recovery. The preceding callback gap was **188.55 ms**, versus a **16.55 ms**
median in that trace. This does not establish reliable right-wink operation.

The receiver's bounded budget is now **128 datagrams per poll**, allowing short
bursts inside the existing **250 ms** callback window to drain without necessarily
being rejected at the old 64-packet limit. Longer interruptions still discard queued
data. Full-face movement requires fresh complete fields and both confidence
checks to rearm. A full budget or sustained backlog still rejects input. The
recording did not retain the exact queue size, so this change does not prove that
its particular interruption is fixed. After **NO FACE DATA**, relax with both eyes
open to rearm, then repeat the intended expression.

A separately approved **30-second verification** is stored locally as
`output/right_face_calibration_20261112T040427Z.json`. All **2,004 of 2,004 samples**
were valid. With the calibrated settings, an offline replay supplied with synthetic
XR readiness now selects one uninterrupted right-turn hold from **9.134 to 17.118
seconds**, then one right sidestep at **25.242 seconds**. The active-turn continuation
margin removes the earlier interruption caused by one left-eye value of **0.155**
lasting **4 ms**; a new turn still requires the left eye at or below **0.15**.
`MouthRight=1` during the wink did not issue translation, and **1,007 neutral samples**
issued no command. XR was off during the recording, so the recognizer accepted the
recorded right-side expressions, but this does not establish end-to-end XR locomotion
or repeatable wearer performance. Further facial recording requires the wearer's
agreement before collection.

A later approved **30-second anchored XR preview** is stored locally as
`output/right_face_calibration_20261112T045007Z.json`. All **855 records** were valid,
XR-ready and had distinct sequences. The runtime selected one right turn at
**9.208 seconds**; 263 consecutive observed samples retained that command through
**17.657 seconds**, spanning **8.449 seconds**. Accompanying `MouthRight=1` did not
select translation. Opposite-eye closure above the continuation limit stopped the
turn at 17.691 seconds, and fully open eyes returned to idle at 17.799 seconds.
All **334 neutral-weight samples** produced no preview command or activation.
Right-lip selections at 24.984 and 25.983 seconds were separated by an actual signal
interruption; brief intermediate pucker/left-lip signals did not select backward or
left movement. This confirms one live recognition check in fixed-base preview,
not repeatability, a false-activation rate or physical walking while handling boxes.
The fixed-base mode was used because the live walking scene's motion guard had
detected actual zero-command foot-supported drift before collection began.
The retained robot-only snapshot showed **0.118 m/s net root movement** and
**0.125 m/s foot-support movement**, with zero operator/filtered movement requests.
Three subsequent owned-process checks—neutral arms, a three-second transition to
the captured arm targets, and a 0.25-second target transition—each remained stable
for **15.02 simulation seconds** with the normal motor/contact/guard paths. The
fast transition reached **2.706 rad/s** measured arm-joint velocity. These checks
do not reproduce the original live hand trajectory or the XR-to-arm mapping, so
they neither explain the pause nor justify weakening its guard. That live balance
issue remains unresolved; the heading and recognition checks above are narrower.

An approved **14 November 2026** preview recording returned **1,723 valid observations
out of 1,733** and two brief right-turn preview activations. The wearer reported not
hearing the spoken cues, so the scheduled prompt windows do not reliably label the
intended expressions and were not used to retune thresholds. Both right turns
stopped when opposite left-eye closure exceeded the active **0.20** limit
(**0.489** and **0.308**). Replay with the pending-wink confirmation fix produced
the same events. This recording therefore does not establish that the reported
right-turn problem is fixed: the opposite-eye conflict remains unresolved, while
the confirmation fix addresses a separate reset of the wink timer. Audio was
subsequently confirmed audible, but the wearer deferred another recording; no
further calibration was collected.

Before the recognition consistency fix, the **native Isaac anchored-preview check
passed all six commands using simulated face input**, with the base remaining
anchored. The rendered controls were also reviewed for readability. That preview run
does not validate the revised recognition behavior.

**Native physical validation passed all six actions after the pending-wink confirmation
update, at the 3× facial request profile with a 0.30-second command attack**, using
the real walking actor,
launcher-calibrated thresholds and simulated facial input. Every action paused on
an injected ambiguous expression, then resumed that same held command after
confirmation without requiring a direction switch. The run also passed wink/mouth
overlap, continuation hysteresis, weak-wink rejection, sustained post-blink wink,
forward blink/heading recovery, release, stale-input stopping and reset-disarming
checks. The pending-wink fixture also passed: right-eye closure could fall below
activation while staying above release without restarting confirmation. The right-turn
route measured **−0.943 radians** of yaw. Arm and finger updater methods each ran
**10,914 times**; this establishes
execution alongside locomotion, not successful hand tracking or box carrying.
The local report is
`output/right_wink_pending_native/face-move-20261114T225951Z-d04a4d7f.json`.

The route used **1.0-second holds**, with **2.5 seconds backward** to obtain turning
clearance. The initial 1.5-second route was refused for insufficient lateral
clearance beside the table; the shorter route retained the collision checks.
Forward traveled **0.308 m** and backward **0.958 m** during their selected holds.
All translations passed the **3° held-end heading / 6° sampled peak heading / 5 cm
cross-track** limits. Forward measured **−1.73° held-end / 2.96° peak / 3.06 cm**;
backward measured **−1.61° / 2.93° / 4.24 cm**. Different route durations prevent a
controlled achieved-speed comparison with previous runs. These results establish
bounded motion in this test, not zero drift, reliable wearer recognition or loaded
performance. The unresolved live zero-command balance limitation remains unchanged.

The complete offline suite passed **1,247 tests in 20.694 seconds** after the
pending-wink, closer-HUD, and held-mouth eye-noise updates, including transport,
expression recovery, source ownership, command-ramp behavior and real-USD HUD checks.
A second native run passed all six actions with the same route and speed profile.
All four confirmed mouth actions continued with both eye closures at **0.16**;
ambiguity, blink/recovery, release, stale-input and wink-priority checks still passed.
Arm/finger updaters each ran **10,914 times**. Forward measured **0.301 m** with
**1.48° held-end / 3.02° peak / 3.27 cm cross-track**; right rotation measured
**0.946 radians**. This validates synthetic input through the real controller and
physics, not a loaded box or wearer tracking. The earlier wearer
preview confirmed visibility of the robot scene and FACE OFF control; live
recognition repeatability and simultaneous box handling remain acceptance checks.
The button visibility change was also checked in the rendered head-camera view
with physics paused: FACE ON hid all four button groups, FACE OFF restored them,
and the separate toggle remained visible and selectable throughout.

The **0.45 m HUD** also passed a paused native render check with a synthetic box:
panels stayed visible in front of its **0.6 m** plane from both **±32 mm** eye offsets;
a **0.2 m** plane hid them. Hit tests agreed using analytic front-face distances
for that known box. These distances were test fixtures, not live eye/PhysX samples.
FACE ON hid the four direction controls and FACE OFF restored them. Captures were
visually reviewed and temporary test geometry removed. Real headset depth comfort,
eye-ray alignment while carrying, and the reported FACE ON interruption still need
a wearer check; no new facial data was recorded.

Reproduce native validation with the installed Isaac Python wrapper, using separate
processes for preview and physical movement. The scripts close their owned simulator.
Forward defaults to the current squint profile. Add `--forward-gesture jaw` to
reproduce the earlier mouth-opening profile.

```powershell
& 'C:/Users/Soheil/Downloads/isaac-sim-standalone-6.1.0-windows-x86_64/python.bat' tools/validate_facial_walking.py --mode preview --speed-scale 3 --output-dir output/facial_validation --ext-path source/extensions/isaacsim.robot.policy.examples --enable isaacsim.robot.policy.examples-5.2.11 --/app/vulkan=false --/app/extensions/fsWatcherEnabled=0 --/metricsAssembler/changeListenerEnabled=false
& 'C:/Users/Soheil/Downloads/isaac-sim-standalone-6.1.0-windows-x86_64/python.bat' tools/validate_facial_walking.py --mode move --speed-scale 3 --hold-s 1.0 --back-hold-s 2.5 --output-dir output/facial_validation --ext-path source/extensions/isaacsim.robot.policy.examples --enable isaacsim.robot.policy.examples-5.2.11 --/app/vulkan=false --/app/extensions/fsWatcherEnabled=0 --/metricsAssembler/changeListenerEnabled=false
```

The physical validation backs away through the walking controller for 2.5 simulation
seconds to obtain turn clearance at scale 3. Use `--speed-scale 1 --back-hold-s 5`
for the baseline profile. It does not reposition the root or alter the warehouse.
Headset transport and real facial/hand gestures are separate from this synthetic replay.

### Experimental gesture walking

This is the retained **pointing** implementation, disabled in both walking
launchers. The following controls and prior measurements apply only when it is
explicitly selected for development:

**This opt-in scene combines physical walking with arm and finger teleoperation.**
NVIDIA's pretrained G1 decoupled policies control the legs and waist. Both arms
and fingers continue following their ordinary inputs and contact limits.
**The blue left-index ray alone selects a destination** in this launcher.
The normal `tools\launch_isaac_vr.bat` workflow remains stationary.
Save the current stage, close Isaac, keep the working SteamVR/Quest connection,
and launch from the repository directory rather than the Isaac installation:

```powershell
Set-Location 'C:\Users\Soheil\Documents\GitHub\IsaacSim-HumanoidBehavior'
$env:G1_GESTURE_WALKING = '1'
$env:G1_LOCOMOTION_INPUT = 'pointing'
$env:G1_POINTING_NAVIGATION = '1'
.\tools\launch_isaac_vr.bat
```

These variables select pointing for the normal VR launcher. Open **Policy → Humanoid**,
click **LOAD**, then **Play**. A previously
loaded stationary scene must be rebuilt; changing an environment variable during
Play cannot remove its world anchor. To return to stationary mode, close Isaac and
launch `tools\launch_isaac_vr.bat` normally, with `G1_GESTURE_WALKING` unset or `0`.

Navigation uses **Quest optical left-hand tracking**. Webcam fallback and controller
poses cannot start or sustain walking. Eye tracking and the red ray keep their
existing behavior independently: gaze direction, loss, and `hmd_forward` fallback
do not gate selection or walking. Webcam robot input is now disabled by the standard
launchers; its former arm/finger fallback remains a separate, disabled experiment.

| Action | Navigation result |
|---|---|
| Open the left hand after startup, Stop, Pause, or Reset | Clear the release requirement before choosing a destination |
| Extend the left index; curl middle, ring, and little | Show a blue pointing ray; thumb position is ignored |
| Hold the blue ray steadily on visible floor or a registered practice object for 0.6 s | Acquire a destination; cyan shows acquisition, green shows the locked target |
| Keep pointing after selection | Plan a detour if needed, turn toward the route, then walk; changing gaze does not redirect it |
| Open the left hand or lose valid hand tracking | Clear forward and turn commands; release before choosing again |
| Reach within 30 cm of the target, or encounter a blocked route | Stop and require release before a new destination |

Destinations must be **0.5–50 m** from the robot, on static floor near ground
height. Selection works in all directions around the robot; it physically turns
before moving forward when the heading difference is large. Pointing directly at a registered
practice object selects a checked floor approach in front of it. The blue ray ends
at the object; the separate floor marker is the stopping destination. Tables and
walls cannot authorize an approach. Keep the selected floor or object steady
throughout the dwell. Both
arms and fingers remain tracked during selection
and walking; the former navigation arm hold is removed.

An adaptive angular filter steadies the blue ray while responding more quickly
to deliberate direction changes. The visible ray and collision query use the same
filtered direction. The 0.6-second dwell accepts **18–30 cm** of drift, depending
on the initial target distance; its anchor and tolerance stay fixed during that
attempt. On a miss the hit marker disappears. The ray still stops at the nearest
non-robot collider, so pointing through a wall, box, or table cannot select floor.
The collision ray extends up to **60 m**, but walking destinations remain limited to
**50 m** from the robot; a visible hit can therefore be outside the permitted range.

Cruise requests are capped at **0.65 m/s**, with slowing beginning at **1.60 m**.
The previous 0.45 m/s profile and this profile request the same straight-line
speeds within 1.20 m of the target; arrival remains 0.30 m. Curved forward steering
is capped at **0.20 rad/s**. Large heading changes use a separate **0.40 rad/s
stepping-turn request**, with zero forward/lateral command. These are command caps,
not guaranteed real-world speeds. The 19 September physical baseline passed
forward walking, both turns, and stopping, before the current stepping-turn change.
Its straight phase averaged **0.488 m/s in simulation**; world-forward progress
per wall second was **0.1889 m/s**, versus **0.0825 m/s** in the earlier 0.45 m/s
run. These bounded replays do not establish operator pointing accuracy.

The robot uses forward travel and physical stepping turns; no reverse or strafe is
requested. Feet can shift the body during a turn: its position is not anchored.
A volume query checks each route segment with **0.76 m width**,
**1.5 m height**, and endpoint clearance. Meaningful yaw requests also require a
wider turning-footprint check, refreshed from the measured position. Heading must
improve by **0.05 rad within 15 wall seconds**, or navigation stops and requires
release. The watchdog resets on a new best heading improvement, turn exit,
release, reset, and route-corner changes; oscillating jitter cannot keep it active.
The current profile passed a synthetic 180° turn-and-approach replay, with **0.493 m**
maximum drift during its initial stepping turn. This does not establish every
turn, route, or loaded-transport scenario.
If a direct route is blocked, a bounded planner searches for a detour while the
robot stands still. Keep pointing during planning, or open the hand to cancel.
Only real floor with sufficient body and turning clearance is accepted. Walls,
narrow aisles, unsupported floor, and search limits can leave a destination unreachable.
New obstacles on an active segment stop the robot and require a fresh selection.
Planned detours use approximately **0.687–0.910 m half-width**, depending on the
route angle. This projects the entire world-axis turning square into the corridor
before adding a 0.15 m tracking reserve. At the start and actual route corners,
the planner adds a **0.50 m stepping-drift reserve**, producing approximately
**1.037 m half-width**. Its search tracks incoming heading so straight passages
need not satisfy the larger corner reserve at every point. These margins can
reject narrow routes; direct close-object approaches keep their earlier
braking-aware query. Earlier narrow and unprojected diagonal routes stopped
safely at a table. The corrected planner then passed a physical detour around
that table to a destination 8.53 m away, stopping 0.299 m from its target.
This replay used synthetic pointing input; it does not establish every factory
route or walking while carrying a package.
Keep the left hand in the headset's tracking area. Clearing commands requests
physical braking; it does not teleport the body or guarantee an instantaneous stop.

The start ramp uses bounded wall time from the existing teleoperation clock;
the physical gait still advances at simulation speed. Live Quest acceptance of
point recognition, stable floor selection, arrival, release, and occlusion is pending.
Walking does not consume gaze samples or change the eye tracker or its red ray.

Stop-on-tracking-loss depends on the validity reported by the XR runtime. Some
runtimes may retain a cached wrist pose or skeleton marked valid while a hand is
occluded. That can conceal the loss from the software; synthetic invalid-input
tests do not establish an immediate stop in that situation. Real Quest tests must
check hands leaving the camera field of view and temporary occlusion before this
behavior can be accepted.

For diagnostics, call `gesture_locomotion_status()` on the running Humanoid example.
The mode is `point_only`. `target`, `candidate`, and `acquisition_progress`
describe selection; `detail` explains readiness, missing input, rejected surfaces,
out-of-range destinations, blocked routes, or a latched fault. `ray_hit_path`,
`ray_hit_distance_m`, `ray_walkable`, `ray_error`, and `corridor_error` separate a
ray miss from an ineligible hit or an obstructed route.
`requested_velocity` and `filtered_velocity` contain `[forward, lateral, yaw]`
in m/s, m/s, and rad/s; `policy_mode` reports `balance` or `walk`.
`route_state`, `route_waypoints`, `route_queries`, and `route_expanded`
describe a pending or completed detour search. `hand_reserved` is false:
navigation does not freeze an arm. Invalid input zeroes
commands and requires a measured release before a fresh selection. Physics faults
pause the timeline; inspect the fault and use Reset or LOAD before continuing.

Stop invalidates the cached physics state so Play reinitializes the controller.
Pause and Stop also discard navigation intent. XR camera scheduling waits for
readiness and valid finite poses, preserving the mounted-camera mapping and gaze.
**Three Stop/Play and two Pause/Play cycles passed with real XR active and no
fault.** The reported native restart crash did not recur in those checks. This
validates that earlier restart sequence, before the point-only change. The full
point-only physical replay passed with synthetic hand input; actual Quest pointing
accuracy, occlusion, and extended-session reliability remain unverified.

**Historical V-controller result:** the 18 September pre-adjustment Quest capture kept a valid optical hand source,
but about 97% of active samples stayed below the walk actor's command threshold.
An earlier zero-command drift at about 0.197 m/s had also triggered a physics pause;
after Reset, the subsequent idle check was stable. These were separate symptoms,
not evidence that the headset source had disconnected. This capture predates the
destination selectors and does not validate the current point-only implementation.

**Stop before precision pickup.** The physical replay reached while walking,
closed and reopened the right fingers, and stopped with the arm extended. Its
extended palm remained about 9–10 cm from the requested target, so the current
controller is not accurate enough to promise precision grasping while walking.
Finger movement does not validate pickup or payload carrying. A simulation fault
pauses the timeline; use Reset or reload instead of repeatedly pressing Play.

The walking scene moves the six-object practice table to world `(2, -2)` m, retaining
its 0.92 m height, and adds four dynamic shipping cartons:

| Asset | Horizontal bounding-box size | Mass | Floor position X, Y |
|---|---:|---:|---|
| CardBox A_01 | 22 cm | 250 g | `(1.5, 1.0)` m |
| CardBox B_01 | 28 cm | 350 g | `(1.5, -1.0)` m |
| CardBox C_01 | 34 cm | 500 g | `(2.6, 1.15)` m |
| CardBox D_04 | 40 cm | 700 g | `(2.6, -1.15)` m |

These are referenced warehouse cardboard assets with gravity and collision geometry,
placed beside the central aisle. The sizes describe their largest horizontal bounds,
not cube side lengths. The scene also adds three tall handled cartons:

| Object | Body dimensions W × D × H | Total mass | Floor position X, Y | Authored handle-center height |
|---|---|---:|---|---:|
| `Box_10` | 32 × 32 × 76 cm | 250 g | `(3.5, 2.8)` m | 68.5 cm |
| `Box_11` | 40 × 32 × 88 cm | 350 g | `(3.5, -2.8)` m | 80.5 cm |
| `Box_12` | 30 × 38 × 96 cm | 450 g | `(1.35, 0)` m | 94.0 cm |

`Box_12` is the initial pickup station directly ahead of the starting robot.
Stop near its handle before reaching; longer walking routes must go around it.
All three props settle through a 5 mm initial floor gap, leaving handle centers
at **68.0, 80.0, and 93.5 cm**. The higher `Box_12` grip reduces downward arm reach
while keeping the existing body clearance and braking reserve.

Each handle has a **3.5 cm diameter**, **16 cm grip length**, and **7 cm opening**
behind it. Handle and carton are one dynamic compound body; the opening remains
open in the collision geometry. These are deliberately lightweight practice props,
not realistic loaded-carton masses. Stop walking, place an open hand around the
handle, oppose the thumb and close the fingers, then lift. Open to release.
Pickup still requires contact and friction; no fixed joint attaches the carton.
Tall-carton grasping and loaded walking need their own live validation.
Floor crouching, bimanual carrying, and reliable floor pickup are not implemented.

This mode requests **60 Hz rendering**, uses **200 Hz CPU physics**, and runs pretrained NVlabs GR00T-WholeBodyControl G1 **balance/walk
actors at 50 Hz**, running through Isaac's bundled ONNX Runtime. The actors
observe all 29 body joints and command 15 leg/waist joints; arm IK supplies the
remaining body targets. Torque-limited body PD and foot contacts matched to the
released deployment are applied only in walking mode. The referenced robot asset
and its mass properties are unchanged. Like the H1 sample, movement comes from
learned joint actuation. The current G1 weights are retained; H1's network is not
transplanted onto a robot with different joints and morphology. The balance/walk
models were trained upstream; no training pipeline is implemented in this repository.

The decoupled walking mode also applies the source controller's shoulder-roll
limits: left **0.19 to 2.2515 rad**, right **−2.2515 to −0.19 rad**, intersected with
the asset's joint limits. They apply while balancing as well as walking. Both arms
remain tracked, but the requested pose keeps the upper arms outward of these inner
limits. A target already outside the range returns gradually under the existing
speed/lead limits; contact protection may hold it rather than force it through a
surface. This affects walking-mode IK and subsequent arm-command processing only;
stationary reach, fingers, and gaze are unchanged. Physical checks of this
configuration passed destination approach and stopping phases plus a separate
final balance hold. Reaching throughout this range while walking remains unverified.

Gravity stays enabled, with no world anchor, root teleporting, station-hold or
turn-hold assistance, or kinematic fallback. Missing policy assets or incompatible
joint data fail explicitly. The weights use the **NVIDIA Open Model License**;
source/configuration uses Apache-2.0. Pinned checkpoints and settings are documented
in [policy provenance](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/robots/data/README.md).

**19 September pointing/throughput update:** **568 offline checks passed**.
Bulk hand reads, bounded 100 Hz raw arm IK, one final body PD update per physics
step, faster lossless PNG compression, and a 60 Hz walking render configuration
reduced repeated work. Input validity, contact feedback, and body torques still
update at 200 Hz. Short live observations changed from **0.255 to 0.364 real-time
factor**, with application updates changing from **23.00 to 21.77/second**.
This is about 42% more simulation progress, not real-time simulation or headset
FPS. The **0.65 m/s physical baseline passed** balance, forward motion, both turns,
and all stopping phases. Straight-release travel was **0.188 m**, ending at
**0.0138 m/s** planar speed. A separate **0.65 m/s** arm/finger replay passed with
maximum sampled palm error **9.23 cm**. The revised 3 m destination replay passed,
traveling **2.702 m** before requesting arrival stop at **0.298 m** remaining.
Three Stop/Play and two Pause/Play cycles passed with XR active. Real operator
pointing accuracy, perceived jitter, and occlusion acceptance remain unverified.
The final 15-second unmodified Quest observation found optical input and the
`hand_tracking` control source in all **134 samples per hand**, with no read or
callback errors. No fingers crossed the observer's motion thresholds during that
window, so it confirms input availability rather than moving-hand accuracy.
Earlier results below retain their original scope.

**Earlier 19 September speed/hand update:** **523 offline checks passed**. The 0.45 m/s
command replay passed straight walking, both turns, and stopping; both hands
passed a physical curl response replay. Three Stop/Play and two Pause/Play cycles
passed with VR active. A short final live sample measured 23.37 app updates/second
and 0.259 real-time factor, up from 19.08 and 0.212. Gaze behavior is unchanged;
end-to-end headset latency and loaded grasp improvement are not established.
See [the measured update](docs/humanoid-control.md#measured-update--19-september-2026).

**18 September point-only validation:** **504 offline checks passed in 9.017 seconds**.
The complete physical replay passed destination approach, arrival stopping,
hand release, explicit tracking loss, and final balance. It moved **0.6047 m**
forward and reached **0.29987 m** from its target, without a health fault or callback
error. Only navigation hand measurements were substituted; production floor and
clearance queries, blue visualization, and learned physical control remained active.
The hand reader was restored, the gaze tracker was preserved without substituting
eye input, and the timeline was paused after cleanup. The updated mode also passed
**three Stop/Play and two Pause/Play cycles in 6.291 seconds**, with three physics
initializations, fresh-release requirements, and no faults or callback errors.
XR was disabled with no connected devices in that run; this is desktop physics
lifecycle acceptance. Point-only Quest hardware, pointing accuracy, and tracking
occlusion remain operator checks.

**Historical point-and-gaze validation:** **505 offline checks passed.** A synthetic
navigation replay using the real scene queries, blue visuals, and physical policy
advanced **0.603 m** and arrived **0.29985 m** from the destination. Arrival stopping,
release, and explicit tracking loss passed. The 300-second wall-time limit expired
during the final balance hold; a separate **3.01 simulation-second** continuation
passed in **84.41 wall seconds**, ending near **0.0001 m/s** with no health fault.
The original timed-out report is retained. This does not establish a complete
uninterrupted replay pass or real Quest pointing/gaze/occlusion acceptance.
Navigation measurement overrides were restored and the existing gaze tracker was
preserved. These results predate the point-only change and do not validate it.
Actual Quest pointing acceptance, payload carrying, and arbitrary simultaneous reaching
remain unverified.

To replay the current selector against an initialized walking scene:

```powershell
python .\tools\validate_point_gaze_walking_live.py --output .\.webcam\point-only-walking-live.json
```

The validator retains its historical filename; its default output is
`.webcam/point-only-walking-live.json`. Its default wall-time budget is **600 seconds** for slow VR sessions; simulation
duration, progress, stopping, and loss checks are unchanged. The tool prints a job
UUID, saves partial progress, restores temporary navigation input overrides, and
pauses afterward. `--resume UUID` retrieves an existing job. See the
[validation record](docs/validation/isaac-sim-6.1.md) for the tested scope and artifacts.

**Historical V-controller-era validation:** the PhysX baseline passed zero-command balance, forward motion, both forward arcs,
and stopping. A separate right-arm replay passed reaching, finger closure/release,
stopping with the arm extended, and synthetic tracking loss without health faults
or new callback errors. These are simulated inputs, not physical Quest tracking,
point-only destination selection, or loaded-object tests. To reproduce the physical
controller replays against an already-loaded walking scene:

```powershell
python .\tools\validate_gesture_walking_live.py --suite all --reset --output .\.webcam\gesture-walking-validation.json
```

Run from the repository root. `--suite baseline` or `--suite reach` selects one
replay; `--port 8227` targets a nondefault Python-server port. `--reset` resets
before the first replay; `all` also resets between replays. The tool restores input
overrides and leaves the simulation paused. It prints a job UUID and polls short
requests, so the replay survives a host connection closing. To retrieve that same
job later, use `--resume UUID --output .\.webcam\gesture-walking-validation.json`
with the same `--port`; do not add `--reset`. Only one validation job can run at a
time. See the
[validation record](docs/validation/isaac-sim-6.1.md) for measurements and remaining
hardware checks.

### Apply an update to an existing session

Save your stage, restart Isaac Sim to reload Python, and LOAD a fresh example in the
selected profile. Switching between stationary and walking modes requires rebuilding
the scene because the fixed pelvis anchor changes the articulation topology. The
extension and launcher enable Kit's native hand component; if it is enabled after an XR instance already exists,
restart the **XR session** as well so that instance requests the skeletal extensions.

The standalone `g1_standalone.py` is a separate walking/hand demo, not this stationary VR
workflow. Its commands are listed under [optional experiments](#optional-moving-mode-experiments).

## Webcam alongside Quest

The webcam now **only displays the operator and body/hand landmarks** for observation
or recording. It does not control the robot, including when Quest tracking is lost.
Robot arms/fingers use Quest optical tracking or VR controllers. Gaze and camera
control are unchanged. This mode applies to current launches; it does not establish
the input configuration used in earlier published recordings.

1. Open PowerShell in the repository folder and prepare the separate environment
   and pretrained models once:

   ```powershell
   Set-Location "C:\Users\Soheil\Documents\GitHub\IsaacSim-HumanoidBehavior"
   python tools/webcam_setup.py
   ```

2. Start the display-only preview in its own terminal:

   ```powershell
   Set-Location "C:\Users\Soheil\Documents\GitHub\IsaacSim-HumanoidBehavior"
   .\tools\launch_webcam_tracking.bat --hands
   ```

   If PowerShell reports that the launcher is not recognized, check the current
   folder with `Get-Location` and run the `Set-Location` command above. Both
   launchers resolve their own files after they start.

   Omit `--hands` for body landmarks only, which costs less CPU. Use `--camera 1`
   to select a second camera. Close other applications using that camera if it
   cannot be opened. No webcam image files are recorded by this tool.

3. Position the camera to show your hands, with good lighting. In OBS, capture the
   **Humanoid webcam tracking** window instead of opening the same webcam again.
   The overlay reads **DISPLAY ONLY - robot uses Quest/controllers**. Press **Q** or
   **Esc** to close it. **C is ignored; calibration is disabled.**

`launch_webcam_tracking.bat` always adds `--preview-only`. In that mode the process
creates no UDP socket and never encodes or sends robot-input packets. It keeps local
MediaPipe inference and visible landmarks; `--headless` is incompatible with this
display-only launcher. Standard Isaac launchers force `G1_WEBCAM_ENABLED=0`, including
the controller walking profile, even if an older terminal has it set to `1`.

The old UDP sender/receiver and calibration code remain for a future manually enabled
experiment, not the current workflow. Running `tools/webcam_tracking.py` directly
without `--preview-only` retains that sender behavior; use the `.bat` preview launcher
for recording. A camera image cannot control the robot through this preview mode.

The environment and model cache live in ignored `.webcam/`. Model setup downloads
Google's pretrained task files. Inference is local; this preview sends no landmark
JSON to Isaac. MediaPipe's own package privacy terms apply to its
usage/performance metrics. See the official
[Pose Landmarker guide](https://developers.google.com/edge/mediapipe/solutions/vision/pose_landmarker/python)
and [MediaPipe package notice](https://pypi.org/project/mediapipe/1.0.1/).

## Controls

### Stationary controls at a glance

Grip/trigger manipulation and optical hand input also apply in the controller walking
profile. Its sticks control locomotion, while A/B/X/Y and stick clicks remain unused;
use keyboard B to recenter there. The face-button actions below are stationary controls.

| Input | Current behavior |
|---|---|
| Valid optical wrist and middle-knuckle positions | Move the matching arm automatically; no grip, pinch, or fist required |
| Rotate a tracked open palm | Align the robot palm anatomically, independent of its starting wrist angle |
| Bend one tracked finger | Bend that robot finger independently |
| Move thumb across the palm | Control thumb opposition separately from thumb flexion |
| Controller side grip | Hold to move/rotate that arm; release holds its pose in physical mode while valid finger input continues |
| Controller index trigger | Curl all fingers and oppose the thumb; grip alone still leaves fingers open |
| B | Recenter forward heading without saving head tilt as a camera offset |
| Y | Force both hands open; reopen/release your input before closing is rearmed |
| Headset rotation | Turn the view and visible head; rotate the eye offset around the measured neck in the stabilized robot frame |
| Left stick click | Keep the robot-mounted camera mode |
| Sticks, X/A, keyboard movement keys, gamepad locomotion, headset gait | No base movement in stationary mode |

The view follows a level, stabilized robot frame. Its neutral height comes from the authored
`torso_link/d435_link` optical marker, about **4.6 cm above** the former render-head
bounding-box midpoint. A one-time calibration after the walking actor settles adjusts
for standing height; subsequent gait bob and torso roll/pitch do not shake the view.
Robot XY travel and yaw are filtered, while the current measured HMD rotation is
applied without that filter. Head turning also rotates the neck-to-eye offset, so
looking down follows the head's eye arc instead of looking inside its mesh.
The camera checks physical-head descriptor orientation and position validity bits.
This installed Kit's raw wrapper lacks its native method, so the validated processed
descriptor is used; supported raw descriptors are preferred on other runtimes.
An invalid descriptor never falls back to an unvalidated
matrix-only read; the existing bounded dropout hold still applies.
"Unfiltered" describes this input/control path; XR runtime and rendering latency remain.

Face forward when tracking starts; **B** sets forward again. Calibration uses only
horizontal heading, so putting on a headset that started tilted cannot leave the
world permanently slanted. Actual head pitch and roll still rotate the view.
If the view faces sideways, face your intended forward direction and press **B**
on the keyboard with the Isaac window focused. Headset translation is
ignored, including during Pause. Tracking loss holds the last relative orientation.
The visible head now rotates with HMD orientation around a fixed neck pivot on the
torso. It follows the torso's position instead of the filtered camera position,
so camera smoothing cannot separate the head from the body. The comfort view keeps
its existing robot-motion stabilization and applies the HMD-driven eye arc in that
stable frame. The eye arc does not copy physical torso bob, pitch or roll.
G1 has no movable neck joint; head collision shapes stay fixed.
This mode assumes a level factory floor and does not follow ramps or stairs.
Eye tracking is unchanged. Native XR floor leveling is overridden only for the
owned robot-view profile; cleanup restores its previous setting. The earlier
rigid-mount validation does not establish comfort of the current implementation.

The current helper keeps the render-only head visible and anchored to the torso
in both camera modes. Earlier camera-following and reversible hiding helpers remain
for legacy diagnostics; production teleoperation uses neither. Physical colliders
are unchanged. A **5 cm baseline near plane** applies to the robot first-person USD
camera and native XR profile. Measured head intrusion during sway/travel increases
only that clip to clear the visible head bounds plus **15 mm**, quantized in **5 mm**
steps; it returns toward baseline when clear. The **30 cm maximum** has an explicit
diagnostic for larger intrusion and is not protection against arbitrary falls.
Very near hands or packages can disappear temporarily. Camera/HMD/gaze matrices,
head attachment/visibility, external-camera clipping and physics are unchanged.
Mode exit and cleanup restore the prior XR near-plane setting. The adaptive change
awaits live visual acceptance. Earlier fixed-5-cm validation passed 25 native XR poses and ten rendered
desktop first-person views, including 85° down and 180° yaw. The head stayed visible
and attached, with gaze and collision opinions preserved. Native per-eye visibility
and perceived headset comfort still require an operator check.

### Pickup with Touch controllers

Grip/trigger pickup also applies in controller walking unless an explicit optical-only
override is selected. In walking, controller face buttons remain unused: use keyboard
B to recenter and release the trigger to open rather than using controller Y.

1. Release trigger and **hold grip** to acquire the arm at its current position.
2. Move and rotate the controller to place the **actual robot palm/fingers** around the
   cube or cylinder on the centered practice table. Grip alone keeps fingers open.
3. Keep grip held and pull the **index trigger** gradually. It curls every digit; thumb
   opposition follows the thumb curl. Contact must enclose and support the object.
4. Keep grip and trigger held while moving the controller to lift/carry.
5. Release the trigger to open. Releasing grip holds the arm's measured pose; the
   trigger still controls the fingers, so grip release alone does not command a drop.

After **Y**, release the trigger before another pickup. Y forces the hands open even
while a trigger remains held, until an open input rearms closure. Finger-input loss
opens the hand and clears contact state; valid input can resume without an extra
open-then-close requirement unless Y is still latched.
A target marker or highlight alone does not mean the actual robot hand has reached the object.
These instructions describe physical mode. The legacy assisted mode uses its documented
0.60/0.35 trigger thresholds to attach and detach a fixed joint.

### Open hands and individual fingers

Put down the controllers and use the headset's bare-hand mode. Keep hands visible to the
tracking cameras. The runtime must supply wrist/palm and named finger landmarks, such as
`index_proximal`, `index_intermediate`, `index_distal`, and `index_tip`.

**Tracking starts from valid data, regardless of whether the hand is open or closed.**
Present an open hand, move it to guide the arm, and bend each finger separately. No activation
button or fist is required. Move the thumb across the palm to oppose the other fingers,
then **pinch or wrap around the object itself**. Physical pickup requires opposing
contacts and friction, not a whole-hand curl threshold or a fist held nearby. Open
your fingers to release. Start with the small cube and cylinder, not the larger props.

For the cube, oppose the thumb farther across the palm so its pad faces the index
pad on the other side of the object. A shallow edge pinch can slip despite closing
the fingers; adjust the actual opposing contact before lifting.

Each hand selects its input independently. Individual optical fingers use their own joint
chains. Missing data relaxes affected fingers. Loss of the arm pose stops tracking
and holds the measured arm pose in physical mode, preventing an automatic return
through the table. Valid finger input remains independent. Complete finger-input
loss commands open.
Y is accepted only from a physical controller, so a stale or emulated button on a
bare-hand device cannot force both hands open. After a controller drop, release
the trigger or open all four tracked fingers to rearm; the thumb can remain
naturally relaxed. Missing finger landmarks cannot count as that release gesture.
Tracking loss alone does not latch this requirement; valid finger input resumes
when it returns.

The Inspire hand has six driven actuators per side: four finger proximals, thumb pitch,
and thumb yaw. Distal joints follow mimic couplings. It reproduces independent digit curl
and thumb opposition, not every human knuckle angle or finger-splay movement separately.
Controllers retain trigger-based whole-hand closure and coupled thumb opposition;
that is not individual optical tracking.

### What constitutes skeletal tracking

OpenXR interaction poses named `grip`, `aim`, `palm`, `pinch`, or `poke` are not a finger
skeleton. A hand-shaped avatar, controller emulation, or `source="hand"` label alone is
also insufficient. Kit's native hand component can set that label before publishing joints.
The controller fallback therefore checks valid Touch grip poses/actions, while partially
available skeletal hands remain optical.

On the tested SteamVR connection, the runtime advertised `XR_EXT_hand_tracking`, but an
earlier Kit instance had not requested it. The new hand-component setting fixes that
application setup omission without changing the working gaze runtime. Earlier observations
were intermittent. After the user started SteamVR independently, the 12 September recording
provided 1,627 optical samples on each hand and 1,627 measured-eye samples during its last
recorded minute. This confirms working transport in that interval, not anatomical accuracy
or acceptance of later arm-control changes.

### Palm angle, arm bending, and latency

Bare hands now use an anatomical frame built from the wrist and index, middle, and little
knuckles. The robot frame comes from its fixed knuckle anchors. A flat hand therefore asks
for a flat robot palm immediately; it no longer inherits an initial 90-degree offset.
The position target is the wrist-to-middle-knuckle midpoint on both operator and robot.
Missing endpoints end arm tracking; missing transverse landmarks leave position tracking
available while withholding orientation. Finger tracking remains independent.

The arm already uses seven-joint IK. Reach has first priority, wrist alignment second,
and a comfortable default posture resolves redundant motion. A large wrist correction
cannot consume the reach's step budget. When a wrist reaches its joint limit, the
solver uses the other available joints to continue alignment without changing the
accepted palm reach. This applies to the live seven-joint solve in both stationary
and walking modes; a physically unreachable angle can still remain misaligned.
Joint limits remain enforced. Actual human elbow
swivel is not measured by hand tracking, so the robot's elbow pose is inferred.

A free-space extension replay confirmed that both arms already approach full extension:
the palm reached **48.87 cm forward of the robot base**, with about **0.28° / 0.34°**
remaining elbow bend,
no joint-health fault, and clean retraction. The report is
`_compat61/arm-extension-baseline.json`. No IK, gain, robot-dimension, or joint-limit
change was needed. Objects were moved closer instead; see the current coordinates
under [Scene and pickup behavior](#scene-and-pickup-behavior).
Targets beyond the real arm workspace cannot be reached, and full extension leaves
less freedom to align the wrist. This reach check does not establish a successful grasp.

The last uninterrupted minute of `session_2026-09-12_02-02-51` advanced 16.26 simulated
seconds in 59.992 real seconds: real-time factor **0.271**. Input filters now use bounded
wall-clock intervals to avoid multiplying filter delay by that slowdown. Joint-speed
limits still use physical simulation time. These changes do not establish real-time
performance; the full simulator and recording overhead must be measured separately.

Enable **Window → Extensions → Python Server**, keep the scene playing, and run:

```powershell
python tools/profile_teleop_live.py --seconds 20 --timeout 45
```

The profiler reports simulation speed, application updates, and control/recording callback
times. Its temporary wrappers are restored afterwards; gaze and camera are not instrumented.
Restart Isaac and LOAD a fresh example to apply the source changes before judging them.

### Next research phase

First validate light table contact and withdrawal, bilateral palm alignment, reachable
arm poses, tracking loss, repeated physical pinch/wrap/lift/release on the small objects,
and wall-clock latency. The following milestones are designs, not enabled features
or a new training pipeline.

**Possible later webcam-input study.** The sender and calibrated arm/finger fallback
are retained but disabled; the current [webcam preview](#webcam-alongside-quest) is
display-only. If webcam robot input is deliberately revisited, measure field-of-view
handover, tracking confidence, latency,
and calibration repeatability while wearing the actual headset. The hip-relative
landmarks are estimates rather than measured room depth, and neither camera can
recover a hand hidden from both views.

**Velocity and gaze intent.** Later, combine the existing gaze observations with hand
approach direction, finger closing speed, closure, and object context to infer a
gentle-to-firm grip request. These are intent cues, **not measured finger pressure**.
Keep the gaze reader unchanged. Use real timestamps, explicit tracking-gap handling,
and calibrated contact/slip feedback for any force-adaptation experiment. Compare
fixed-grip, speed-only, and gaze-plus-speed baselines on success, slip/drop rate,
contact force, and latency before training on held-out objects and sessions. No new
intent model or training pipeline is implemented yet.

## Validation

Run one live test at a time against the already-loaded application. Do not run a synthetic
replay at the same time as real-hand observation.

| Check | What it verifies | What it does not establish |
|---|---|---|
| Offline regression suite | Head rotation, release-latch recovery, contact limits, input-loss arm holding, joint armature, articulation health, and Quest/webcam priority | Headset transport, rendered behavior, or live grasp success |
| Table contact live replay | The reproduced 20-cycle close/open failure passes with a 1e-4 kg·m² hand-joint armature floor, including clean withdrawal and zero faults/base motion | Every contact trajectory, hardware tracking, or all hand orientations |
| Contact grasp live replay | Earlier smaller-object combined replay failed because the cube slipped; isolated successes retain their original configurations | Pickup of the enlarged objects, reliable cube pickup, or hardware tracking |
| Humanoid live replay | Actual IK, rigid-body physics, grip, assisted pickup/lift/release, and root stability | Default physical grasping or hardware tracking accuracy |
| Finger live replay | Measured movement of all ten digits and both thumb-opposition joints, source transitions, tracking loss | Real headset camera recognition |
| Historical fixed-camera replay | Former constant camera-to-body transform during Play/Pause and simulated head motion | Current orientation-driven eye arc or detailed compositor behavior for every runtime |
| Real-hand observer | Actual XR landmarks, optical commands, and measured robot-joint variation | Guaranteed tracking accuracy or detection from an unseen hand |

See the [dated validation record](docs/validation/isaac-sim-6.1.md) for test counts
and live results. From the repository root, use Isaac Sim's bundled Python for the offline suite:

```powershell
& "C:/path/to/isaac-sim/python.bat" tools/run_humanoid_tests.py
```

```bash
/path/to/isaac-sim/python.sh tools/run_humanoid_tests.py --isaac-sim-dir /path/to/isaac-sim
```

For the experimental physical mode, LOAD a fresh scene, initialize physics, and enable
the Python server. Test light table contact with ordinary host Python:

```powershell
python tools/validate_table_contact_live.py --timeout 240
```

The default right-hand replay uses synthetic optical input to approach an empty area
of the front table, lower the hand, command a further 1 cm downward motion, hold for
1.5 simulated seconds, and withdraw. It records contact forces, measured joints,
waist motion, and root stability in `_compat61/table-contact-live.json`. It restores
input and leaves the scene paused. A pass covers that trajectory; it does not establish
headset tracking quality or every finger/table orientation. Run live scripts one at
a time, and inspect each report's result.

Earlier open and curled right-hand runs at **1000 rad/s coupling and 0.12 rad lead**
passed with actual table contact and a
1 cm inward command. Peak waist deflection was 0.00781 rad (0.45°) with the open
hand and 0.004744 rad (0.27°) with curled fingers. Both had zero base movement and
zero callback errors. Reports are `_compat61/table-contact-production-open.json`
and `_compat61/table-contact-production-curled.json`. These results do not validate
the current **500 rad/s, 0.18 rad** defaults; their fresh-scene recheck is recorded
separately below. Real headset handling remains an operator check.

Later fresh-default right-hand open and curled trials also passed at **500 rad/s,
damping ratio 1, and 0.18 rad lead**, recorded in `_compat61/table-final-right-open.json`
and `_compat61/table-final-right-curled.json`. The transition to a left-hand trial
then exposed an automatic right-arm return through the table on input loss; the
joint-health guard paused that transition. Those isolated passes do not validate the
full sequence. The corrected handoff now passes with arm-pose holding on input loss
and predictive contact constraints enabled.

**Earlier fixed-pose table-contact checks passed sequentially in one scene**:
right open, right curled, then left open. Each ran for 12.9 simulated seconds and
withdrew cleanly. All three had zero base movement, articulation faults, and callback
errors. Maximum waist deflection across the sequence was 0.008452 rad (0.484°).
Reports: `_compat61/table-stable-right-open.json`,
`_compat61/table-stable-right-curled.json`, and `_compat61/table-stable-left-open.json`.
The following same-scene pickup run passed the cylinder but the cube slipped with
the shallow thumb profile. The cube retry passed after increasing thumb opposition;
the final fresh-scene pickup recheck nevertheless slipped the cube again. This is a
failed combined pickup validation, not a repeatable grasp result.

These table trials held each selected finger pose; they did not repeatedly close and
open the hand while loaded by the table. A later 20-cycle dynamic stress test failed
on its first closing phase at 9.8 simulated seconds, with a measured joint speed of
100.868 rad/s (`_compat61/dynamic-table-before.json`). The sudden pause therefore
reflects a real unstable joint state. The selected fix changes joint inertia while
the guard threshold remains unchanged.

The selected **1e-4 kg·m² armature floor** passed the same 20-cycle test, including
withdrawal: 29.36 simulated seconds, peak joint speed 8.294 rad/s, maximum waist
deflection 0.015026 rad (0.861°), zero root motion, and no articulation fault or callback
error. Evidence: `_compat61/dynamic-table-armature1e4.json`. Run this dynamic check
against a freshly initialized scene with the Python server enabled:

```powershell
python tools/validate_table_contact_live.py --close-open-cycles 20 --timeout 300
```

A separate test used recorded **measured arm joint positions** as smoothed,
contact-limited targets and passed 27.4 simulated seconds, with peak joint speed
15.243 rad/s, all 2,740 contact reads healthy, zero root movement, and no fault or
callback error (`_compat61/stop-fix-recorded-path.json`). This is a reconstruction
from robot motion, not an exact replay of raw optical landmarks.

The enlarged **6 cm diameter, 10 cm cylinder** passed with palm offset
`(0.003, 0.015, 0.070)` world metres: minimum lift 0.110497 m, opposing support
throughout its 2.01 simulated-second hold, and a 0.130688 m fall after release.
Evidence: `_compat61/larger-cylinder-pickup.json`. These are new-size results,
separate from the earlier 4 cm cylinder trials. The enlarged cube's first high
approach touched the top with its thumb and the side with its index; those normals
were not opposing, and the pickup failed. The lower cube approach at world offset
`(0.008, 0.013, 0.035)` also failed to establish opposing support, without instability
(`_compat61/larger-cube-side-pinch.json`). The higher `(0.008, 0.013, 0.050)` and lower
approaches both remain recorded as failed grip trials.

The stop-fix handoff at **12 September 2026, 09:58:36 UTC** restored a fresh production
scene, initialized and paused, with live input/contact readers restored. All 24 hand
armatures read approximately `1e-4 kg·m²`; the enlarged dimensions were confirmed,
markers were hidden, and no articulation fault or callback error was present.
Isaac reported an empty XR-device list. This records a clean simulation state,
not verified real Quest input. Evidence: `_compat61/stop-fix-ready-state.json`.
That snapshot predates the four additional practice shapes.

In a fresh scene with the original cube and cylinder on the front table, recheck
their pickup using:

```powershell
python tools/validate_contact_grasp_live.py --object both --timeout 300
```

This replay moves the simulated arm and fingers using synthetic optical landmarks;
production IK, contacts, and PhysX remain active. It records each phase, contact forces,
object motion, and pass/fail checks in `_compat61/contact-grasp-live.json`. It does not
reload the scene, move objects directly, or create grasp joints. On exit it restores
live input, commands a drop, and leaves the timeline paused. Open your input before
resuming after this forced-drop cleanup. Each run reports its own pass/fail status;
headset hardware is outside this synthetic test's scope.
`--object both` selects the original cube and cylinder, not the four added shapes.
A combined trial using **500 rad/s coupling, damping ratio 1, and 0.18 rad contact
lead**, with the earlier **4 cm cube and 4 cm diameter, 8 cm cylinder**, lifted the
cube at least 11.535 cm and cylinder at least 11.463 cm,
held both for two simulated seconds with opposing contact throughout, and released
them freely. This was an intermediate success: final fresh-scene reproduction failed
on the cube and does not establish reliable gripping.
Earlier rigid-coupling passes predate the table-contact repair. See configurations
and current results in
[the validation record](docs/validation/isaac-sim-6.1.md).

The later same-scene run exposed a shallow cube pinch: thumb curl `0.35` and
opposition `0.30` slipped, while the cylinder passed with an 11.4844 cm minimum lift.
The cube retry passed at thumb curl `0.45` and opposition `0.40`, lifting at least
11.3552 cm, holding with opposing contact throughout, and falling 11.3632 cm after
opening. This more opposed thumb/index pad contact remains the **exploratory cube replay
default**, but a later fresh-scene retry slipped again. It does not change human-hand
retargeting or establish a robust grasp. Cylinder defaults remain thumb curl `0.55`
and opposition `0.50`. Coupling `500/1` and the `0.18 rad` lead were unchanged.
The final fresh-scene report `_compat61/contact-stable-default-profiles.json` records
the combined failure. Its cylinder trial passed with a minimum lift of 11.4477 cm,
opposing support throughout a 2.01 simulated-second hold, and an 11.4704 cm fall after
release. All 2,943 contact reads were healthy, with no articulation faults, callback
errors, or root movement. This separates the remaining cube-grasp limitation from
the tested table-stability repair. Keep this failure alongside isolated successes
when assessing grasp quality; see [the validation record](docs/validation/isaac-sim-6.1.md).

The existing humanoid replay requires **legacy assisted mode**; set
`EX._grasp_mode = "assisted"` before loading/rebuilding its example. It expects an
attachment and does not validate default physical grasping. With the example loaded
and the Python server enabled, use ordinary Python for live replays:

```powershell
python tools/validate_humanoid_live.py --reload-example --timeout 300
python tools/validate_camera_live.py --timeout 180
```

For the full finger replay, restart Isaac Sim, LOAD a fresh example, press Play,
and wait until physics has initialized all six finger roles per hand. This avoids
reusing the post-pickup scene configuration:

```powershell
python tools/validate_fingers_live.py --timeout 420
# Shorter verification of controller transitions only:
python tools/validate_fingers_live.py --controllers-only --timeout 120
```

These replay inputs and leave the timeline paused afterward. The humanoid replay also
exercises highlight transitions. Actual robot joints, collisions, and pickup constraints
remain live. Save stage edits before using `validate_humanoid_live.py --reload-example`:
that option clears and rebuilds the example for fresh package positions.

The recorded stationary checks on 7 September 2026 included a 1,286-step humanoid replay
with a **0.1292 m lift**, unchanged root pose, and no callback errors. The full finger replay
passed **19.73 simulated seconds**, including independent 0.7 normalized targets on all ten
fingers and both thumb-opposition joints. These are historical assisted simulation
results, not acceptance of the new physical grasp mode or later hardware changes. See the
[validation details](docs/humanoid-control.md#automated-validation) for scope and measurements.

The [11 September Isaac Sim 6.1 validation](docs/validation/isaac-sim-6.1.md) passed
pickup/release, the historical fully fixed camera, and the full finger replay in an
initialized fresh scene. The finger replay failed on the right little finger when run after pickup;
the cause of that condition-dependent failure remains unresolved. An earlier
headset observation supplied no optical skeletons or unified eye gaze; the later
12 September recording confirms recovery after the user started SteamVR
independently. New palm/arm changes still await live acceptance. Gaze code and
settings were not changed.

### Real-hand observation

Press Play, wear the headset, put down the controllers, and move individual bare fingers
while running:

```powershell
python tools/observe_hand_tracking_live.py --seconds 20
```

The observer supplies no inputs and changes no timeline, gaze, or tracking settings. It
uses **wall time**, reports real pose names and validity, and compares optical targets
with measured robot-joint ranges. Motion flags indicate observed optical commands and
corresponding robot movement; they do not measure anatomical accuracy. Missing movement
can mean occlusion, a still hand, missing transport, or too few physics updates.

For the fist-only report, compare an interval with fingers open/moving separately against
one with a closed hand. If landmarks disappear when the hand opens, the input is missing
before retargeting. Increasing grasp thresholds or forcing a fake skeleton will not correct
that. If landmarks remain valid but the robot stops following them, preserve the observer
report and Kit log to investigate the control path.

Stationary CPU physics defaults to **100 simulated steps/second**, with a **90 Hz
requested rendering cadence**. Walking uses **200 Hz physics / 60 Hz rendering**;
its policy remains 50 Hz. These settings do not guarantee wall-clock FPS. Slow VR rendering stretches
simulation-time replays and motion response. See
[performance and CPU physics](docs/humanoid-control.md#performance-and-cpu-physics).

## Scene and pickup behavior

The scene uses NVIDIA's `full_warehouse.usd`. The small table is centered at
`(0.46, 0.0)`, with its top **0.92 m above the floor**. Its visual and collision
geometry are resized vertically so the feet remain grounded. The anchored robot
cannot walk to the side benches or squat to the floor.

The current physical-grasp scene spaces six distinct shapes across this centered
table. The sphere, cube, and orange cylinder form the nearer row; the
tall cylinder, flat block, and cone sit in the second row. They are lightweight
dynamic bodies with real collision and gravity:

| Color | Shape | Dimensions | Mass | Center X, Y (m) |
|---|---|---|---:|---|
| Blue | Cube | 6 × 6 × 6 cm | 60 g | 0.320, -0.160 |
| Orange | Cylinder | 6 cm diameter × 10 cm high | 80 g | 0.320, 0.000 |
| Green | Sphere | 7 cm diameter | 50 g | 0.320, 0.160 |
| Purple | Tall thin cylinder | 4 cm diameter × 14 cm high | 60 g | 0.440, 0.160 |
| Yellow | Flat rectangular block | 9 × 6 × 3 cm | 70 g | 0.440, 0.000 |
| Red | Cone | 7 cm diameter × 10 cm high | 50 g | 0.440, -0.160 |

Stationary mode sets the starting arm pose before the first physics step. This
prevents the asset's extended starting hands from striking the side objects as
the scene starts or resets. Restart Isaac and LOAD a fresh example to apply
the updated table and starting pose.

The original cube/cylinder retain their dimensions and masses. The four additions
provide different surfaces and thicknesses for practice; their pickup behavior has
not been validated. Existing cylinder success and cube limitations apply only to
their recorded trajectories, before the current position refresh. Moving objects
closer does not establish new pickup success or increase the robot's physical reach.
The varied YCB package/floor layout remains in legacy
assisted mode.

**Physical contact is the experimental default.** The earlier fixed-pose table sequence
passed after the input-loss arm-hold fix, but repeated close/open contact later failed.
The selected hand-joint armature floor now passes that same 20-cycle dynamic test;
the reconstructed recorded-motion path and enlarged-cylinder pickup also pass.
Both tested enlarged-cube pinches failed to establish opposing support without
destabilizing the robot; cube-grasp reliability remains unresolved. Earlier smaller-cube
pickup was pose/contact-path-sensitive; successful lifts did not establish repeatability.
Real headset handling is a separate check. Bounded finger drive targets close the
actual articulated digits against the object. The
first contact stores a separate closing cap for each actuator/contacted body at the
measured curl plus **0.18 rad**, converted to that actuator's range. That ceiling
stays fixed while the contact persists. Each command is separately bounded by the
request, current measured curl plus the lead, and the ceiling. This preserves
preload during gradual closing without following a finger rolling over the object.
A gap of up to **40 ms of simulation time** retains
only this command cap; missing opposing contacts clears support evidence immediately.
Opening always takes priority; fully open finger and thumb-opposition input, tracking
loss, or reset clears the caps. Thumb opposition is contact-limited even with straight fingers.
The closing limit also responds to measured contacts with scenery and other robot links,
including predictive contacts with a positive gap. Only eligible-object contacts
within 2 mm can contribute to opposing pinch/wrap support evidence. The
object remains dynamic and must be supported by contacts and friction; no hand-to-object
fixed joint, object teleport, or kinematic attachment supplies support. A candidate
highlight is guidance only. Open to release; Y forces open until your input opens and
rearms closure. Contact-based status is recorded separately from legacy attachment state.

Physical mode prepares the hand's existing mimic relationships with finite,
critically damped compliance (`naturalFrequency = 500` rad/s, `dampingRatio = 1`)
before Play. The asset's original soft settings allowed excessive thumb deflection;
the subsequent rigid `0/0` setting passed simple pickups but could destabilize the
whole articulation against the table. The current fix preserves gearing, offsets,
limits, references, and all drive settings; passive knuckles remain undriven.
Assisted mode retains the asset's original coupling. These are simulation settings,
not calibrated tendon properties or a finger-pressure controller.
The instrumented physical props stay awake so static contact forces remain observable.

Physical mode also applies an artificial armature floor of **1e-4 kg·m²** to all 24
hand revolute joints before Play. This adds joint-space inertia to reduce abrupt
acceleration of light finger links. Higher authored values and existing per-axis
overrides are respected. Passive joints remain undriven and receive no new independent
velocity caps. This is numerical stabilization, not a calibrated motor/rotor model.

Measured hand contacts against non-graspable external colliders also limit the final
arm command after smoothing. The limit blocks motion into each contact normal,
including fingertip motion caused by wrist rotation, while allowing withdrawal and
tangential motion. Graspable props normally remain outside this arm limit. During
physical decoupled walking, a measured upward normal on the hand (`normal.z >= 0.5`)
with at least **0.02 N** also limits inward arm motion into a graspable package.
Horizontal side contacts remain available for squeezing; tangential motion and upward
withdrawal remain possible. This is directional yielding, not a force controller or
proof that a shelf supports the box: top contacts with a free or tilted carton can
also qualify. Finger commands, gains, the walking policy and gaze are unchanged.
The final native carton press/withdrawal check passed, including **1,024 actual inward
requests limited by the projection** and clear withdrawal. This checks loaded contact
response, not a complete real-hand lower-and-rotate placement.
Other external colliders are treated as obstacles even if they are dynamic; the
robot's own links are excluded from this arm limit.
Loaded predictive contacts are included even at positive separation; the 2 mm
support-diagnostic threshold does not discard an obstacle that already exerts force.
This reacts to observed contact; it is not a collision-free path planner. Invalid
contact reads hold the arm at measured joints and command fingers open until healthy
readings return. Gaze, camera mounting, stationary anchoring, and hidden target spheres
retain their existing behavior.

For historical comparisons, set `EX._grasp_mode = "assisted"` on the example **before
loading/rebuilding the scene**. There is no UI mode selector. Assisted mode retains
distance-gated fixed-joint pickup and the settings below; they are not physical-grasp
success criteria. In that mode coincident attachment frames preserve relative pose,
and release/drop/tracking loss/reset remove the constraint.

| Setting | Default | Purpose |
|---|---|---|
| `_grab_assist_radius` | 0.30 m | Green candidate highlight |
| `_grab_radius` | 0.18 m | Search around the measured palm/finger center |
| `_grasp_contact_distance` | 0.09 m | Object center to nearest palm/finger link center |
| Controller close/release | 0.60 / 0.35 | Trigger hysteresis |
| Optical close/release | 0.55 / 0.35 | Mean five-finger curl hysteresis |

A green candidate can still be too far away to grasp. Gaze alone does not pick up an
object. An assisted fixed joint can support an object an unassisted hand could not;
keep mode labels when comparing recordings and do not treat the published assisted
videos as validation of the new physical mode.

Yellow gaze and green candidate highlights share prebuilt visual-only shells. Each
shell permanently inherits its carton's motion and has no collision or mass schema.
Selection changes only color/opacity inputs on a material outside the rigid body's
subtree. Original materials and all material bindings remain untouched during Play.
If ownership changes while the winning color stays the same, no USD write occurs.
Clearing the last owner makes the shell transparent, revealing the original object.
This addresses cartons returning to stale authored poses when bindings changed with
Fabric enabled; even a `full` render-purpose binding failed the physical check.
The shell implementation passed a fresh physical reset test with a 20.30 cm
authored/live pose difference and at most 1.23e-7 m motion during set/clear.
Fresh rendered captures also passed: original carton, green selection, then the
restored original appearance. See the
[validation record](docs/validation/isaac-sim-6.1.md#carton-reset-and-explicit-reset-investigation).
Gaze input, ray direction, hit selection, and highlight colors/priorities are unchanged.

## Behavioral Data Collection

Every example load creates a session under `~/BehavioralCollection/raw_sessions/`:

```text
session_YYYY-MM-DD_HH-MM-SS/
├── metadata.json
├── behavior.csv
├── hand_tracking.csv
├── gaze.csv
├── object_states.csv
├── frame_timestamps.csv
└── frames/eye_camera/*.png
```

`metadata.json` records robot/mode settings, time steps, log rates, fixed-base and grasp
configuration, and finger roles. Hand mechanics are labeled by `hand_mimic_coupling`,
`hand_mimic_natural_frequency_rad_s`, `hand_mimic_damping_ratio`, and
`hand_mimic_joint_paths`. Current physical recordings use `compliant`; earlier `hard`
recordings describe the superseded rigid setting. Physical `contact_supported` and
`contact_hand` status is separate from `is_grabbed`, which remains a legacy fixed-joint attachment field and
is false for unassisted physical objects. Sensor CSV files share `unix_time`, `sim_time`, and
`step_index` for alignment. `frame_timestamps.csv` instead contains `frame_id`, `unix_time`,
`sim_time`, `camera_name`, and `image_path`; align images by timestamps. The default
requests behavior, hand, gaze, and object rows at nominally **100 Hz in simulation
time in both modes**. Derived recording intervals account for the 200 Hz walking
physics timestep, so walking does not double these log rates. The 256×256 eye-camera PNG rate
remains approximately 10 Hz; gaze raycasts remain 50 Hz. PNG compression uses
lossless level 1 to reduce encoding time; files can be larger than earlier captures.
Frame timestamps identify saved images; wall-clock capture rates depend on runtime performance.
`get_rgba()` returns the most recently rendered image, and its timestamp is written
after PNG saving. The recorder does not store that render's original timestamp or
a per-frame camera transform, so CSV/image alignment is approximate rather than
hardware synchronization.

Hand inertia is recorded in `hand_joint_armature_floor_kg_m2`, the actual authored
`hand_joint_armature_kg_m2_by_path` map, and `hand_joint_armature_meaning`. Use the
actual values when comparing trials; the floor is numerical stabilization, not
measured hardware inertia. Earlier recordings without these fields predate this fix.

CSV buffers flush at a nominal 2.5-second simulation interval and on orderly cleanup.
One background writer handles up to eight pending batches, preserving file schemas
and row order. A full queue keeps new rows in their original buffers; orderly cleanup
drains accepted writes before starting a new session. No simulator APIs run on this
worker. Failed batches remain in `_behavioral_csv_failed_batches` with their original
paths and generate warnings; later rows for a failed file are retained rather than
appended out of order. This recovery buffer is memory, not durable storage.
An abrupt shutdown can lose queued or buffered rows. Save/review complete sessions
before changing recording schemas or training on them. PNG encoding remains synchronous;
frame timestamp rows are created only after an image saves successfully.

The contact-grasp replay writes `validation_<run_id>.json` into the active session
when one exists. It labels `source` as `synthetic_hand_replay` and records start/end
Unix time, simulation time, and physics step. Use these interval boundaries when
filtering training or analysis data: the rest of that same recording may contain
real user input. The replay report includes the marker path in `recording_provenance`.

| File | Contents |
|---|---|
| `behavior.csv` | HMD motion, robot pose, base commands, gait state, and joint states |
| `hand_tracking.csv` | Hand/controller poses, buttons, source labels, finger targets, and hand closure |
| `gaze.csv` | Gaze origin/direction, hit point/object, and explicit source |
| `object_states.csv` | Sample-object poses, velocities, grasp mode, contact evidence/health, and legacy attachment state |
| `frame_timestamps.csv` | Alignment between sensor rows and eye-camera frames |

### Finger columns in `hand_tracking.csv`

| Column | Meaning |
|---|---|
| `<side>_finger_thumb/index/middle/ring/little` | Smoothed operator curl request, 0=open and 1=closed |
| `<side>_finger_thumb_yaw` | Smoothed thumb-opposition request |
| `<side>_finger_target_<role>` | Applied curl target after physical contact limits, including `thumb_yaw` |
| `<side>_contact_supported/object/mode` | Opposing-contact support evidence, object path, and `pinch`/`wrap` classification |
| `<side>_hand_closure` | Mean curl across the five fingers, excluding thumb opposition |
| `<side>_finger_source` | `hand_tracking`, `controller`, or `none` |

Optical curl sums adjacent bone bends from the metacarpal to the tip. Full-flexion references
are 150° for fingers and 95° for the thumb; angles beyond 180° do not reverse the resulting
curl. Thumb opposition uses a palm-local frame. Missing fingers relax independently.
The request columns describe smoothed operator input, and target columns describe
commands sent to the robot after contact limits; `behavior.csv` joint
states describe its measured response. Final arm joint targets, walking-policy joint
actions, and body motor efforts are not in the current CSV schema. Hand poses alone
therefore do not specify the full action applied to the robot.

### `behavior.csv` schema

| Column group | Columns | Description |
|---|---|---|
| **Timestamps** | `unix_time`, `sim_time`, `step_index` | Wall-clock (Unix epoch, float), simulation time (s), sample counter |
| **HMD position** | `hmd_pos_x`, `hmd_pos_y`, `hmd_pos_z` | Headset position (m), normally in the runtime's physical tracking frame; see coordinate-frame caveat below |
| **HMD orientation** | `hmd_qw`, `hmd_qi`, `hmd_qj`, `hmd_qk`, `hmd_yaw` | Quaternion + extracted yaw (rad) |
| **HMD velocity** | `hmd_vel_x`, `hmd_vel_y`, `hmd_vel_z`, `hmd_horiz_speed` | Filtered velocity (m/s) and horizontal speed magnitude |
| **Gait signal** | `gait_filtered_h`, `gait_vel_sign`, `gait_horiz_gate`, `gait_output`, `gait_pulse_rem` | Internal gait detector state |
| **Step event** | `step_event` | `1` on the exact sample when a footfall is detected, `0` otherwise |
| **Robot pose** | `robot_pos_x/y/z`, `robot_qw/qi/qj/qk`, `robot_yaw` | G1 base world pose |
| **Commands** | `cmd_forward`, `cmd_lateral`, `cmd_yaw` | Locomotion commands driving the base (m/s, rad/s) |
| **Joint states** | `j_<joint_name>_pos`, `j_<joint_name>_vel` | Position (rad) and velocity (rad/s) for every one of the G1's 53 DOFs (29 body + 24 finger) |

The HMD reader prefers the runtime's physical `get_pose()`/`get_raw_pose()` data and falls
back to a virtual-world pose when necessary. The cached HMD sample has no frame/source
column, so recorded HMD coordinates are not guaranteed to share the robot's USD Z-up
world frame. Confirm the actual pose source and transform before combining these columns
with robot or object coordinates; derived HMD velocity/yaw require the same care.

Stationary sessions have zero base locomotion commands. HMD features and the retained gait
columns must not be interpreted as evidence that the robot walked. For manipulation learning,
align hand inputs and targets with measured joints, object states, gaze source, and frames.
The [`learning/`](learning/) scaffold provides the downstream data/model workflow; it does
not replace inspecting the session metadata or verifying hardware input quality.

### Gaze source and camera frames

Each gaze row identifies `eye_tracker`, `hmd_forward`, or an unavailable source. HMD-forward
is a fallback intent direction, not measured eye gaze. Raycasts run at 50 Hz in simulation
time; recorded rows may reuse the latest hit between raycast ticks. Tracking loss clears
cached hits. Camera frames use the robot-mounted view in the current stationary mode.

## Quest Pro Eye Tracking (optional)

`eye_gaze_tracker.py` reads the runtime's combined ("unified") OpenXR eye-gaze
pose (`XR_EXT_eye_gaze_interaction`) — already the runtime's calibrated fusion
of both eyes — raycasts it into the PhysX scene, and draws a **thin red ray
from your eyes to the gazed point** with a **large blood-red marker sphere** at
the collision. The per-eye devices are deliberately not mixed in: on
SteamVR + Steam Link their poses carry a head-like orientation that biased the
ray toward the view center when gazing near straight ahead. The sample boxes
and the ground plane are physics colliders, so both are valid gaze targets. On
top of the visuals:

- The looked-at sample box is tinted yellow.
- Every change of gaze target prints a live terminal line, e.g.
  `[EyeGaze] looking at sample box Box_03 @ (5.21, -0.44, 0.31) m, 3.80 m away`
  (fires on transitions only, so the terminal stays readable).
- The latest raycast sample feeds `gaze.csv` at nominally 100 Hz in both stationary
  and gesture-walking modes; raycasts remain 50 Hz.
  `gaze_source` is `eye_tracker`, `hmd_forward`, or blank when unavailable.
  Robot hits are excluded and tracking loss clears the cached hit immediately.

### Verified working setup (SteamVR + Steam Link)

> ⚠️ **The verified eye-gaze setup uses Steam Link, connected and left connected.**
> The gaze has to reach the PC as `XR_EXT_eye_gaze_interaction`, and on this rig that has
> only ever happened while the Steam Link driver was the one carrying the headset —
> its log line `Client HMD type (3) supports eye tracking, creating input component`
> is present in every working session and absent from every broken one. Start Steam Link
> **before** Isaac Sim and leave it up: in the broken sessions Steam Link had already
> disconnected minutes before the VR session began.
>
> An earlier version of this document claimed Meta's PC runtime "never" exposes the
> extension over Link. The logs on this machine do not support that: the extension is
> enabled and `/user/eyes_ext` is an active OpenXR device in the failing sessions too.
> An active device alone does not establish that usable gaze poses reached Kit; the
> streaming path and action bindings must also work.

1. **Headset:** Settings → Movement tracking → **Eye tracking: ON** (grant the
   permission and run the eye calibration once).
2. **Headset:** Settings → Privacy & Safety → App permissions → **Eye tracking →
   allow Steam Link**.
3. **Steam Link app settings** (on the headset): **"Share eye tracking data to
   other apps on this PC": ON** — off by default, and the switch most people miss.
4. **PC:** set SteamVR as the active OpenXR runtime (SteamVR → Settings →
   OpenXR → *Set SteamVR as OpenXR runtime*), connect via Steam Link, then launch
   `isaac-sim.xr.vr.bat`.

On success the console logs `[EyeGaze] ray source: real eye tracking (unified gaze
device)` — and it logs it whenever gaze comes good, including mid-session, so you can put
the headset on, fix the toggle, and watch the line change without restarting Isaac Sim.
Kit registers the eye device as `/user/eye/unified`; the pose name in this build's
manifest is **`gaze_ext`** (`gaze` is kept as a fallback for other runtimes).

### Eye-tracking checks

- `xrCreateInstance ... XR_ERROR_API_VERSION_UNSUPPORTED` for API 1.1 at startup
  is **harmless** — Kit retries and creates the session with OpenXR 1.0.
- **`python tools/check_eye_tracking.py`** answers "is eye tracking reaching Isaac Sim?"
  in a second, without launching anything: it reads the OpenXR runtime from the registry,
  the SteamVR share setting, the Steam Link driver log, and the newest Kit session log, and
  tells you which link is broken. Watch the *date* on the Steam Link line — a stale "ok"
  from a previous day is the usual trap.
- If no gaze arrives for ~3 s of play, the tracker prints the numbered fix list above
  plus **the full list of XR devices the session can see**, on stdout where you will
  actually see it. If `/user/eye/unified` is missing, unified eye gaze is unavailable
  to Kit. Recheck steps 1–3 and the runtime/action bindings; the missing device alone
  does not identify which part failed. When a valid headset pose is available,
  `gaze.csv` falls back to `hmd_forward` rows, and `gaze_source` records the source.
- A visible ray can come from either real eye gaze or the HMD-forward fallback.
  Check the source log or `gaze_source` column to distinguish them; early-session
  poses may be unavailable until tracking becomes valid.

Toggles in `HumanoidExample.__init__()`:

```python
self._eye_gaze_enabled = True             # master switch for the tracker
self._eye_gaze_ray_visual_enabled = True  # red ray + hit marker in the scene
```

## Troubleshooting

### Hand detection starts only when making a fist

This remains a reported hardware/input issue, not a resolved feature. The application reads
valid optical skeletons with an open hand and does not gate finger updates on closure. A fist
only requests pickup. Run the [real-hand observer](#real-hand-observation) during open-hand
and closed-hand movement. A raw `hand` source with only interaction poses, or poses whose
validity flags are zero, is not usable optical finger data.

Verify that the headset is worn, bare hands are visible, and its hand-tracking/automatic
hand-controller switching mode is active. Keep the working SteamVR/Steam Link eye-gaze
configuration while diagnosing missing landmarks. The confirmed Kit startup setting is:

```text
/xr/openxr/components/omni.kit.xr.openxr.ext.hand_tracking/enabled = true
```

The launcher/extension already supply it. An existing XR instance needs an XR-session restart
to request the extension; this does not by itself guarantee the streaming app supplies hands.
A valid source plus wrist/finger landmarks must still appear.

### Grip/trigger stopped working after enabling hand tracking

Kit can temporarily label Touch devices as `hand` while exposing only generic interaction
poses. The updated classifier retains controller fallback only when a valid world grip pose
and trigger/thumbstick components are present. Partial real skeletons remain optical so
occlusion cannot convert stale button data into a grab. Restart after source changes and run
the short controller replay to check this path.

### The robot or camera still moves like the old version

Confirm that the loaded extension comes from the updated checkout. Save the scene, restart
Isaac Sim, and LOAD a fresh example. Stationary mode authors a fixed world-to-pelvis anchor;
an existing moving scene is not converted by changing a Python string in a live instance.
The default `robot_head` view uses a level, stabilized robot frame at fixed optical
height while following headset pitch/roll and relative heading. **B** resets heading;
it never stores headset tilt as a horizon offset and does not
change eye-gaze calibration. The left stick cannot enable room-scale camera motion.

### Isaac window exits unexpectedly

The reported unsolicited GUI exits remain unresolved. The latest affected process's
log, `kit_20261111_223503.log`, ends at **12 November 2026, 04:10:10 UTC**
(11 November, 11:10:10 pm Eastern) with native component cleanup interleaved with
XR camera updates. The local passive record `output/isaac_shutdown_events.jsonl`
contains its diagnostic-installation entry but no captured Python quit/restart event.
A bounded Windows Application/System event review found no matching application
crash or hang report, and no new local crash dump was found. Earlier XR errors
reported an invalid anchor matrix and invalid swapchain/composition resources;
their occurrence several minutes earlier does not establish the cause of the exit.

This is separate from a walking guard pausing the timeline while Isaac remains open.
The evidence does not identify the caller or exit reason, and the facial/gaze fixes
do not establish that this GUI-exit problem is fixed. Retain the affected Kit log
under `C:/Users/Soheil/.nvidia-omniverse/logs/Kit/Isaac-Sim XR VR/6.1/` when investigating
another occurrence.

### Walking pauses after looking away near a box

The later recorded pause occurred **9.54 simulation seconds after release**, while
the robot remained upright and box contact was active. Over the guard's window,
net root speed was **0.182 m/s**, foot-centroid speed **0.183 m/s**, and stance
excursion **0.151 m**. This was the support-aware residual-motion guard, separate
from the removed four-second gaze settling timer; the recording does not establish
whether arm contact or the walking controller caused the drift.

With zero movement requested, the translation guard allows **1.5 simulation
seconds** for braking, then requires a **0.4-second** sustained-overspeed interval,
net root and support speeds both above **0.10 m/s**, and support excursion above
**0.15 m**. The independent fast-runaway guard pauses baseline-profile root speed
above **0.8 m/s** or yaw speed above **1.2 rad/s** sustained for **0.25 seconds**.
The experimental scale-3 gaze/facial profile expands only this fast envelope to
**2.34 m/s** and **1.60 rad/s**, so its intended faster commands are not automatically
classified as runaway. The zero-intent root/support drift conditions above and the
fall guards remain unchanged.

Inspect `EX.gaze_locomotion_status()['last_motion_fault']` for the retained reason,
commands, signed velocities, support measurements and bounded contact summary.
It survives Pause/Reset on the same example; cached arm/contact and actor fields
are labeled as preceding the failing callback. Use **Reset** after a latched fault;
Play alone does not clear it.

The revised stopping feedback passed **1,019 offline regressions in 12.521 seconds**
and a **68.75-simulation-second** recorded-input replay over **13,750 normal physics
ticks**. In the final two seconds, the root-position envelope was **3.09 mm** and
foot-centroid envelope below **0.001 mm**; final native root speed was **0.00438 m/s**.
At 1.4 seconds after a zero request, net support travel was **2.15 cm**, versus
**7.18 cm** in the baseline; both runs passed. The candidate replay included earlier
bimanual support of Box 21 and a **1.87 cm** lift, but late contacts were only with
the shelf. It did not demonstrate sustained payload support or reproduce the
original late Box 20 fault at 9.54 seconds after release. These results do not
establish that the original contact failure is fixed. The separate higher-speed
four-direction check passed with synthetic eyes and neutral arms, as described
above; it does not extend the payload evidence.

Inspect `EX.gaze_locomotion_status()['stop_feedback']` for the correction and
effective actor input. The `behavior.csv` fields `cmd_forward`, `cmd_lateral` and
`cmd_yaw` record the ordinary filtered request and omit this separate corrective
actor input; a zero value there does not establish that the actor received zero.

### Touching the table bends the robot or pauses physics

Earlier table-contact stops corresponded to measured joint-speed faults, including a real
ring-joint observation above 108 rad/s. They are not merely missing hand input or a
false pause flag. Earlier fixed-pose table passes did not exercise repeated close/open
motion. The selected fix adds a **1e-4 kg·m²** armature floor before Play and passed
the reproduced 20-cycle close/open stress test. Passive finger joints remain undriven,
and gaze, camera mounting, and the pause threshold are preserved. This pass covers
that trajectory; real headset handling and other contact paths are outside its scope.

Restart Isaac after source changes and LOAD a fresh example. The updated physical
mode uses compliant hand couplings and removes inward arm commands at measured
scenery contacts. Test with an open hand over an empty table area: lower it gently
until the fingertips touch, slide a short distance along the surface, then lift away.
Repeat with each hand. The arm may stop short of your real hand's target while the
surface blocks it; withdrawal should remain possible. Do not judge table behavior
from a previously loaded rigid-coupling scene.

Release the controller grip or briefly hide the tracked hand near the table. Physical
mode should hold that arm's measured pose instead of returning to rest. Missing
finger input opens the hand; a still-valid trigger continues to control finger curl.
Reacquire tracking or hold grip again to resume arm movement.

An articulation-health fault automatically pauses the timeline before further
teleoperation updates. **Use Reset or reload the scene before continuing**; pressing
Play alone does not clear the fault. Keep the console's joint/fault message if it
recurs. The health guard detects invalid/nonfinite state, absolute joint angles over
20 rad, joint speeds over 100 rad/s, or joint-limit overshoot over 0.35 rad. These
bounds detect solver failure; they are not normal movement targets or hardware limits.

### A highlighted object will not lift

Physical mode does not attach highlighted objects. Use the small cube/cylinder and place
the thumb opposite the contacting fingers; pinch or wrap around the object before lifting.
Hold grip and use the trigger for controller closure. Open/release after Y to rearm;
tracking loss alone opens and clears contact state without latching a rearm requirement.
Check actual contacts and finger travel; a marker cannot
pull an object to the hand. In legacy assisted mode only, compare the actual hand/object
distance with the attachment thresholds above.

### Movement is slow or a replay times out

A fixed 0.01-second physics step is simulation time, not proof of 100 wall-clock updates each
second. VR rendering, recording, and hardware load can slow the loop substantially. Compare
`wall_seconds` and `simulated_seconds` in observer/replay reports and see
[performance and CPU physics](docs/humanoid-control.md#performance-and-cpu-physics).
Use a longer replay timeout or the controller-only check; a timeout without callback errors
is not evidence of a failed joint drive.

### Inspect an already-running session

The project launcher enables the Python server. In an existing app, it can also be enabled
from **Window → Extensions → Python Server**. Run these read-only checks from the repository root:

```powershell
python tools/kit_exec.py "print(EX.describe_xr())"
python tools/kit_exec.py "print(EX._eye_gaze_tracker.describe())"
python tools/check_eye_tracking.py
python tools/observe_hand_tracking_live.py --seconds 20
```

`EX` resolves to the loaded `HumanoidExample`. Logs are under
`~/.nvidia-omniverse/logs/Kit/Isaac-Sim XR VR/6.1/` for the new default installation
(`6.0/` contains earlier sessions). Read the newest log and preserve the first
error, rather than only the repeated downstream exceptions:

```powershell
rg -n 'EyeGaze|\[G1\]|hand_tracking|py stderr|Error' "C:/path/to/kit_current.log"
```

Use `tools/launch_isaac_vr.bat --xr-verbose` on the next launch for OpenXR initialization
information. Check log dates; a successful old Steam Link connection does not establish
that the current session receives gaze or finger data.

## Optional moving-mode experiments

The supported entry point for the new physical experiment is
[Experimental gesture walking](#experimental-gesture-walking). The choices below
describe the retained **legacy** paths; they are separate from strict physical
gesture walking and do not validate balance with moving arms or payloads.

### Locomotion choices

The interactive default in `HumanoidExample.__init__()` is:

```python
self._g1_locomotion = "stationary"
```

Legacy alternatives are `policy` and `kinematic`; rebuilding the scene is required to
change the fixed-base configuration. Without strict physical locomotion, `policy`
runs Unitree's recurrent twelve-leg-joint actor at 50 Hz; `kinematic` integrates a
commanded base pose while holding posture. Kinematic fallback belongs only to this
legacy assisted path and provides no dynamic balance controller. The gesture launcher
instead selects the decoupled balance/walk policies and fails explicitly on policy errors.

Policy integration depends on joint-name mapping, trained observation scales/gains,
command limits, and resetting recurrent state. The actor's training joint order is not
PhysX's articulation order. Its command limits are 0.8 m/s forward, 0.5 m/s lateral, and
1.57 rad/s yaw. Historical travel/turning measurements in earlier revisions do not qualify
these modes for current manipulation loads. See
[locomotion implementation](docs/humanoid-control.md#locomotion-and-lifecycle).

In these legacy moving modes only, keyboard Up requests forward, Left/Right yaw, and Down brakes
translation. XR left-stick axes request forward/reverse/strafe; right stick and X/A request
yaw. Headset gait remains disabled by default. Enabling `_headset_gait_enabled` cannot move
the robot while locomotion remains `stationary`.

### Standalone walking/hand demo

From the Isaac Sim install directory:

```powershell
$demo = "C:/path/to/IsaacSim-HumanoidBehavior/source/standalone_examples/api/isaacsim.robot.policy.examples/g1_standalone.py"
.\python.bat $demo --device cpu
.\python.bat $demo --device cpu --headless --seconds 20
.\python.bat $demo --device cpu --locomotion kinematic
.\python.bat $demo --device cpu --hand ThreeFinger
```

Its flags are `--headless`, `--seconds N`, `--locomotion policy|kinematic`,
`--hand Inspire|ThreeFinger|None`, `--device cuda|cpu`, and `--test`. The standalone script
still defaults to `policy` locomotion and CUDA if not overridden. It is a separate demo;
it does not provide the full stationary VR scene and behavioral collection flow above.

### Retained moving-camera modes

`head_compose`, `stage_anchor`, `custom_anchor`, and `camera_lock` are historical experiments
for a moving avatar. Physical-head calibration, alternate camera conventions, headset-height
offsets, and gait stabilization belong to those paths. They are bypassed by stationary mode,
which uses a stabilized robot mount and an eye arc driven by headset orientation.
Its **B** action only resets horizontal heading. Do not apply old room-scale calibration or
camera-cycle advice to the current default.

## Source reference and tuning

| File | Responsibility |
|---|---|
| [`humanoid_example_extension.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example_extension.py) | Registers the Humanoid example and builds its profile-specific instructions |
| [`humanoid_example.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py) | Scene, hand/controller input, IK, pickup, camera mount, recording |
| [`g1.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/robots/g1.py) | Standing anchor, robot joint drives, optional locomotion |
| [`g1_decoupled_policy.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/robots/g1_decoupled_policy.py) | Paired balance/walk actors, 29-joint observations, 15 leg/waist actions, and history |
| [`g1_foot_contacts.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/robots/g1_foot_contacts.py) | Walking-only foot contact compatibility; preserves referenced asset mass properties |
| [`validate_gesture_walking_live.py`](tools/validate_gesture_walking_live.py) | Reproducible PhysX walking and right-arm acceptance replay |
| [`point_gaze_navigation.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/point_gaze_navigation.py) | `PointNavigation`: left-index floor dwell, destination locking, release, and bounded velocity commands; filename retained for compatibility |
| [`point_navigation_scene.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/point_navigation_scene.py) | Blue visuals, real floor/object approaches, segment clearance, and turning footprints |
| [`factory_route.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/factory_route.py) | Bounded incremental detour planning over verified floor |
| [`comfort_camera.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/comfort_camera.py) | Robot XY/yaw stabilization and fixed neutral optical height; no HMD filtering |
| [`tall_packages.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/tall_packages.py) | Lightweight tall cartons with physical handles |
| [`xr_pose.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/xr_pose.py) | Shared world-pose validation and time-based smoothing |
| [`material_highlights.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/material_highlights.py) | Preauthored visual shells for gaze/hand colors; avoids binding edits on running rigid bodies |
| [`grasp_controller.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/grasp_controller.py) | Contact-limited closing and eligible-object pinch/wrap support diagnostics |
| [`grasp_contacts.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/grasp_contacts.py) | Prepared PhysX contact reader for hands, object/scenery identities, and reader health |
| [`arm_contact.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/arm_contact.py) | Constrains final arm commands against measured scenery-contact normals |
| [`articulation_health.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/articulation_health.py) | Detects unusable joint states and supplies a reason for latched simulation pause |
| [`eye_gaze_tracker.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_gaze_tracker.py) | Existing unified-eye gaze, raycasts, and visualization |
| [`behavioral_csv_writer.py`](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/behavioral_csv_writer.py) | Bounded background CSV writes; no simulator API access from the worker |
| [`tools/`](tools/) | Host-side offline tests, live replays and read-only inspection utilities |

The principal finger defaults are `_finger_smoothing=0.35`, `_finger_control_enabled=True`,
and the open/close thresholds listed above. Robot-side finger drive defaults are
`FINGER_STIFFNESS=20.0`, `FINGER_DAMPING=0.6`, `FINGER_MAX_EFFORT=10.0`, and
`FINGER_MAX_VELOCITY=8.0` rad/s. Only the six driven joints per hand receive position targets;
driving mimic joints separately fights their coupling. These simulation settings do not
specify hardware actuator limits.

Recording intervals are derived from physics frequency. Review metadata and timestamps
after changing them. Keep tuning localized to the subsystem under investigation; missing
skeletal input does not call for changing gaze or widening pickup distance.

## License

This file is a modification of NVIDIA Isaac Sim source code and is licensed under the **Apache License 2.0**, the same license as the upstream repository.  
See [LICENSE](LICENSE) for the full text.

Original copyright: © 2020–2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.  
Modifications: © 2026 Soheil Sepahyar.

The NVIDIA GR00T balance/walk weights use the **NVIDIA Open Model License**; their
source/configuration uses **Apache-2.0**. The older twelve-leg-joint Unitree RL Gym
checkpoint retains its **BSD 3-Clause** provenance; see
[robots/data/README.md](source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/robots/data/README.md)
and the linked upstream sources/licenses. Robot and environment assets retain their respective
NVIDIA/asset-provider terms.
