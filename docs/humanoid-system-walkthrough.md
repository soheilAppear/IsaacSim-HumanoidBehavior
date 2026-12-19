# From a hand movement to a scored G1 delivery

A person can steer the G1 while both hands hold a carton. Three questions matter when debugging a trial.
Which input requested motion? What did the simulated joints actually do? Did the carton reach the shelf?
The controller, the physics engine and the delivery observer answer those questions separately.

## What this project added

The shared ancestor with Isaac Sim's `release/6.1` branch is the [6.0 GA humanoid example][baseline].
It drives an H1 flat-terrain policy from keyboard commands. This fork keeps the example lifecycle
and adds G1 control, a stabilized headset view, optical and controller manipulation, gaze and facial
steering, synchronized behavioral recording and a scored warehouse task. The Windows launcher uses
the checkout's extension in an installed Isaac Sim 6.1 application.

The [balance and walking networks][weights] are NVIDIA's released GR00T Whole-Body Control actors.
The project contribution is how the application divides control between those actors and the operator,
accounts for physical contact and measures the outcome. The code comparison establishes what changed
in this fork. Establishing a research first or a performance advantage would require separate evidence.

## Follow one physics update

Start in [`humanoid_example.py`][host]. For an eye-driven command, see the
[gaze and squint walkthrough](gaze-and-squint.md). Line ranges refer to
[the reviewed source at `3c39c537`](https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/tree/3c39c5373f1b7bbcbeb05c23174db4e728430df5).
The method names are useful search terms after edits.

| Lines | What executes and why |
| --- | --- |
| 224–319, 811–873 | `__init__` chooses the input profile and physics rate. Stationary and gaze preview anchor the pelvis at 100 Hz. Physical walking uses a free base at 200 Hz. Switching between them requires rebuilding the scene. |
| 1623–1669 | `setup_scene` saves the app's physics settings, enables Fabric, creates the floor and work surfaces, then places objects and prepares highlight geometry before physics starts. |
| 1670–1691 | Create the G1 with Inspire hands, configure physical grasping and add the camera and controls. Direct physical walking enables gravity compensation on the arms. |
| 1692–1782 | `setup_post_load` connects the keyboard and XR devices, initializes optional face and eye input, flushes the previous session and starts a new recording when enabled. |
| 1783–1817 | Zero the command buffers and subscribe to the timeline, camera updates and post-physics events. The warehouse launcher also requests the delivery observer. |

The key ordering is in [`on_physics_step` and `_advance_physics_step`][tick].
The callback reads the state **after** a physics step and prepares targets for the **next** one.

| Lines | What happens during the callback |
| --- | --- |
| 2170–2188 | Cache shared hand samples for this callback. The `finally` block discards them even on a fault. |
| 2189–2218 | Reject invalid time steps, pause on a latched fault and invalidate stale physics views. |
| 2219–2234 | Check articulation health and balance, update the input clock and select a movement command. |
| 2235–2247 | Combine allowed inputs, brake translation if requested, bound each axis and check for unintended motion before smoothing the request. |
| 2248–2263 | Compute any stop correction separately. Run the body controller and defer motor effort calculation when the arms still need to update. A locomotion failure pauses physics. |
| 2264–2277 | Read contacts and drive fingers first. Arm and grasp logic can now use this tick's closure evidence. An arm update exception deactivates both hands. |
| 2278–2287 | Compute the combined body efforts once using the final arm targets. A motor failure pauses physics. |
| 2288–2300 | Update the headset view, refresh the gaze observation and collect data. Each operation reports errors independently. |
| 2301–2319 | On the first valid callback, initialize the robot, map the arm joints and set the camera. Normal control starts on a subsequent callback. |

## From controller input to motor effort

In [`_update_controller_command`][dispatch], the gaze profile first offers one ray to the facial
integration. When that integration handles the tick, the caller returns. Otherwise it selects hybrid
or gaze-only control. The dedicated controller profile enters a separate stick reader.

For a concrete example, use the [controller walking launcher][controller-launch] and center both sticks.
Then move only the left stick forward to 0.575.

| Source | Calculation |
| --- | --- |
| [`humanoid_example.py` 8232–8283][sticks] | Require tracked controller grips and finite stick actions. Switching to optical hands invalidates residual controller actions. |
| [`controller_locomotion.py` 41–111][controller] | Require neutral at startup and after tracking loss or a callback gap over 0.25 wall seconds. Remove the 0.15 dead zone. |
| [`controller_locomotion.py` 112–127][controller] | Forward becomes `(0.575 - 0.15) / 0.85 = 0.5`. Negate horizontal stick axes for body-left and yaw-left, then cap diagonal translation at unit magnitude. |
| [`humanoid_example.py` 8284–8294][sticks] | The controller profile's 0.65 m/s forward cap gives a 0.325 m/s request. Returning both sticks to neutral clears the filtered base command. |
| [`g1.py` 936–1010][policy-step] | Map observed joints and driven joints separately. At a scheduled 50 Hz update, express angular velocity and gravity in body coordinates and read measured joint motion. |
| [`g1_decoupled_policy.py` 257–291][infer] | Build one 86-value frame. Six frames make 516 inputs. Select balance or walk by command magnitude, validate 15 outputs and convert them into leg and waist position targets. |
| [`g1.py` 812–868][efforts] | For all 29 body joints, compute stiffness times position error minus damping times velocity. Add optional gravity compensation to the 14 arm joints, clip torque per motor and write the efforts. |

The requested velocity can differ from travel. Check the change in robot position and heading over
simulation time before reporting a walking speed. Even at zero command the physical actor must balance.

## How hands and the headset stay independent

| Source in [`humanoid_example.py`][host] | What it controls |
| --- | --- |
| 7365–7407 | `_update_g1_fingers` reads physical contacts even during XR loss. Complete loss of input clears finger state and commands opening. |
| 7408–7438 | For each hand, prefer optical curls, then an eligible trigger. Standard launchers disable the optional webcam fallback. Check for explicit release before smoothing. Keep requested and contact-limited curls separate. |
| 7439–7456 | Send both hands' contacts and intent to the [bimanual monitor][bimanual]. It looks for sustained opposing contacts on the same object. It estimates vertical support capacity separately. |
| 7457–7521 | Check the release latch and measurement validity. Convert a common angular limit into a per-joint fraction of travel to bound closing at contact. |
| 7224–7290 | `_update_g1_arms_from_hand_tracking` checks arm ownership and selects each arm's source. Optical hands provide a palm pose. The controller grip establishes a relative movement reference. Switching sources clears old reference poses. |
| 7291–7329 | Compute palm targets and solve inverse kinematics, the conversion from a desired hand pose to joint angles. Hold inactive arms at a captured pose in physical mode, smooth the angles and constrain inward motion at contacts. |
| 7330–7364 | Releasing the grip clears the arm reference. A valid trigger can keep the fingers closed while the arm holds position. |
| 2982–3041, 3716–3737 | Remove the headset's initial heading while preserving pitch and roll. Rotate the visible head around the neck, then express the eye's arc in the stabilized robot frame. Physical room translation is excluded. |
| 3826–3866 | Use the [comfort filter][camera] for robot travel and heading. A calibrated eye height removes vertical gait bob on the level factory floor. |

The [arm solver][ik] has a useful debugging sequence. Lines 6557–6614 compute palm position error in world
coordinates. Lines 6615–6655 select the correct Jacobian rows and columns for the fixed or floating base
and account for the palm's offset from the wrist. Lines 6656–6728 solve for a bounded reach, retrying
with the remaining joints when one hits a limit. Lines 6729–6840 use the remaining freedom to rotate
the wrist and bias the arm toward its default posture. The four-joint fallback at 6922–6985 handles
position only. A hand that reaches the right point with the wrong wrist angle warrants checking that path.

## What earns a delivery

The [warehouse launcher][delivery-launch] enables the challenge on top of facial and gaze control.
The [observer][observer] derives the destination from shelf dimensions, checks the identity of
`Box_20` and runs after the hand update. It reads either single-hand support, bimanual support or
a legacy assisted attachment. The [floor arrows][signs] guide the operator visually.
The scorer does not drive the robot or require the operator to follow a particular route.

The destination's `target_half_extent` describes the outer center bounds
of the painted pad. The [rotated footprint check][delivery-update] projects
the actual carton onto X and Y. For example, a 6 cm Y offset plus a rotated
9 cm half-width fits the 16.45 cm half-extent. The same offset plus a 12 cm
half-width overhangs. The observer requires the full footprint to fit
through release and settling.

| [`carton_delivery.py`][score] | Condition for progression |
| --- | --- |
| 102–126 | Ignore other cartons. Reset on a missing pose, a gap above 0.25 simulation seconds or an implausibly large position jump. |
| 127–137 | Establish support within 15 cm horizontally and 3.5 cm vertically of pickup. Lift at least 5 cm there to enter `carry`. Timing begins after this transition. |
| 138–149 | Accumulate progress toward the target between consecutive supported observations. Check that the carton entered the bay with support. |
| 150–160 | Require at least 10 cm of supported progress, a footprint that fits and a supported set-down near the deck. Release upright within 1.5 cm of the target center height. |
| 161–174 | Require continuous settling for 0.60 simulated seconds, with translation at most 0.025 m/s and rotation at most 0.15 rad/s. Latch `delivered`. |

[`WarehouseDelivery.update`][delivery-update] checks tilt within 12 degrees, includes rotated overhang
and saves elapsed time and horizontal placement error. It samples after at least 1/30 simulated second.
At 200 Hz this takes seven ticks, or 35 ms. A score alone cannot establish uninterrupted two-hand
transport. The [scripted validator][validator] supplies carrying velocity and support, so a wearer
trial is still needed to establish pickup, balance and release under real input.

On 18 December 2026 the headless validator scored both scripted transfers in
9.87 and 12.07 simulated seconds. Reset retained the 9.87 s best time.
The route check covered 11.5075 m. With `--profile-recording off` the run
created no dataset camera and wrote zero recording PNGs. The scorer still ran.

## Reconstruct a recorded trial

[`_start_behavioral_session`][session] creates a unique directory under
`~/BehavioralCollection/raw_sessions/`. Read `metadata.json` for the resolved locomotion,
grasp mode and rates. With `--no-recording`, the practice session skips these behavioral files.

| Collector in [`humanoid_example.py`][host] | Data and interpretation |
| --- | --- |
| 5376–5397 | Advance one shared counter. Scalar samples target 100 Hz of simulation time, every second walking tick or every stationary tick. |
| 4694–4801 | `behavior.csv` includes filtered `cmd_*`, headset pose, robot pose and measured joints. Stop corrections can change what reaches the actor. |
| 5038–5169 | `hand_tracking.csv` separates finger source, requested curl, applied target, contact evidence and estimated capacity. |
| 5170–5240 | `gaze.csv` distinguishes real eye tracking from headset-forward estimates. Check `gaze_valid`, `gaze_source` and `gaze_hit_valid` separately. |
| 5241–5375 | `object_states.csv` contains one row per observed rigid object per logging step. Physical support and assisted attachment have separate fields. |
| 4971–5018 | `frame_timestamps.csv` points to PNGs at a nominal 10 Hz. Align by nearest `sim_time` within a continuous interval. The timestamp describes capture in the callback. |
| 4802–4934 | Submit batches every 2.5 simulated seconds to an [ordered CSV writer][writer]. Close drains accepted jobs and retries buffered rows. Check warnings for failures retained only in memory. |

For a suspected drop, filter object rows to `Box_20` and join them to hand and behavior rows by
session and `step_index`. Compare `contact_health`, `contact_supported` and `pos_z` across the lift.
A closing command with stable object height shows no lift. Rising height followed by a fall while
closure persists warrants looking for slip or a tracking gap. The five CSVs alone cannot identify
a squint from a forward command. That analysis needs time-aligned facial signals, the selected input
source and a record of what the wearer intended.

To isolate the recognition stage, the [paired gesture experiment](gesture-lab.md)
scores a prompted squint, a wink or a quiet interval against the actual FACE
preview. Its trial numbers belong to a separate session. They cannot be joined
to a warehouse recording by `step_index`.

## Where EEG and learning fit

The [BrainBit entry point](../tools/brainbit_teleop.py#L40-L150) is a separate host process.
Lines 40–73 validate acquisition options. Lines 74–98 set up a live or synthetic preview.
The remaining lines start the source, run headless or with the panel, and finalize recordings
even after interruption. In [`PreviewApp`](../tools/eeg/app.py#L28-L132), lines 28–72 create
the queue, recorder and worker. Lines 73–114 drain samples, update quality and write preview
events with `robot_output_enabled=False`. Lines 115–132 shut down and close the session.
The 117 offline EEG tests passed on 18 December 2026. They do not establish wearable accuracy.

The [learning directory](../learning/README.md) describes a planned dataset and training
pipeline. The current project records demonstrations and runs existing movement actors.
Before training, build a converter that checks session continuity, aligns streams to
simulation time, preserves signal provenance and separates training and evaluation sessions.

[baseline]: https://github.com/isaac-sim/IsaacSim/blob/40316786340b3f034a229d9e12650df1ac0b68ab/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py
[weights]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/robots/data/README.md
[host]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py
[tick]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L2170-L2319
[dispatch]: https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/blob/3c39c5373f1b7bbcbeb05c23174db4e728430df5/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L8599-L8637
[controller-launch]: ../tools/launch_controller_walking.bat
[sticks]: https://github.com/soheilAppear/IsaacSim-HumanoidBehavior/blob/3c39c5373f1b7bbcbeb05c23174db4e728430df5/source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L8232-L8294
[controller]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/controller_locomotion.py#L41-L127
[policy-step]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/robots/g1.py#L936-L1010
[infer]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/robots/g1_decoupled_policy.py#L257-L291
[efforts]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/robots/g1.py#L812-L868
[bimanual]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/bimanual_grasp.py#L177-L297
[camera]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/comfort_camera.py#L117-L196
[ik]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L6557-L6985
[delivery-launch]: ../tools/launch_warehouse_delivery.bat
[observer]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/warehouse_delivery.py#L36-L118
[signs]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/warehouse_delivery_scene.py#L133-L152
[score]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/carton_delivery.py#L102-L174
[delivery-update]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/warehouse_delivery.py#L120-L166
[validator]: ../tools/validate_warehouse_delivery.py
[session]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py#L4547-L4693
[writer]: ../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/behavioral_csv_writer.py#L72-L212
