# G1 revision files

Branch `2026-12-18` · Changes since `73a510ac`

Start with [the README](../README.md) for launch commands and results. This
[file map](g1-revision-files.md) groups changes by task. Each section lists
the relevant guides, implementation and checks. Local run logs, headset data
and personal calibration profiles stay outside this index.

- [Start the G1](#start-the-g1)
- [Verify the experiment and inspect the images](#verify-the-experiment-and-inspect-the-images)
- [Select a direction and stop](#select-a-direction-and-stop)
- [Calibrate squints and winks](#calibrate-squints-and-winks)
- [Track eye and mouth timing](#track-eye-and-mouth-timing)
- [Run the guided study](#run-the-guided-study)
- [Deliver a carton and compare gaze](#deliver-a-carton-and-compare-gaze)

## Start the G1

| File | What to look for |
| --- | --- |
| [`HUMANOID_VR_CONTROL.md`](../HUMANOID_VR_CONTROL.md) | Headset setup and controls for repeating a missed cue. |
| [`launch_gaze_walking.bat`](../tools/launch_gaze_walking.bat) | Announces the chosen base mode and explains when to leave FACE off. |
| [`launch_isaac_vr.bat`](../tools/launch_isaac_vr.bat) | Reports recording status separately from walking mode. |
| [`humanoid_example_extension.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example_extension.py) | Shows the active mode, gesture settings and recording choice in the examples browser. |
| [`test_humanoid_mode_overview_controls.py`](../tools/tests/test_humanoid_mode_overview_controls.py) | Checks startup guidance against gaze, FACE and recording settings. |
| [`test_practice_launcher_controls.py`](../tools/tests/test_practice_launcher_controls.py) | Checks the walking and recording messages through the Windows launcher chain. |
| [`test_facial_launcher_controls.py`](../tools/tests/test_facial_launcher_controls.py) | Checks preview defaults, explicit movement and incompatible study options. |

## Select a direction and stop

| File | What to look for |
| --- | --- |
| [`gaze-and-squint.md`](gaze-and-squint.md) | Explains a registered gaze hit with a stationary base and how to launch live walking. |
| [`humanoid-system-walkthrough.md`](humanoid-system-walkthrough.md) | Traces stick and gaze requests through the command filter and walking policy. |
| [`gaze_controls_scene.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_controls_scene.py) | Draws stereo directional arrows and shows the selection state over the warehouse. |
| [`gaze_locomotion.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/gaze_locomotion.py) | Reports a preview selection with zero velocity and identifies when XR must start. |
| [`humanoid_example.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/humanoid_example.py) | Routes operator intent to the walking policy, handles reversals and checks hand evidence. |
| [`walking_stop.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/walking_stop.py) | Uses measured foot motion to test optional braking after a gaze hold ends. |
| [`validate_gaze_walking.py`](../tools/validate_gaze_walking.py) | Runs scripted eye targets in Isaac and records the active braking settings. |
| [`compare_gaze_motion.py`](../tools/compare_gaze_motion.py) | Compares measured pelvis travel and turning after release in two matched runs. |
| [`test_gaze_controls_scene_controls.py`](../tools/tests/test_gaze_controls_scene_controls.py) | Checks stereo hit geometry, arrow direction and label bounds. |
| [`test_gaze_locomotion_controls.py`](../tools/tests/test_gaze_locomotion_controls.py) | Compares all four buttons in preview and moving modes for holds and steps. |
| [`test_gaze_integration_controls.py`](../tools/tests/test_gaze_integration_controls.py) | Distinguishes a disconnected XR session from eye loss or a stopped simulation. |
| [`test_command_reversal_controls.py`](../tools/tests/test_command_reversal_controls.py) | Checks braking through zero across different update intervals and input sources. |
| [`test_walking_stop_controls.py`](../tools/tests/test_walking_stop_controls.py) | Checks the support window, correction limits and return to operator control. |
| [`test_compare_gaze_motion_controls.py`](../tools/tests/test_compare_gaze_motion_controls.py) | Checks measured distances and angles and rejects incomplete or mismatched pairs. |

## Verify the experiment and inspect the images

| File | What to look for |
| --- | --- |
| [Movement walkthrough](g1-motion.md) | Reproduce the UI captures, early braking and direct changes between a walk and a turn. |
| [Repeated measurements](g1-motion-trials.md) | Compare three completed runs per condition and inspect the separate failed attempt. |
| [`check_gaze_session.py`](../tools/check_gaze_session.py) | Read the current owner, headset gates and one simulated pelvis pose without changing the session. |
| [`summarize_gaze_trials.py`](../tools/summarize_gaze_trials.py) | Check distinct run IDs, matched inputs and timing before computing medians and ranges. |
| [`test_gaze_session_controls.py`](../tools/tests/test_gaze_session_controls.py) | Exercise the local diagnostic against fake sessions and missing or stale observations. |
| [`test_gaze_trial_controls.py`](../tools/tests/test_gaze_trial_controls.py) | Verify incompatible flags stop before startup and a failed capture leaves the stage intact. |
| [`test_summarize_gaze_trials_controls.py`](../tools/tests/test_summarize_gaze_trials_controls.py) | Reject invalid groups and repeated evidence. Check units, ordering and aggregate values. |
| [Preview Forward](images/g1-motion/preview.png) | Confirm the amber base lock and selected button. |
| [Start XR](images/g1-motion/start-xr.png) | Distinguish a disabled headset session from an anchored robot or a normal blink. |
| [Live Forward](images/g1-motion/live.png) | Locate the current request and the most recent selection. |
| [Back](images/g1-motion/back.png) | Watch the stance during the first retreat from the shelf. |
| [Left turn](images/g1-motion/turn-left.png) | Inspect the foot positions partway through a left turn. |
| [Right turn](images/g1-motion/turn-right.png) | See the ray and right-turn target from the side. |
| [Forward](images/g1-motion/forward.png) | See the robot approaching the work surface. |
| [Release plot](images/g1-motion/release-comparison.png) | Compare the first pair of uncaptured trials with the release boundary marked. |

## Calibrate squints and winks

| File | What to look for |
| --- | --- |
| [`hold-audit.md`](hold-audit.md) | Explains how reordering the same eye samples can change a timed hold. |
| [`eye_calibration.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_calibration.py) | Checks whether fresh samples sustain a squint or wink for the configured interval. |
| [`hold_audit.py`](../tools/gesture_lab/hold_audit.py) | Fits synthetic eye samples and compares each decision with ordinary FACE preview. |
| [`hold_report.py`](../tools/gesture_lab/hold_report.py) | Displays the sample timelines and disagreements between fitting and recognition. |
| [`test_eye_calibration_controls.py`](../tools/tests/test_eye_calibration_controls.py) | Tests scattered peaks, blink recovery and per-eye confirmation times. |
| [`test_gesture_hold_audit_controls.py`](../tools/tests/test_gesture_hold_audit_controls.py) | Checks paired inputs at multiple update rates and protects personal profiles. |
| [`test_gesture_hold_report_controls.py`](../tools/tests/test_gesture_hold_report_controls.py) | Verifies counts, timelines and rejection of malformed or unmatched examples. |

## Track eye and mouth timing

| File | What to look for |
| --- | --- |
| [`split-timing.md`](split-timing.md) | Reproduces a short squint followed by a late mouth packet. |
| [`facial_locomotion.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion.py) | Times eye holds from eye observations and interrupts conflicting movement. |
| [`facial_locomotion_integration.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_locomotion_integration.py) | Connects FACE recognition, preview timing and movement requests to the example. |
| [`eye_packet_timing.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_packet_timing.py) | Counts fresh eye observations and how long they await the rest of a face update. |
| [`osc_packets.py`](../tools/gesture_lab/osc_packets.py) | Builds local eye and mouth OSC packets for repeatable input tests. |
| [`split_audit.py`](../tools/gesture_lab/split_audit.py) | Varies packet order and timing to detect early, missed or duplicate commands. |
| [`split_report.py`](../tools/gesture_lab/split_report.py) | Presents the same timing counts in the terminal and HTML. |
| [`native_split_report.py`](../tools/gesture_lab/native_split_report.py) | Checks and displays the six anchored Isaac timing cases. |
| [`test_facial_integration_controls.py`](../tools/tests/test_facial_integration_controls.py) | Checks early eye updates, command cancellation and observer resets. |
| [`test_facial_locomotion_controls.py`](../tools/tests/test_facial_locomotion_controls.py) | Checks that a conflicting eye signal stops a hold while mouth data is pending. |
| [`test_facial_split_deadline_controls.py`](../tools/tests/test_facial_split_deadline_controls.py) | Tests eye gestures just before and at the confirmation deadline. |
| [`test_gesture_eye_packet_timing_controls.py`](../tools/tests/test_gesture_eye_packet_timing_controls.py) | Checks fresh pairs, cached observations and interrupted streams. |
| [`test_gesture_split_audit_controls.py`](../tools/tests/test_gesture_split_audit_controls.py) | Checks the timing matrix and details of premature or repeated commands. |
| [`test_gesture_split_validator_controls.py`](../tools/tests/test_gesture_split_validator_controls.py) | Tests the six simulator cases and rejects unintended movement. |
| [`test_gesture_native_split_report_controls.py`](../tools/tests/test_gesture_native_split_report_controls.py) | Checks the native report counts and rejects invalid evidence. |
| [`test_gesture_packet_report_controls.py`](../tools/tests/test_gesture_packet_report_controls.py) | Keeps missing timing observations distinct from values that round to zero. |

## Run the guided study

| File | What to look for |
| --- | --- |
| [`gesture-study.md`](gesture-study.md) | Covers the ten cues, optional follow-up and combined offline report. |
| [`gesture-recovery.md`](gesture-recovery.md) | Distinguishes a retry after neutral from a scored follow-up. |
| [`turn-verification.md`](turn-verification.md) | Explains how to compare a disputed turn with a later attempt. |
| [`launch_gesture_study.bat`](../tools/launch_gesture_study.bat) | Keeps the base anchored and requires explicit flags for a paired follow-up. |
| [`facial_controls_scene.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/facial_controls_scene.py) | Displays the extra study prompts in the stereo eye panel. |
| [`eye_study.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_study.py) | Scores the initial cues and tracks later attempts separately. |
| [`eye_follow_up.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/eye_follow_up.py) | Selects missed cues and pairs them with consistent successes when available. |
| [`study_replay.py`](../tools/gesture_lab/study_replay.py) | Replays synthetic cues with a disputed squint and controlled gaze interruptions. |
| [`study_report.py`](../tools/gesture_lab/study_report.py) | Checks follow-up outcomes and summarizes timing without exporting raw expressions. |
| [`run_eye_study.py`](../tools/run_eye_study.py) | Runs a demo, reads a completed study or checks existing validation results. |
| [`check_eye_pipeline.py`](../tools/check_eye_pipeline.py) | Combines calibration, packet timing and carry results in one offline index. |
| [`validate_facial_walking.py`](../tools/validate_facial_walking.py) | Exercises facial movement, split packets and follow-up prompts in Isaac. |
| [`humanoid_test_support.py`](../tools/tests/humanoid_test_support.py) | Loads the same timing observer and cue selector for tests outside Isaac. |
| [`test_facial_scene_controls.py`](../tools/tests/test_facial_scene_controls.py) | Checks optional prompts and verifies that the panel labels movement as requested. |
| [`test_gesture_study_controls.py`](../tools/tests/test_gesture_study_controls.py) | Requires fresh eye evidence through the study confirmation interval. |
| [`test_gesture_study_follow_up_controls.py`](../tools/tests/test_gesture_study_follow_up_controls.py) | Checks repeat selection and prevents a wrong control response from inflating recovery. |
| [`test_gesture_study_report_controls.py`](../tools/tests/test_gesture_study_report_controls.py) | Reconciles repeat outcomes and checks cases without an eligible control. |
| [`test_gesture_study_validator_controls.py`](../tools/tests/test_gesture_study_validator_controls.py) | Verifies that motion observations cover both extra prompts. |
| [`test_gesture_pipeline_controls.py`](../tools/tests/test_gesture_pipeline_controls.py) | Checks portable output and preserves existing files when a measurement fails. |

## Deliver a carton and compare gaze

| File | What to look for |
| --- | --- |
| [`humanoid-control.md`](humanoid-control.md) | Explains contact evidence and the release check at the receiving shelf. |
| [`carry-eye-study.md`](carry-eye-study.md) | Explains how to compare gaze loss during a squint with the preceding rest. |
| [`launch_carry_check.bat`](../tools/launch_carry_check.bat) | Enables the delivery observer for one launch and starts anchored by default. |
| [`carton_delivery.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/carton_delivery.py) | Requires a supported set-down and uninterrupted hand clearance before scoring. |
| [`warehouse_delivery.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/warehouse_delivery.py) | Combines placement checks, hand contact and eye observations for the chosen carton. |
| [`warehouse_delivery_scene.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/warehouse_delivery_scene.py) | Shows the current placement instruction on the receiving shelf. |
| [`carry_eye_study.py`](../source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples/interactive/humanoid/carry_eye_study.py) | Pairs rest and tightening observations while the hand condition stays unchanged. |
| [`carry_replay.py`](../tools/gesture_lab/carry_replay.py) | Replays equal gaze loss during a squint with different resting baselines. |
| [`carry_report.py`](../tools/gesture_lab/carry_report.py) | Compares free hands with two-hand support and marks missing evidence as unknown. |
| [`validate_warehouse_delivery.py`](../tools/validate_warehouse_delivery.py) | Exercises blocked and valid releases plus scripted gaze loss in Isaac. |
| [`test_physical_grasp_integration_controls.py`](../tools/tests/test_physical_grasp_integration_controls.py) | Rejects stale contact evidence after failed finger reads or actuator updates. |
| [`test_warehouse_delivery_controls.py`](../tools/tests/test_warehouse_delivery_controls.py) | Checks tracking loss, remaining palm contact and interrupted settling. |
| [`test_warehouse_delivery_scene_controls.py`](../tools/tests/test_warehouse_delivery_scene_controls.py) | Checks receiving labels, phase transitions and cleanup. |
| [`test_warehouse_release_validator_controls.py`](../tools/tests/test_warehouse_release_validator_controls.py) | Requires fresh settling after each obstruction in both delivery rounds. |
| [`test_gesture_carry_cli_controls.py`](../tools/tests/test_gesture_carry_cli_controls.py) | Checks demo and live summaries and rejects incomplete validation files. |
| [`test_gesture_carry_integration_controls.py`](../tools/tests/test_gesture_carry_integration_controls.py) | Checks two-hand contact on the chosen carton and unchanged movement requests. |
| [`test_gesture_carry_replay_controls.py`](../tools/tests/test_gesture_carry_replay_controls.py) | Checks replay counts, resting references and commands in the scoring interval. |
| [`test_gesture_carry_report_controls.py`](../tools/tests/test_gesture_carry_report_controls.py) | Checks weighting, sign and missing observations in carry comparisons. |
| [`test_gesture_carry_study_controls.py`](../tools/tests/test_gesture_carry_study_controls.py) | Tests cached packets, blinks and support changes during a paired observation. |
