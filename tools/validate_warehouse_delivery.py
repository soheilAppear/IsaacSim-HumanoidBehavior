#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise the delivery challenge on a real warehouse shelf in an isolated Isaac process.

The fixture supplies a scripted carry velocity to the designated dynamic carton
and reports hand support during transport. PhysX handles the free release and
shelf landing. The production observer reads the carton's measured pose and
decides when the delivery is complete. A headset or a human grasp is not tested.
Use --check-release to drive the production support monitor with scripted palm
contacts and challenge the observer with a loaded hand and a failed contact feed.

Run with the installed Isaac python.bat and --output-dir PATH. Add --capture to
save the prompt from the G1 head camera. Kit arguments may follow these options.
Pass --profile-recording on or off in separate runs to compare Kit frame times
during the same deliveries. The recording-on run writes simulated robot and
camera data below the output directory. No headset is needed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
import traceback
import uuid
from pathlib import Path

from validate_gaze_walking import _capture_camera, _require


class _ReleaseCheck:
    """Supply contacts only to the delivery observer and audit its actual scoring samples."""

    def __init__(self, host: object, path: str, monitor: object, sample: type) -> None:
        self._host = host  # All unrelated reads, including world pose and physics health, reach the live host.
        self._path = path  # Qualify support only for the nominated carton.
        self._monitor = monitor  # A separate production monitor owns the synthetic dwell.
        self._sample = sample  # Use the same immutable contact records as the physical hands.
        self._grasp_mode = "physical"  # Exercise the contact-based release rule.
        self._grabbed_objects_by_side = {}  # No assisted attachments.
        self._physical_grasp_results = {}  # No independent single-hand support.
        self._latest_hand_contacts = {"left": [], "right": []}  # A healthy empty scan covers both palms.
        self._contact_health = "ok"  # Inject a reader failure only after real settling starts.
        self._bimanual_grasp_result = monitor.result  # Start without any established grip.
        self._stage = "idle"  # Allow initial scene warmup before the first round.
        self._last_s = 0.0  # Exclude any profiling warmup before begin().

    def __getattr__(self, name: str) -> object:
        """Forward reads without altering contact state used by the robot or recorder."""
        return getattr(self._host, name)

    def begin(self, number: int) -> dict:
        """Begin a fresh audit and expose its partial results if a later check fails."""
        self._stage = "idle"  # Pickup will see valid empty contacts.
        self._last_s = 0.0  # Only the unrounded carry clock advances at the observer's actual sample rate.
        self.result = {"round": number, "windows": {}, "transitions": [], "passed": False}  # Retain partial results.
        return self.result

    def drive(self, dt: float, held: bool, position: object) -> None:
        """Prepare the next observation with one physics step of contact evidence."""
        if held:  # The same scripted guide drives the carton in both modes.
            self._stage = "opposed"  # Hold through the approach and controlled descent.
        elif self._stage == "opposed":
            self._stage = "palm"  # Dropping support leaves a loaded palm on the carton.
        self._contact_health = "unavailable" if self._stage == "fault" else "ok"  # Empty can also mean missing.
        contacts = {"left": [], "right": []}  # Replace both lists on every tick.
        if self._stage in ("opposed", "palm"):
            x, y, z = map(float, position)  # Center the two synthetic palms on the measured carton.
            contacts["left"].append(self._sample(self._path, "palm", (x, y + 0.12, z), (0, 1, 0), 2.0))
            if held:  # An opposing second 2 N contact starts the monitor's normal dwell.
                contacts["right"].append(self._sample(self._path, "palm", (x, y - 0.12, z), (0, -1, 0), 2.0))
        self._latest_hand_contacts = contacts  # The observer reads the same evidence as the monitor.
        curls = dict.fromkeys(("thumb", "index", "middle", "ring", "little"), 0.25)  # Script valid curved fingers.
        self._bimanual_grasp_result = self._monitor.update(
            dt=dt,  # Accumulate real simulation time, never a fabricated completed dwell.
            contacts_by_side=contacts,  # One palm alone cannot count as an opposed grasp.
            curls_by_side=dict.fromkeys(contacts, curls),  # Both hands supply intent.
            input_valid_by_side=dict.fromkeys(contacts, True),  # Tracking remains independent of sensor health.
            contact_health=self._contact_health,  # Exercise the monitor's actual loss of evidence.
            object_masses_kg={},  # No mass or lifting capacity is inferred.
        )

    def observe(self, elapsed: float, status: dict, marker: str) -> None:
        """Score a completed observer sample before changing the next tick's scripted contacts."""
        stage = self._stage  # The prior input is still the one that produced the current status.
        if stage in ("idle", "done") or elapsed == self._last_s:
            return  # Ignore pickup, repeated physics polls and the latched score.
        _require(elapsed > self._last_s, "Delivery clock reset during release check")
        self._last_s = elapsed  # The observer clock advances once per measured carton pose during carry.
        phase, gate = status["phase"], status["release_gate"]  # Read the actual scoring decision.
        progress, hint = status["settle_progress"], status["placement_hint"]  # Keep the status and USD sign distinct.
        expected = {"opposed": "held", "palm": "hand_contact", "fault": "contact_unavailable"}.get(stage, "clear")
        windows = self.result["windows"]  # Each stimulus occurs once per round.
        if stage == "palm" and gate == "held" and stage not in windows and "mixed_window" not in self.result:
            _require(phase == "carry" and progress == 0, "Mixed release window credited settling")
            self.result["mixed_window"] = elapsed  # A mid-window guide release can retain one earlier held substep.
            return  # Never count this sample toward the one-palm block.
        _require(gate == expected, f"{stage} at {elapsed:.3f}s expected {expected}, got {gate}")
        if stage not in windows:
            windows[stage] = {"gate": gate, "start_s": elapsed, "observations": 0, "hint_samples": 0}
        window = windows[stage]  # Store counts and spans, never raw measurements.
        window["observations"] += 1  # A repeated render or physics callback cannot inflate this count.
        window["span_s"] = elapsed - window["start_s"]  # The first sample has zero elapsed support.
        transitions = self.result["transitions"]  # Preserve the observed sequence, including interrupted settling.
        if not transitions or transitions[-1]["phase"] != phase or transitions[-1]["stage"] != stage:
            transitions.append({"stage": stage, "phase": phase, "gate": gate, "at_s": elapsed})
        if stage in ("opposed", "palm", "fault"):
            _require(phase == "carry" and progress == 0, f"{stage} failed to block settling: {status}")
            if stage == "opposed":
                _require(self._bimanual_grasp_result.contact_supported, "Carry lacked opposed contact dwell")
                return  # The external guide decides when to release.
            wanted = "hands" if stage == "palm" else "contact"  # A failed scan must be distinguishable from touch.
            if hint != wanted and "hint" not in window:
                return  # The carton may still be landing on the unassisted shelf.
            _require(hint == wanted and marker == wanted, f"{stage} hint mismatch: {hint}, USD {marker}")
            window["hint"] = wanted  # Verify the blocked time on the deck, after the first correct sign.
            window["hint_samples"] += 1  # Count fresh matching observations in this window.
            window["blocked_s"] = elapsed - window.setdefault("hint_start_s", elapsed)
            if window["blocked_s"] > 0.60 and window["hint_samples"] >= 2:
                self._stage = "partial" if stage == "palm" else "released"  # Return to measured empty contacts.
            return
        _require(hint is None and marker == "none", f"Cleared hands left a stale hint: {hint}, USD {marker}")
        if stage == "partial":
            _require(phase == "settling" and 0 <= progress < 1, "Expected an incomplete settling interval")
            if progress >= 0.25:  # Interrupt after at least 150 ms of actual shelf settling.
                self.result["interrupted_progress"] = progress  # Require the failed scan to discard this time.
                self._stage = "fault"  # The next update supplies empty but unhealthy contacts.
            return
        _require(phase in ("settling", "delivered"), "Carton failed to resume settling after sensor recovery")
        _require(progress * 0.60 <= window["span_s"] + 1e-8, "Settling reused time from before the contact failure")
        if phase == "delivered":
            _require(progress == 1 and window["span_s"] + 1e-8 >= 0.60, "Scored without a fresh 0.60 s release")
            self.result["passed"] = True  # Completion requires every preceding block and a complete new dwell.
            self._stage = "done"  # Leave both hands empty through reset.


async def capture_shelf_view(stage, example, path, *, eye, subject, focal_length) -> dict:
    """Capture an external observer view, with head-mounted controls hidden in this test process."""
    from types import SimpleNamespace

    from omni.kit.viewport.utility import get_active_viewport
    from pxr import Gf, Usd, UsdGeom

    camera_path = "/World/DeliveryCheckOverview"
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        camera = UsdGeom.Camera.Define(stage, camera_path)
        matrix = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*subject), Gf.Vec3d(0, 0, 1))
        camera.AddTransformOp().Set(matrix.GetInverse())
        camera.GetFocalLengthAttr().Set(focal_length)
        hud = UsdGeom.Imageable(stage.GetPrimAtPath("/World/G1_GazeControls"))
        if hud:
            old_visibility = hud.GetVisibilityAttr().Get()
            hud.GetVisibilityAttr().Set(UsdGeom.Tokens.invisible)
    try:
        return await _capture_camera(SimpleNamespace(_head_camera_path=camera_path), path)
    finally:
        viewport = get_active_viewport()
        if viewport is not None:
            viewport.camera_path = example._head_camera_path
        with Usd.EditContext(stage, stage.GetSessionLayer()):
            if hud:
                hud.GetVisibilityAttr().Set(old_visibility)
            stage.RemovePrim(camera_path)


async def validate(example, output: Path, capture: bool, report: dict) -> None:
    import numpy as np
    import omni.kit.app
    import omni.usd
    from isaacsim.core.experimental.prims import RigidPrim
    from isaacsim.core.simulation_manager import SimulationManager
    from isaacsim.core.simulation_manager.impl.isaac_events import IsaacEvents
    from pxr import Usd, UsdGeom, UsdPhysics

    app = omni.kit.app.get_app()
    await example.load_world_async()
    while not example._physics_ready:
        await app.next_update_async()
    status = example.delivery_challenge_status()
    _require(status["available"] and status["phase"] == "pickup", f"Unexpected starting state: {status}")
    stage = omni.usd.get_context().get_stage()
    root = stage.GetPrimAtPath("/World/G1_DeliveryChallenge")
    _require(root.IsValid(), "Missing delivery markers in the warehouse")
    _require(root.GetAttribute("delivery:phase").Get() == "pickup", "Pickup signs did not initialize")
    arrows = UsdGeom.Imageable(stage.GetPrimAtPath("/World/G1_DeliveryChallenge/RouteArrows"))
    _require(arrows and arrows.ComputeVisibility() == UsdGeom.Tokens.invisible, "Route arrows must start hidden")
    for prim in Usd.PrimRange(root):
        _require(not prim.HasAPI(UsdPhysics.CollisionAPI), f"Marker has collision: {prim.GetPath()}")
        _require(not prim.HasAPI(UsdPhysics.RigidBodyAPI), f"Marker is dynamic: {prim.GetPath()}")
    path = status["carton_path"]
    _require(stage.GetPrimAtPath(path).HasAPI(UsdPhysics.RigidBodyAPI), "The selected carton is not dynamic")
    report["carton_path"] = path
    report["markers"] = len(list(Usd.PrimRange(root)))
    if capture:
        report["capture"] = await _capture_camera(example, output / "pickup.png")
        report["overview"] = await capture_shelf_view(
            stage, example, output / "overview.png", eye=(-3.0, 1.5, 2.0), subject=(1.35, 1.45, 0.72), focal_length=15
        )

    observer = example._delivery_challenge
    check = None  # Ordinary runs keep their original scripted support shortcut.
    if report.get("check_release"):
        from isaacsim.robot.policy.examples.interactive.humanoid.bimanual_grasp import BimanualGraspMonitor
        from isaacsim.robot.policy.examples.interactive.humanoid.grasp_controller import ContactSample

        check = _ReleaseCheck(observer.host, path, BimanualGraspMonitor(), ContactSample)  # Isolate both palms.
        report["release_checks"] = []  # Preserve each round's observations independently.
        hint_attribute = root.GetAttribute("delivery:hint")  # Read the actual sign token in the live USD stage.
    clock = 0.0
    held = False
    goal = None
    error = None
    transitions = []
    rigid = RigidPrim(paths=path)
    frame_times = []
    profile = report.get("recording_profile")

    def pose():
        actual = example._get_object_world_pose(path)
        _require(actual is not None, "Lost carton physics pose")
        return np.asarray(actual[0], dtype=float)

    def tick(dt: float, context: object) -> None:
        nonlocal clock, error
        clock += dt
        if error is not None:
            return
        try:
            state = example.delivery_challenge_status()  # Read the preceding completed pose at most once per tick.
            phase = state["phase"]
            if not transitions or transitions[-1] != phase:
                transitions.append(phase)
            if check is not None:
                elapsed = observer.task.elapsed_s  # Rounded HUD time cannot certify the entire release interval.
                if elapsed > 0 and elapsed != check._last_s:  # Avoid repeated USD reads between pose samples.
                    check.observe(elapsed, state, hint_attribute.Get())  # Inspect before changing the evidence.
                check.drive(dt, held, pose() if held or check._stage in ("opposed", "palm") else None)
            if goal is not None:
                # Drive a continuously moving rigid body. Release removes the
                # fixture completely, so only physics can settle it on the rack.
                delta = goal - pose()
                speed = min(4.0, 0.70 / max(float(np.linalg.norm(delta)), 1e-6))
                velocity = delta * speed
                velocity[2] += 9.81 * dt
                rigid.set_velocities(linear_velocities=[velocity.tolist()], angular_velocities=[[0.0, 0.0, 0.0]])
        except Exception as exc:
            error = exc

    async def advance():
        await app.next_update_async()
        if profile is not None and frame_times:
            frame_times.append(time.perf_counter())
        if error is not None:
            raise error
        _require(example._articulation_health_fault is None, str(example._articulation_health_fault))

    async def wait_sim(seconds: float) -> None:
        end = clock + seconds
        while clock < end:
            await advance()

    async def guide(point) -> None:
        nonlocal goal
        goal = np.asarray(point, dtype=float)
        deadline = clock + 12.0
        while float(np.linalg.norm(goal - pose())) > 0.012:
            _require(clock < deadline, f"Carton did not reach {goal.tolist()}, measured {pose().tolist()}")
            await advance()

    async def deliver(round_number: int, hold_delay: float):
        nonlocal held, goal
        transitions.clear()
        if check is not None:
            report["release_checks"].append(check.begin(round_number))  # Expose partial diagnostics on failures.
        if profile is not None:
            start_sim = clock
            frame_times.append(time.perf_counter())
        await wait_sim(0.8)
        pending = example.delivery_challenge_status()
        _require(
            pending["phase"] == "pickup" and pending["completed_deliveries"] == round_number - 1,
            "An untouched carton advanced the task",
        )
        if check is not None:
            _require(pending["release_gate"] == "clear" and pending["settle_progress"] == 0, "Stale pickup evidence")
            _require(pending["placement_hint"] is None and hint_attribute.Get() == "none", "Stale pickup sign")
            check.result["pickup_gate"] = pending["release_gate"]  # Includes the reset and second warmup.
        start = pose()
        target = np.asarray(status["target_center"], dtype=float)
        lifted = max(float(start[2]), float(target[2])) + 0.30
        report.update(start=start.tolist(), target=target.tolist(), phase=f"carrying_round_{round_number}")
        held = True
        await wait_sim(0.20)
        await guide((start[0], start[1], lifted))
        _require(example.delivery_challenge_status()["phase"] == "carry", "A supported lift did not start the carry")
        _require(arrows.ComputeVisibility() != UsdGeom.Tokens.invisible, "Carry phase did not show the route")
        if capture and round_number == 1:
            report["carry"] = await capture_shelf_view(
                stage,
                example,
                output / "carry.png",
                eye=(-4.6, 3.3, 6.4),
                subject=(0.45, 1.55, 0.10),
                focal_length=17,
            )
        await guide((target[0], target[1], lifted))
        await guide((target[0], target[1], target[2] + 0.018))
        await wait_sim(hold_delay)
        _require(example.delivery_challenge_status()["phase"] == "carry", "A carton still held above the rack scored")
        held = False
        goal = None
        if check is None:
            await wait_sim(2.5)  # Preserve the original replay timing for ordinary and recording comparisons.
        else:
            report["phase"] = f"release_round_{round_number}"  # Identify the failed round on timeout.
            deadline = clock + 5.0  # Allow two blocks, interrupted settling, fresh settling and shelf landing.
            while not check.result["passed"]:
                _require(clock < deadline, f"Release check stalled: {check.result}")
                await advance()  # Only the physics callback can qualify another scoring observation.
            expected = ["pickup", "carry", "settling", "carry", "settling", "delivered"]
            _require(transitions == expected, f"Missing interruption or unexpected phase: {transitions}")
            check.result["phases"] = list(transitions)  # Retain both entries into settling in each round.
        final = example.delivery_challenge_status()
        measured = pose()
        _require(final["phase"] == "delivered", f"Released carton did not score: {final}, pose={measured.tolist()}")
        _require(root.GetAttribute("delivery:phase").Get() == "delivered", "Shelf signs did not show delivery")
        _require(math.dist(measured, target) < 0.04, "The scored carton is too far from the expected support")
        result = final["last_delivery"]
        _require(final["completed_deliveries"] == round_number, "Incorrect completed delivery count")
        _require(arrows.ComputeVisibility() == UsdGeom.Tokens.invisible, "Finished round left route arrows visible")
        _require(result["placement_error_cm"] < 4.0, f"Unexpected scoring precision: {result}")
        await wait_sim(0.8)
        _require(example.delivery_challenge_status()["phase"] == "delivered", "Completion did not latch")
        _require(transitions.count("delivered") == 1, f"Unexpected phase changes: {transitions}")
        if round_number == 1:
            _require(final["best_time_s"] == final["elapsed_s"], "First delivery did not set the best time")
            report.update(transitions=list(transitions), final_position=measured.tolist(), result=result)
        if capture and round_number == 1:
            report["delivered"] = await capture_shelf_view(
                stage,
                example,
                output / "delivered.png",
                eye=(1.7, 3.9, 1.55),
                subject=(3.5, 3.27, 0.91),
                focal_length=22,
            )
        if profile is not None:
            intervals = np.diff(frame_times)
            wall_s = frame_times[-1] - frame_times[0]
            sim_s = clock - start_sim
            profile["rounds"].append(
                {
                    "round": round_number,
                    "kit_updates": len(intervals),
                    "wall_s": wall_s,
                    "simulated_s": sim_s,
                    "kit_updates_per_s": len(intervals) / wall_s,
                    "real_time_factor": sim_s / wall_s,
                    "p50_update_ms": float(np.percentile(intervals, 50) * 1000),
                    "p95_update_ms": float(np.percentile(intervals, 95) * 1000),
                }
            )
            frame_times.clear()
        return final

    original_host = observer.host  # Always restore the live observer before checking routes or cleaning up.
    callback = SimulationManager.register_callback(tick, IsaacEvents.POST_PHYSICS_STEP, order=0)  # Before order one.
    try:
        if check is None:
            observer._is_held = lambda: held  # Legacy scripted support for an ordinary replay.
        else:
            observer.host = check  # Only the delivery observer sees the synthetic measurements.
        if profile is not None:
            # Exclude scene loading, initial camera setup and the between-round reset.
            await wait_sim(2.0)
        first = await deliver(1, 0.8)
        await example.reset_async()
        for _ in range(10):
            await app.next_update_async()
        reset = example.delivery_challenge_status()
        _require(
            reset["available"] and reset["phase"] == "pickup" and reset["elapsed_s"] == 0,
            f"Reset failed: {reset}",
        )
        _require(
            reset["completed_deliveries"] == 1 and reset["best_time_s"] == first["best_time_s"], "Reset lost the best"
        )
        _require(math.dist(pose(), report["start"]) < 0.025, "Reset did not return the designated carton to its shelf")
        rigid = RigidPrim(paths=path)
        second = await deliver(2, 3.0)
        _require(second["last_delivery"]["elapsed_s"] > first["last_delivery"]["elapsed_s"], "Replay must be slower")
        _require(second["best_time_s"] == first["best_time_s"], "Slower replay replaced the best time")
        report.update(replay=second["last_delivery"], completed_deliveries=2, best_time_s=second["best_time_s"])
    finally:
        if check is None:
            del observer._is_held  # Restore ordinary support classification.
        else:
            observer.host = original_host  # Keep the real robot's contacts, sensors and recordings untouched.
        SimulationManager.deregister_callback(callback)
    from warehouse_delivery_route_check import verify_route

    report["approach_route"] = verify_route(example)
    _require(report["approach_route"]["passed"], f"No verified G1 approach lane: {report['approach_route']}")
    report.update(passed=True, phase="complete", reset_phase=reset["phase"])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--check-release",
        action="store_true",  # Keep the standard scripted timing when omitted.
        help="Test two blocked releases and full settling on each scripted carry",
    )
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--capture", action="store_true")
    options.add_argument(
        "--profile-recording", choices=("on", "off"), help="Time the replay with the production recorder on or off"
    )
    args, kit_args = parser.parse_known_args()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    root = Path(__file__).resolve().parents[1]
    extension = root / "source/extensions/isaacsim.robot.policy.examples"
    sys.argv = [
        sys.argv[0],
        "--ext-path",
        str(extension),
        "--enable",
        "isaacsim.robot.policy.examples-5.2.11",
        *kit_args,
    ]
    os.environ.update(
        G1_DELIVERY_CHALLENGE="1",
        G1_GESTURE_WALKING="1",
        G1_LOCOMOTION_INPUT="gaze",
        G1_GAZE_PREVIEW="0",
        G1_FACE_ENABLED="1",
        G1_FACE_PREVIEW="0",
        G1_FACE_OSC_PORT="0",
        G1_POINTING_NAVIGATION="0",
        G1_WEBCAM_ENABLED="0",
        G1_FACE_CALIBRATION_FILE="",
    )
    os.environ["G1_RECORD_BEHAVIOR"] = "1" if args.profile_recording == "on" else "0"
    from isaacsim import SimulationApp

    sim = SimulationApp({"headless": True, "width": 1280, "height": 960})
    report = {
        "passed": False,  # Remain failed until both deliveries, reset and route checks pass.
        "phase": "load",  # Report startup faults separately from scoring failures.
        "check_release": args.check_release,  # Indicate whether the production contact checks ran.
        "fixture": "Native physics with scripted carry and "
        + ("synthetic palm contacts through BimanualGraspMonitor" if args.check_release else "scripted held flag"),
    }
    example = task = None
    try:
        from isaacsim.robot.policy.examples.interactive.humanoid import humanoid_example

        _require(Path(humanoid_example.__file__).resolve().is_relative_to(extension), "Wrong policy checkout loaded")
        example = humanoid_example.HumanoidExample()
        _require(
            example._behavioral_data_enabled == (args.profile_recording == "on"), "Recorder switch was not applied"
        )
        if args.profile_recording is not None:
            # Run without a headset, face stream or webcam. Refuse an XR-enabled
            # Kit process before any recording session can start in load_world_async.
            try:
                from omni.kit.xr.core import XRCore
            except ImportError:
                pass
            else:
                _require(
                    not XRCore.get_singleton().is_xr_enabled(), "Recording comparison requires an inactive XR runtime"
                )
            example._facial_input = None
            example._behavioral_data_output_dir = output / "simulated_recordings" / uuid.uuid4().hex
            example._behavioral_sessions_root = example._behavioral_data_output_dir / "raw_sessions"
            report["recording_profile"] = {"mode": args.profile_recording, "rounds": []}
        task = asyncio.ensure_future(validate(example, output, args.capture, report))
        deadline = time.monotonic() + 240
        while not task.done():
            _require(time.monotonic() < deadline, f"Timed out during {report['phase']}")
            sim.update()
        task.result()
        if args.profile_recording is not None:
            enabled = args.profile_recording == "on"
            png_count = sum(1 for _ in example._behavioral_sessions_root.glob("*/frames/eye_camera/*.png"))
            camera_created = bool(example._behavioral_frame_camera)
            report["recording_profile"].update(camera_created=camera_created, recorded_pngs=png_count)
            _require(
                camera_created == enabled and (png_count > 0) == enabled, "Unexpected recording camera or PNG output"
            )
    except Exception:
        report.update(passed=False, error=traceback.format_exc())
    finally:
        if task is not None and not task.done():
            task.cancel()
            sim.update()
        if example is not None:
            try:
                example.physics_cleanup()
            except Exception:
                report.update(passed=False, cleanup_error=traceback.format_exc())
        (output / "delivery.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2), flush=True)
        sim.close(exit_code=0 if report["passed"] else 1)
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
