# SPDX-License-Identifier: Apache-2.0

"""Check the current local G1 gaze session once without changing the simulation or recording tracking data."""

from __future__ import annotations

import argparse
import inspect  # Send the same fixed getter exercised by the offline tests.
import io
import json
from contextlib import redirect_stderr, redirect_stdout

import kit_exec  # Reuse the project's local Kit transport and HumanoidExample lookup.


def _snapshot(sample: object, playing: bool) -> dict:
    """Read only the launch mode, command metadata, XR gates and an optional measured robot pose in Kit."""
    import math  # This function also runs in an isolated namespace in the simulator.

    if getattr(sample, "g1", None) is None:
        return {"loaded": False}  # The example may be registered before the user presses LOAD.
    status = sample.gaze_locomotion_status()
    config = sample._gaze_locomotion.config  # FACE preview can coexist with a live gaze base.
    detail = str(status.get("detail", ""))  # Older builds may lack a detailed blocker.
    data = {
        "loaded": True,
        "enabled": status["enabled"],
        "preview": config.preview,
        "base": status["robot_locomotion"],
        "playing": playing,
        "ready": bool(sample._physics_ready and not sample._timeline_stopped),
        "fault": bool(status["fault"] or status["state"] == "fault"),
        "owner": status.get("source") or (status.get("hybrid") or {}).get("source", "gaze"),
        "mode": config.control_mode,
        "eye_valid": status["eye_valid"],
        "state": status["state"],
        "target": status["target"],  # A pending target and a historical selection have different meanings.
        "last_action": status["last_action"],
        "activation_count": status["activation_count"],
        "blocked": detail.startswith(("Unknown gaze button", "Gaze button unavailable or occluded")),
        "back_disabled": detail.startswith("Backward movement is disabled"),
    }
    if data["fault"] or not (data["enabled"] and playing and data["ready"]):
        return data  # Avoid stale XR and articulation handles during pause, teardown or a fault.
    xr = sample._xr_core
    try:
        # Read the same gates as EyeGazeTracker.control_session_ready without polling an eye device.
        profile = xr.get_current_profile()
        data["xr"] = {
            "profile": bool(profile is not None and profile.get_name() and profile.is_enabled()),
            "enabled": bool(xr.is_xr_enabled()),
            "display": bool(xr.is_xr_display_enabled()),
            "viewport": bool(xr.is_xr_viewport_enabled()),
            "tracker": sample._eye_gaze_tracker is not None,
        }
    except (AttributeError, RuntimeError, TypeError, ValueError):
        data["xr"] = None  # An unreadable XR service is different from a single missing eye sample.
    try:
        pose = sample._get_g1_base_pose_for_arms()  # Read a validated root tensor, never an HMD or eye pose.
        if pose is not None:
            values = [float(v) for v in (*pose[0], pose[1])]
            if len(values) == 4 and all(math.isfinite(v) for v in values):
                data["root_xyz_m_yaw_rad"] = [round(v, 5) for v in values]
    except (AttributeError, RuntimeError, TypeError, ValueError):
        pass  # A missing optional measurement must not obscure an input blocker.
    return data


def _diagnose(data: dict) -> tuple[str, str]:
    """Find the first actionable blocker without treating a requested velocity as proof of travel."""
    if not data["loaded"]:
        return "unloaded", "Load the Humanoid example, press Play and start XR."
    if data["fault"]:
        return "fault", "A fault stopped locomotion. Inspect the Isaac console and resolve the fault before restarting."
    launch = r"Save your work, exit Isaac and run .\tools\launch_facial_walking.bat --move --no-recording"
    if not data["enabled"]:
        return "disabled", f"Gaze walking is disabled. {launch}"
    if data["preview"] or data["base"] == "stationary":
        return "preview", f"The base is anchored. Buttons can register without walking or turning. {launch}"
    if not data["playing"]:
        return "paused", "Press Play. A paused timeline cannot process movement."
    if not data["ready"]:
        return "physics", "Wait for physics initialization. Check the Isaac console if it stays unavailable."
    xr = data["xr"]
    if xr is None:
        return "xr_unavailable", "Check the XR extension and headset connection, then start XR."
    if not xr["profile"] or not xr["enabled"]:
        return "xr_session", "Choose an enabled XR profile and start XR in Isaac."
    if not xr["display"] and not xr["viewport"]:
        return "xr_display_viewport", "Start XR to restore both the headset display and the XR viewport."
    if not xr["display"]:
        return "xr_display", "Restore the XR headset display, then look between the buttons."
    if not xr["viewport"]:
        return "xr_viewport", "Enable the XR viewport, then look between the buttons."
    if not xr["tracker"]:
        return "tracker", "Check eye tracker initialization in the Isaac console and reload the Humanoid example."
    state = data["state"]
    if data["owner"] == "face":
        return "face", "FACE owns movement. Dwell on FACE ON to switch it off, then look between the arrows."
    if data["owner"] == "controller" or state in ("controller_wait", "controller", "controller_preview"):
        return "sticks", "Center both controller sticks, then look between the gaze buttons to rearm."
    # An accepted step can continue through a blink. Neither an active request nor a zero request measures motion.
    if state == "stopping":
        return "stopping", "Wait for the step to settle, then look away from the buttons before selecting again."
    if state == "active":
        return "requested", "Request accepted. Check the robot or compare root poses to verify travel."
    if not data["eye_valid"]:
        return "eye", "Check headset fit and eye tracking. A drawn ray can use a fallback that cannot drive the G1."
    if data["blocked"]:
        return "blocked", "The hit was blocked or unrecognized. Clear the sight line and look between buttons first."
    if data["back_disabled"]:
        return "back_disabled", "Reverse is disabled in this profile. Try Forward or a turn."
    if state == "awaiting_release":
        return "rearm", "Look between the buttons until READY, then select a direction."
    if state == "dwelling":
        return "dwell", "Keep looking at the same arrow until the dwell ring fills."
    if state == "idle" and data["owner"] == "gaze":
        if data["mode"] == "hold":
            return "ready", "Keep looking at the desired arrow. Looking away ends a hold. Last action is history."
        return "ready", "Dwell on the desired arrow to request a step. Last action is history."
    return "unavailable", "Check the current HUD input state and Isaac console, then look between the buttons."


def _read_session() -> dict:
    """Make one loopback request with no caller-supplied code, endpoint or runtime changes."""
    script = inspect.getsource(_snapshot) + (
        "\nimport json, omni.timeline\n"
        "print(json.dumps(_snapshot(EX, omni.timeline.get_timeline_interface().is_playing()), allow_nan=False))"
    )
    # Contain helper definitions and imports outside the user's Kit globals. Only EX crosses this boundary.
    code = f"exec({script!r}, {{'EX': EX}})"
    output = io.StringIO()
    with redirect_stdout(output), redirect_stderr(io.StringIO()):
        result = kit_exec.execute(code, "127.0.0.1", kit_exec.DEFAULT_PORT, 5.0)
    if result:
        raise ValueError("The local Kit probe failed")
    data = json.loads(output.getvalue())  # Reject extra output rather than combining multiple observations.
    if not isinstance(data, dict) or type(data.get("loaded")) is not bool:
        raise ValueError("Expected one humanoid snapshot")
    summary_fields = {"base", "owner", "state", "eye_valid", "target", "last_action", "activation_count"}
    if data["loaded"] and not summary_fields <= data.keys():
        raise ValueError("Incomplete humanoid snapshot")
    return data


def main(argv: list[str] | None = None) -> int:
    """Print one terminal or JSON report. Exit nonzero if no usable snapshot was obtained."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", action="store_true", help="Print the diagnosis, guidance and snapshot as JSON.")
    args = parser.parse_args(argv)
    try:
        data = _read_session()
        diagnosis, guidance = _diagnose(data)
    except (ValueError, KeyError, TypeError, AttributeError):
        data = {}  # Keep malformed output and server-side tracebacks out of the terminal report.
        diagnosis = "read_error"
        guidance = "Check the local Isaac Python server on port 8226 and the loaded Humanoid example."
    if args.json:
        print(json.dumps({"diagnosis": diagnosis, "guidance": guidance, "session": data}, allow_nan=False))
    else:
        print(guidance)
        if data.get("loaded"):
            print(f"Base {data['base']} | Owner {data['owner']} | State {data['state']} | Eye {data['eye_valid']}")
            print(
                f"Target {data['target'] or '-'} | Last action {data['last_action'] or '-'}"
                f" | Selections {data['activation_count']}"
            )
            if data.get("xr"):
                print("XR " + " | ".join(f"{key} {value}" for key, value in data["xr"].items()))
            if "root_xyz_m_yaw_rad" in data:
                print("Single root pose (x, y, z in m, yaw in rad)", *data["root_xyz_m_yaw_rad"])
    return 0 if data else 1


if __name__ == "__main__":
    raise SystemExit(main())
