# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Speak short eye-calibration cues without blocking the simulator update thread.

The worker reuses the repository's offline SAPI backend and selects an explicit
headset output. One pending cue is retained. A newer phase replaces an unspoken
cue, and reset discards pending work. An already speaking short cue can finish
after cancellation, while its obsolete completion cannot overwrite current status.
The calibration clock owns measurement timing. These cues follow state changes,
and their playback completion does not change preparation or capture windows.
"""

from __future__ import annotations

import importlib.util
import threading
from pathlib import Path
from types import ModuleType

DEFAULT_DEVICE = "Speakers (Steam Streaming Speakers)"
PREPARATION_CUES = {
    "neutral": "Get ready. Relax both eyes.",
    "blink": "Get ready to blink normally.",
    "left_wink": "Get ready. Left wink, right eye open.",
    "right_wink": "Wink your right eye naturally. Let your left eye relax.",
    "squint": "Use your smallest comfortable squint. Avoid squeezing hard.",
}
CAPTURE_CUES = {
    "neutral": "Measuring now. Keep your eyes relaxed.",
    "blink": "Measuring. Blink normally.",
    "left_wink": "Measuring now. Keep holding your left wink.",
    "right_wink": "Measuring now. Keep holding your right wink.",
    "squint": "Hold that easy squint, eyes partly open.",
}
TERMINAL_CUES = {
    "complete": "Calibration complete. Relax. Face control is off.",
    "cancelled": "Calibration cancelled. Relax your eyes.",
    "failed": "Calibration stopped. Relax and check the panel.",
}
CANCELLATION_CUES = {
    "timeline_pause": "Calibration stopped. Simulation paused.",
    "timeline_stop": "Calibration stopped. Simulation stopped.",
    "scene_reset": "Calibration stopped. Scene reset.",
    "scene_closed": "Calibration stopped. Scene closed.",
    "recentered": "Calibration stopped. View recentered.",
    "input_fault": "Calibration stopped. Control input fault.",
    "articulation_fault": "Calibration stopped. Robot control fault.",
    "control_reset": "Calibration stopped. Controls reset.",
    "session_lost": "Calibration stopped. Headset connection lost.",
    "operator_cancelled": TERMINAL_CUES["cancelled"],
    "gaze_cancelled": TERMINAL_CUES["cancelled"],
}
INTERRUPTION_CUES = {
    "tracking": "Calibration stopped. Eye tracking was lost.",
    "timing": "Calibration stopped. Timing was interrupted.",
    "samples": "Calibration stopped. Too few eye samples.",
}
FAILURE_CUES = {
    "neutral": "Relaxed eye check failed. Relax and check the panel.",
    "blink": "Blink check failed. Relax and check the panel.",
    "left_wink": "Left wink check failed. Relax and check the panel.",
    "right_wink": "Right wink check failed. Relax and check the panel.",
    "squint": "Squint check failed. Relax and check the panel.",
}
SQUINT_REFRESH_COMPLETE_CUE = "Squint refreshed. Wink settings retained. Face control is off."


def _load_backend() -> ModuleType:
    """Load the existing offline audio backend from this complete checkout."""
    for parent in Path(__file__).resolve().parents:
        source = parent / "tools" / "eeg" / "audio.py"
        if source.is_file():
            spec = importlib.util.spec_from_file_location("humanoid_calibration_sapi_backend", source)
            if spec is None or spec.loader is None:
                raise RuntimeError("The offline audio backend could not be loaded")
            backend = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(backend)
            return backend
    raise RuntimeError("The checkout's tools/eeg/audio.py backend is unavailable")


class CalibrationAudio:
    """Play state-change cues on a serial background worker with a bounded queue.

    Args:
        device_name: Exact audio output name or token ID exposed by Windows SAPI.

    Raises:
        ValueError: The requested device is empty or malformed.

    The constructor creates no process and plays no sound. Call update with the
    calibration's status after explicit start and on subsequent ticks. Reset when
    the host resets, and close when it tears down. Backend failures remain visible
    in status without stopping the visual calibration sequence.
    """

    def __init__(self, device_name: str = DEFAULT_DEVICE) -> None:
        if not isinstance(device_name, str) or not device_name.strip() or "\0" in device_name:
            raise ValueError("Calibration audio needs an exact nonempty output name or ID")
        self.device_name = device_name
        self._condition = threading.Condition()
        self._worker: threading.Thread | None = None
        self._backend: ModuleType | None = None
        self._pending: tuple[int, str] | None = None
        self._last_key: tuple | None = None
        self._generation = 0
        self._device_epoch = 0
        self._session_active = False
        self._closed = False
        self._busy = False
        self._device: dict[str, str] | None = None
        self._error: str | None = None

    def update(self, status: dict) -> None:
        """Queue one short cue when the calibration phase or capture state changes."""
        if not isinstance(status, dict):
            return
        state = status.get("state")
        phase = status.get("phase")
        preparing = status.get("preparing") is True
        key = (state, phase, preparing) if state == "running" else (state,)
        if state == "running":
            cue = (PREPARATION_CUES if preparing else CAPTURE_CUES).get(phase)
        elif state == "cancelled":
            cue = CANCELLATION_CUES.get(status.get("issue"), TERMINAL_CUES["cancelled"])
        elif state == "failed" and status.get("winks_updated"):
            cue = "Both wink turns are ready. Squint check was unclear. Face control is off."
        elif state == "failed":
            cue = INTERRUPTION_CUES.get(status.get("issue"), FAILURE_CUES.get(phase, TERMINAL_CUES["failed"]))
        elif state == "complete" and status.get("mode") == "squint":
            cue = SQUINT_REFRESH_COMPLETE_CUE
        else:
            cue = TERMINAL_CUES.get(state)
        with self._condition:
            if self._closed or key == self._last_key:
                return
            self._last_key = key
            if cue is None:
                return
            if state == "running":
                self._session_active = True
            else:
                # The host retains the previous calibration outcome across
                # resets. Speak it only for a session observed in this epoch.
                if not self._session_active:
                    return
                self._session_active = False
            self._generation += 1
            self._pending = (self._generation, cue)
            self._error = None
            if self._worker is None:
                self._worker = threading.Thread(target=self._run, name="EyeCalibrationAudio", daemon=True)
                self._worker.start()
            self._condition.notify()

    def reset(self) -> None:
        """Discard queued cues and invalidate old results before another session."""
        with self._condition:
            self._generation += 1
            self._device_epoch += 1
            self._pending = None
            self._last_key = None
            self._session_active = False
            self._device = None
            self._error = None
            self._closed = False
            self._condition.notify()

    def close(self) -> None:
        """Discard pending speech and let an already speaking short cue finish."""
        with self._condition:
            self._generation += 1
            self._device_epoch += 1
            self._pending = None
            self._last_key = None
            self._session_active = False
            self._device = None
            self._closed = True
            self._condition.notify()

    def status(self) -> dict:
        """Return current output and error information without waiting for speech."""
        with self._condition:
            return {
                "enabled": not self._closed,
                "device": dict(self._device) if self._device is not None else None,
                "requested_device": self.device_name,
                "error": self._error,
                "busy": self._busy or self._pending is not None,
            }

    def _select_device(self, backend: ModuleType) -> dict[str, str]:
        """Resolve the exact requested output, preserving the OS default device."""
        outputs = backend.list_audio_outputs(timeout=10.0)
        matching = [device for device in outputs if self.device_name in (device["name"], device["id"])]
        if len(matching) != 1:
            raise RuntimeError(f"Calibration audio output is unavailable or ambiguous: {self.device_name}")
        return matching[0]

    def _run(self) -> None:
        """Consume the latest requested cue, doing all backend work off the caller."""
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending is not None)
                if self._closed:
                    self._worker = None
                    return
                generation, cue = self._pending
                self._pending = None
                self._busy = True
                device = self._device
                device_epoch = self._device_epoch
            try:
                if self._backend is None:
                    self._backend = _load_backend()
                if device is None:
                    device = self._select_device(self._backend)
                with self._condition:
                    # A phase change expires its cue, but a successful device
                    # lookup remains useful throughout this reset epoch. Keep it
                    # so slow enumeration cannot repeatedly starve newer cues.
                    if device_epoch == self._device_epoch and not self._closed:
                        self._device = dict(device)
                    if generation != self._generation or self._closed:
                        continue
                self._backend.speak(cue, device_id=device["id"], volume=60, timeout=12.0)
            except (RuntimeError, OSError, ValueError, ImportError) as error:
                with self._condition:
                    if generation == self._generation and not self._closed:
                        self._error = str(error)
                        self._device = None
            finally:
                with self._condition:
                    self._busy = False
                    self._condition.notify_all()
