# SPDX-License-Identifier: Apache-2.0

"""Load only the project's pure Python controls without starting the Kit extension."""

from __future__ import annotations

import sys  # Make the extension's single absolute dependency available during import.
from pathlib import Path  # Find source files relative to this checkout regardless of the working directory.

# The extension's own package initializer imports the simulator and its UI.
_SOURCE = Path(__file__).resolve().parents[3] / "source/extensions/isaacsim.robot.policy.examples"
_PACKAGE = "isaacsim.robot.policy.examples.interactive.humanoid"  # Match the dependency in facial_locomotion.
__path__.append(str(_SOURCE.joinpath(*_PACKAGE.split("."))))  # Resolve the original files under a local namespace.

from gesture_lab.runtime import gaze_locomotion  # noqa: E402  # Resolve the shared motion engine first.

_GAZE = _PACKAGE + ".gaze_locomotion"  # Only this dependency needs the fully qualified production name.
if _GAZE in sys.modules:  # Never substitute a different checkout or interfere with an active Kit session.
    raise RuntimeError("Run the gesture lab in its own Python process outside Isaac Sim.")
sys.modules[_GAZE] = gaze_locomotion  # Satisfy the existing absolute import without copying any controller code.
try:
    from gesture_lab.runtime.facial_locomotion import FacialLocomotion, FacialLocomotionConfig  # Original hold logic.
finally:
    del sys.modules[_GAZE]  # Remove the temporary binding even if the controller fails to import.

__all__ = ["FacialLocomotion", "FacialLocomotionConfig"]  # Expose only the two types needed by the experiment.
