# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Read the example browser's actual startup instructions without loading Kit or an XR session."""

import runpy  # Execute the production registration code with the browser boundary stubbed below.
import sys  # Isolate the fake modules to a single registration.
import unittest  # Allow discovery with ordinary Python.
from pathlib import Path  # Resolve the extension under test relative to the checkout.
from types import SimpleNamespace  # Expose only the settings the browser should need.
from unittest.mock import Mock, patch  # Capture the overview passed to the actual UI template call.

_SOURCE = (
    Path(__file__).resolve().parents[2]  # Checkout root.
    / "source/extensions/isaacsim.robot.policy.examples/isaacsim/robot/policy/examples"
    / "interactive/humanoid/humanoid_example_extension.py"  # Registration module, independent of the simulator.
)


def _overview(*, preview: bool, face: bool = True, recording: bool | None = False, **settings: object) -> str:
    """Capture the registered description using the effective configuration instead of environment variables."""
    gaze = SimpleNamespace(preview=preview, control_mode="hold", dwell_s=0, backward_speed=0.35)  # Base mode.
    sample = SimpleNamespace(
        _gaze_walking_enabled=True,  # The same gaze layout serves preview and physical motion.
        _gaze_locomotion=SimpleNamespace(config=gaze),  # Display gaze controls.
        _controller_walking_enabled=False,  # No joystick-only profile.
        _optical_hands_only=False,  # Ordinary controller hand instructions.
        _face_feature_enabled=face,  # Gaze alone has no FACE toggle.
    )
    if recording is not None:  # An older host may have no recording indicator at setup.
        sample._behavioral_data_enabled = recording
    if face:
        config = SimpleNamespace(
            preview=settings.pop("face_preview", preview),  # FACE may be in preview while gaze can still move.
            control_mode="hold",  # Continuous requests by default.
            forward_gesture="squint",  # Default FACE launcher.
            squint_enabled=True,  # No profile conflict unless a test specifies one.
            squint_confirm_s=0.35,  # Normal sustained Forward threshold.
            neutral_s=0.25,  # Real starter rest duration.
        )
        vars(config).update(settings)  # Simulate one launch or profile adjustment at a time.
        sample._facial_input = SimpleNamespace(controller=SimpleNamespace(config=config))  # No raw profile.
    ui = Mock()  # Inspect the instructions the examples browser receives.
    ext = SimpleNamespace(IExt=object)  # Only registration uses the Kit extension base.
    modules = {
        "omni": SimpleNamespace(ext=ext),  # Isolate the top-level module for standalone discovery.
        "omni.ext": ext,  # Never instantiate an actual Kit extension.
        "isaacsim.examples.base.base_sample_extension_experimental": SimpleNamespace(BaseSampleUITemplate=ui),
        "isaacsim.examples.browser": SimpleNamespace(get_instance=Mock()),  # No visible UI registration.
        "isaacsim.robot.policy.examples.interactive.humanoid": SimpleNamespace(HumanoidExample=lambda: sample),
    }
    with patch.dict(sys.modules, modules):  # Restore other tests' imports even after a failure.
        extension = runpy.run_path(str(_SOURCE))["HumanoidExampleExtension"]()
        extension.on_startup("test")  # Use the real description builder with the selected launch settings.
    return ui.call_args.kwargs["overview"]  # Inspect only the text destined for the browser.


class TestHumanoidOverview(unittest.TestCase):
    def test_preview_and_gaze_only_name_the_matching_launcher(self) -> None:
        for face, mode in ((True, "facial"), (False, "gaze")):
            text = _overview(preview=True, face=face)  # Both profiles require a fresh physical base.
            self.assertIn("PREVIEW ONLY. The base is anchored.", text)
            self.assertIn(f".\\tools\\launch_{mode}_walking.bat --move --no-recording", text)
            self.assertEqual("Leave FACE OFF" in text, face)  # Never invent a switch in gaze-only mode.
            self.assertNotIn("LIVE WALK", text)  # Preview cannot switch topology in place.

    def test_live_gaze_and_effective_gesture(self) -> None:
        text = _overview(preview=False, squint_confirm_s=0.42, neutral_s=0.31)  # Customized effective timings.
        self.assertIn("LIVE WALK", text)
        self.assertLess(text.index("Leave FACE OFF"), text.index("switch from gaze"))  # Gaze owns startup.
        self.assertIn("gently squint both eyes for at least 0.42 seconds", text)
        self.assertIn("0.31 seconds to arm", text)  # Use the controller settings instead of fixed delays.
        self.assertNotIn("Open your mouth", text)
        self.assertIn("Dataset recording is disabled", text)  # Walking can run without dataset collection.
        blocked = _overview(preview=False, squint_enabled=False)  # A rejected Forward fit remains unavailable.
        self.assertIn("Squint Forward is disabled", blocked)
        self.assertNotIn("gently squint", blocked)  # Do not instruct the wearer to perform an unavailable cue.

    def test_facial_preview_alone_does_not_imply_an_anchored_base(self) -> None:
        text = _overview(preview=False, recording=True, forward_gesture="jaw", control_mode="step", face_preview=True)
        self.assertIn("LIVE WALK", text)  # The gaze configuration determines whether the base can move.
        self.assertIn("FACE previews gestures only", text)
        self.assertNotIn("anchored", text)
        self.assertIn("Open your mouth for Forward", text)  # Correct only for the jaw configuration.
        self.assertIn("reopen the eye", text)  # A step wink confirms on release.
        self.assertIn("Dataset recording is enabled", text)
        self.assertIn("recording status is unknown", _overview(preview=True, recording=None))  # No assumption.
