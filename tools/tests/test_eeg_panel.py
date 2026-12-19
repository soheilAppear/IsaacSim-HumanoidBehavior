# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check desktop acquisition shutdown without loading Tk, a display or EEG hardware."""

from __future__ import annotations

import importlib.util  # Load a private panel instance so the Tk double cannot leak into other tests.
import json  # Inspect the session the caller finalizes after the panel returns.
import sys  # Scope the checkout import and the fake Tk module to this test.
import unittest  # Exercise the same lifecycle as the standalone EEG runner.
from pathlib import Path  # Find the panel independently of the current working directory.
from tempfile import TemporaryDirectory  # Keep real recorder output out of the user's session folder.
from unittest.mock import Mock, patch  # Substitute widgets and timer delivery only.

_TOOLS = Path(__file__).resolve().parents[1]  # Locate the EEG package in this checkout.
with patch.object(sys, "path", [str(_TOOLS), *sys.path]):
    from eeg.app import PreviewApp  # Exercise the real event queue, stop flag and recorder.


class TestEegPanel(unittest.TestCase):
    """Stop an unlimited panel on the same tick that consumes an acquisition failure."""

    def _check_failure(self, state: str, *, stream_first: bool) -> None:
        tk = Mock(TclError=RuntimeError)  # No actual Tcl interpreter or desktop is needed.
        root = tk.Tk.return_value  # Inspect scheduled callbacks and window destruction.
        canvas = tk.Canvas.return_value  # Count redraws before and after a failure.
        canvas.winfo_width.return_value = 900  # Let a healthy tick draw normally.
        spec = importlib.util.spec_from_file_location("test_panel", _TOOLS / "eeg" / "panel.py")
        panel = importlib.util.module_from_spec(spec)  # Avoid replacing the normal eeg.panel module.
        with patch.dict(sys.modules, {"tkinter": tk}):  # Allow use on Python builds without Tk.
            spec.loader.exec_module(panel)  # Keep both Tk and ttk widgets inert.
        message = f"Acquisition {state}"  # This exact error must reach the user's recording metadata.

        def mainloop() -> None:
            if stream_first:  # Exercise an ordinary redraw before a mid-session disconnect.
                app.events.put({"type": "status", "state": "streaming", "message": "Streaming"})
                root.after.call_args.args[1]()  # Dispatch the initial timer synchronously.
                root.destroy.assert_not_called()  # A healthy unlimited recording must stay open.
                self.assertEqual(root.after.call_count, 2)  # Exactly one further refresh should be pending.
            app.events.put({"type": "status", "state": state, "message": message})  # Deliver a terminal status.
            refresh = root.after.call_args.args[1]  # Dispatch only the next tick to bound a broken loop.
            refresh()  # PreviewApp.pump sets the stop flag without raising an exception.
            self.assertEqual(app.error, message)  # Preserve the cause before the caller drains remaining events.
            root.destroy.assert_called_once_with()  # The panel's finally block must not hide a stuck loop.
            refresh()  # A late callback after closure must be harmless.

        root.mainloop.side_effect = mainloop  # Run the narrow event loop instead of blocking on user input.
        with TemporaryDirectory() as output:  # Exercise real session finalization in an isolated location.
            app = PreviewApp("synthetic", Path(output), None, {})  # No acquisition worker or device required.
            try:
                panel.run_panel(app, duration=0)  # An unlimited session cannot rely on a timeout to exit.
            finally:
                result = app.finish()  # The outer launcher owns the final drain and file close.
            root.destroy.assert_called_once_with()  # Late callbacks and shutdown cannot destroy the window twice.
            self.assertEqual(root.after.call_count, 1 + int(stream_first))  # No timer after terminal input.
            self.assertEqual(canvas.delete.call_count, int(stream_first))  # No redraw of a failed preview.
            self.assertEqual(result, 1)  # A disconnect must not appear to be a normal stop.
            metadata = json.loads((app.recorder.path / "metadata.json").read_text(encoding="utf-8"))
            self.assertEqual((metadata["outcome"], metadata["error"]), ("failed", message))  # Keep the exact reason.

    def test_failure_on_first_refresh(self) -> None:
        self._check_failure("error", stream_first=False)  # An acquisition can fail before streaming begins.

    def test_disconnect_after_normal_refresh(self) -> None:
        self._check_failure("disconnected", stream_first=True)  # A running session can lose its device.
