# SPDX-License-Identifier: Apache-2.0

"""Keep the original lab import available for scripts written before the preview coach."""

from gesture_lab.runtime.eye_retry import WinkGuard  # Use the identical decision rule in both previews.

__all__ = ["WinkGuard"]  # Preserve the original standalone interface.
