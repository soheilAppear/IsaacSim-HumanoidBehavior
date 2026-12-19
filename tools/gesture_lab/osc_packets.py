# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Encode synthetic Steam Link eye and relaxed mouth bundles without importing Kit or opening a socket."""

from __future__ import annotations

import struct  # OSC lengths and floats use network byte order.
from collections.abc import Iterable, Mapping  # Accept the control schema directly from either runtime.


def bundle(*parts: bytes) -> bytes:
    """Encode an immediate OSC bundle with one big-endian length per element."""
    return b"#bundle\0" + struct.pack(">Q", 1) + b"".join(struct.pack(">I", len(part)) + part for part in parts)


def _float(address: str, value: float) -> bytes:
    """Encode one Steam Link field with a four-byte-aligned string and one float argument."""
    name = f"/sl/xrfb/{address}\0".encode("ascii")  # Terminate the address before padding.
    return name + bytes(-len(name) % 4) + b",f\0\0" + struct.pack(">f", value)  # Use OSC float32.


def eye_packet(weights: Mapping[str, float]) -> bytes:
    """Encode one complete synthetic eye pair with valid upper-face confidence."""
    fields = (_float(f"facew/{key}", value) for key, value in weights.items())  # Preserve both sides.
    return bundle(*fields, _float("facec/UpperFace", 0.9))  # No lower-face fields.


def mouth_packet(expression_names: Iterable[str]) -> bytes:
    """Complete the lower region without advancing the eye sequence."""
    names = (key for key in expression_names if not key.startswith(("EyesClosed", "LidTightener")))
    return bundle(*(_float(f"facew/{key}", 0.0) for key in names), _float("facec/LowerFace", 0.95))  # Relaxed.
