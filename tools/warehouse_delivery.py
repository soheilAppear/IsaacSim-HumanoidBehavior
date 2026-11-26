#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Start, inspect, or remove shelf-delivery scoring in the open G1 warehouse."""

import argparse

from kit_exec import DEFAULT_HOST, DEFAULT_PORT, execute


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("start", "status", "off"))
    action = parser.parse_args().action
    commands = {
        "start": (
            "from isaacsim.robot.policy.examples.interactive.humanoid.warehouse_delivery import enable_delivery\n"
            "delivery = enable_delivery(EX)"
        ),
        "status": "delivery = getattr(EX, '_delivery_challenge', None)",
        "off": (
            "delivery = getattr(EX, '_delivery_challenge', None)\n"
            "if delivery is not None: delivery.close()\n"
            "delivery = None"
        ),
    }
    code = (
        "import json\n"
        + commands[action]
        + "\nprint(json.dumps(delivery.status() if delivery is not None else {'enabled': False, 'available': False, 'phase': 'off'}))"
    )
    return execute(code, DEFAULT_HOST, DEFAULT_PORT, 15.0)


if __name__ == "__main__":
    raise SystemExit(main())
