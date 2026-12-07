"""Send ONE command to the STM32, built with protocol.command_template, and show the reply.

    python tools/send_once.py 0.2 -2.1            # preview only: prints text + bytes, sends nothing
    python tools/send_once.py 0.2 -2.1 --yes      # really send it on the configured port
    python tools/send_once.py 0 0 --yes --listen 8

X Y are robot millimetres (normally read from the vision overlay / logs). The
coordinates go through the same checks as the pick workflow: inside
workspace_polygon, formatted exactly like the real pick commands (same rounding,
same line ending). Nothing is sent without --yes.
"""

from __future__ import annotations

import argparse
import time

from _common import read_json, resolve

from src.robot_communication import (RobotCommand, RobotLinkError, load_env_file as _env, load_protocol,
                                     resolve_serial_settings)
from src.safety import load_robot_geometry, point_in_polygon


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("x", type=float)
    ap.add_argument("y", type=float)
    ap.add_argument("--class-id", type=int, default=0)
    ap.add_argument("--yes", action="store_true", help="really send (otherwise preview only)")
    ap.add_argument("--listen", type=float, default=5.0, help="seconds to print replies after sending")
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int)
    args = ap.parse_args()

    cfg = read_json("config/robot_config.json")
    protocol = load_protocol(cfg)
    geometry = load_robot_geometry(cfg)
    names = {0: "circle", 1: "square", 2: "triangle"}
    cmd = RobotCommand(1, 0, args.class_id, names.get(args.class_id, "?"), args.x, args.y, None, None, None, None)
    try:
        text = protocol.format_command(cmd)
    except RobotLinkError as exc:
        print(exc)
        return 1
    data = (text + protocol.line_ending).encode(protocol.encoding)
    print(f"command : {text!r} + {protocol.line_ending!r}")
    print(f"bytes   : {data.hex(' ').upper()}")
    if geometry.workspace_polygon is None or not point_in_polygon((args.x, args.y), geometry.workspace_polygon):
        print("REFUSED: X/Y outside workspace_polygon in config/robot_config.json")
        return 1
    if not args.yes:
        print("preview only - add --yes to send")
        return 0
    port, baud = resolve_serial_settings(cfg, _env(resolve(".env")))
    port, baud = args.port or port, args.baud or baud
    if not port or not baud:
        print("serial port / baud rate not configured")
        return 1
    import serial
    try:
        ser = serial.Serial(port, baud, timeout=0.1)
    except Exception as exc:
        print(f"cannot open {port}: {exc}")
        return 1
    try:
        time.sleep(0.2)                      # let the adapter settle after opening
        ser.reset_input_buffer()
        n = ser.write(data)
        ser.flush()
        print(f"sent {n} bytes on {port} @ {baud}")
        end, buf = time.time() + args.listen, b""
        while time.time() < end:
            buf += ser.read(256)
        if buf:
            print(f"reply   : {buf!r}")
            print(f"reply hex: {buf.hex(' ').upper()}")
        else:
            print(f"no reply within {args.listen:g} s (normal if the firmware does not answer)")
    finally:
        ser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
