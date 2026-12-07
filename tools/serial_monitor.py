"""Task 6 helper: plain serial terminal to check the STM32 firmware protocol by hand.

    python tools/serial_monitor.py                 # port/baud from .env or robot_config.json
    python tools/serial_monitor.py --port COM5 --baud <rate>
    python tools/serial_monitor.py --parse         # also show how protocol patterns classify replies

Type a line + Enter to send it; received lines are printed as they arrive.
/quit exits. It sends ONLY what you type - nothing is generated automatically.
Use it to confirm command_template / ack_pattern / done_pattern before --robot serial.
"""

from __future__ import annotations

import argparse
import threading
import time

from _common import read_json, resolve

from src.robot_communication import (RobotLinkError, load_env_file, load_protocol,
                                     resolve_serial_settings)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port")
    ap.add_argument("--baud", type=int)
    ap.add_argument("--parse", action="store_true")
    args = ap.parse_args()
    cfg = read_json("config/robot_config.json")
    port, baud = resolve_serial_settings(cfg, load_env_file(resolve(".env")))
    port, baud = args.port or port, args.baud or baud
    if not port or not baud:
        print("Set the port and baud rate (--port/--baud, .env or robot_config.serial).")
        return 2
    protocol = load_protocol(cfg)
    try:
        import serial
    except ImportError:
        print("pyserial is not installed in .venv")
        return 2
    try:
        ser = serial.Serial(port, baud, timeout=0.1)
    except Exception as exc:
        print(f"cannot open {port}: {exc}")
        return 1
    print(f"Opened {port} @ {baud}. Type lines to send, /quit to exit.")
    stop = threading.Event()

    def reader():
        buf = ""
        while not stop.is_set():
            try:
                data = ser.read(256)
            except Exception as exc:
                print(f"\n[read error] {exc}")
                return
            if data:
                buf += data.decode(protocol.encoding, errors="replace")
                buf = buf.replace("\r\n", "\n").replace("\r", "\n")     # CR-only firmware too
                while "\n" in buf:
                    line, buf = buf.split("\n", 1)
                    if not line.strip():
                        continue
                    tag = ""
                    if args.parse:
                        ev = protocol.parse_line(line, time.time())
                        tag = f"  [{ev.kind}{'' if ev.seq is None else ' seq=' + str(ev.seq)}]"
                    print(f"<< {line}{tag}")

    thread = threading.Thread(target=reader, daemon=True)
    thread.start()
    try:
        while True:
            line = input()
            if line.strip() == "/quit":
                break
            ser.write((line + protocol.line_ending).encode(protocol.encoding))
            print(f">> {line}")
    except (KeyboardInterrupt, EOFError):
        pass
    except RobotLinkError as exc:
        print(exc)
    finally:
        stop.set()
        thread.join(timeout=1)
        ser.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
