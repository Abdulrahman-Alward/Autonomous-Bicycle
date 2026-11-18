"""Motor-disabled live IMU-to-PPO run on the Raspberry Pi. NO MOTOR OUTPUT EXISTS IN THIS SOFTWARE.

    python3 scripts/live_motor_off.py --out live_runs/A1                         # Mode A: wheel speed unavailable
    python3 scripts/live_motor_off.py --out live_runs/B1 --mode B \\
        --model ppo_v2_actor_weights.npz --confirm-motor-disconnected            # Mode B: wheel ASSUMED at rest

While it runs, every latch, watchdog event and refused reset is shown at once. Mid-run resets are disabled (#89):
typing   r + Enter   is refused and logged, so a latch ends the useful inference part of the run. Type   q + Enter
to stop; Ctrl+C also stops and keeps every row written so far. See docs/live_motor_off.md for the checklist and what
each mode can show.
Needs numpy and this repository (run from simulation/reaction_wheel_rl). Runs only with the motor disconnected.
"""
from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))

from hwprep import live_runner as R  # noqa: E402


class Console:
    """One stdin reader for both the prompts and the run-time commands (r, q), and one terminal writer for the safety
    messages. notify() only puts the text on a queue, so the 10 ms loop never waits for the terminal; a separate
    thread prints it. If printing fails, later notify() calls raise, and the runner logs the failure."""

    def __init__(self, stream=sys.stdin, out=None):
        self.q = queue.Queue()
        self.out, self.writer_error = out, None
        self._msgs, self._pending, self._lock = queue.SimpleQueue(), 0, threading.Lock()
        threading.Thread(target=self._read, args=(stream,), daemon=True).start()
        threading.Thread(target=self._write, daemon=True).start()

    def _read(self, stream):
        for line in stream:
            self.q.put(line.rstrip("\n"))

    def _write(self):
        while True:
            text = self._msgs.get()
            try:
                print(text, file=self.out or sys.stdout, flush=True)
            except Exception as exc:                      # noqa: BLE001 - reported through notify()
                self.writer_error = exc
                return
            finally:
                with self._lock:
                    self._pending -= 1

    def notify(self, text):
        """Queue one message for the terminal; never blocks on the terminal itself."""
        if self.writer_error is not None:
            raise RuntimeError(f"terminal output failed: {self.writer_error}")
        with self._lock:
            self._pending += 1
        self._msgs.put(text)

    def drain(self, timeout=2.0):
        """After the run: wait (bounded) until the queued messages are printed."""
        end = time.monotonic() + timeout
        while self._pending > 0 and self.writer_error is None and time.monotonic() < end:
            time.sleep(0.005)

    def input(self, prompt=""):
        print(prompt, end="", flush=True)
        return self.q.get()

    def commands(self):
        out = []
        while not self.q.empty():
            out.append(self.q.get_nowait())
        return out


def main(argv=None, port_factory=None, console=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, help="NEW folder for this run (refused if it exists)")
    ap.add_argument("--mode", choices=("A", "B"), default="A")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--port", default="/dev/serial0")
    ap.add_argument("--model", help="Mode B: the frozen seed 2 export (ppo_v2_actor_weights.npz from the Release)")
    ap.add_argument("--pitch-zero", type=float, help="use this upright pitch (deg) instead of measuring it")
    ap.add_argument("--sign", type=int, choices=(1, -1), default=1, help="+1: right lean positive (provisional)")
    ap.add_argument("--confirm-motor-disconnected", action="store_true")
    ap.add_argument("--label", default="live")
    ap.add_argument("--config", default=str(HERE / "configs" / "hwprep_v0.toml"))
    a = ap.parse_args(argv)
    cfg = tomllib.load(open(a.config, "rb"))
    console = console or Console()
    print(R.LABEL)
    print(f"Mode {a.mode}: wheel speed {R.MODES[a.mode]['wheel']}; controller {R.MODES[a.mode]['controller']}")
    try:
        s = R.run_live(a.mode, a.seconds, a.out, cfg, port=a.port, port_factory=port_factory, model=a.model,
                       pitch_zero=a.pitch_zero, sign=a.sign, confirm_motor_disconnected=a.confirm_motor_disconnected,
                       input_fn=console.input, commands=console.commands, label=a.label,
                       notify=getattr(console, "notify", None))
    except (R.ConfirmationMissing, ValueError, FileExistsError) as exc:
        print(f"not started: {exc}")
        return 2
    finally:
        if hasattr(console, "drain"):
            console.drain()
    sess = s.get("session") or {}
    print(json.dumps({"status": s["status"], "slots_run": sess.get("slots_run"),
                      "latches": len(sess.get("latches", [])),
                      "watchdog_events": sess.get("watchdog_events"), "resets_refused": sess.get("resets_refused"),
                      "controller_calls": sess.get("controller_calls"), "folder": a.out}, indent=1))
    return {"completed": 0, "stopped_by_operator": 0, "interrupted": 130}.get(s["status"], 1)


if __name__ == "__main__":
    raise SystemExit(main())
