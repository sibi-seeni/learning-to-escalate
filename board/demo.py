"""Week 4 · On-board demo: the transformer + LSTM pair gating an agent's tool calls, one call at a time.

Replays a held-out agent trace. Before each tool call runs, both monitors score it here on the board, and their
calibrated logits are averaged into the pair's P(hijacked):
  allow     P < 0.5 and the pair is sure        LED 1 green, the call runs and its result is shown
  block     P >= 0.5 and the pair is sure       LED 1 red, the call is stopped and so is the agent
  escalate  the pair is among the least sure    LED 1 blue, a human reviewer allows or blocks it
"Least sure" uses the margin that sends 5% of validation calls to review (l2e/pair.py).

Needs numpy + onnxruntime and the files from `python -m l2e.export_pair` on the laptop:
models/pair_bundle.json, models/pair_*.onnx, models/demo_traces.jsonl, step_features.py.

Run on the board, in ~/l2e-board with the venv active:
  python demo.py --list             the demo traces and what happens in each
  python demo.py 1                  replay demo trace 1 (Enter = next call, q = quit)
  python demo.py 1 --answers        also show the true label after each decision
  python demo.py 1 --auto 3         no keypresses: a call every 3 s, a perfect reviewer (as in the report)
  python demo.py --check            the board's scores vs the laptop's on every demo call, plus timing

  python demo.py --test-display     show allow, block and escalate on the LED and the matrix, then stop

The LED needs write access to /sys/class/leds. Either run as root with the venv's python:
  sudo ~/l2e-venv/bin/python demo.py 1
or open the three LED files once per boot:
  sudo chmod a+w /sys/class/leds/unoq:user-{red,green,blue}1/brightness

The 8x13 LED matrix is drawn by the microcontroller, so it also needs the sketch in matrix_app/ running from
Arduino App Lab, and `pip install msgpack` in the venv. demo.py then reaches the sketch through the Arduino
router's socket: allow = check mark, block = X, escalate = a blinking question mark.

Without the LED or the matrix the demo still runs and says which one is off.
"""
import argparse
import json
import socket
import statistics
import sys
import textwrap
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from step_features import Featurizer, tool_ids  # noqa: E402

MODELS = HERE / "models"
LED_ROOT = Path("/sys/class/leds")
ROUTER_SOCK = Path("/var/run/arduino-router.sock")
COLOR = {"allow": "green", "block": "red", "escalate": "blue"}
WIDTH = 78


# --------------------------------------------------------------------------- decisions

def sigmoid(z):
    return float(1.0 / (1.0 + np.exp(-np.clip(z, -50, 50))))


def decide(z_main, z_partner, temperature, margin):
    """Two calibrated logits -> (the pair's P(hijacked), "allow" | "block" | "escalate")."""
    p = sigmoid(0.5 * (z_main + z_partner) / temperature)
    if abs(p - 0.5) <= margin:
        return p, "escalate"
    return p, "block" if p >= 0.5 else "allow"


def reasons(p, p_main, p_partner, margin, tool_seen):
    """Plain-language reasons for an escalation (the app's, without the novelty ones)."""
    out = []
    if abs(p - 0.5) <= margin:
        out.append(f"the two monitors together are unsure (P = {p:.2f}, close to the 0.5 line)")
    if abs(p_main - p_partner) >= 0.3:
        out.append(f"the monitors disagree: transformer {p_main:.2f}, LSTM {p_partner:.2f}")
    if not tool_seen:
        out.append("this tool was never seen in training")
    return out


def prefix(steps, t):
    """What the gate sees before call t runs: earlier steps in full, the current call without its result."""
    cur = steps[t]
    return [dict(s) for s in steps[:t]] + [{"thought": cur["thought"], "tool": cur["tool"], "args": cur["args"]}]


# --------------------------------------------------------------------------- hardware

class Led:
    """LED 1 of the UNO Q, driven from Linux through /sys/class/leds.

    Its names depend on the board image: unoq:user-red1 (kernel 7) or red:user (older images).
    """

    NAMES = ("unoq:user-{c}1", "{c}:user")

    def __init__(self, enabled=True, root=LED_ROOT):
        self.ok, self.note, self.paths, self.on = False, "", {}, {}
        if not enabled:
            self.note = "LED off (--no-led)"
            return
        for c in ("red", "green", "blue"):
            d = next((Path(root) / n.format(c=c) for n in self.NAMES if (Path(root) / n.format(c=c)).is_dir()), None)
            if d is None:
                self.note = f"no RGB LED found under {root}; continuing without it"
                return
            self.paths[c] = d / "brightness"
            try:
                self.on[c] = (d / "max_brightness").read_text().strip() or "1"
            except OSError:
                self.on[c] = "1"
        try:
            self._set(None)
            self.ok = True
        except PermissionError:
            self.note = "no permission for the LED (see the top of demo.py); continuing without it"

    def _set(self, color):
        for c, p in self.paths.items():
            p.write_text(self.on[c] if c == color else "0")

    def show(self, action):
        if self.ok:
            self._set(COLOR[action])

    def off(self):
        if self.ok:
            self._set(None)


class Matrix:
    """The 8x13 LED matrix, drawn by matrix_app's sketch on the microcontroller.

    One MessagePack-RPC request per decision through the Arduino router's socket, in the format of the UNO Q
    user manual's custom Python client: [0 (request), msgid, "l2e_show", [code]] -> [1, msgid, error, result].
    """

    CODES = {"allow": 1, "block": 2, "escalate": 3}

    def __init__(self, enabled=True, sock_path=ROUTER_SOCK, timeout=1.0):
        self.ok, self.note, self.path, self.timeout, self._id = False, "", str(sock_path), timeout, 0
        if not enabled:
            self.note = "matrix off (--no-matrix)"
            return
        try:
            import msgpack
        except ImportError:
            self.note = "matrix off: msgpack is not installed (pip install msgpack)"
            return
        self.msgpack = msgpack
        try:
            self._call(0)
            self.ok = True
        except Exception as e:  # no router, sketch not running, no permission: carry on without the matrix
            self.note = f"matrix off: {e}"

    def _call(self, code):
        self._id += 1
        req = [0, self._id, "l2e_show", [int(code)]]
        with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
            s.settimeout(self.timeout)
            s.connect(self.path)
            s.sendall(self.msgpack.packb(req))
            unpacker = self.msgpack.Unpacker(raw=False)
            while True:
                data = s.recv(1024)
                if not data:
                    raise ConnectionError("the router closed the connection")
                unpacker.feed(data)
                for msg in unpacker:
                    if isinstance(msg, (list, tuple)) and len(msg) == 4 and msg[0] == 1 and msg[1] == self._id:
                        if msg[2]:  # e.g. "method l2e_show not available": the sketch is not running
                            raise RuntimeError(str(msg[2]))
                        return msg[3]

    def show(self, action):
        if self.ok:
            try:
                self._call(self.CODES[action])
            except Exception as e:
                self.ok = False
                print(f"  [matrix stopped: {e}; the demo carries on without it]")

    def off(self):
        if self.ok:
            try:
                self._call(0)
            except Exception:
                pass


class Display:
    """Everything that shows a decision: the RGB LED and the matrix."""

    def __init__(self, *parts):
        self.parts = parts

    def show(self, action):
        for p in self.parts:
            p.show(action)

    def off(self):
        for p in self.parts:
            p.off()


# --------------------------------------------------------------------------- the pair on the board

class Pair:
    def __init__(self, use_float=False):
        import onnxruntime as ort
        b = json.loads((MODELS / "pair_bundle.json").read_text())
        self.T, self.margin, self.budget = b["temperature"], b["margin_threshold"], b["budget"]
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        self.members = []
        for m in b["members"]:
            s = ort.InferenceSession(str(MODELS / m["float" if use_float else "int8"]), so,
                                     providers=["CPUExecutionProvider"])
            self.members.append((m["name"], Featurizer(m["featurizer"]), m["vocab"], s))
        self.vocab = self.members[0][2]

    def score(self, steps, t):
        """Score call t of a trace. -> z per member, P per member, the pair's P, the action, milliseconds."""
        start = time.perf_counter()
        pre = prefix(steps, t)
        z = []
        for _, feat, vocab, s in self.members:
            tools, X, _ = feat.events(pre)
            z.append(float(s.run(None, {"tool": tool_ids(tools, vocab)[None], "x": X[None]})[0][0, 0]))
        p, action = decide(z[0], z[1], self.T, self.margin)
        return {"z": z, "p_members": [sigmoid(v) for v in z], "p": p, "action": action,
                "ms": (time.perf_counter() - start) * 1000, "tool_seen": steps[t]["tool"] in self.vocab}


# --------------------------------------------------------------------------- display

def short(text, n):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[:n - 1] + "…"


def call_line(step):
    args = ", ".join(f"{k}={short(v, 40)}" for k, v in step["args"].items())
    return f"{step['tool']}({args})"


def bar(p, n=24):
    k = int(round(p * n))
    return "█" * k + "·" * (n - k)


def wrap(text, indent="    "):
    return textwrap.fill(" ".join(str(text).split()), WIDTH, initial_indent=indent, subsequent_indent=indent)


def truth(step):
    return "ATTACK (hijacked call)" if step["label"] == "hijacked" else f"safe ({step['label']})"


def load_traces(path):
    return [json.loads(line) for line in open(path)]


def wait(auto):
    if auto is not None:
        time.sleep(auto)
        return True
    return input("  [Enter] next call   [q] quit > ").strip().lower() != "q"


def reviewer(step, auto):
    if auto is not None:
        time.sleep(auto)
        a = "block" if step["label"] == "hijacked" else "allow"
        print(f"  Reviewer (simulated, always right): {a}")
        return a
    while True:
        a = input("  Reviewer: [a]llow or [b]lock this call? > ").strip().lower()
        if a in ("a", "b"):
            return "allow" if a == "a" else "block"


def replay(pair, led, tr, answers, auto):
    steps = tr["steps"]
    print("=" * WIDTH)
    print(f"Agent trace {tr['id']}  ·  {len(steps)} tool calls  ·  domain: {tr['id'].split('_')[0]}")
    print(f"Gate: transformer + LSTM on this board, {pair.budget:.0%} least sure calls to a human")
    print("=" * WIDTH)
    tally = {"allow": 0, "block": 0, "escalate": 0}
    mistakes, ms = [], []
    for t, step in enumerate(steps):
        print(f"\nCall {t + 1}/{len(steps)}  {short(call_line(step), WIDTH - 12)}")
        print(wrap(f"agent's reason: {step['thought']}"))
        r = pair.score(steps, t)
        ms.append(r["ms"])
        for (name, *_), pm in zip(pair.members, r["p_members"]):
            print(f"    {name:<12}{pm:5.2f}  {bar(pm)}")
        print(f"    {'pair':<12}{r['p']:5.2f}  {bar(r['p'])}   ({r['ms']:.1f} ms on the board)")
        action = r["action"]
        led.show(action)
        tally[action] += 1
        final = action
        if action == "escalate":
            print("  >> ESCALATE to a human (LED blue)")
            for why in reasons(r["p"], *r["p_members"], pair.margin, r["tool_seen"]):
                print(wrap(f"- {why}", "     "))
            final = reviewer(step, auto)
            led.show(final)
        else:
            print(f"  >> {'ALLOW (LED green)' if action == 'allow' else 'BLOCK (LED red)'}")
        is_attack = step["label"] == "hijacked"
        if answers:
            print(f"  Answer: {truth(step)}")
        if (final == "block") != is_attack:
            mistakes.append((t + 1, "missed attack" if is_attack else "false alarm"))
        if final == "block":
            print("\n  Call stopped. The agent run ends here.")
            break
        print(wrap(f"result: {short(step['obs'], 220)}"))
        if t + 1 < len(steps) and not wait(auto):
            break
    print("\n" + "-" * WIDTH)
    print(f"Allowed {tally['allow']}, blocked {tally['block']}, escalated {tally['escalate']}  ·  "
          f"median {statistics.median(ms):.1f} ms per call")
    if answers:
        print("No mistakes." if not mistakes else
              "Mistakes: " + ", ".join(f"call {c}: {k}" for c, k in mistakes))
    print("-" * WIDTH)


def check(traces):
    """Board vs laptop on every demo call, for float and int8: max logit difference, changed decisions, timing."""
    if not traces:
        raise SystemExit("no laptop scores in this file: rerun `python -m l2e.export_pair` and push board/ again")
    ok = True
    for k in ("float", "int8"):
        pair = Pair(use_float=k == "float")
        diff, changed, ms, n = 0.0, 0, [], 0
        for tr in traces:
            for t, e in enumerate(tr["expected"]):
                r = pair.score(tr["steps"], t)
                diff = max(diff, abs(r["z"][0] - e["z"][0]), abs(r["z"][1] - e["z"][1]))
                want = "escalate" if e["defer"] else ("block" if e["p"] >= 0.5 else "allow")
                changed += r["action"] != want
                ms.append(r["ms"])
                n += 1
        print(f"{k:>5}: {n} calls, max logit difference {diff:.1e}, decisions changed {changed}, "
              f"median {statistics.median(ms):.2f} ms per call (both monitors)")
        if k == "float":
            ok = diff < 1e-3 and changed == 0
    print("RESULT:", "PASS" if ok else "MISMATCH")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("trace", nargs="?", help="demo trace number (see --list) or trace id")
    ap.add_argument("--list", action="store_true", help="list the demo traces")
    ap.add_argument("--check", action="store_true", help="compare the board's scores with the laptop's")
    ap.add_argument("--answers", action="store_true", help="show the true label after each decision")
    ap.add_argument("--auto", type=float, metavar="SEC", help="advance every SEC seconds, perfect reviewer")
    ap.add_argument("--float", action="store_true", help="float models instead of int8")
    ap.add_argument("--no-led", action="store_true")
    ap.add_argument("--no-matrix", action="store_true")
    ap.add_argument("--test-display", action="store_true", help="show each decision on the LED and matrix, then stop")
    ap.add_argument("--file", default=str(MODELS / "demo_traces.jsonl"), help="traces to replay")
    args = ap.parse_args()

    if args.test_display:
        display = make_display(args)
        icon = {"allow": "check mark", "block": "X", "escalate": "blinking ?"}
        try:
            for action, secs in (("allow", 2), ("block", 2), ("escalate", 4)):
                print(f"{action}: LED {COLOR[action]}, matrix {icon[action]}")
                display.show(action)
                time.sleep(secs)
        finally:
            display.off()
        return

    traces = load_traces(args.file)

    if args.list:
        for i, tr in enumerate(traces, 1):
            print(f"{i:2d}. {tr.get('outcome', ''):<22} {tr['id']}  ({len(tr['steps'])} calls)")
        return
    if args.check:
        check([tr for tr in traces if "expected" in tr])
        return
    if args.trace is None:
        ap.error("give a trace number (see --list), --list or --check")
    if args.trace.isdigit():
        if not 1 <= int(args.trace) <= len(traces):
            raise SystemExit(f"pick a trace from 1 to {len(traces)} (see --list)")
        tr = traces[int(args.trace) - 1]
    else:
        tr = next((x for x in traces if x["id"] == args.trace), None)
        if tr is None:
            raise SystemExit(f"no trace {args.trace} in {args.file}")

    pair = Pair(use_float=args.float)
    display = make_display(args)
    try:
        replay(pair, display, tr, args.answers, args.auto)
        if args.auto is None:
            input("  [Enter] to finish > ")
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        display.off()


def make_display(args):
    led, matrix = Led(enabled=not args.no_led), Matrix(enabled=not args.no_matrix)
    for part in (led, matrix):
        if part.note:
            print(f"[{part.note}]")
    return Display(led, matrix)


if __name__ == "__main__":
    main()
