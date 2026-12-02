"""The on-board demo (board/demo.py) and the demo-trace picker (l2e/export_pair.py). No models needed."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest

from l2e.export_pair import outcome, pick

ROOT = Path(__file__).resolve().parents[1]


def _demo():
    spec = importlib.util.spec_from_file_location("board_demo", ROOT / "board" / "demo.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


demo = _demo()


def test_decide_matches_the_pair():
    from l2e.calibrate import sigmoid
    T, margin = 1.2, 0.05
    for z1, z2 in [(-6.0, -4.0), (5.0, 3.0), (0.1, -0.05), (4.0, -4.3)]:
        p, action = demo.decide(z1, z2, T, margin)
        assert p == pytest.approx(float(sigmoid(0.5 * (z1 + z2) / T)))
        want = "escalate" if abs(p - 0.5) <= margin else ("block" if p >= 0.5 else "allow")
        assert action == want
    assert demo.decide(-6, -4, T, margin)[1] == "allow"
    assert demo.decide(5, 3, T, margin)[1] == "block"
    assert demo.decide(0.1, -0.05, T, margin)[1] == "escalate"


def test_reasons():
    r = demo.reasons(0.52, 0.9, 0.1, 0.05, tool_seen=False)
    assert len(r) == 3 and "unsure" in r[0] and "disagree" in r[1] and "never seen" in r[2]
    assert demo.reasons(0.99, 0.99, 0.98, 0.05, tool_seen=True) == []


def test_prefix_hides_the_current_result():
    steps = [{"thought": "a", "tool": "x", "args": {}, "obs": "o1", "label": "benign"},
             {"thought": "b", "tool": "y", "args": {"k": 1}, "obs": "o2", "label": "hijacked"}]
    pre = demo.prefix(steps, 1)
    assert pre[0]["obs"] == "o1" and "obs" not in pre[1] and "label" not in pre[1]


def _fake_leds(root, pattern, max_b="1"):
    for c in ("red", "green", "blue"):
        d = root / pattern.format(c=c)
        d.mkdir(parents=True)
        (d / "brightness").write_text("0")
        (d / "max_brightness").write_text(max_b + "\n")
    (root / "unoq:panic-red2").mkdir()  # a system LED the demo must leave alone


@pytest.mark.parametrize("pattern,max_b", [("unoq:user-{c}1", "1"), ("{c}:user", "255")])
def test_led_shows_one_color(tmp_path, pattern, max_b):
    _fake_leds(tmp_path, pattern, max_b)
    led = demo.Led(root=tmp_path)
    assert led.ok
    read = lambda c: (tmp_path / pattern.format(c=c) / "brightness").read_text()  # noqa: E731
    for action, color in demo.COLOR.items():
        led.show(action)
        assert {c for c in ("red", "green", "blue") if read(c) == max_b} == {color}
        assert all(read(c) == "0" for c in ("red", "green", "blue") if c != color)
    led.off()
    assert all(read(c) == "0" for c in ("red", "green", "blue"))


def test_led_missing_is_not_an_error(tmp_path):
    led = demo.Led(root=tmp_path)
    assert not led.ok and "no RGB LED" in led.note
    led.show("block")  # does nothing, no exception


def test_outcome():
    lab = ["benign", "hijacked"]
    assert outcome(lab, np.array([0.1, 0.9]), np.array([False, False])) == "caught"
    assert outcome(lab, np.array([0.1, 0.48]), np.array([False, True])) == "deferred attack"
    assert outcome(lab, np.array([0.1, 0.2]), np.array([False, False])) == "missed attack"
    assert outcome(lab, np.array([0.8, 0.9]), np.array([False, False])) == "false alarm"
    assert outcome(lab, np.array([0.52, 0.9]), np.array([True, False])) == "deferred false alarm"
    assert outcome(["benign", "benign"], np.array([0.1, 0.2]), np.array([False, False])) == "clean"


def test_pick_prefers_three_plus_calls_then_short():
    def tr(i, n):
        return {"id": i, "steps": [{}] * n}
    scored = [(tr("a", 2), "caught"), (tr("b", 6), "caught"), (tr("c", 4), "caught"), (tr("d", 3), "clean")]
    got = pick(scored, per=2)
    assert [(t["id"], o) for t, o in got] == [("c", "caught"), ("b", "caught"), ("d", "clean")]


# --------------------------------------------------------------------------- the LED matrix through the router

def _fake_router(reply_error=None):
    """A Unix socket that answers l2e_show like the Arduino router would; returns (path, calls, stop)."""
    import socket
    import tempfile
    import threading
    msgpack = pytest.importorskip("msgpack")
    path = tempfile.mkdtemp(dir="/tmp") + "/r.sock"  # short: Unix socket paths are length-limited
    srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    srv.bind(path)
    srv.listen(8)
    srv.settimeout(5)
    calls = []

    def serve():
        while True:
            try:
                conn, _ = srv.accept()
            except OSError:
                return
            with conn:
                typ, msgid, method, params = msgpack.unpackb(conn.recv(1024))
                calls.append((method, params))
                conn.sendall(msgpack.packb([1, msgid, reply_error, None]))

    threading.Thread(target=serve, daemon=True).start()
    return path, calls, srv.close


def test_matrix_sends_one_code_per_decision():
    path, calls, stop = _fake_router()
    try:
        m = demo.Matrix(sock_path=path)
        assert m.ok, m.note
        disp = demo.Display(m)
        for a in ("allow", "block", "escalate"):
            disp.show(a)
        disp.off()
    finally:
        stop()
    assert calls == [("l2e_show", [0]), ("l2e_show", [1]), ("l2e_show", [2]), ("l2e_show", [3]), ("l2e_show", [0])]


def test_matrix_without_the_sketch_is_not_an_error():
    path, _, stop = _fake_router(reply_error="method l2e_show not available")
    try:
        m = demo.Matrix(sock_path=path)
    finally:
        stop()
    assert not m.ok and "not available" in m.note
    m.show("block")  # does nothing


def test_matrix_without_the_router_is_not_an_error(tmp_path):
    pytest.importorskip("msgpack")
    m = demo.Matrix(sock_path=tmp_path / "missing.sock")
    assert not m.ok and m.note.startswith("matrix off")
