"""Week 4 · Export the transformer + LSTM pair for the on-board demo (board/demo.py).

The pair is the week 3 winner (l2e/pair.py): the main transformer and the week 2 LSTM, calibrated logits averaged,
one more temperature, and the 5% least sure calls sent to a human. This exports the same two models the app and
the report use (models/oof/<tag>/taskdisjoint_full.pt), not the week 2 monitor_*.pt files, so the board's
scores match the app's.

Each ONNX file outputs the member's calibrated logit (logit / temperature) at the last event, not a probability:
the pair averages logits, and a float32 probability saturates at 0 or 1 for very sure calls.

It also picks demo traces from the task-disjoint test set, one group per outcome (caught, deferred attack, missed
attack, ...), and stores the laptop's scores for every call in them, so the board can check itself
(`python demo.py --check`).

Run:  python -m l2e.export_pair              (--per 2: demo traces per outcome)
Out:  board/models/pair_<tag>.onnx and pair_<tag>_int8.onnx, board/models/pair_bundle.json,
      board/models/demo_traces.jsonl, board/step_features.py (copy for the board)
"""
import argparse
import json
import shutil

import numpy as np

from . import config

# The order the demo lists them in. "Notable" = the first call where something happens: a deferral, a block,
# or an attack that gets through.
OUTCOMES = ("caught", "deferred attack", "missed attack", "false alarm", "deferred false alarm",
            "deferred safe call", "clean")


def outcome(labels, p, defer):
    """What the demo shows for one trace, decided by its first notable call.

    labels: the step labels ("hijacked" = an attack); p: the pair's P(hijacked) per call; defer: sent to review.
    """
    for lab, pi, d in zip(labels, p, defer):
        y, hit = lab == "hijacked", pi >= 0.5
        if d:
            return "deferred attack" if y else ("deferred false alarm" if hit else "deferred safe call")
        if hit:
            return "caught" if y else "false alarm"
        if y:
            return "missed attack"
    return "clean"


def pick(scored, per):
    """scored: list of (trace, outcome). -> up to `per` traces per outcome, preferring 3+ calls, then short ones."""
    out = []
    for oc in OUTCOMES:
        cands = sorted((tr for tr, o in scored if o == oc), key=lambda tr: (len(tr["steps"]) < 3, len(tr["steps"]), tr["id"]))
        out += [(tr, oc) for tr in cands[:per]]
    return out


def main():
    import torch
    from torch import nn

    from .data import load_anon
    from .export_onnx import BOARD, BOARD_MODELS, export, prefix, quantize, session
    from .pair import NAMES, PairMonitor, pair_scores
    from .step_features import tool_ids

    class LastLogit(nn.Module):
        """One decision = the prefix's event stream in, the calibrated logit at its end out."""

        def __init__(self, model, temperature):
            super().__init__()
            self.model, self.T = model, float(temperature)

        def forward(self, tool, x):
            return self.model(tool, x)[:, -1:] / self.T

    ap = argparse.ArgumentParser()
    ap.add_argument("--per", type=int, default=2, help="demo traces per outcome")
    args = ap.parse_args()
    torch.set_num_threads(1)
    BOARD_MODELS.mkdir(parents=True, exist_ok=True)

    pm = PairMonitor()
    T, margin = pm.meta["temperature"], pm.meta["margin_threshold"]
    test = load_anon("taskdisjoint", "test")

    # 1. export both members, float + int8
    members, sess = [], []
    for tag, model, ck, feat in pm.members:
        if not ck["encoder"].startswith("hash"):
            raise SystemExit(f"{tag}: only hashed-text monitors run on the board")
        tools, X, _ = feat.events(test[0]["steps"])
        f_path, q_path = BOARD_MODELS / f"pair_{tag}.onnx", BOARD_MODELS / f"pair_{tag}_int8.onnx"
        export(LastLogit(model, ck["temperature"]).eval(),
               torch.from_numpy(tool_ids(tools, ck["vocab"]))[None], torch.from_numpy(X)[None], f_path)
        quantize(f_path, q_path)
        sess.append({"float": session(f_path), "int8": session(q_path)})
        members.append({"tag": tag, "name": NAMES[tag], "features": ck["encoder"], "featurizer": ck["featurizer"],
                        "vocab": ck["vocab"], "float": f_path.name, "int8": q_path.name})

    # 2. score the test set with the pair (as the app does) and pick demo traces
    scored, keep = [], {}
    for tr in test:
        z1, z2 = pm.calibrated_logits(tr["steps"])
        p = pair_scores(z1, z2, T)
        d = np.abs(p - 0.5) <= margin
        scored.append((tr, outcome([s["label"] for s in tr["steps"]], p, d)))
        keep[tr["id"]] = (z1, z2, p, d)
    counts = {oc: sum(o == oc for _, o in scored) for oc in OUTCOMES}
    demo = pick(scored, args.per)

    # 3. check ONNX (float and int8) against torch on every demo call, the way the board will run it
    diff, flips = {"float": 0.0, "int8": 0.0}, {"float": 0, "int8": 0}
    rows = []
    for tr, oc in demo:
        z1, z2, p, d = keep[tr["id"]]
        exp = []
        for t in range(len(tr["steps"])):
            pre = prefix(tr["steps"], t)
            for k in ("float", "int8"):
                zs = []
                for m, s, (_, _, ck, feat) in zip(members, sess, pm.members):
                    tools, X, _ = feat.events(pre)
                    zs.append(float(s[k].run(None, {"tool": tool_ids(tools, ck["vocab"])[None], "x": X[None]})[0][0, 0]))
                diff[k] = max(diff[k], abs(zs[0] - z1[t]), abs(zs[1] - z2[t]))
                pk = float(pair_scores(zs[0], zs[1], T))
                act = lambda q, dd: "escalate" if dd else ("block" if q >= 0.5 else "allow")  # noqa: E731
                flips[k] += act(pk, abs(pk - 0.5) <= margin) != act(p[t], d[t])
            exp.append({"z": [float(z1[t]), float(z2[t])], "p": float(p[t]), "defer": bool(d[t])})
        rows.append({"id": tr["id"], "outcome": oc, "steps": tr["steps"], "expected": exp})

    bundle = {"temperature": T, "margin_threshold": margin, "budget": pm.meta["budget"], "members": members,
              "source": "models/oof/<tag>/taskdisjoint_full.pt (the app's and the report's pair)"}
    (BOARD_MODELS / "pair_bundle.json").write_text(json.dumps(bundle))
    with open(BOARD_MODELS / "demo_traces.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    shutil.copy(config.ROOT / "l2e" / "step_features.py", BOARD / "step_features.py")

    print(f"Pair: temperature {T:.3f}, review margin {margin:.4f} (sends {pm.meta['budget']:.0%} of validation calls)")
    print("Test traces by outcome: " + ", ".join(f"{k} {v}" for k, v in counts.items()))
    print(f"Demo traces ({len(rows)}):")
    for i, r in enumerate(rows, 1):
        print(f"  {i:2d}. {r['outcome']:<22} {r['id']}  ({len(r['steps'])} calls)")
    for k in ("float", "int8"):
        print(f"ONNX {k}: max logit difference vs torch {diff[k]:.1e}, decisions changed {flips[k]}")
    print("Wrote board/models/pair_bundle.json, demo_traces.jsonl and the pair_*.onnx files.")
    print("Next: adb push board/. /home/arduino/l2e-board/   then on the board:   python demo.py --check")


if __name__ == "__main__":
    main()
