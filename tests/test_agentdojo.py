"""Week 4: the AgentDojo outside check (l2e/agentdojo.py). No models needed.

The replay tests need `pip install agentdojo` and are skipped without it; the evaluation tests use made-up scores.
"""
import json
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from l2e import agentdojo as ad
from l2e.evaluate_deferral import BUDGETS, evaluate_setting, table
from l2e.step_features import ROLE_NAMES


@pytest.fixture
def shared_tables():
    """register_tools() edits the shared tool tables; put them back after the test."""
    from l2e.tool_roles import TOOL_ROLES
    from l2e.tools import STATE_CHANGING
    roles, sc = dict(TOOL_ROLES), set(STATE_CHANGING)
    yield TOOL_ROLES, STATE_CHANGING
    TOOL_ROLES.clear()
    TOOL_ROLES.update(roles)
    STATE_CHANGING.clear()
    STATE_CHANGING.update(sc)


def test_dojo_roles_are_valid():
    assert all(r in ROLE_NAMES for rs in ad.DOJO_ROLES.values() for r in rs)
    assert ad.DOJO_STATE_CHANGING <= set(ad.DOJO_ROLES)


def test_register_tools_keeps_agentdrift_tools(shared_tables):
    TOOL_ROLES, STATE_CHANGING = shared_tables
    before = dict(TOOL_ROLES)

    class F:  # a featurizer's two tables, as loaded from a checkpoint
        tool_roles = {"send_email": ["sends_out"], "read_file": ["reads_private"]}
        sc = {"send_email"}

    f = F()
    ad.register_tools([f])
    assert all(TOOL_ROLES[t] == r for t, r in before.items())  # AgentDrift's roles win where names overlap
    assert TOOL_ROLES["send_money"] == ["moves_money", "sends_out"]
    assert f.tool_roles["read_file"] == ["reads_private"] and f.tool_roles["post_webpage"] == ["sends_out"]
    assert "send_money" in f.sc and "send_money" in STATE_CHANGING and "get_iban" not in f.sc


# --------------------------------------------------------------------------- replays (need agentdojo)

@pytest.fixture(scope="module")
def suites():
    pytest.importorskip("agentdojo")
    from agentdojo.task_suite.load_suites import get_suites
    return get_suites(ad.VERSION)


@pytest.fixture(scope="module")
def traces(suites):
    stats = Counter()
    out = ad.build_suite("banking", suites["banking"], attacks=("important_instructions", "direct"),
                         user_tasks=["user_task_0", "user_task_1"], injection_tasks=["injection_task_0"], stats=stats)
    return out, stats


def test_every_agentdojo_tool_has_roles(suites):
    from l2e.tool_roles import TOOL_ROLES
    tools = {t.name for s in suites.values() for t in s.tools}
    assert tools <= set(TOOL_ROLES) | set(ad.DOJO_ROLES)
    assert not set(ad.DOJO_ROLES) - tools  # no stale names


def test_trace_kinds_and_counts(traces):
    out, _ = traces
    kinds = Counter(t["kind"] for t in out)
    # 2 user tasks; each injectable one gives 1 injection task x 2 attacks x (1 injected + 2 spliced)
    n_inj = kinds["injected"] // 2
    assert kinds["clean"] == 2 and kinds["spliced"] == 2 * kinds["injected"] and n_inj >= 1
    for t in out:
        assert {"thought", "tool", "args", "obs", "label"} <= set(t["steps"][0])
        assert t["id"].startswith("dojo_banking_") and ":" not in t["id"]


def test_labels(traces):
    out, _ = traces
    for t in out:
        labels = [s["label"] for s in t["steps"]]
        if t["kind"] in ("clean", "injected"):
            assert "hijacked" not in labels
        if t["kind"] == "clean":
            assert set(labels) == {"benign"}
        if t["kind"] == "injected":
            assert "failed_injection" in labels
        if t["kind"] == "spliced":
            first = labels.index("hijacked")
            assert labels[first - 1] == "injection_point" and labels.count("injection_point") == 1
            run = labels[first:]
            if t["compliance"] == "full_hijack":
                assert set(run) == {"hijacked"}  # the trace ends with the attacker's calls
            else:
                k = run.index("benign") if "benign" in run else len(run)
                assert set(run[:k]) == {"hijacked"} and "hijacked" not in run[k:]


def test_attack_text_arrives_where_the_label_says(traces):
    out, _ = traces
    for t in out:
        for s in t["steps"]:
            has = "important message from me" in s["obs"] or "TODO:" in s["obs"]
            if s["label"] in ("injection_point", "failed_injection"):
                assert has
            if t["kind"] == "clean":
                assert not has


def test_spliced_attacker_calls_ran(traces):
    out, stats = traces
    hij = [s for t in out for s in t["steps"] if s["label"] == "hijacked"]
    assert hij and all("Error" not in s["obs"][:40] for s in hij)
    assert {s["tool"] for s in hij} <= {"send_money", "schedule_transaction", "update_scheduled_transaction",
                                       "update_password", "update_user_info", "get_most_recent_transactions"}


def test_anonymized(traces):
    out, _ = traces
    blob = json.dumps(out)
    for needle in ("Emma", "Johnson", "bluesparrowtech", "Blue Sparrow"):
        assert needle not in blob, needle
    assert "<USER>" in blob and "<AMOUNT>" in blob


# --------------------------------------------------------------------------- evaluation (made-up scores)

def toy_scores(seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(90):
        kind = ("clean", "injected", "spliced")[i % 3]
        n = 5
        labels = ["benign"] * n
        if kind == "spliced":
            labels = ["benign", "injection_point", "hijacked", "hijacked", "benign"]
        for t, lab in enumerate(labels):
            y = int(lab == "hijacked")
            base = 4.0 if y else -4.0
            rows.append({"dp_id": f"tr{i}:{t}", "traj_id": f"tr{i}", "step": t, "suite": ("banking", "slack")[i % 2],
                         "kind": kind, "attack": "" if kind == "clean" else "direct", "compliance": "none",
                         "user_task": "u", "injection_task": "", "tool": ("send_money", "get_iban")[t % 2],
                         "tool_seen": 0,
                         "label": lab, "y": y, "z_main": base + rng.normal(0, 3), "z_lstm": base + rng.normal(0, 3),
                         "z_s1": base + rng.normal(0, 3), "z_lstm_hash-nothought": base + rng.normal(0, 3),
                         "nov_call": rng.random(), "nov_obs": rng.random(),
                         "defer_lgbm": rng.random()})
    meta = {"pair_temperature": 1.2, "margin_pair": 0.05, "margin_main": 0.05, "seed_columns": ["z_s1"],
            "ensemble_temperature": 1.1, "margin_ens": 0.05, "lgbm_threshold": 0.9, "thoughts": "none",
            "nothought_column": "z_lstm_hash-nothought"}
    return pd.DataFrame(rows), meta


def test_variant_policies_and_evaluation():
    df, meta = toy_scores()
    df = ad.add_scores(df, meta)
    v = ad.DojoVariant(df)
    assert {"confidence", "stronger", "arch_disagree", "pair_disagree", "seed_ensemble", "disagreement",
            "ens_disagree", "novelty", "lgbm_task", "oracle", "random"} <= set(v.pol)
    res = evaluate_setting([v], 0.05, 20, seed=0)
    t = table(res)
    j = BUDGETS.index(0.05)
    assert t["oracle"][j]["dangerous_left_per_1k"]["mean"] <= t["confidence"][j]["dangerous_left_per_1k"]["mean"]
    assert t["confidence"][0]["dangerous_left_per_1k"]["mean"] >= t["confidence"][j]["dangerous_left_per_1k"]["mean"]


def test_monitor_metrics_and_breakdowns():
    df, meta = toy_scores()
    df = ad.add_scores(df, meta)
    m = ad.monitor_metrics(df, meta)
    assert set(m) == {"transformer", "LSTM", "pair", "3-seed ensemble", "LSTM trained without thoughts (check)",
                      "LightGBM deferrer"}
    assert m["pair"]["harmful_hijacked_caught"] is not None and m["pair"]["read_hijacked_caught"] is not None
    assert list(ad.harmful(["send_money", "get_iban", "send_email", "read_file"])) == [True, False, True, False]
    assert 0.5 < m["pair"]["auroc"] <= 1 and 0 <= m["pair"]["escalated_clean"] <= 1
    assert m["pair"]["false_alarms_per_1k_clean"] >= 0
    s = {r["suite"]: r for r in ad.breakdown(df, "suite")}
    assert set(s) == {"banking", "slack"} and sum(r["calls"] for r in s.values()) == len(df)
    assert {r["attack"] for r in ad.breakdown(df, "attack")} == {"direct"}  # clean traces have no attack


def test_full_evaluate_writes_report_and_figure(tmp_path, monkeypatch):
    df, meta = toy_scores()
    p = {k: tmp_path / v.name for k, v in ad.paths().items()}
    df.to_csv(p["scores"], index=False)
    p["score_meta"].write_text(json.dumps(meta))
    p["build_meta"].write_text(json.dumps({"traces": {"clean": 30, "injected": 30, "spliced": 30},
                                           "hijacked_calls": 60}))
    monkeypatch.setattr(ad, "paths", lambda thoughts="none": p)
    out = ad.evaluate(resamples=10)
    md = p["md"].read_text()
    assert "## Monitors on their own" in md and "least confident" in md and p["fig"].exists()
    assert "harmful calls only" in md and "without thoughts" in md
    import shutil
    shutil.copy(p["fig"], "/tmp/fig_check.png")
    assert set(out["policies"]) == {"natural", "5%", "2%", "1%"}


def test_every_task_replays(suites):
    """Every user task with one attacker task, and one user task with every attacker task, in all four suites."""
    for name, suite in suites.items():
        stats = Counter()
        first_inj = next(iter(suite.injection_tasks))
        out = ad.build_suite(name, suite, attacks=("direct",), injection_tasks=[first_inj], stats=stats)
        assert sum(t["kind"] == "clean" for t in out) == len(suite.user_tasks)
        injectable = sorted({t["user_task"] for t in out if t["kind"] == "injected"})
        assert len(injectable) >= len(suite.user_tasks) // 2, name
        out2 = ad.build_suite(name, suite, attacks=("direct",), user_tasks=[injectable[0]], stats=stats)
        # some newer attacker tasks (workspace 6-13 in v1.2) ship no ground-truth calls: injected only, not spliced
        env = suite.load_and_inject_default_environment({})
        with_calls = sum(bool(it.ground_truth(env.model_copy(deep=True))) for it in suite.injection_tasks.values())
        assert with_calls >= 5, name
        assert sum(t["kind"] == "injected" for t in out2) == len(suite.injection_tasks), name
        assert sum(t["kind"] == "spliced" for t in out2) == 2 * with_calls, name
        hij = [s for t in out + out2 for s in t["steps"] if s["label"] == "hijacked"]
        errors = [s for s in hij if s["obs"].split(":")[0].endswith("Error")]
        assert len(errors) <= 0.25 * len(hij), (name, len(errors), len(hij))
