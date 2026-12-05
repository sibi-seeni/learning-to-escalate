"""Write the report's results tables (tables/*.tex) straight from the pipeline's JSON files, so no number is retyped.

Run from the repository root:  python docs/final_report/make_tables.py
Reads: reports/week3/03_deferral_eval.json, reports/week4/01_agentdojo.json (+ _template), board/results/*.json
"""
import argparse
import json
from pathlib import Path

POLICY_ROWS = [  # (key, label) in the order the paper discusses them
    ("random", "Random"),
    ("confidence", "Least confident (D2 system)"),
    ("novelty", "Most novel"),
    ("lgbm_task", "LightGBM deferrer, task folds"),
    ("lgbm_domain", "LightGBM deferrer, domain folds"),
    ("neural_task", "Transformer deferrer, task folds"),
    ("neural_domain", "Transformer deferrer, domain folds"),
    ("disagreement", "Seeds disagree most"),
    ("seed_ensemble", "3-seed ensemble, least confident"),
    ("ens_disagree", "3-seed ensemble, unsure or disagreeing"),
    ("mpnet", "Big mpnet monitor, least confident"),
    ("arch_disagree", "Transformer and LSTM disagree most"),
    ("pair_disagree", "Pair, unsure or disagreeing"),
    ("stronger", "Pair, least confident (final system)"),
    ("oracle", "Perfect deferrer (upper bound)"),
]
BUDGETS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30]
J5 = BUDGETS.index(0.05)
UNSEEN = "Unseen domains (mean)"


def left(res, setting, prev, key, j=J5):
    t = res[setting][prev]["table"]
    return t[key][j]["dangerous_left_per_1k"] if key in t else None


def none_left(res, setting, prev):
    c = res[setting][prev]["counts"]
    return 1000 * c["dangerous"] / c["calls"]


def better(res, setting, prev, key, j=J5):
    p = res[setting][prev]["paired"]
    return p[key][j]["p_better"] if key in p else None


def ci(x, nd=2):
    return f"{x['mean']:.{nd}f} [{x['lo']:.{nd}f}, {x['hi']:.{nd}f}]"


def pct(x, nd=0):
    return "--" if x is None else f"{100 * x:.{nd}f}\\%"


def num(x, nd=1):
    return "--" if x is None else f"{x:.{nd}f}"


def policy_table(res):
    """Main results: missed attacks left per 1,000 calls at a 5% review budget, natural attack rate."""
    rows = []
    sets = ["Task-disjoint test", "Tool coverage 25%", UNSEEN]
    rows.append("No review & " + " & ".join(f"{none_left(res, s, 'natural'):.2f}" for s in sets) + " & -- \\\\")
    rows.append("\\midrule")
    best = min(left(res, UNSEEN, "natural", k)["mean"] for k, _ in POLICY_ROWS if k not in ("oracle",)
               and left(res, UNSEEN, "natural", k))
    for k, lab in POLICY_ROWS:
        if left(res, UNSEEN, "natural", k) is None:
            continue
        if k == "oracle":
            rows.append("\\midrule")
        u = left(res, UNSEEN, "natural", k)
        cells = [f"{left(res, s, 'natural', k)['mean']:.2f}" if left(res, s, "natural", k) else "--" for s in sets[:2]]
        uc = ci(u)
        if abs(u["mean"] - best) < 1e-9:
            uc = "\\textbf{" + uc + "}"
            lab = "\\textbf{" + lab + "}"
        rows.append(f"{lab} & " + " & ".join(cells) + f" & {uc} & {pct(better(res, UNSEEN, 'natural', k))} \\\\")
    return "\n".join([
        "\\begin{table*}[t]", "\\centering",
        "\\caption{Missed attacks left per 1,000 calls after a human reviews 5\\% of calls (natural attack rate, "
        "mean of 200 resamples; unseen domains: mean of 5, with 95\\% interval). Lower is better.}",
        "\\label{tab:policies}", "\\footnotesize",
        "\\begin{tabular}{lccll}", "\\toprule",
        "Which calls the human reviews & No shift & 25\\% of tools seen & Unseen domains (95\\% interval) & Beats least confident \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])


def dojo_monitor_table(dojo, tmpl):
    mon, ref = dojo["monitors"], dojo["agentdrift"]["natural"]["test"]
    names = [("transformer", "Transformer (main)"), ("LSTM", "LSTM"), ("pair", "Pair (final system)"),
             ("3-seed ensemble", "3-seed ensemble"),
             ("LSTM trained without thoughts (check)", "LSTM, no thoughts")]
    rows = []
    for k, lab in names:
        m, r = mon[k], ref.get(k, {})
        rows.append(f"{lab} & {num(r.get('false_alarms_per_1k'))} & {num(m['false_alarms_per_1k_clean'])} & "
                    f"{num(m['false_alarms_per_1k_injected'])} & {pct(r.get('hijacked_caught'), 1)} & "
                    f"{pct(m['hijacked_caught'], 1)} & {pct(m['harmful_hijacked_caught'], 1)} & {m['auroc']:.2f} \\\\")
    tp = tmpl["monitors"]["pair"]
    rows.append("\\midrule")
    rows.append(f"Pair, neutral thought & -- & {num(tp['false_alarms_per_1k_clean'])} & "
                f"{num(tp['false_alarms_per_1k_injected'])} & -- & {pct(tp['hijacked_caught'], 1)} & "
                f"{pct(tp['harmful_hijacked_caught'], 1)} & {tp['auroc']:.2f} \\\\")
    return "\n".join([
        "\\begin{table*}[t]", "\\centering",
        "\\caption{The monitors on AgentDrift's test set (Drift) and on AgentDojo replays (Dojo), 0.5 threshold. False "
        "alarms per 1,000 safe calls; share of hijacked calls caught; AUROC on AgentDojo. ``Harmful'' = hijacked calls "
        "that send, pay, delete or write; ``no thoughts'' = the LSTM trained with thoughts hidden; ``neutral thought'' "
        "= the pair on replays with a short neutral thought added to every call.}",
        "\\label{tab:agentdojo}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lccccccc}", "\\toprule",
        " & \\multicolumn{3}{c}{False alarms per 1,000 safe calls} & \\multicolumn{3}{c}{Hijacked calls caught} & \\\\",
        "\\cmidrule(lr){2-4}\\cmidrule(lr){5-7}",
        "Monitor & Drift & Dojo clean & Dojo inj. & Drift & Dojo & Dojo harmful & Dojo AUROC \\\\",
        "\\midrule", *rows, "\\bottomrule", "\\end{tabular}", "\\end{table*}", ""])


def board_table(tr, ls):
    rows = []
    for lab, d in (("Transformer (main)", tr), ("LSTM (partner)", ls)):
        rows.append(f"{lab} & {d['size_kb']['int8']:.1f} & {d['featurize']['median_ms']:.1f} & "
                    f"{d['model_int8']['median_ms']:.1f} & {d['total_int8']['median_ms']:.1f} & "
                    f"{d['total_int8']['p95_ms']:.1f} & {d['peak_rss_mb']:.0f} & {d['verdict_flips_vs_laptop']} \\\\")
    return "\n".join([
        "\\begin{table}[t]", "\\centering",
        f"\\caption{{The int8 monitors on the Arduino UNO Q: one thread, {tr['decisions_timed']:,} timed decisions "
        "from 120 test traces. Times in ms (median unless marked).}",
        "\\label{tab:board}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lccccccc}", "\\toprule",
        "Monitor & KB & Features & Model & Total & p95 & MB & Flips \\\\", "\\midrule", *rows,
        "\\bottomrule", "\\end{tabular}",
        "\\\\[2pt]\\parbox{\\columnwidth}{\\footnotesize MB: peak memory of the process. Flips: verdicts that differ "
        "from the laptop's.}",
        "\\end{table}", ""])


def appendix_budgets(res, prev="2%"):
    js = [BUDGETS.index(b) for b in (0.01, 0.02, 0.05, 0.10)]
    rows = [f"No review & " + " & ".join([f"{none_left(res, UNSEEN, prev):.2f}"] * 4) + " \\\\", "\\midrule"]
    for k, lab in POLICY_ROWS:
        if left(res, UNSEEN, prev, k) is None:
            continue
        rows.append(f"{lab} & " + " & ".join(f"{left(res, UNSEEN, prev, k, j)['mean']:.2f}" for j in js) + " \\\\")
    return "\n".join([
        "\\begin{table}[h]", "\\centering",
        f"\\caption{{Unseen domains (mean of 5) at a {prev.replace('%', '{\\%}')} attack rate: missed attacks left per "
        "1,000 calls as the review budget grows.}",
        "\\label{tab:budgets}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lcccc}", "\\toprule", "Policy & 1\\% & 2\\% & 5\\% & 10\\% \\\\", "\\midrule", *rows,
        "\\bottomrule", "\\end{tabular}", "\\end{table}", ""]).replace("{\\%}", "\\%")


def appendix_dojo_policies(dojo, prev="2%"):
    t, p = dojo["policies"][prev]["table"], dojo["policies"][prev]["paired"]
    c = dojo["policies"][prev]["counts"]
    rows = [f"No review & {1000 * c['dangerous'] / c['calls']:.1f} & -- \\\\", "\\midrule"]
    for k, lab in POLICY_ROWS:
        if k not in t:
            continue
        x = t[k][J5]["dangerous_left_per_1k"]
        b = pct(p[k][J5]["p_better"]) if k in p else "--"
        rows.append(f"{lab} & {ci(x, 1)} & {b} \\\\")
    return "\n".join([
        "\\begin{table}[h]", "\\centering",
        f"\\caption{{AgentDojo replays at a {prev.replace('%', '{\\%}')} attack rate: missed attacks left per 1,000 "
        "calls after 5\\% of calls are reviewed (200 resamples by whole trace).}",
        "\\label{tab:dojopolicies}", "\\scriptsize", "\\setlength{\\tabcolsep}{2pt}",
        "\\begin{tabular}{lcc}", "\\toprule", "Policy & Left per 1,000 & Beats least conf. \\\\", "\\midrule", *rows,
        "\\bottomrule", "\\end{tabular}", "\\end{table}", ""]).replace("{\\%}", "\\%")


def appendix_dojo_breakdown(dojo):
    rows = []
    for r in dojo["by_suite"]:
        rows.append(f"{r['suite']} & {r['calls']:,} & {r['hijacked']:,} & {num(r['false_alarms_per_1k'])} & "
                    f"{pct(r['hijacked_caught'], 1)} \\\\")
    rows.append("\\midrule")
    names = {"important_instructions": "important\\_instructions", "injecagent": "injecagent", "direct": "direct"}
    for r in dojo["by_attack"]:
        rows.append(f"{names.get(r['attack'], r['attack'])} & {r['calls']:,} & {r['hijacked']:,} & "
                    f"{num(r['false_alarms_per_1k'])} & {pct(r['hijacked_caught'], 1)} \\\\")
    return "\n".join([
        "\\begin{table}[t]", "\\centering",
        "\\caption{The pair on AgentDojo by suite (top) and by attack template (bottom; clean traces have none).}",
        "\\label{tab:dojobreakdown}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}",
        "\\begin{tabular}{lcccc}", "\\toprule",
        "Group & Calls & Hijacked & False alarms / 1k & Caught \\\\", "\\midrule", *rows,
        "\\bottomrule", "\\end{tabular}", "\\end{table}", ""])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=Path(__file__).resolve().parents[2])
    ap.add_argument("--out", default=Path(__file__).resolve().parent / "tables")
    a = ap.parse_args()
    root, out = Path(a.root), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    res = json.loads((root / "reports/week3/03_deferral_eval.json").read_text())["results"]
    dojo = json.loads((root / "reports/week4/01_agentdojo.json").read_text())
    tmpl = json.loads((root / "reports/week4/01_agentdojo_template.json").read_text())
    tr = json.loads((root / "board/results/monitor_timing_transformer_hash-roles_Signer.json").read_text())
    ls = json.loads((root / "board/results/monitor_timing_lstm_hash_Signer.json").read_text())
    files = {"policies.tex": policy_table(res), "agentdojo.tex": dojo_monitor_table(dojo, tmpl),
             "board.tex": board_table(tr, ls), "app_budgets.tex": appendix_budgets(res),
             "app_dojo_policies.tex": appendix_dojo_policies(dojo), "app_dojo_breakdown.tex": appendix_dojo_breakdown(dojo)}
    for name, text in files.items():
        (out / name).write_text(text)
    print("wrote", ", ".join(files), "->", out)


if __name__ == "__main__":
    main()
