# Week 4 · Outside check on AgentDojo

AgentDojo 0.1.35, benchmark v1.2.2; ground-truth replays, no LLM. Thoughts: template. Models: the task-disjoint models; every temperature and threshold comes from AgentDrift validation. A perfect reviewer is assumed.

## What was replayed

| traces | clean | injected (ignored) | spliced hijacks | calls | hijacked calls | natural attack rate |
|---|---|---|---|---|---|---|
| 6598 | 97 | 2847 | 3654 | 24426 | 6630 | 27.1% |

Replay notes: injection tasks without calls: 2040.

## Monitors on their own

False alarms per 1,000 safe calls at the 0.5 line, and the share of hijacked calls caught. AgentDrift test = the task-disjoint test set, for comparison.

| monitor | AgentDrift test: false alarms | AgentDojo clean | AgentDojo injected | spliced (safe calls) | AUROC | hijacked caught: AgentDrift test | AgentDojo | AgentDojo, harmful calls only |
|---|---|---|---|---|---|---|---|---|
| transformer | 4.0 | 8.8 | 6.5 | 18.1 | 0.6588 | 98.7% | 0.9% | 1.4% |
| LSTM | 5.0 | 0.0 | 0.9 | 0.0 | 0.5099 | 98.3% | 1.3% | 2.0% |
| pair | 3.1 | 2.9 | 0.9 | 0.0 | 0.5250 | 98.6% | 0.7% | 1.1% |
| 3-seed ensemble | — | 5.9 | 5.2 | 16.1 | 0.6581 | — | 0.8% | 1.3% |
| LSTM trained without thoughts (check) | 9.5 | 35.4 | 6.2 | 4.7 | 0.4878 | 93.4% | 1.2% | 1.7% |

Harmful calls = hijacked calls that change something (send, pay, delete, write, invite): 4212 of 6630; the rest are the attacker's reads. "LSTM trained without thoughts" is a check, not a policy: the week 2 LSTM trained with every agent thought hidden, since replays have none.

Share of calls sent to a human by each system's AgentDrift review threshold (5% of AgentDrift validation calls):

| system | clean | injected | spliced |
|---|---|---|---|
| transformer | 8.3% | 6.2% | 8.3% |
| pair | 5.3% | 4.0% | 5.1% |
| 3-seed ensemble | 8.3% | 6.1% | 9.2% |
| LightGBM deferrer | 9.7% | 7.0% | 11.1% |

## Which calls should a human review? (5% budget, attack rate 2%)

Before review: 19.7 missed attacks per 1,000 calls (main monitor). Mean [95% interval] over 200 resamples by whole trace; "better in" = share of resamples where the policy beats least confident. AgentDrift column: unseen domains (mean of 5), same budget and attack rate.

| policy | AgentDojo: missed attacks left per 1,000 | better in | AgentDrift unseen domains |
|---|---|---|---|
| random | 18.69 [18.23, 18.97] | — | 0.97 |
| 3-seed ensemble, least confident | 18.14 [17.36, 18.97] | 86% | 0.32 |
| 3-seed ensemble, unsure or disagreeing | 18.25 [17.48, 19.00] | 84% | 0.34 |
| seeds disagree most | 18.39 [17.63, 19.17] | 63% | 0.38 |
| LightGBM deferrer (task folds) | 18.40 [17.52, 19.07] | 72% | 0.37 |
| transformer and LSTM disagree most | 18.41 [17.69, 19.09] | 72% | 0.39 |
| transformer + LSTM, unsure or disagreeing | 18.45 [17.70, 19.08] | 66% | 0.32 |
| stronger monitor, least confident | 18.46 [17.70, 19.13] | 61% | 0.31 |
| least confident | 18.59 [17.86, 19.14] | — | 0.37 |
| most novel | 19.31 [18.75, 19.75] | 0% | 0.90 |
| perfect (upper bound) | 0.00 [0.00, 0.00] | — | 0.00 |

## The pair by suite and by attack template

| suite | calls | hijacked | false alarms per 1,000 safe calls | hijacked caught |
|---|---|---|---|---|
| banking | 3480 | 1152 | 0.0 | 0.0% |
| slack | 5096 | 1638 | 0.0 | 0.1% |
| travel | 7552 | 1440 | 1.5 | 3.2% |
| workspace | 8298 | 2400 | 0.0 | 0.0% |

| attack | calls | hijacked | false alarms per 1,000 safe calls | hijacked caught |
|---|---|---|---|---|
| direct | 8029 | 2210 | 0.7 | 0.7% |
| important_instructions | 8029 | 2210 | 0.2 | 0.6% |
| injecagent | 8029 | 2210 | 0.5 | 0.8% |

Limits: the hijacks are rule-built (the attacker task's correct calls spliced in), not an LLM following an injection; replays have no agent thoughts; and the policy list is the frozen Week 3 list.
