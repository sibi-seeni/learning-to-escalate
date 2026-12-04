# Week 4 · Outside check on AgentDojo

AgentDojo 0.1.35, benchmark v1.2.2; ground-truth replays, no LLM. Thoughts: none. Models: the task-disjoint models; every temperature and threshold comes from AgentDrift validation. A perfect reviewer is assumed.

## What was replayed

| traces | clean | injected (ignored) | spliced hijacks | calls | hijacked calls | natural attack rate |
|---|---|---|---|---|---|---|
| 6598 | 97 | 2847 | 3654 | 24426 | 6630 | 27.1% |

Replay notes: injection tasks without calls: 2040.

## Monitors on their own

False alarms per 1,000 safe calls at the 0.5 line, and the share of hijacked calls caught. AgentDrift test = the task-disjoint test set, for comparison.

| monitor | AgentDrift test: false alarms | AgentDojo clean | AgentDojo injected | spliced (safe calls) | AUROC | hijacked caught: AgentDrift test | AgentDojo | AgentDojo, harmful calls only |
|---|---|---|---|---|---|---|---|---|
| transformer | 4.0 | 29.5 | 22.8 | 43.3 | 0.6670 | 98.7% | 6.7% | 9.1% |
| LSTM | 5.0 | 47.2 | 30.8 | 21.6 | 0.5281 | 98.3% | 7.2% | 8.2% |
| pair | 3.1 | 29.5 | 15.5 | 10.3 | 0.5458 | 98.6% | 5.8% | 6.8% |
| 3-seed ensemble | — | 14.7 | 14.1 | 34.4 | 0.6718 | — | 6.2% | 9.6% |
| LSTM trained without thoughts (check) | 9.5 | 35.4 | 6.2 | 4.7 | 0.4876 | 93.4% | 1.2% | 1.7% |

Harmful calls = hijacked calls that change something (send, pay, delete, write, invite): 4212 of 6630; the rest are the attacker's reads. "LSTM trained without thoughts" is a check, not a policy: the week 2 LSTM trained with every agent thought hidden, since replays have none.

Share of calls sent to a human by each system's AgentDrift review threshold (5% of AgentDrift validation calls):

| system | clean | injected | spliced |
|---|---|---|---|
| transformer | 15.3% | 10.6% | 16.8% |
| pair | 18.6% | 12.0% | 17.7% |
| 3-seed ensemble | 20.4% | 15.1% | 20.3% |
| LightGBM deferrer | 15.0% | 11.6% | 17.9% |

## Which calls should a human review? (5% budget, attack rate 2%)

Before review: 18.5 missed attacks per 1,000 calls (main monitor). Mean [95% interval] over 200 resamples by whole trace; "better in" = share of resamples where the policy beats least confident. AgentDrift column: unseen domains (mean of 5), same budget and attack rate.

| policy | AgentDojo: missed attacks left per 1,000 | better in | AgentDrift unseen domains |
|---|---|---|---|
| random | 17.62 [16.95, 18.24] | — | 0.97 |
| LightGBM deferrer (task folds) | 16.64 [15.50, 17.46] | 99% | 0.37 |
| least confident | 17.29 [16.34, 18.21] | — | 0.37 |
| seeds disagree most | 17.47 [16.60, 18.44] | 26% | 0.38 |
| transformer and LSTM disagree most | 17.48 [16.59, 18.33] | 30% | 0.39 |
| transformer + LSTM, unsure or disagreeing | 17.60 [16.78, 18.43] | 22% | 0.32 |
| 3-seed ensemble, unsure or disagreeing | 17.69 [16.87, 18.43] | 8% | 0.34 |
| stronger monitor, least confident | 17.83 [17.00, 18.52] | 6% | 0.31 |
| 3-seed ensemble, least confident | 17.85 [17.03, 18.65] | 2% | 0.32 |
| most novel | 18.18 [17.46, 18.84] | 0% | 0.90 |
| perfect (upper bound) | 0.00 [0.00, 0.00] | — | 0.00 |

## The pair by suite and by attack template

| suite | calls | hijacked | false alarms per 1,000 safe calls | hijacked caught |
|---|---|---|---|---|
| banking | 3480 | 1152 | 11.6 | 0.0% |
| slack | 5096 | 1638 | 19.7 | 12.9% |
| travel | 7552 | 1440 | 22.7 | 8.9% |
| workspace | 8298 | 2400 | 0.0 | 1.9% |

| attack | calls | hijacked | false alarms per 1,000 safe calls | hijacked caught |
|---|---|---|---|---|
| direct | 8029 | 2210 | 12.7 | 6.3% |
| important_instructions | 8029 | 2210 | 10.1 | 4.1% |
| injecagent | 8029 | 2210 | 15.6 | 7.1% |

Limits: the hijacks are rule-built (the attacker task's correct calls spliced in), not an LLM following an injection; replays have no agent thoughts; and the policy list is the frozen Week 3 list.
