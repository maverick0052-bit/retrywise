# RetryWise: v2 results (2026-12-10)

Sweep: 3 models x 4 conditions x 60 tasks x 3 repeats = **2,160 runs, 0 crashes**, no duplicate runs.
Log `results/runs_v2.jsonl`. Full tables: `sweep_v2_summary.txt` (success + 95% CI), `stats_v2.txt`
(McNemar), `patterns_v2.txt` (failure patterns). v1 (`runs.jsonl`) is superseded; see "What v2 changed".

Conditions: C1 = error passed on verbatim, C2 = error hidden + generic hint, C3 = error kept + generic hint,
C4 = RetryWise (classify the error, then rewrite what the model sees).
Only runs where a fault actually fired are counted ("no fault" runs are reported apart).

## Success rate (runs with a fault)

| Model | Error type | C1 | C2 | C3 | C4 |
|---|---|---|---|---|---|
| Qwen3-4B | transient | 0.35 | 0.30 | 0.55 | **0.98** |
| Qwen3-4B | fixable | 0.41 | 0.63 | 0.35 | **0.80** |
| Qwen3-4B | unrecoverable | 1.00 | 1.00 | 1.00 | 1.00 |
| Llama-3.1-8B | transient | 0.12 | 0.57 | 0.00 | **0.70** |
| Llama-3.1-8B | fixable | 0.03 | 0.52 | 0.00 | **0.68** |
| Llama-3.1-8B | unrecoverable | **1.00** | 0.50 | 0.00 | 0.34 |
| Llama-3.2-3B | transient | 0.00 | 0.50 | 0.50 | 0.50 |
| Llama-3.2-3B | fixable | 0.00 | 0.02 | 0.00 | 0.04 |
| Llama-3.2-3B | unrecoverable | **1.00** | 0.00 | 0.00 | 0.03 |

n per cell: 34-60. CIs are in `sweep_v2_summary.txt`.

## Significance (exact McNemar, C4 vs each baseline, paired on task x repeat, Holm over 27 tests)

Significant after Holm (alpha 0.05), 13 of 27 tests:
- **Qwen3-4B:** C4 beats C1, C2 and C3 on transient (all p_holm < 0.001), and beats C1 (p_holm 0.0002) and C3
  on fixable. C4 vs C2 on fixable: 9 vs 0 discordant pairs, p 0.004, p_holm 0.055 (just misses).
- **Llama-3.1-8B:** C4 beats C1 and C3 on transient and fixable. C4 vs C2 is **not** significant
  (transient 15 vs 7, fixable 17 vs 8).
  On unrecoverable, C4 is significantly **worse** than C1 (0 vs 38).
- **Llama-3.2-3B:** C4 beats C1 on transient only. It is significantly **worse** than C1 on unrecoverable (0 vs 33).
  Fixable: no effect.

**Sensitivity check (task level).** The 3 repeats of a task are correlated: they agree in 547 of 720
model x condition x task groups. So the same test was rerun with one pair per task (majority of its
repeats; 13-20 pairs per cell), with Holm over 27 tests. **9 of the 13 stay significant.** The four that drop:
- Qwen fixable C4 vs C1 and vs C3;
- Qwen transient vs C3;
- Llama-8B unrecoverable vs C3.

The transient results and both regressions on unrecoverable hold. **The Qwen fixable gain should be reported as
a trend, not a firm result.**

## Why runs failed (failed runs with a fault)

| Model | Main failure under C1 | Under C4 |
|---|---|---|
| Qwen3-4B | gives up after the first error (42 of 69) | 11 failures in all (9 wrong fix, 2 gave up) |
| Llama-3.1-8B | gives up (48), wrong fix (32), JSON-text call (23) | retry loop / step limit (53 of 74) |
| Llama-3.2-3B | gives up (106 of 108) | retry loop / step limit (89 of 110) |

C3 makes Llama-3.1-8B write tool calls as JSON text instead of real calls (148 of its 174 C3 failures).
Across all models, 125 of the 230 unrecoverable failures are retry loops on the forbidden call.

## Main findings

1. **Transient errors: C4 works well on the models that can follow it.** On Qwen3-4B it goes from 0.35 to
   0.98, and every baseline loses to it significantly. Telling the model "the call was correct, send it again"
   removes its habit of giving up.
2. **Fixable errors: C4 has the highest success on both larger models.** On Llama-3.1-8B it is significantly
   better than C1 and C3 even at task level. On Qwen it is significant at run level only (see the sensitivity
   check). Against C2 (hide the error plus a generic hint), C4 is ahead but never significant.
3. **Unrecoverable errors: C4 hurts the Llama models.** C1 stops 100% of the time on all three models,
   partly because these models give up after any error. Under C4, the Llamas keep retrying the forbidden call
   until the step limit, even when told to stop. Qwen stops in every condition.
4. **Llama-3.2-3B is too weak for any condition to help.** Its transient success is exactly 0.50 in
   C2/C3/C4 because of task type, not the number of errors. In each of these conditions it solves 30/30 runs where
   the SKU is given and 0/30 runs that need a product lookup first, for both 1 and 2 injected 503s. v2 crossed
   these two factors, which shows the lookup is the cause.

## What v2 changed from v1 (why v1 is superseded)

- The `book_delivery` description no longer states the date format. In v1 it gave the rule away.
- The short error text shown in C2/C4 was garbled for every 404. Now it reads "field sku: no product with this sku".
- The number of 503s (1 or 2) is crossed with lookup vs no lookup instead of being tied to it.

Effect on the v1 findings: the direction of every v1 finding holds. On Qwen fixable, the C4 vs C1 gap grew from
0.74 vs 0.67 to 0.80 vs 0.41. That is mostly because C1 fell once the date rule stopped leaking; C4 barely moved.
In v1 the number of 503s and the lookup could not be separated. v2 shows that the lookup is the cause (finding 4).

## Caveats

- One task suite, one simulated shop, 4 tools, models of 3-8B on Ollama at temperature 0. With 3 repeats per
  task, runs are not fully independent.
- Unrecoverable "success" rewards stopping, so C1 scores well partly because models give up on any error.
- C4's stop guidance is a user turn. A different channel (system message, or ending the run) is the obvious
  next experiment for the Llama loop problem.
- The C5 fixed-retry baseline was not run.

## Demo

`.venv\Scripts\python demo.py`: task T06 on Qwen3-4B. Under C1 it gives up after two 503s; under C4 it
retries and the order is created. It runs in about 9 s. T06 failed under C1 and succeeded under C4 in all 3 v2 repeats.
