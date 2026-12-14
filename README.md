# RetryWise

**What should a small AI agent see after a tool call fails?**

Small local models (3-8B parameters) are good enough to call tools now, but they handle errors badly. Some give up after the first `503`. Some retry a call that can never work. Some "fix" an argument that was already correct.

RetryWise is my experiment on one idea: **look at what kind of error happened, then change what the model sees next.** I ran 2,160 agent runs on three local models to find out where this helps, and where it makes things worse.

## The idea

Not all tool errors are the same, so they should not all be handled the same way:

| Error type | Example | What a good agent does |
|---|---|---|
| **transient** | `503 Service Unavailable` | Send the same call again |
| **fixable** | wrong date format, an old item code, an order over a hidden limit | Fix the arguments, then retry |
| **unrecoverable** | `403 Forbidden` | Stop and explain to the user |

RetryWise sits between the tools and the model in a LangGraph loop:

```
agent -> tools -> retrywise -> agent
```

1. A rule-based **classifier** labels each tool error as transient, fixable or unrecoverable.
2. A **rewriter** edits the message history before the model's next step. For a transient error it says "the call was correct, send it again". For a fixable error it shows the short reason. For an unrecoverable error it says to stop.

## The experiment

I compared RetryWise against three simpler ways to show an error:

| Condition | What the model sees after an error |
|---|---|
| C1 | The raw error, unchanged |
| C2 | The failed call is hidden, plus one generic hint |
| C3 | The failed call is kept, plus the same generic hint |
| **C4** | **RetryWise:** guidance for the classified error type |

The setup:

- **Environment:** a mock shop (in-memory SQLite) with 4 tools: `find_product`, `create_order`, `book_delivery`, `cancel_order`. Faults are injected on purpose.
- **Tasks:** 60 tasks, 20 per error type. Each task has an automatic check against the database.
- **Models** (through [Ollama](https://ollama.com), temperature 0): Qwen3-4B (`qwen3:4b-instruct`), Llama-3.2-3B, Llama-3.1-8B.
- **Sweep:** 3 models x 4 conditions x 60 tasks x 3 repeats = **2,160 runs**, step limit 25. It took about 47 minutes on one laptop GPU (RTX 5060).
- **Stats:** success rates with bootstrap 95% CIs, and exact McNemar tests (C4 vs each baseline, paired on task and repeat, Holm-corrected over 27 tests).

Only runs where a fault actually fired are counted.

## Results

Success rate per model, error type and condition:

| Model | Error type | C1 raw | C2 hide | C3 keep | C4 RetryWise |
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

Full tables with CIs, the McNemar tests and the failure patterns are in [`results/`](results/). The longer write-up is [`results/report_v2.md`](results/report_v2.md).

### What I found

1. **Transient errors: a big win on Qwen3-4B.** Success went from 0.35 to 0.98, and RetryWise beat every baseline significantly. The gains over C1 and C2 hold even in the stricter task-level test. Without guidance, Qwen mostly gave up after the first `503`. Telling it "the call was correct, send it again" removed that habit.
2. **Fixable errors: best on both larger models, but not a clear win over hiding the error.** RetryWise had the highest success on Qwen3-4B and Llama-3.1-8B. Against C2 (hide the error and give a generic hint), it was ahead but never significant.
3. **Unrecoverable errors: RetryWise made the Llama models worse.** With the raw error, every model stopped. With RetryWise, Llama-3.1-8B kept retrying the forbidden call until it hit the step limit (38 of its 38 failures), even though the guidance told it to stop.
4. **Llama-3.2-3B is limited by capability, not by how the error looks.** Its transient score is exactly 0.50 in C2-C4: it solved every task where the item code was given, and none of the tasks that needed a product lookup first.
5. **The surprise:** the "stop and explain" guidance is sent as a *user* message, and the Llama models seem to read a new user message as a reason to try again. Sending the guidance through another channel (a system message, or ending the run) is the obvious next experiment.

### Limitations

I want to be clear about what this does *not* show:

- One mock environment, 60 templated tasks, three small models. The results may not carry over to real tools or larger models.
- The 3 repeats of a task are correlated. When I rerun the tests with one pair per task, 9 of the 13 significant results hold. The Qwen fixable gain drops to a trend.
- On unrecoverable errors, C1 scores well partly because these models give up after *any* error.
- The Llama models sometimes write tool calls as JSON text instead of real calls. Those runs count as failures; the summary table also reports success without them.
- I did not test a plain "retry N times" baseline.

## Files

| File | What it does |
|---|---|
| `tools.py` | Mock shop, strict argument checks, fault table |
| `retrywise.py` | Error classifier, the C1-C4 rewriters, the LangGraph agent graph |
| `tasks.py` | The 60 tasks and their success checks |
| `run.py` | Runs the sweep. Writes one JSON line per run and resumes from the log. |
| `analyse.py` | Success rate per model x error type x condition, with bootstrap CIs |
| `stats.py` | Exact McNemar tests with Holm correction |
| `patterns.py` | Counts why runs failed (`--show PATTERN N` prints example runs) |
| `demo.py` | Runs one task under C1 and C4 and prints both transcripts |
| `test_retrywise.py` | Self-checks with a scripted fake model (no Ollama needed) |
| `results/runs_v2.jsonl` | The raw log of all 2,160 runs |

## Run it yourself

You need Python 3.13, [Ollama](https://ollama.com), and about 10 GB of disk for the three models.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt

ollama pull qwen3:4b-instruct
ollama pull llama3.2:3b
ollama pull llama3.1:8b

python test_retrywise.py                          # quick self-check, no Ollama needed
python demo.py                                    # one task (T06) on Qwen3-4B, C1 vs C4, ~10 s
python run.py --log results/my_runs.jsonl         # full sweep, 2,160 runs
python analyse.py results/my_runs.jsonl           # success table
python stats.py results/my_runs.jsonl             # significance tests
```

To check my numbers without running any model: `python analyse.py results/runs_v2.jsonl`.

To try a few runs first: `python run.py --models llama3.2:3b --tasks T00 F00 U00 --repeats 1 --log results/smoke.jsonl`.

## License

MIT. See [`LICENSE`](LICENSE).
