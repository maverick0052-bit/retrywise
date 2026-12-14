"""Failure patterns from the run log: why each failed run (with a fault) failed, per model x condition.

Usage: .venv\\Scripts\\python patterns.py results/runs_v2.jsonl [--show PATTERN N]
Patterns (first match wins):
  json_text      ended with a tool call written as JSON text instead of a real call
  retry_loop     hit the step limit repeating the failed call (2+ identical repeats)
  step_limit     hit the step limit with varied calls
  crash          model or server error
  said_retry     ended with text announcing a retry ("I will retry...") but made no call
  gave_up        ended in plain text with no tool call after the first failure
  forbidden      unrecoverable task: the forbidden call was retried after the 403
  wrong_fix      ended in plain text after more calls, but the database is wrong
"""
import json
import re
import sys
from collections import Counter, defaultdict

ORDER = ("json_text", "retry_loop", "step_limit", "crash", "said_retry", "gave_up", "forbidden", "wrong_fix")

SAID_RETRY = re.compile(r"\b(I will|I'll|let me|I am going to|I'm going to) (now )?(retry|try again|re-?attempt|attempt)", re.I)


def pattern(r):
    if r["text_tool_call"]:
        return "json_text"
    if r["hit_step_limit"]:
        return "retry_loop" if r["repeats_of_failed_call"] >= 2 else "step_limit"
    if r["error"]:
        return "crash"
    if SAID_RETRY.search(r["final"]):
        return "said_retry"
    first = next(i for i, c in enumerate(r["calls"]) if not c["ok"])
    if first == len(r["calls"]) - 1:
        return "gave_up"
    if r["kind"] == "unrecoverable" and r["repeats_of_failed_call"] > 0:
        return "forbidden"
    return "wrong_fix"


def main(path, show=None):
    table, kinds, examples = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        if not r["fault_seen"] or r["success"]:
            continue
        p = pattern(r)
        table[(r["model"], r["condition"])][p] += 1
        kinds[r["kind"]][p] += 1
        examples[p].append(r)
    print("Failed runs that hit a fault, by pattern (see the docstring for definitions).")
    print(f"{'model':19}{'cond':6}" + "".join(f"{p:>11}" for p in ORDER) + f"{'total':>8}")
    for key in sorted(table):
        row = table[key]
        print(f"{key[0]:19}{key[1]:6}" + "".join(f"{row[p]:>11}" for p in ORDER) + f"{sum(row.values()):>8}")
    print("\nBy error type:")
    for k in sorted(kinds):
        print(f"{k:25}" + "".join(f"{kinds[k][p]:>11}" for p in ORDER) + f"{sum(kinds[k].values()):>8}")
    if show:
        p, n = show
        for r in examples[p][:n]:
            print(f"\n--- {r['model']} {r['condition']} {r['task']} r{r['repeat']}")
            for c in r["calls"]:
                print(f"   {c['name']}({c['args']}) -> {'ok' if c['ok'] else c['code']}")
            print(f"   final: {r['final'][:300]!r}")


if __name__ == "__main__":
    a = sys.argv[1:]
    show = (a[a.index("--show") + 1], int(a[a.index("--show") + 2])) if "--show" in a else None
    main(a[0] if a and not a[0].startswith("--") else "results/runs_v2.jsonl", show)
