"""Success rate per model x error type x condition, with 95% bootstrap intervals (stdlib only).

Usage: .venv\\Scripts\\python analyse.py results/runs.jsonl
Fixable runs where the model never hit an error ("no fault") are counted apart, as the plan says.
"""
import json
import random
import sys
from collections import defaultdict


def boot(xs, n=2000, rng=random.Random(0)):
    if not xs:
        return (float("nan"),) * 2
    means = sorted(sum(rng.choices(xs, k=len(xs))) / len(xs) for _ in range(n))
    return means[int(0.025 * n)], means[int(0.975 * n)]


def main(path):
    groups, nofault, why = defaultdict(list), defaultdict(int), defaultdict(lambda: [0, 0, 0])
    no_text = defaultdict(list)
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        key = (r["model"], r["kind"], r["condition"])
        if not r["fault_seen"]:
            nofault[key] += 1
            continue
        groups[key].append(1 if r["success"] else 0)
        if not r["text_tool_call"]:
            no_text[key].append(1 if r["success"] else 0)
        if not r["success"]:  # why it failed: step limit, tool call written as text, or ended with a wrong result
            w = why[key]
            w[0 if r["hit_step_limit"] else 1 if r["text_tool_call"] else 2] += 1
    print("Runs where a fault happened. fail = step limit / JSON-text call / ended but wrong.")
    print("succ-no-text = success rate leaving out runs that ended with a JSON-text call (sensitivity check).")
    print(f"{'model':19}{'type':15}{'cond':6}{'n':>4}{'success':>9}  95% CI        fail: step text wrong  succ-no-text  no-fault")
    for key in sorted(set(groups) | set(nofault)):
        xs, nt, w = groups[key], no_text[key], why[key]
        lo, hi = boot(xs)
        rate = sum(xs) / len(xs) if xs else float("nan")
        ntr = sum(nt) / len(nt) if nt else float("nan")
        print(f"{key[0]:19}{key[1]:15}{key[2]:6}{len(xs):>4}{rate:>9.2f}  [{lo:.2f}, {hi:.2f}]  {w[0]:>10}{w[1]:>5}{w[2]:>6}  {ntr:>12.2f}  {nofault[key]:>8}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results/runs.jsonl")
