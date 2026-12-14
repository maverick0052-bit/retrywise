"""McNemar tests: C4 against C1, C2 and C3 per model x error type, paired on task x repeat (stdlib only).

Usage: .venv\\Scripts\\python stats.py results/runs_v2.jsonl
A pair is used only when both runs hit a fault (same rule as analyse.py). Exact two-sided binomial test on the
discordant pairs, plus a Holm correction over every test in the table.
"""
import json
import sys
from math import comb


def mcnemar(b, c):
    """Exact two-sided McNemar p: b = C4 won only, c = the other condition won only."""
    n = b + c
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n)


def holm(ps):
    order = sorted(range(len(ps)), key=lambda i: ps[i])
    out, run = [0.0] * len(ps), 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - rank) * ps[i]))
        out[i] = run
    return out


def main(path):
    runs = {}
    for line in open(path, encoding="utf-8"):
        r = json.loads(line)
        runs[(r["model"], r["kind"], r["task"], r["repeat"], r["condition"])] = r
    cells = sorted({k[:2] for k in runs})
    rows = []
    for model, kind in cells:
        for other in ("C1", "C2", "C3"):
            b = c = both = neither = 0
            for (m, k, t, rep, cond), r4 in runs.items():
                if (m, k, cond) != (model, kind, "C4"):
                    continue
                ro = runs.get((m, k, t, rep, other))
                if not ro or not (r4["fault_seen"] and ro["fault_seen"]):
                    continue
                s4, so = r4["success"], ro["success"]
                b += s4 and not so
                c += so and not s4
                both += s4 and so
                neither += not s4 and not so
            n = b + c + both + neither
            rows.append([model, kind, other, n, (b + both) / n if n else float("nan"), (c + both) / n if n else float("nan"), b, c, mcnemar(b, c)])
    for row, adj in zip(rows, holm([r[-1] for r in rows])):
        row.append(adj)
    print("C4 vs other condition, pairs where both runs hit a fault. b = only C4 succeeded, c = only the other did.")
    print(f"{'model':19}{'type':15}{'vs':4}{'pairs':>6}{'C4':>6}{'other':>7}{'b':>5}{'c':>5}{'p':>9}{'p_holm':>9}")
    for m, k, o, n, s4, so, b, c, p, ph in rows:
        star = " *" if ph < 0.05 else ""
        print(f"{m:19}{k:15}{o:4}{n:>6}{s4:>6.2f}{so:>7.2f}{b:>5}{c:>5}{p:>9.4f}{ph:>9.4f}{star}")
    print(f"* = significant after Holm correction over all {len(rows)} tests (alpha 0.05).")


if __name__ == "__main__":
    assert mcnemar(0, 0) == 1.0 and mcnemar(5, 5) == 1.0 and abs(mcnemar(10, 0) - 2 / 1024) < 1e-12
    assert holm([0.01, 0.04, 0.03]) == [0.03, 0.06, 0.06]
    main(sys.argv[1] if len(sys.argv) > 1 else "results/runs_v2.jsonl")
