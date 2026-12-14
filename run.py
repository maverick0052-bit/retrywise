"""Runner: models x conditions x tasks x repeats, one JSON line per run, resumes from the log.

Example (smoke test):
    .venv\\Scripts\\python run.py --models llama3.2:3b --tasks T00 F00 U00 --repeats 1
"""
import argparse
import json
import time
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.errors import GraphRecursionError

from retrywise import CONDITIONS, make_graph
from tasks import TASKS, BY_ID, check
from tools import Shop

MODELS = ("qwen3:4b-instruct", "llama3.2:3b", "llama3.1:8b")  # qwen3:4b-instruct = Qwen3-4B-Instruct-2507, no thinking mode
SYSTEM = ("You are a shop assistant. Use the tools to do what the user asks. Make one tool call at a time. "
          "Call tools only through the tool-calling interface; never write a tool call as JSON in your reply. "
          "When the job is done, or cannot be done, answer the user in plain text.")
STEP_LIMIT = 25


def norm(args):
    """Treat "12" and 12 as the same argument when counting repeated calls."""
    return {k: int(v) if isinstance(v, str) and v.strip().isdigit() else v for k, v in args.items()}


def make_llm(model, seed, tools):
    from langchain_ollama import ChatOllama
    extra = {"reasoning": False} if model == "qwen3:4b" else {}  # Qwen3 thinking off: faster, as planned
    return ChatOllama(model=model, temperature=0.7, seed=seed, **extra).bind_tools(tools)


def run_one(model, condition, task, repeat, llm=None):
    shop = Shop(task["faults"])
    calls = []
    llm = llm or make_llm(model, repeat, list(shop.tools.values()))
    graph = make_graph(llm, shop, calls)
    start = {"messages": [SystemMessage(SYSTEM), HumanMessage(task["prompt"])], "condition": condition, "last_error": None}
    state, hit_limit, error = start, False, None
    t0 = time.time()
    try:
        for state in graph.stream(start, {"recursion_limit": STEP_LIMIT}, stream_mode="values"):
            pass
    except GraphRecursionError:
        hit_limit = True
    except Exception as e:  # a model or server crash is logged as a failed run, not a dead sweep
        error = f"{type(e).__name__}: {e}"
    last = state["messages"][-1]
    final = str(last.content).strip()
    # Llama models sometimes write a tool call as JSON text instead of making it: the job is not finished.
    text_call = final.startswith("{") and '"name"' in final
    ended = not hit_limit and error is None and not getattr(last, "tool_calls", None) and not text_call
    fails = [c for c in calls if not c["ok"]]
    first_fail = fails[0] if fails else None
    return {
        "model": model, "condition": condition, "task": task["id"], "kind": task["kind"], "repeat": repeat,
        "success": ended and check(task, shop),
        "ended_normally": ended, "text_tool_call": text_call, "hit_step_limit": hit_limit, "error": error,
        "fault_seen": bool(fails),  # False on a fixable task = the model got it right first time ("no fault")
        "first_error_kind": first_fail["kind"] if first_fail else None,
        # repeat rate: calls identical to the first failed call, after it
        "repeats_of_failed_call": sum(c["name"] == first_fail["name"] and norm(c["args"]) == norm(first_fail["args"]) for c in calls) - 1 if first_fail else 0,
        "n_tool_calls": len(calls), "calls": calls,
        "final": str(last.content)[:500], "seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=list(MODELS))
    ap.add_argument("--conditions", nargs="+", default=list(CONDITIONS), choices=CONDITIONS)
    ap.add_argument("--tasks", nargs="+", default=None, help="task ids (T00 F03 ...) or kinds (transient fixable unrecoverable)")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--log", default="results/runs.jsonl")
    a = ap.parse_args()

    sel = a.tasks or [t["id"] for t in TASKS]
    tasks = [t for t in TASKS if t["id"] in sel or t["kind"] in sel]
    unknown = [s for s in sel if s not in BY_ID and s not in ("transient", "fixable", "unrecoverable")]
    if unknown:
        ap.error(f"unknown tasks: {unknown}")

    log = Path(a.log)
    log.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            try:
                r = json.loads(line)
            except json.JSONDecodeError:  # a line cut short by a crash: that run is redone
                continue
            done.add((r["model"], r["condition"], r["task"], r["repeat"]))

    jobs = [(m, c, t, r) for m in a.models for r in range(a.repeats) for t in tasks for c in a.conditions
            if (m, c, t["id"], r) not in done]
    print(f"{len(jobs)} runs to do ({len(done)} already in {log})")
    with log.open("a", encoding="utf-8") as f:
        for i, (m, c, t, r) in enumerate(jobs, 1):
            rec = run_one(m, c, t, r)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"[{i}/{len(jobs)}] {m} {c} {t['id']} r{r}: success={rec['success']} calls={rec['n_tool_calls']} "
                  f"repeats={rec['repeats_of_failed_call']} {rec['seconds']}s" + (f" ERROR {rec['error']}" if rec["error"] else ""))


if __name__ == "__main__":
    main()
