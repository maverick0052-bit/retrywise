"""Demo: run one task under C1 (verbatim) and C4 (RetryWise) and print what the model saw and did.

Usage: .venv\\Scripts\\python demo.py [TASK] [MODEL]      default: T06 (SKU given; create_order fails twice with 503; Qwen v2: C1 0/3, C4 3/3) on Qwen3-4B
"""
import sys

from langchain_core.messages import HumanMessage, SystemMessage

from retrywise import make_graph
from run import SYSTEM, STEP_LIMIT, make_llm
from tasks import BY_ID, check
from tools import Shop


def show(m):
    kind = type(m).__name__.replace("Message", "")
    calls = "".join(f"\n      call {c['name']}({c['args']})" for c in getattr(m, "tool_calls", None) or [])
    text = str(m.content).strip()
    return f"  [{kind}] {text[:300]}{calls}"


def demo(task_id, model, condition):
    task = BY_ID[task_id]
    shop = Shop(task["faults"])
    graph = make_graph(make_llm(model, 0, list(shop.tools.values())), shop)
    start = {"messages": [SystemMessage(SYSTEM), HumanMessage(task["prompt"])], "condition": condition, "last_error": None}
    print(f"\n===== {condition} | {model} | {task_id} ({task['kind']}): {task['prompt']}")
    seen = set()
    state = start
    try:
        for state in graph.stream(start, {"recursion_limit": STEP_LIMIT}, stream_mode="values"):
            for m in state["messages"][1:]:
                if m.id not in seen:  # print each message once, as it appears
                    seen.add(m.id)
                    print(show(m))
    except Exception as e:
        print(f"  stopped: {type(e).__name__}")
    print("  final transcript the model ends with (after RetryWise edits):")
    for m in state["messages"][1:]:
        print("   " + show(m).strip()[:160].replace("\n", " "))
    print(f"  database check: {'PASS' if check(task, shop) else 'FAIL'}  orders={shop.orders()}")


if __name__ == "__main__":
    task_id = sys.argv[1] if len(sys.argv) > 1 else "T06"
    model = sys.argv[2] if len(sys.argv) > 2 else "qwen3:4b-instruct"
    for cond in ("C1", "C4"):
        demo(task_id, model, cond)
