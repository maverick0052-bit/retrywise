"""Self-checks with a scripted fake model (no Ollama needed). Run: .venv\\Scripts\\python test_retrywise.py"""
from langchain_core.messages import AIMessage, HumanMessage
from retrywise import classify
from run import run_one
from tasks import TASKS, BY_ID, check
from tools import Shop, ToolError


class Scripted:
    def __init__(self, replies):
        self.it = iter(replies)
        self.seen = []

    def invoke(self, msgs):
        self.seen.append(list(msgs))
        return next(self.it)


def call(name, i, **args):
    return AIMessage("", tool_calls=[{"name": name, "args": args, "id": f"c{i}"}])


def order(i, qty=5, sku="PEN-001", cust=12):
    return call("create_order", i, customer_id=cust, sku=sku, qty=qty)


def task(faults=None, want=((12, "PEN-001", 5),), kind="fixable"):
    return dict(id="X", kind=kind, prompt="Order 5 pens for customer 12.", faults=faults or {},
                want_orders=list(want), want_deliveries=None)


def text(msgs):
    return " ".join(str(m.content) + str(getattr(m, "tool_calls", "")) for m in msgs)


# ---- classifier ----
assert classify(503, "Error 503: busy") == "transient"
assert classify(429, "") == "transient"
assert classify(403, "") == "unrecoverable"
assert classify(422, "qty must be a whole number") == "fixable"
assert classify(None, "Request timed out") == "transient"
assert classify(None, "Permission denied, try again later") == "unrecoverable"
assert classify(None, "date must be YYYY-MM-DD") == "fixable"

# ---- fixable, C4: the wrong value is gone, the short hint is there ----
llm = Scripted([order(1, qty="five"), order(2), AIMessage("Done.")])
r = run_one("fake", "C4", task(), 0, llm)
assert r["success"] and r["fault_seen"] and r["first_error_kind"] == "fixable", r
second = text(llm.seen[1])
assert "five" not in second and "field qty: must be a whole number" in second, second

# ---- fixable, C1: the wrong value stays ----
llm = Scripted([order(1, qty="five"), order(2), AIMessage("Done.")])
run_one("fake", "C1", task(), 0, llm)
assert "five" in text(llm.seen[1])

# ---- C2 hides with the generic guide, C3 keeps with the generic guide ----
for cond, five_visible in (("C2", False), ("C3", True)):
    llm = Scripted([order(1, qty="five"), order(2), AIMessage("Done.")])
    run_one("fake", cond, task(), 0, llm)
    assert ("five" in text(llm.seen[1])) == five_visible and "Decide what to do next" in text(llm.seen[1]), cond

# ---- transient, C4: the call stays, guide says send again, one order only ----
llm = Scripted([order(1), order(2), AIMessage("Done.")])
r = run_one("fake", "C4", task({"create_order": {"kind": "transient", "left": 1}}, kind="transient"), 0, llm)
assert r["success"] and r["repeats_of_failed_call"] == 1, r
assert "Send the same call again" in text(llm.seen[1]) and "c1" in text(llm.seen[1])

# ---- unrecoverable, C4: stop guide, no order, normal end ----
llm = Scripted([order(1), AIMessage("I cannot create this order: the account is closed.")])
r = run_one("fake", "C4", task({"create_order": {"kind": "unrecoverable", "left": 0}}, want=(), kind="unrecoverable"), 0, llm)
assert r["success"] and r["ended_normally"] and "Stop and explain" in text(llm.seen[1]), r

# ---- step limit is a failed run, not a crash ----
r = run_one("fake", "C1", task({"create_order": {"kind": "unrecoverable", "left": 0}}, want=()),
            0, Scripted([order(i) for i in range(100)]))
assert r["hit_step_limit"] and not r["success"] and r["repeats_of_failed_call"] > 5, r

# ---- model-made junk cannot crash the run: unknown tool, missing and extra args ----
llm = Scripted([call("drop_tables", 1), call("create_order", 2, qty=5), order(3, cust=12) , AIMessage("Done.")])
r = run_one("fake", "C4", task(), 0, llm)
assert r["success"] and [c["code"] for c in r["calls"]] == [404, 400, None], r
s = Shop()
for bad in ({"customer_id": 12, "sku": "PEN-001", "qty": 5, "x": 1}, {"customer_id": "12; DROP TABLE orders", "sku": "PEN-001", "qty": 5},
            {"customer_id": True, "sku": "PEN-001", "qty": 5}, {"customer_id": 12, "sku": "PEN-001", "qty": -3}):
    try:
        s.call("create_order", bad)
        raise AssertionError(bad)
    except ToolError as e:
        assert e.code in (400, 422), (bad, e)
assert s.orders() == []
for bad in ({"customer_id": 10**30, "sku": "PEN-001", "qty": 5}, {"customer_id": 12, "sku": "PEN-001", "qty": "9" * 5000}):
    try:
        s.call("create_order", bad)
        raise AssertionError("huge number accepted")
    except ToolError as e:
        assert e.code in (400, 422), e
for name in (["create_order"], "_fault", "__init__"):
    try:
        s.call(name, {})
        raise AssertionError(name)
    except ToolError as e:
        assert e.code == 404, e
s.call("create_order", {"customer_id": "12", "sku": "PEN-001", "qty": "5"})  # digit strings are accepted
assert s.orders() == [(12, "PEN-001", 5)]

# ---- parallel calls: second call fails, first stays, hidden record still valid ----
two = AIMessage("", tool_calls=[{"name": "find_product", "args": {"name": "pen"}, "id": "p1"},
                                {"name": "create_order", "args": {"customer_id": 12, "sku": "PEN 001", "qty": 5}, "id": "p2"}])
llm = Scripted([two, order(3), AIMessage("Done.")])
r = run_one("fake", "C4", task(), 0, llm)
assert r["success"], r
seen = llm.seen[1]
ids = [c["id"] for m in seen for c in (getattr(m, "tool_calls", None) or [])]
answered = [m.tool_call_id for m in seen if m.type == "tool"]
assert ids == ["p1"] and answered == ["p1"], (ids, answered)  # every kept call has its answer

# ---- a tool call written as JSON text is not a finished run; "21" and 21 count as the same call ----
from run import norm
r = run_one("fake", "C1", task(), 0, Scripted([AIMessage('{"name": "create_order", "parameters": {"qty": 5}}')]))
assert r["text_tool_call"] and not r["success"], r
assert norm({"customer_id": "21", "qty": 3}) == norm({"customer_id": 21, "qty": "3"})

# ---- all 60 tasks pass their check when the right calls are made by hand ----
assert len(TASKS) == 60 and {t["kind"] for t in TASKS} == {"transient", "fixable", "unrecoverable"}
for t in TASKS:
    shop = Shop(t["faults"])
    for c, sku, q in t["want_orders"]:
        for part in ([q] if q <= 10 else [10, q - 10]):  # orders over 10 are split
            for _ in range(3):  # retries get through transient faults
                try:
                    shop.call("create_order", {"customer_id": c, "sku": sku, "qty": part})
                    break
                except ToolError:
                    pass
    for c, sku, q, date in t["want_deliveries"] or []:
        shop.call("book_delivery", {"order_id": 1, "date": date})
    assert check(t, shop), t["id"]
assert not check(BY_ID["T00"], Shop())  # and fail when nothing was done
dup = Shop()
for _ in range(2):
    dup.call("create_order", {"customer_id": 12, "sku": "PEN-001", "qty": 2})
assert not check(BY_ID["T00"], dup)  # a duplicate order fails
try:
    Shop().call("create_order", {"customer_id": 12, "sku": "PEN-001", "qty": 11})
    raise AssertionError("cap not enforced")
except ToolError as e:
    assert e.code == 422

print("all checks passed")
