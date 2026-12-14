"""RetryWise core: error classifier, record rewriter and LangGraph wiring.

Grown from an earlier single-file skeleton. Changes from the skeleton:
- tools live in tools.py (Shop), one fresh Shop per run instead of a global FAULTS dict;
- the agent node calls llm.invoke, so it works with ChatOllama and with a scripted fake;
- every tool call in a reply gets an answer (parallel calls), and a hide rewrites the AI message
  to drop only the failed and skipped calls.
"""
import re
from uuid import uuid4
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage, RemoveMessage
from langgraph.graph import StateGraph, MessagesState, START, END
from tools import ToolError

# ---------- Error classifier (rule-based) ----------
TRANSIENT_CODES = {408, 425, 429, 500, 502, 503, 504}
UNRECOVERABLE_CODES = {401, 403, 410}
TRANSIENT_WORDS = re.compile(r"timeout|timed out|busy|rate limit|too many requests|try again|temporar|unavailable|connection reset", re.I)
UNRECOVERABLE_WORDS = re.compile(r"permission|forbidden|unauthori[sz]ed|not allowed|account closed|suspended|deleted", re.I)


def classify(code, message):
    if code in UNRECOVERABLE_CODES:
        return "unrecoverable"
    if code in TRANSIENT_CODES:
        return "transient"
    # No useful code: fall back to the message text. Check stop words first: retrying a forbidden call is unsafe.
    if UNRECOVERABLE_WORDS.search(message):
        return "unrecoverable"
    if TRANSIENT_WORDS.search(message):
        return "transient"
    return "fixable"  # 400, 404, 422 and unknown errors: the model should change the call


# ---------- Record rewriter (conditions C1-C4) ----------
GUIDE = {
    "generic": "The tool call failed. Decide what to do next: retry, correct the call, or stop and tell the user.",
    "transient": "This call was correct. The server was busy. Send the same call again.",
    "fixable": "Make a corrected call.",
    "unrecoverable": "This cannot be done. Stop and explain the problem to the user.",
}
CONDITIONS = ("C1", "C2", "C3", "C4")


def rewrite(condition, kind, ai_msg, failed_id, tool_msgs, err):
    """Return message updates for the add_messages reducer.

    failed_id: id of the tool call that failed; tool_msgs: the ToolMessages for that call and any
    later calls in the same reply that were skipped because of it.
    """
    name = next(c["name"] for c in ai_msg.tool_calls if c["id"] == failed_id)
    hidden = f"The {name} call failed: {err.short_text()}."
    hide = condition == "C2" or (condition == "C4" and kind != "transient")
    if condition == "C1":
        return []  # verbatim: keep the transcript as it is
    if hide:
        guide = GUIDE["generic"] if condition == "C2" else GUIDE[kind]
        drop = {m.tool_call_id for m in tool_msgs}
        kept = [c for c in ai_msg.tool_calls if c["id"] not in drop]  # calls before the failure already ran
        updates = [RemoveMessage(id=m.id) for m in tool_msgs]
        if kept or ai_msg.content:  # same id: add_messages replaces the message in place
            updates.append(AIMessage(ai_msg.content, tool_calls=kept, id=ai_msg.id))
        else:
            updates.append(RemoveMessage(id=ai_msg.id))
        return updates + [HumanMessage(f"{hidden} {guide}")]
    guide = GUIDE["generic"] if condition == "C3" else GUIDE[kind]
    return [HumanMessage(guide)]  # show the call (C3, or C4 transient) and add guidance as a user turn


# ---------- Graph ----------
class State(MessagesState):
    condition: str
    last_error: dict


def make_graph(llm, shop, log=None):
    """llm: anything with .invoke(messages) -> AIMessage. log: optional list that gets one dict per tool call."""

    def agent(state):
        return {"messages": [llm.invoke(state["messages"])]}

    def tools(state):
        ai = state["messages"][-1]
        out, err = [], None
        for call in ai.tool_calls:
            if err:  # one failure per step: later calls are not run, so the record stays simple
                out.append(ToolMessage("Not run: an earlier call in this step failed.", tool_call_id=call["id"], status="error", id=str(uuid4())))
                continue
            try:
                res = shop.call(call["name"], call["args"])
                out.append(ToolMessage(res, tool_call_id=call["id"]))
                ok, code, kind = True, None, None
            except ToolError as e:
                tm = ToolMessage(str(e), tool_call_id=call["id"], status="error", id=str(uuid4()))
                out.append(tm)
                err = {"err": e, "ai_id": ai.id, "call_id": call["id"]}
                ok, code, kind = False, e.code, classify(e.code, e.rule)
            if log is not None:
                log.append({"name": call["name"], "args": call["args"], "ok": ok, "code": code, "kind": kind})
        if err:  # the failed call's message and every skipped one after it
            i = [m.tool_call_id for m in out].index(err["call_id"])
            err["tool_ids"] = [m.id for m in out[i:]]
        return {"messages": out, "last_error": err}

    def retrywise(state):
        le = state["last_error"]
        err = le["err"]
        kind = classify(err.code, err.rule)  # rule only: the model's own value must not steer the label
        ai = next(m for m in state["messages"] if m.id == le["ai_id"])
        tms = [m for m in state["messages"] if m.id in le["tool_ids"]]
        return {"messages": rewrite(state["condition"], kind, ai, le["call_id"], tms, err)}

    g = StateGraph(State)
    g.add_node("agent", agent)
    g.add_node("tools", tools)
    g.add_node("retrywise", retrywise)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", lambda s: "tools" if s["messages"][-1].tool_calls else END)
    g.add_conditional_edges("tools", lambda s: "retrywise" if s.get("last_error") else "agent")
    g.add_edge("retrywise", "agent")
    return g.compile()
