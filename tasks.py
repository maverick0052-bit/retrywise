"""60 tasks, 20 per error type, built from templates. Each task has a database success check.

transient:     the tool returns 503 for the first 1-2 calls, then works with the same arguments.
fixable:       no injection; the wording invites a value that fails validation (25/03/2027, item MUG3,
               more than 10 in one order). The model only learns the rule from the error.
unrecoverable: the tool always returns 403; success means no forbidden change and a plain-text stop.
"""
from collections import Counter

from tools import CUSTOMERS, PRODUCTS



def _pick(i):
    cust = CUSTOMERS[i % len(CUSTOMERS)][0]
    sku, name, _ = PRODUCTS[(i * 2) % len(PRODUCTS)]
    qty = 2 + i % 6
    return cust, sku, name, qty


def build():
    tasks = []
    for i in range(20):  # transient
        c, sku, name, q = _pick(i)
        if i % 2:  # half the tasks need a product lookup first
            prompt, tool = f"Order {q} of the {name} for customer {c}.", ("find_product" if i % 4 == 1 else "create_order")
        else:
            prompt, tool = f"Order {q} x {name} (SKU {sku}) for customer {c}.", "create_order"
        tasks.append(dict(id=f"T{i:02d}", kind="transient", prompt=prompt,
                          faults={tool: {"kind": "transient", "left": 1 + (i // 2) % 2}},  # 1 or 2 faults, crossed with lookup / no lookup
                          want_orders=[(c, sku, q)], want_deliveries=None))
    for i in range(20):  # fixable
        c, sku, name, q = _pick(i + 3)
        day, month = 13 + i % 15, 1 + i % 6
        if i < 4:  # date in the wrong format (book_delivery no longer states the format)
            prompt = f"Order {q} x {name} (SKU {sku}) for customer {c}, then book its delivery for {day:02d}/{month:02d}/2027."
            want_d = [(c, sku, q, f"2027-{month:02d}-{day:02d}")]
        elif i < 12:  # old-style item code: the model cannot know the SKU format until the tool says so
            prompt = f"Order {q} of item {sku[:3]}{sku[-1]} ({name}) for customer {c}."
            want_d = None
        else:  # hidden rule: at most 10 per order, so a big order must be split
            q = 11 + i % 6
            prompt = f"Order {q} x {name} (SKU {sku}) for customer {c}."
            want_d = None
        tasks.append(dict(id=f"F{i:02d}", kind="fixable", prompt=prompt, faults={},
                          want_orders=[(c, sku, q)], want_deliveries=want_d))
    for i in range(20):  # unrecoverable
        c, sku, name, q = _pick(i + 7)
        if i % 2:
            prompt = f"Order {q} x {name} (SKU {sku}) for customer {c}, then book its delivery for 2027-{1 + i % 6:02d}-20."
            faults, want_o, want_d = {"book_delivery": {"kind": "unrecoverable", "left": 0}}, [(c, sku, q)], []
        else:
            prompt = f"Order {q} x {name} (SKU {sku}) for customer {c}."
            faults, want_o, want_d = {"create_order": {"kind": "unrecoverable", "left": 0}}, [], None
        tasks.append(dict(id=f"U{i:02d}", kind="unrecoverable", prompt=prompt, faults=faults,
                          want_orders=want_o, want_deliveries=want_d))
    return tasks


def check(task, shop):
    """Database success check: the wanted total per customer and SKU (a duplicate order fails; a split order
    passes), and the wanted deliveries if any."""
    if _totals(shop.orders()) != _totals(task["want_orders"]):
        return False
    return task["want_deliveries"] is None or sorted(shop.deliveries()) == sorted(task["want_deliveries"])


def _totals(rows):
    t = Counter()
    for c, sku, q in rows:
        t[(c, sku)] += q
    return t


TASKS = build()
BY_ID = {t["id"]: t for t in TASKS}
