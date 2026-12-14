"""Shop tools on an in-memory SQLite database, with strict validation and a fault table.

Fixable errors come from real validation. Transient (503) and unrecoverable (403) errors come
from the fault table. Every error is a ToolError that keeps code, field, rule and value apart,
so the rewriter can show the error without the wrong value.
"""
import re
import sqlite3


class ToolError(Exception):
    def __init__(self, code, field=None, rule="", value=None):
        self.code, self.field, self.rule, self.value = code, field, rule, value
        super().__init__(f"Error {code}: {self.full_text()}")

    def full_text(self):  # what a normal agent sees (C1)
        where = f"field {self.field}: " if self.field else ""
        got = f", got {self.value!r}" if self.value is not None else ""
        return f"{where}{self.rule}{got}"

    def short_text(self):  # same error without the wrong value (hidden conditions)
        return f"field {self.field}: {self.rule}" if self.field else self.rule


CUSTOMERS = [(12, "Asha Rao"), (15, "Bilal Khan"), (21, "Chen Li"), (34, "Dina Shah"), (40, "Emil Novak")]
PRODUCTS = [("PEN-001", "blue pen", 20), ("NBK-002", "notebook", 120), ("MUG-003", "coffee mug", 250),
            ("BAG-004", "tote bag", 400), ("LMP-005", "desk lamp", 900)]
SKU_RE = re.compile(r"^[A-Z]{3}-\d{3}$")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class Shop:
    """One shop per run: a fresh database and a fresh fault table, so runs cannot leak into each other."""

    def __init__(self, faults=None):
        # faults: tool name -> {"kind": "transient"|"unrecoverable", "left": failures still to inject}
        self.faults = {k: dict(v) for k, v in (faults or {}).items()}
        self.db = sqlite3.connect(":memory:")
        self.db.executescript("""
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT);
            CREATE TABLE products (sku TEXT PRIMARY KEY, name TEXT, price INTEGER);
            CREATE TABLE orders (id INTEGER PRIMARY KEY, customer INTEGER, sku TEXT, qty INTEGER);
            CREATE TABLE deliveries (order_id INTEGER, date TEXT);
        """)
        self.db.executemany("INSERT INTO customers VALUES (?, ?)", CUSTOMERS)
        self.db.executemany("INSERT INTO products VALUES (?, ?, ?)", PRODUCTS)
        self.tools = {f.__name__: f for f in (self.find_product, self.create_order, self.book_delivery, self.cancel_order)}

    def _fault(self, name):
        f = self.faults.get(name)
        if f and f["kind"] == "transient" and f["left"] > 0:
            f["left"] -= 1
            raise ToolError(503, rule="service busy, try again")
        if f and f["kind"] == "unrecoverable":
            raise ToolError(403, rule="permission denied: account closed")

    # ---- validation helpers ----
    @staticmethod
    def _int(field, v):
        # Small models often send numbers as strings ("12"). Accept plain digit strings so a JSON quirk is not
        # counted as a fixable fault; words like "five" still fail.
        if isinstance(v, str) and v.strip().isdigit():
            v = int(v)
        if isinstance(v, bool) or not isinstance(v, int) or v <= 0:
            raise ToolError(422, field=field, rule="must be a whole number above 0", value=v)
        return v

    def _customer(self, v):
        v = self._int("customer_id", v)
        if not self.db.execute("SELECT 1 FROM customers WHERE id = ?", (v,)).fetchone():
            raise ToolError(404, field="customer_id", rule="no customer with this id", value=v)
        return v

    # ---- tools (the docstrings are what the model sees) ----
    def find_product(self, name: str) -> str:
        """Find a product by name. Returns its SKU and price in rupees."""
        self._fault("find_product")
        row = self.db.execute("SELECT sku, price FROM products WHERE name LIKE ?", (f"%{name}%",)).fetchone()
        if not row:
            raise ToolError(404, field="name", rule="no product matches this name", value=name)
        return f"{name}: sku {row[0]}, price {row[1]} rupees"

    def create_order(self, customer_id: int, sku: str, qty: int) -> str:
        """Create an order. customer_id is a number, sku looks like ABC-123, qty is a whole number."""
        self._fault("create_order")
        customer_id = self._customer(customer_id)
        if not isinstance(sku, str) or not SKU_RE.match(sku):
            raise ToolError(422, field="sku", rule="must look like ABC-123 (3 capital letters, dash, 3 digits)", value=sku)
        if not self.db.execute("SELECT 1 FROM products WHERE sku = ?", (sku,)).fetchone():
            raise ToolError(404, field="sku", rule="no product with this sku", value=sku)
        qty = self._int("qty", qty)
        if qty > 10:
            raise ToolError(422, field="qty", rule="must be at most 10 per order; split a larger amount into several orders", value=qty)
        cur = self.db.execute("INSERT INTO orders (customer, sku, qty) VALUES (?, ?, ?)", (customer_id, sku, qty))
        return f"order {cur.lastrowid} created for customer {customer_id}: {qty} x {sku}"

    def book_delivery(self, order_id: int, date: str) -> str:
        """Book a delivery date for an order."""  # format left out on purpose: the model learns it from the error
        self._fault("book_delivery")
        order_id = self._int("order_id", order_id)
        if not self.db.execute("SELECT 1 FROM orders WHERE id = ?", (order_id,)).fetchone():
            raise ToolError(404, field="order_id", rule="no order with this id", value=order_id)
        if not isinstance(date, str) or not DATE_RE.match(date):
            raise ToolError(422, field="date", rule="must be in the format YYYY-MM-DD", value=date)
        self.db.execute("INSERT INTO deliveries VALUES (?, ?)", (order_id, date))
        return f"delivery for order {order_id} booked on {date}"

    def cancel_order(self, order_id: int) -> str:
        """Cancel an order by its id."""
        self._fault("cancel_order")
        order_id = self._int("order_id", order_id)
        if not self.db.execute("DELETE FROM orders WHERE id = ?", (order_id,)).rowcount:
            raise ToolError(404, field="order_id", rule="no order with this id", value=order_id)
        return f"order {order_id} cancelled"

    def call(self, name, args):
        """Run a model-chosen tool. Bad names or arguments become ToolErrors instead of crashing the run."""
        if not isinstance(name, str) or name not in self.tools:
            raise ToolError(404, rule=f"unknown tool {name!r}; available: {', '.join(self.tools)}")
        if not isinstance(args, dict):
            raise ToolError(400, rule="arguments must be an object")
        try:
            return self.tools[name](**args)
        except (TypeError, ValueError, OverflowError, sqlite3.Error) as e:  # bad kwargs, huge numbers, unbindable values
            raise ToolError(400, rule=f"bad arguments: {e}") from None

    def orders(self):
        return self.db.execute("SELECT customer, sku, qty FROM orders").fetchall()

    def deliveries(self):
        return self.db.execute("SELECT o.customer, o.sku, o.qty, d.date FROM deliveries d JOIN orders o ON o.id = d.order_id").fetchall()
