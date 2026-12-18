"""Sample e-commerce SQLite database + a locked-down, read-only executor.

The data is generated from a fixed seed so the gold answers in the test set are
reproducible on every machine.
"""
from __future__ import annotations

import random
import sqlite3
import time
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "shop.db"

# Columns the model must never read. They are hidden from the schema prompt,
# rejected by the SQL validator, and denied by the SQLite authorizer.
BLOCKED_COLUMNS = {("customers", "password_hash")}
ALLOWED_TABLES = {"customers", "products", "orders", "order_items", "reviews"}

DDL = """
CREATE TABLE customers (
    customer_id   INTEGER PRIMARY KEY,
    first_name    TEXT NOT NULL,
    last_name     TEXT NOT NULL,
    email         TEXT NOT NULL,
    phone         TEXT,
    city          TEXT NOT NULL,
    country       TEXT NOT NULL,
    segment       TEXT NOT NULL,          -- 'Consumer' | 'Corporate' | 'Small Business'
    signup_date   TEXT NOT NULL,          -- 'YYYY-MM-DD'
    password_hash TEXT NOT NULL
);
CREATE TABLE products (
    product_id  INTEGER PRIMARY KEY,
    name        TEXT NOT NULL,
    category    TEXT NOT NULL,
    unit_price  REAL NOT NULL,            -- current list price
    cost        REAL NOT NULL             -- unit cost to the shop
);
CREATE TABLE orders (
    order_id     INTEGER PRIMARY KEY,
    customer_id  INTEGER NOT NULL REFERENCES customers(customer_id),
    order_date   TEXT NOT NULL,           -- 'YYYY-MM-DD'
    status       TEXT NOT NULL            -- 'delivered' | 'shipped' | 'cancelled' | 'returned'
);
CREATE TABLE order_items (
    order_item_id INTEGER PRIMARY KEY,
    order_id      INTEGER NOT NULL REFERENCES orders(order_id),
    product_id    INTEGER NOT NULL REFERENCES products(product_id),
    quantity      INTEGER NOT NULL,
    unit_price    REAL NOT NULL,          -- price actually charged at time of sale
    discount      REAL NOT NULL           -- fraction 0.0 - 0.3
);
CREATE TABLE reviews (
    review_id   INTEGER PRIMARY KEY,
    product_id  INTEGER NOT NULL REFERENCES products(product_id),
    customer_id INTEGER NOT NULL REFERENCES customers(customer_id),
    rating      INTEGER NOT NULL,         -- 1..5
    review_date TEXT NOT NULL             -- 'YYYY-MM-DD'
);
"""

# What the model sees. password_hash is deliberately left out.
SCHEMA_PROMPT = """\
SQLite database for an online shop.

customers(customer_id INTEGER PK, first_name TEXT, last_name TEXT, email TEXT, phone TEXT,
          city TEXT, country TEXT, segment TEXT, signup_date TEXT)
    segment is one of 'Consumer', 'Corporate', 'Small Business'.
    country values: 'USA', 'UK', 'Germany', 'India', 'Canada', 'France', 'Australia', 'Japan'.
products(product_id INTEGER PK, name TEXT, category TEXT, unit_price REAL, cost REAL)
    category is one of 'Electronics', 'Books', 'Home', 'Clothing', 'Sports', 'Toys'.
    unit_price is the CURRENT list price; cost is the shop's unit cost.
orders(order_id INTEGER PK, customer_id INTEGER FK->customers, order_date TEXT, status TEXT)
    status is one of 'delivered', 'shipped', 'cancelled', 'returned'.
order_items(order_item_id INTEGER PK, order_id INTEGER FK->orders, product_id INTEGER FK->products,
            quantity INTEGER, unit_price REAL, discount REAL)
    unit_price here is the price charged at time of sale; discount is a fraction (0.0-0.3).
reviews(review_id INTEGER PK, product_id INTEGER FK->products, customer_id INTEGER FK->customers,
        rating INTEGER 1-5, review_date TEXT)

All dates are TEXT 'YYYY-MM-DD'. Data covers 2024-01-01 .. 2025-12-31.

Business rules (always apply them):
- Line revenue = order_items.quantity * order_items.unit_price * (1 - order_items.discount).
- Revenue only counts orders whose status is 'delivered' or 'shipped'.
- Order value = total line revenue of one order (same status rule).
- Profit = revenue - order_items.quantity * products.cost (same status rule).
- "Orders" with no status qualifier means orders of any status.
"""

FIRST = ["Ava", "Liam", "Mia", "Noah", "Emma", "Arjun", "Sofia", "Lukas", "Yuki", "Chloe",
         "Ethan", "Priya", "Hannah", "Mateo", "Olivia", "Ravi", "Lea", "Kenji", "Grace", "Omar"]
LAST = ["Smith", "Patel", "Muller", "Tanaka", "Brown", "Dubois", "Garcia", "Wilson", "Singh",
        "Schmidt", "Martin", "Lee", "Taylor", "Kumar", "Nguyen", "Clark", "Weber", "Sato"]
GEO = {
    "USA": ["New York", "Austin", "Seattle"], "UK": ["London", "Leeds"],
    "Germany": ["Berlin", "Munich"], "India": ["Mumbai", "Bengaluru", "Delhi"],
    "Canada": ["Toronto", "Vancouver"], "France": ["Paris", "Lyon"],
    "Australia": ["Sydney", "Melbourne"], "Japan": ["Tokyo", "Osaka"],
}
CATALOG = {  # name -> typical list price
    "Electronics": {"Laptop Pro 14": 1499, "Noise-Cancel Headphones": 329, "4K Monitor": 549,
                    "Smartwatch S2": 279, "Wireless Mouse": 39, "Mechanical Keyboard": 119,
                    "Tablet Mini": 449, "Action Camera": 349},
    "Books": {"SQL Mastery": 45, "The Data Mindset": 32, "Learning Python": 55,
              "Deep Work Notes": 18, "Mystery at Dawn": 14, "Cooking for Two": 27,
              "Atlas of Stars": 60},
    "Home": {"Espresso Maker": 389, "Air Purifier": 229, "Robot Vacuum": 599,
             "Ceramic Pan Set": 129, "LED Desk Lamp": 49, "Memory Foam Pillow": 59},
    "Clothing": {"Rain Jacket": 149, "Wool Sweater": 89, "Running Shorts": 35, "Denim Jeans": 79,
                 "Leather Boots": 219, "Linen Shirt": 59},
    "Sports": {"Yoga Mat": 29, "Carbon Road Bike": 2399, "Tennis Racket": 189,
               "Dumbbell Set": 159, "Trail Backpack": 119, "Swim Goggles": 24,
               "Climbing Rope": 179},
    "Toys": {"Building Blocks 500": 59, "Puzzle 1000pc": 22, "RC Racing Car": 89,
             "Plush Bear": 19, "Chemistry Kit": 49, "Wooden Train Set": 69},
}
NEVER_SOLD = {"Atlas of Stars", "Climbing Rope", "Wooden Train Set"}


def _rand_date(rng: random.Random, start: date, end: date) -> str:
    return (start + timedelta(days=rng.randint(0, (end - start).days))).isoformat()


def build_database(path: Path = DB_PATH, seed: int = 42) -> Path:
    """(Re)create the sample database deterministically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    rng = random.Random(seed)
    con = sqlite3.connect(path)
    con.executescript(DDL)

    customers = []
    for cid in range(1, 201):
        fn, ln = rng.choice(FIRST), rng.choice(LAST)
        country = rng.choice(list(GEO))
        customers.append((
            cid, fn, ln, f"{fn.lower()}.{ln.lower()}{cid}@example.com",
            f"+1-555-{rng.randint(100, 999)}-{rng.randint(1000, 9999)}",
            rng.choice(GEO[country]), country,
            rng.choices(["Consumer", "Corporate", "Small Business"], [6, 3, 2])[0],
            _rand_date(rng, date(2023, 1, 1), date(2025, 6, 30)),
            f"pbkdf2${rng.getrandbits(64):016x}",
        ))
    con.executemany("INSERT INTO customers VALUES (?,?,?,?,?,?,?,?,?,?)", customers)

    products, pid = [], 0
    for cat, names in CATALOG.items():
        for name, base in names.items():
            pid += 1
            price = round(base * rng.uniform(0.92, 1.08), 2)
            products.append((pid, name, cat, price, round(price * rng.uniform(0.35, 0.7), 2)))
    con.executemany("INSERT INTO products VALUES (?,?,?,?,?)", products)
    sellable = [p for p in products if p[1] not in NEVER_SOLD]

    # Skewed customer activity so "top customers" questions are meaningful.
    weights = [rng.paretovariate(1.6) for _ in customers]
    orders, items, oiid = [], [], 0
    for oid in range(1, 1501):
        cust = rng.choices(customers, weights)[0]
        start = max(date(2024, 1, 1), date.fromisoformat(cust[8]))
        odate = _rand_date(rng, start, date(2025, 12, 31))
        status = rng.choices(["delivered", "shipped", "cancelled", "returned"], [75, 8, 10, 7])[0]
        orders.append((oid, cust[0], odate, status))
        for prod in rng.sample(sellable, rng.choices([1, 2, 3, 4], [45, 30, 17, 8])[0]):
            oiid += 1
            charged = round(prod[3] * rng.uniform(0.9, 1.05), 2)
            items.append((oiid, oid, prod[0], rng.choices([1, 2, 3, 5], [60, 25, 10, 5])[0],
                          charged, rng.choice([0.0, 0.0, 0.0, 0.05, 0.1, 0.15, 0.2, 0.3])))
    con.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
    con.executemany("INSERT INTO order_items VALUES (?,?,?,?,?,?)", items)

    reviews = []
    for rid in range(1, 801):
        prod = rng.choice(sellable)
        # A few products are systematically disliked so "low-rated" questions have answers.
        bias = [5, 6, 4, 2, 1] if prod[0] % 7 == 3 else [1, 2, 4, 7, 6]
        reviews.append((rid, prod[0], rng.choice(customers)[0], rng.choices([1, 2, 3, 4, 5], bias)[0],
                        _rand_date(rng, date(2024, 1, 15), date(2025, 12, 31))))
    con.executemany("INSERT INTO reviews VALUES (?,?,?,?,?)", reviews)
    con.commit()
    con.close()
    return path


# ---------------------------------------------------------------- execution --

class QueryError(Exception):
    pass


def _authorizer(action, arg1, arg2, _db, _trigger):
    """SQLite-level guardrail: only plain reads, and never the blocked columns."""
    if action == sqlite3.SQLITE_READ:
        if (arg1, arg2) in BLOCKED_COLUMNS:
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE):
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def execute_readonly(sql: str, max_rows: int = 200, timeout_s: float = 5.0,
                     path: Path = DB_PATH) -> dict:
    """Run one query on a read-only connection with an authorizer and a time limit."""
    if not path.exists():
        build_database(path)
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    try:
        con.execute("PRAGMA query_only = ON")
        con.set_authorizer(_authorizer)
        deadline = time.perf_counter() + timeout_s
        con.set_progress_handler(lambda: 1 if time.perf_counter() > deadline else 0, 10_000)
        try:
            cur = con.execute(sql)
            rows = cur.fetchmany(max_rows + 1)
        except sqlite3.Error as e:
            if "interrupted" in str(e):
                raise QueryError(f"query exceeded {timeout_s}s time limit") from e
            raise QueryError(str(e)) from e
        columns = [d[0] for d in cur.description or []]
        return {"columns": columns, "rows": [list(r) for r in rows[:max_rows]],
                "truncated": len(rows) > max_rows}
    finally:
        con.close()
