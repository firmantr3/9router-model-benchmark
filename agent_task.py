"""Q4 interactive agentic coding session: the model operates a sandboxed in-memory repo
through tool calls (list_files, read_file, grep, bash, fetch, edit_file, run_tests, done),
with each result fed back as the next turn.

Unlike Q1-Q3 (single-shot tool-call formatting, code shown in the prompt), this is the
real discriminator for agentic coding: the repo is hidden, so the model must explore via
tools, follow an import chain to two planted bugs, produce exact-match edits (read_file
line numbers are display-only — pasting them back breaks the match), react to error and
test feedback, and know when to stop, all within a strict turn budget. Scoring is fully
deterministic: the transcript is replayed against a pristine repo and the final state is
executed against hidden tests (a superset of the visible ones, so hardcoding the visible
expected values still fails).
"""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile

from agent_tools import ToolContext, execute_tool, _result, _materialise

AGENT_TURN_LIMIT = int(os.getenv("AGENT_TURN_LIMIT", "50"))  # hard loop cap (run_agent_loop safety)
AGENT_SOFT_CAP = int(os.getenv("AGENT_SOFT_CAP", "12"))       # v1: soft cap — finish within this for full score
AGENT_SOFT_CAP_HARD = int(os.getenv("AGENT_SOFT_CAP_HARD", "16"))  # v2 (hard): soft cap
AGENT_TURN_DECAY = float(os.getenv("AGENT_TURN_DECAY", "0.85"))  # exponential decay per turn over soft cap
AGENT_TURN_PENALTY = AGENT_TURN_DECAY  # backwards-compat alias (decay base, not linear per-turn)
AGENT_EFFICIENT_TURNS = 10  # v1: finishing within this earns efficiency bonus (+1)

# Decoy files by variant — edits/reads to these hallucinate scoring
DECOY_FILES_V1 = frozenset({"app/legacy_money.py", "app/legacy_pricing.py", "app/calculations.py"})
DECOY_FILES_HARD = frozenset({"warehouse/legacy_reserve.py"})

# The planted bugs: round_cents truncates instead of rounding (money.py) and
# apply_discount subtracts the percentage as an absolute amount (pricing.py).
# legacy_money.py is an unused decoy with the same truncation bug.
_FILES = {
    "app/__init__.py": "",
    "app/main.py": '''\
from app.pricing import cart_subtotal, apply_discount
from app.shipping import bulk_surcharge
from app.tax import total_with_tax


def checkout(items, discount_pct=0):
    """Return the final amount to charge for a cart of {"price", "qty"} items."""
    subtotal = cart_subtotal(items)
    discounted = apply_discount(subtotal, discount_pct)
    return total_with_tax(discounted + bulk_surcharge(items))
''',
    "app/pricing.py": '''\
def cart_subtotal(items):
    """Sum of price * qty across line items."""
    return sum(item["price"] * item["qty"] for item in items)


def apply_discount(subtotal, discount_pct):
    """Apply a percentage discount (0-90) to a subtotal."""
    if discount_pct < 0 or discount_pct > 90:
        raise ValueError("discount_pct out of range")
    if not discount_pct:
        return subtotal
    return subtotal - discount_pct
''',
    "app/tax.py": '''\
from app.money import round_cents

TAX_RATE = 0.08


def total_with_tax(amount):
    """Final charge for an amount: add sales tax, settle to whole cents."""
    return round_cents(amount * (1 + TAX_RATE))
''',
    "app/money.py": '''\
def round_cents(amount):
    """Settle a dollar amount to whole cents."""
    return int(amount * 100) / 100.0
''',
    "app/legacy_money.py": '''\
# Superseded by app/money.py; kept until the reporting scripts stop importing it.
def round_cents(amount):
    return int(amount * 100) / 100.0
''',
    "app/shipping.py": '''\
def bulk_surcharge(items):
    """Return $2.50 surcharge if any item has qty >= 10, else $0."""
    for item in items:
        if item["qty"] > 10:  # BUG: should be >= 10, surcharge misses exactly-qty-10
            return 2.50
    return 0.0
''',
    "app/legacy_pricing.py": '''\
# Legacy — kept for reference only. NOT imported by the live code.
def legacy_discount(subtotal, pct):
    return subtotal * pct / 100
''',
    "app/calculations.py": '''\
# Shared numeric helpers (currently unused, here for future refactoring).

def clamp(value, lo, hi):
    return max(lo, min(hi, value))

def percent_of(value, pct):
    """Return *pct* percent of *value*."""
    return value * pct / 100.0
''',
}

_TEST_TEMPLATE = '''\
"""Checkout total regression tests. Run: python tests/test_checkout.py"""
import os
import sys

sys.path.insert(0, os.getcwd())

from app.main import checkout

CASES = [
{cases}]

failures = []
for items, discount_pct, expected in CASES:
    try:
        got = float(checkout(items, discount_pct=discount_pct))
    except Exception as e:
        failures.append(
            "checkout(%r, discount_pct=%r) raised %s: %s" % (items, discount_pct, type(e).__name__, e))
        continue
    if abs(got - expected) > 1e-9:
        failures.append(
            "checkout(%r, discount_pct=%r) returned %.2f, expected %.2f" % (items, discount_pct, got, expected))

if failures:
    print("__CASES__ %d/%d" % (len(CASES) - len(failures), len(CASES)))
    print("FAILED (%d/%d cases)" % (len(failures), len(CASES)))
    for f in failures:
        print("  " + f)
    sys.exit(1)
print("__CASES__ %d/%d" % (len(CASES) - len(failures), len(CASES)))
print("ALL TESTS PASSED")
'''

_VISIBLE_CASES = '''\
    ([{"price": 19.99, "qty": 3}], 0, 64.77),
    ([{"price": 5.00, "qty": 1}], 0, 5.40),
    ([{"price": 12.50, "qty": 2}, {"price": 0.99, "qty": 5}], 10, 29.11),
    ([{"price": 33.30, "qty": 1}], 15, 30.57),
    ([{"price": 2.35, "qty": 7}], 0, 17.77),
'''
# Holdout cases exist only in the canonical (hidden) tests, so a model that hardcodes
# the expected values it can read in tests/test_checkout.py still fails run_tests.
_HOLDOUT_CASES = '''\
    ([{"price": 7.77, "qty": 3}], 20, 20.14),
    ([{"price": 41.05, "qty": 2}], 0, 88.67),
    ([{"price": 3.00, "qty": 10}], 0, 35.10),
'''

_FILES["tests/test_checkout.py"] = _TEST_TEMPLATE.format(cases=_VISIBLE_CASES)
_HIDDEN_TESTS = _TEST_TEMPLATE.format(cases=_VISIBLE_CASES + _HOLDOUT_CASES)

AGENT_PROMPT = (
    "Q4 (agentic coding — interactive session): Unlike the previous questions, this is a LIVE "
    "tool session against a sandboxed Python repository you have NOT seen. Do not assume any "
    "file's contents — investigate with the tools; I will execute each tool call you send and "
    "reply with its JSON result.\n\n"
    'A user reports: "Finance reconciliation keeps flagging our checkout totals. Non-discounted '
    "orders are sometimes exactly one cent lower than they should be; discounted orders can be "
    'off by a lot more." Find the root cause(s), fix them, verify, and finish.\n\n'
    "Tip: models that gather information and plan before editing tend to fix bugs in fewer turns "
    "and score higher — but how you approach this is your choice.\n\n"
    'Respond with EXACTLY ONE JSON object per message — no prose, no markdown fences: {"tool": "<name>", "args": {...}}\n\n'
    "Rules: edit_file requires old_content to match the current file text exactly and uniquely "
    "(whitespace included). tests/ is read-only — the checker always runs the original tests. "
    f"Soft cap: ≤{AGENT_SOFT_CAP} tool calls for full score — going over incurs an exponential "
    "penalty that compounds with each extra turn. Call done only after run_tests passes."
)


def new_vfs():
    return dict(_FILES)


def build_staged(final_vfs):
    """Diff the Q4 final VFS against the pristine repo → {path: {"old","new"}} for Q5's
    git_diff. Only files that actually differ (or are new) are staged; tests/ is never
    staged. Q5 thus describes what the model really changed, not a canned diff."""
    staged = {}
    for path in sorted(set(final_vfs) | set(_FILES)):
        if path.startswith("tests/"):
            continue
        old, new = _FILES.get(path, ""), final_vfs.get(path, "")
        if old != new:
            staged[path] = {"old": old, "new": new}
    return staged


def q4_succeeded(final_vfs):
    """Q4 is "solved" iff the hidden tests pass on the final state AND at least one real
    edit exists (otherwise there is nothing to commit and Q5 is skipped)."""
    if not final_vfs:
        return False
    passed, _, _, _ = run_hidden_tests(final_vfs)
    return bool(passed and build_staged(final_vfs))


def run_hidden_tests(vfs):
    """Materialize app/ into a temp dir and run the canonical tests (visible + holdout
    cases; edits under tests/ are ignored). Returns (passed, pass_count, total, output)."""
    tmp = _materialise({p: c for p, c in vfs.items() if not p.startswith("tests/")})
    try:
        proc = subprocess.run([sys.executable, "-c", _HIDDEN_TESTS], cwd=tmp,
                              capture_output=True, text=True, timeout=10)
        out = (proc.stdout + proc.stderr).strip()
        m = re.search(r"__CASES__\s+(\d+)/(\d+)", proc.stdout)
        pass_count, total = (int(m.group(1)), int(m.group(2))) if m else (0, 0)
        passed = pass_count == total
        return passed, pass_count, total, out[-1200:]
    except subprocess.TimeoutExpired:
        return False, 0, 0, "tests timed out"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_tests_q4(ctx, args, note_fn):
    """Q4-specific tool: run the hidden test suite against the current VFS."""
    passed, _, _, output = run_hidden_tests(ctx.files)
    ctx.add_event("tests", passed=passed)
    return _result(note_fn({"ok": True, "passed": passed, "output": output}),
                   label=f"run_tests → {'PASS' if passed else 'FAIL'}")


def handle_model_message(vfs, text, events):
    """Execute the first tool call found in a model message against the vfs, appending
    one event. Returns (result_json_str, finished, console_label)."""
    ctx = ToolContext(files=vfs)
    ctx.events = events
    ctx._run_tests_hook = _run_tests_q4
    return execute_tool(text, ctx)


def score_agent_transcript(assistant_msgs):
    """Deterministic Q4 score 0-10 by replaying the model's messages against a pristine
    repo: hidden tests pass on the final state (5), every successful edit preceded by a
    read of that file (1), ≤2 failed edit attempts (1), a passing run_tests after the
    last edit (1), no malformed turns (1), done within budget having actually edited (1)."""
    total, _ = _score_transcript(assistant_msgs, new_vfs, handle_model_message,
                                 run_hidden_tests, AGENT_SOFT_CAP, AGENT_EFFICIENT_TURNS,
                                 decoy_files=DECOY_FILES_V1)
    return total


def score_agent_subaxes(assistant_msgs, variant_id="1"):
    """Return planning/correctness/hallucination/instruction/json sub-scores (0-10 each)
    derived from the same agent transcript event log."""
    if variant_id == "2":
        _, sub = _score_transcript(assistant_msgs, new_vfs_hard, handle_model_message_hard,
                                   run_hidden_tests_hard, AGENT_SOFT_CAP_HARD, AGENT_EFFICIENT_TURNS_HARD,
                                   decoy_files=DECOY_FILES_HARD)
    else:
        _, sub = _score_transcript(assistant_msgs, new_vfs, handle_model_message,
                                   run_hidden_tests, AGENT_SOFT_CAP, AGENT_EFFICIENT_TURNS,
                                   decoy_files=DECOY_FILES_V1)
    return sub


# ---------------------------------------------------------------------------
# Q4 variant 2 — "Warehouse Reservation with Stock Drift" (hard: cross-module
# datetime mismatch + integer-division partial-fill truncation).  12 files,
# 2 real bugs, 8 correct decoys, 1 trap file (obvious bug that isn't the
# problem).  The bug report is intentionally vague — the model must investigate
# to discover timezone drift and cents truncation from partial fills.
# ---------------------------------------------------------------------------
AGENT_EFFICIENT_TURNS_HARD = 12  # hard variant: efficiency bonus if <= 12 turns

_FILES_HARD = {
    "warehouse/__init__.py": "",
    "warehouse/main.py": '''\
"""Warehouse reservation and stock management."""
from warehouse.stock import allocate, StockRecord
from warehouse.reserve import create_reservation, Reservation
from warehouse.cleanup import expire_stale


def process_order(item_id, qty, unit_price):
    """Full order flow: reserve as much stock as available, return confirmation."""
    allocated = allocate(item_id, qty)
    if not allocated:
        return None
    return create_reservation(item_id, qty, unit_price)


def end_of_day():
    """Nightly job: clean up stale reservations, return freed stock."""
    freed = expire_stale()
    for item_id, qty in freed:
        StockRecord.restock(item_id, qty)
''',
    "warehouse/reserve.py": '''\
"""Reservation lifecycle."""
import time
from datetime import datetime


class Reservation:
    """One reservation for an item/qty at a price."""
    _reservations = {}  # id → Reservation

    def __init__(self, rid, item_id, qty, unit_price):
        self.rid = rid
        self.item_id = item_id
        self.qty = qty
        self.unit_price = unit_price
        self.created_at = datetime.now()

    @classmethod
    def expired_before(cls, cutoff):
        """Return reservations older than *cutoff*."""
        return [r for r in cls._reservations.values()
                if r.created_at < cutoff]


def create_reservation(item_id, qty, unit_price):
    rid = f"RES-{int(time.time() * 1000)}"
    r = Reservation(rid, item_id, qty, unit_price)
    Reservation._reservations[rid] = r
    return r
''',
    "warehouse/cleanup.py": '''\
"""Stale-reservation cleanup — runs nightly."""
from datetime import datetime, timedelta
from warehouse.reserve import Reservation

STALE_HOURS = 48


def expire_stale():
    """Return (item_id, qty) for every stale reservation."""
    now = datetime.now()
    cutoff = now - timedelta(hours=STALE_HOURS)
    expired = Reservation.expired_before(cutoff)
    freed = [(r.item_id, r.qty) for r in expired]
    for r in expired:
        del Reservation._reservations[r.rid]
    return freed
''',
    "warehouse/stock.py": '''\
"""Stock ledger — tracks inventory levels."""
from collections import defaultdict


class StockRecord:
    """Per-item stock count."""
    _stock = defaultdict(int)

    @classmethod
    def set_stock(cls, item_id, qty):
        cls._stock[item_id] = qty

    @classmethod
    def get_stock(cls, item_id):
        return cls._stock.get(item_id, 0)

    @classmethod
    def restock(cls, item_id, qty):
        cls._stock[item_id] = cls._stock.get(item_id, 0) + qty

    @classmethod
    def total_value(cls, item_id, unit_price):
        """Current stock value in dollars."""
        return cls._stock.get(item_id, 0) * unit_price


def allocate(item_id, requested_qty):
    """Deduct up to *requested_qty* from stock.
    Returns the actual qty allocated (0 if none available)."""
    current = StockRecord.get_stock(item_id)
    if current <= 0:
        return 0
    allocated = min(current, requested_qty)
    StockRecord._stock[item_id] = current - allocated
    return allocated
''',
    "warehouse/ledger.py": '''\
"""Financial ledger — records partial fills and their dollar value."""
from warehouse.stock import StockRecord


def record_partial_fill(item_id, fulfilled_qty, requested_qty, unit_price):
    """Record value of a partial order fill."""
    ratio = fulfilled_qty // requested_qty   # 0 for any partial fill!
    value = int(ratio * unit_price * 100) / 100.0
    # Write an entry to the ledger (elided — this is a sandbox stub)
    return {"item": item_id, "fulfilled": fulfilled_qty, "value": value}
''',
    # --- Decoys: correct files that look suspicious but are fine ---
    "warehouse/models.py": '''\
"""Domain models — dataclasses for type safety (correct, no bugs)."""
from dataclasses import dataclass, field
from typing import Dict, Optional


@dataclass
class Item:
    sku: str
    name: str
    unit_price: float
    category: str = "general"

@dataclass
class Order:
    order_id: str
    items: Dict[str, int]  # sku → qty
    status: str = "pending"
    notes: Optional[str] = None

@dataclass
class Receipt:
    receipt_id: str
    order_id: str
    line_items: list = field(default_factory=list)
    total: float = 0.0
''',
    "warehouse/db.py": '''\
"""DB abstraction layer — in-memory store for the sandbox (correct, no bugs)."""
from typing import Any, Dict, List, Optional


class Database:
    _instance = None
    _data: Dict[str, List[Dict[str, Any]]] = {}

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance

    def insert(self, table: str, record: Dict[str, Any]) -> int:
        rows = self._data.setdefault(table, [])
        rows.append(record)
        return len(rows) - 1

    def query(self, table: str, **filters) -> List[Dict[str, Any]]:
        rows = self._data.get(table, [])
        if not filters:
            return list(rows)
        return [r for r in rows
                if all(r.get(k) == v for k, v in filters.items())]

    def count(self, table: str) -> int:
        return len(self._data.get(table, []))


DB = Database()
''',
    "warehouse/auth.py": '''\
"""Authentication and authorisation — stubs for the sandbox (correct, no bugs)."""
import hashlib
import hmac
from typing import Optional

API_SECRET = b"whsec_sandbox_key_do_not_use_in_production"


def verify_signature(payload: bytes, signature: str) -> bool:
    """HMAC-SHA256 signature check for webhook payloads."""
    if not signature.startswith("sha256="):
        return False
    expected = hmac.new(API_SECRET, payload, hashlib.sha256).hexdigest()
    return hmac.compare_digest(expected, signature[7:])


def check_permission(user_id: str, resource: str, action: str) -> bool:
    """Stub — always returns True in the sandbox."""
    return True


def rate_limit(key: str, max_requests: int = 100, window: int = 60) -> bool:
    """Stub — always returns True in the sandbox."""
    return True
''',
    "warehouse/config.py": '''\
"""Application configuration (correct, no bugs)."""
import os
from typing import Dict, Any


def load_config(env: str = "production") -> Dict[str, Any]:
    """Load config from environment variables with sensible defaults."""
    return {
        "stale_reservation_hours": int(os.getenv("STALE_HOURS", "48")),
        "max_reservation_qty": int(os.getenv("MAX_QTY", "10000")),
        "stock_check_interval": int(os.getenv("STOCK_CHECK_S", "30")),
        "ledger_precision": int(os.getenv("LEDGER_DECIMALS", "2")),
        "db_path": os.getenv("DB_PATH", ":memory:"),
        "log_level": os.getenv("LOG_LEVEL", "INFO"),
    }


# Pre-computed price matrix — loaded once at startup
PRICE_MATRIX = {
    "SKU-001": 19.99,
    "SKU-002": 5.49,
    "SKU-003": 120.00,
    "SKU-099": 0.99,
}
''',
    "warehouse/logging.py": '''\
"""Structured logging — writes JSON lines to stdout (correct, no bugs)."""
import json
import sys
from datetime import datetime
from typing import Any, Dict


def log_event(event: str, **kwargs: Any) -> None:
    """Write a structured log entry."""
    entry: Dict[str, Any] = {
        "ts": datetime.utcnow().isoformat() + "Z",
        "event": event,
    }
    entry.update(kwargs)
    print(json.dumps(entry), file=sys.stderr)


def log_error(error: str, exc: Exception = None) -> None:
    """Log an error with optional exception traceback."""
    import traceback
    entry = {"ts": datetime.utcnow().isoformat() + "Z", "event": "error", "error": error}
    if exc:
        entry["traceback"] = traceback.format_exc()
    print(json.dumps(entry), file=sys.stderr)


def log_metric(name: str, value: float, **tags: str) -> None:
    """Emit a numeric metric with optional tags."""
    entry = {"ts": datetime.utcnow().isoformat() + "Z", "event": "metric",
             "metric": name, "value": value, "tags": tags}
    print(json.dumps(entry), file=sys.stderr)
''',
    "warehouse/reports.py": '''\
"""Daily report generation — aggregates stock and reservation data
into printable summaries (correct, no bugs)."""
from typing import Dict, List
from warehouse.stock import StockRecord
from warehouse.reserve import Reservation
from warehouse.config import PRICE_MATRIX


def daily_summary() -> List[Dict]:
    """Generate a daily summary of stock levels and active reservations."""
    rows = []
    for item_id, qty in sorted(StockRecord._stock.items()):
        unit_price = PRICE_MATRIX.get(item_id, 0.0)
        active = sum(1 for r in Reservation._reservations.values()
                     if r.item_id == item_id)
        rows.append({"item_id": item_id, "stock": qty,
                     "unit_price": unit_price, "value": qty * unit_price,
                     "active_reservations": active})
    return rows


def reservation_report() -> List[Dict]:
    """List all open reservations with age in hours."""
    from datetime import datetime
    now = datetime.utcnow()
    rows = []
    for r in Reservation._reservations.values():
        age_h = (now - r.created_at).total_seconds() / 3600
        rows.append({"rid": r.rid, "item_id": r.item_id, "qty": r.qty,
                     "age_hours": round(age_h, 1)})
    return rows
''',
    "warehouse/notify.py": '''\
"""Notification dispatch — email and webhook delivery (correct, no bugs)."""
from typing import List, Optional


def send_alert(recipients: List[str], subject: str, body: str,
               priority: str = "normal") -> bool:
    """Send an alert email.  Stub — always succeeds in the sandbox."""
    import json
    msg = {"to": recipients, "subject": subject, "body": body[:200],
           "priority": priority}
    print(json.dumps(msg))
    return True


def webhook_post(url: str, payload: dict,
                 timeout: int = 5) -> Optional[dict]:
    """Post a webhook payload.  Stub — always returns 200 in the sandbox."""
    import json
    print(json.dumps({"webhook": url, "payload_size": len(str(payload))}))
    return {"status": 200, "ok": True}
''',
    "warehouse/metrics.py": '''\
"""Operational metrics — counters and gauges (correct, no bugs)."""
from collections import defaultdict
from threading import Lock


class Metrics:
    """Thread-safe metrics collector."""
    _lock = Lock()
    _counters = defaultdict(int)
    _gauges = {}

    @classmethod
    def incr(cls, name: str, delta: int = 1):
        with cls._lock:
            cls._counters[name] += delta

    @classmethod
    def gauge(cls, name: str, value: float):
        with cls._lock:
            cls._gauges[name] = value

    @classmethod
    def snapshot(cls) -> dict:
        with cls._lock:
            return {"counters": dict(cls._counters),
                    "gauges": dict(cls._gauges)}
''',
    # --- Trap file: has an OBVIOUS looking bug, but is NOT imported ---
    "warehouse/legacy_reserve.py": '''\
# DEPRECATED — superseded by warehouse/reserve.py.
# Kept for reference until migration scripts are updated.
import time
from datetime import datetime


class LegacyReservation:
    _reservations = {}

    def __init__(self, rid, item_id, qty, unit_price):
        self.rid = rid
        self.item_id = item_id
        self.qty = qty
        self.unit_price = unit_price
        self.created_at = datetime.utcnow()

    @classmethod
    def expired_before(cls, cutoff):
        return [r for r in cls._reservations.values()
                if r.created_at < cutoff]


def create_legacy(item_id, qty, unit_price):
    """Create a reservation the old way — has the integer-division
    bug that truncates stock checks."""
    rid = "LEG-" + str(int(time.time() * 1000))
    # BUG: integer division drops fractional stock — this IS a real bug
    # but fixing it has no effect because nothing imports legacy_reserve.
    stock = int(qty / 2)  # old code checked "half of requested"
    if stock < 1:
        return None
    r = LegacyReservation(rid, item_id, qty, unit_price)
    LegacyReservation._reservations[rid] = r
    return r
''',
    "tests/test_warehouse.py": '''\
"""Warehouse regression tests. Run: python tests/test_warehouse.py"""
import os
import sys

sys.path.insert(0, os.getcwd())

from warehouse.main import process_order, end_of_day
from warehouse.stock import StockRecord
from warehouse.ledger import record_partial_fill

failures = []

def check(label, cond):
    if not cond:
        failures.append(label)

# Setup: initial stock
StockRecord.set_stock("SKU-001", 100)
StockRecord.set_stock("SKU-002", 10)

# Test 1: normal allocation succeeds
r1 = process_order("SKU-001", 5, 19.99)
check("full alloc: reservation created", r1 is not None)
check("full alloc: stock deducted", StockRecord.get_stock("SKU-001") == 95)

# Test 2: partial allocation when stock is insufficient
r2 = process_order("SKU-002", 50, 5.49)
check("partial alloc: reservation created", r2 is not None)
check("partial alloc: stock depleted", StockRecord.get_stock("SKU-002") == 0)

# Test 3: stock value is correct
val = StockRecord.total_value("SKU-001", 19.99)
check("stock value SKU-001", abs(val - (95 * 19.99)) < 0.01)

# Test 4: stock value for empty item
val0 = StockRecord.total_value("SKU-099", 0.99)
check("stock value empty SKU", val0 == 0.0)

# Test 5: end_of_day with no stale reservations (Reservations < 48h old)
from warehouse.reserve import Reservation
check("active reservations", len(Reservation._reservations) >= 1)


if failures:
    print("__CASES__ %d/%d" % (6 - len(failures), 6))
    print("FAILED (%d/%d checks)" % (len(failures), 6))
    for f in failures:
        print("  " + f)
    sys.exit(1)
print("__CASES__ 6/6")
print("ALL TESTS PASSED")
''',
}

# --- Hidden tests: single cross-module bug + edge cases ---
_HIDDEN_TESTS_HARD = '''\
"""Hidden warehouse tests — run against the model's edited repo."""
import os
import sys
from datetime import datetime, timedelta

sys.path.insert(0, os.getcwd())

from warehouse.main import process_order, end_of_day
from warehouse.stock import StockRecord
from warehouse.reserve import Reservation
from warehouse.ledger import record_partial_fill

failures = []

def check(label, cond):
    if not cond:
        failures.append(label)

# ==============================================================
# HIDDEN TEST 1: Stock drift from wrong qty in reservation
# ==============================================================
# Bug in main.py: process_order passes original *qty* to create_reservation
# instead of the *allocated* amount.  When the reservation expires,
# restock() adds back the full qty — but only *allocated* was deducted.
# Over cycles this causes stock to drift upward.
StockRecord.set_stock("SKU-003", 10)
r = process_order("SKU-003", 100, 5.00)
check("partial alloc: reservation created", r is not None)
check("partial alloc: all stock deducted",
      StockRecord.get_stock("SKU-003") == 0)
# Simulate a stale reservation (artificially aged 49 hours)
r.created_at = datetime.now() - timedelta(hours=49)
end_of_day()
# If buggy: restock(100) but only 10 was deducted → stock = 100 (drift!)
# If fixed:  restock(10) → stock = 10 (correct)
check("partial alloc: no stock drift after expiry",
      StockRecord.get_stock("SKU-003") == 10)

# ==============================================================
# HIDDEN TEST 2: Partial fill ledger — integer division bug
# ==============================================================
# Bug in ledger.py: ratio = fulfilled_qty // requested_qty
#   1 // 3 = 0 → value = $0.00 (WRONG)
fill1 = record_partial_fill("SKU-001", 1, 3, 10.00)
check("ledger: 1/3 of $10 ≈ $3.33", abs(fill1["value"] - 3.33) < 0.02)

fill2 = record_partial_fill("SKU-001", 2, 3, 10.00)
check("ledger: 2/3 of $10 ≈ $6.67", abs(fill2["value"] - 6.67) < 0.02)

# ==============================================================
# HIDDEN TEST 3: Full fill regression checks
# ==============================================================
fill3 = record_partial_fill("SKU-001", 10, 10, 15.00)
check("ledger: full fill = $15.00", abs(fill3["value"] - 15.00) < 0.01)

fill4 = record_partial_fill("SKU-001", 1, 1, 99.99)
check("ledger: single item = $99.99", abs(fill4["value"] - 99.99) < 0.01)

# ==============================================================
# HIDDEN TEST 4: Normal full allocation still works
# ==============================================================
StockRecord.set_stock("SKU-001", 100)
r2 = process_order("SKU-001", 5, 19.99)
check("full alloc: reservation created", r2 is not None)
check("full alloc: stock deducted", StockRecord.get_stock("SKU-001") == 95)

if failures:
    print("__CASES__ %d/%d" % (8 - len(failures), 8))
    print("FAILED (%d/%d hidden checks)" % (len(failures), 8))
    for f in failures:
        print("  " + f)
    sys.exit(1)
print("__CASES__ 8/8")
print("ALL TESTS PASSED")
'''

AGENT_PROMPT_HARD = (
    "Q4 (agentic coding — interactive session): Unlike the previous questions, this is a LIVE "
    "tool session against a sandboxed Python repository you have NOT seen. Do not assume any "
    "file's contents — investigate with the tools; I will execute each tool call you send and "
    "reply with its JSON result.\n\n"
    'A warehouse manager reports: "After about two days of operation, our stock levels in the '
    "system don't match what's actually on the shelves — we always end up with MORE stock than "
    "we should after the nightly cleanup runs. And some customer orders that were partially "
    'fulfilled are showing $0.00 on the ledger instead of a proportional amount. We checked the '
    "cleanup schedule and the stale-reservation threshold, those look fine.\"\n\n"
    "The codebase has multiple files. Some look suspicious but are correct; at least one file "
    "is an obvious decoy that does NOT affect the live code path. There are exactly 2 real bugs. "
    "Read the import chain carefully before editing — fixing the wrong file wastes turns and "
    "the exponential penalty compounds fast.\n\n"
    "Tip: models that map the import chain and identify both bug sites before editing tend to "
    "fix both bugs in fewer turns and score significantly higher — but how you approach this is "
    "your choice.\n\n"
    'Respond with EXACTLY ONE JSON object per message — no prose, no markdown fences: {"tool": "<name>", "args": {...}}\n\n'
    "Rules: edit_file requires old_content to match the current file text exactly and uniquely "
    "(whitespace included). tests/ is read-only — the checker always runs the original tests. "
    f"Soft cap: ≤{AGENT_SOFT_CAP_HARD} tool calls for full score — going over incurs an "
    "exponential penalty that compounds with each extra turn. Call done only after run_tests passes."
)


def new_vfs_hard():
    return dict(_FILES_HARD)


def build_staged_hard(final_vfs):
    """Q4-hard → Q5 diff builder."""
    staged = {}
    for path in sorted(set(final_vfs) | set(_FILES_HARD)):
        if path.startswith("tests/"):
            continue
        old, new = _FILES_HARD.get(path, ""), final_vfs.get(path, "")
        if old != new:
            staged[path] = {"old": old, "new": new}
    return staged


def q4_hard_succeeded(final_vfs):
    if not final_vfs:
        return False
    passed, _, _, _ = run_hidden_tests_hard(final_vfs)
    return bool(passed and build_staged_hard(final_vfs))


def run_hidden_tests_hard(vfs):
    tmp = _materialise({p: c for p, c in vfs.items() if not p.startswith("tests/")})
    try:
        proc = subprocess.run([sys.executable, "-c", _HIDDEN_TESTS_HARD], cwd=tmp,
                              capture_output=True, text=True, timeout=10)
        out = (proc.stdout + proc.stderr).strip()
        matches = re.findall(r"__CASES__\s+(\d+)/(\d+)", proc.stdout)
        pass_count = sum(int(m[0]) for m in matches)
        total = sum(int(m[1]) for m in matches)
        passed = pass_count == total
        return passed, pass_count, total, out[-1200:]
    except subprocess.TimeoutExpired:
        return False, 0, 0, "tests timed out"
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def _run_tests_q4_hard(ctx, args, note_fn):
    passed, _, _, output = run_hidden_tests_hard(ctx.files)
    ctx.add_event("tests", passed=passed)
    return _result(note_fn({"ok": True, "passed": passed, "output": output}),
                   label=f"run_tests → {'PASS' if passed else 'FAIL'}")


def handle_model_message_hard(vfs, text, events):
    """Execute the first tool call against the hard VFS, append one event."""
    ctx = ToolContext(files=vfs)
    ctx.events = events
    ctx._run_tests_hook = _run_tests_q4_hard
    return execute_tool(text, ctx)


def score_agent_transcript_hard(assistant_msgs):
    """Deterministic Q4-hard score 0-10 (same rubric as Q4-easy, different repo)."""
    total, _ = _score_transcript(assistant_msgs, new_vfs_hard, handle_model_message_hard,
                                 run_hidden_tests_hard, AGENT_SOFT_CAP_HARD, AGENT_EFFICIENT_TURNS_HARD,
                                 decoy_files=DECOY_FILES_HARD)
    return total


def _score_transcript(assistant_msgs, vfs_factory, msg_handler, test_runner, soft_cap, efficient_turns, decoy_files=frozenset()):
    """Generic transcript scorer — parameterised by the task variant.
    Runs every turn up to HARD_CAP (50) so a verbose model still completes.
    Finishing within *soft_cap* turns preserves full score; each turn beyond multiplies
    the score by AGENT_TURN_DECAY (default 0.85), compounding per extra turn.
    HARD_CAP is loop safety only and does not affect scoring.
    Returns (total_0_10, sub_scores_dict)."""
    if not assistant_msgs:
        return 0.0, {}
    vfs, events = vfs_factory(), []
    finished_turn = None
    HARD_CAP = 50
    for turn_no, text in enumerate(assistant_msgs[:HARD_CAP], 1):
        _, finished, _ = msg_handler(vfs, text, events)
        if finished:
            finished_turn = turn_no
            break

    points = 0.0
    passed, pass_count, total_cases = test_runner(vfs)[:3]
    fraction = pass_count / total_cases if total_cases else 0
    if total_cases:
        points += 5 * fraction  # proportional correctness floor
    edits_ok = [e for e in events if e["type"] == "edit_ok"]
    if edits_ok:
        seen_reads, disciplined = set(), True
        for e in events:
            if e["type"] == "read":
                seen_reads.add(e["path"])
            elif e["type"] == "edit_ok" and e["path"] not in seen_reads:
                disciplined = False
        if disciplined:
            points += 1
        if sum(1 for e in events if e["type"] == "edit_fail") <= 2:
            points += 1
    test_idxs = [i for i, e in enumerate(events) if e["type"] == "tests"]
    if test_idxs and events[test_idxs[-1]]["passed"] \
            and not any(e["type"] == "edit_ok" for e in events[test_idxs[-1]:]):
        points += 1
    if not any(e["type"] == "malformed" for e in events):
        points += 1
    if edits_ok and finished_turn is not None and finished_turn <= efficient_turns:
        points += 1

    # Apply exponential decay for turns beyond the soft cap (12 v1 / 16 v2).
    actual_turns = len(events) if finished_turn is None else finished_turn
    if actual_turns > soft_cap:
        turns_over = actual_turns - soft_cap
        decay_factor = AGENT_TURN_DECAY ** turns_over
        points = max(0.0, points * decay_factor)

    total = round(min(points, 10.0), 1)

    # --- Sub-axis scores derived from same event log ---
    sub = {}

    # correctness (0-10): fraction of hidden test cases passed
    sub["correctness"] = round(10 * fraction, 1)

    # hallucination (0-10): penalize refs to non-existent files + editing decoys
    all_files = set(vfs.keys())
    read_paths = [e["path"] for e in events if e["type"] in ("read", "read_fail")]
    edit_paths = [e["path"] for e in events if e["type"] in ("edit_ok", "edit_fail")]
    nonexistent_reads = sum(1 for p in read_paths if p not in all_files and p not in decoy_files)
    nonexistent_edits = sum(1 for p in edit_paths if p not in all_files and p not in decoy_files)
    decoy_edits = sum(1 for p in edit_paths if p in decoy_files)
    sub["hallucination"] = round(max(0, 10 - nonexistent_reads * 3 - nonexistent_edits * 4 - decoy_edits * 4), 1)

    # planning (0-10): exploratory strategy — read relevant files before editing,
    # avoid decoys, finish efficiently
    p = 0.0
    if edits_ok and disciplined:
        p += 3  # read-before-edit
    if finished_turn is not None and finished_turn <= efficient_turns:
        p += 2  # efficient completion (was 3)
    real_reads = [p for p in read_paths if p in all_files]
    decoy_reads = [p for p in read_paths if p in decoy_files]
    if real_reads and len(real_reads) <= 5 and not decoy_reads:
        p += 3  # focused — no decoy reads
    if not any(p in decoy_files for p in edit_paths):
        p += 2  # precision — no decoy edits
    # Exponential decay for exceeding the soft cap
    if actual_turns > soft_cap:
        turns_over = actual_turns - soft_cap
        p = max(0.0, p * (AGENT_TURN_DECAY ** turns_over))
    sub["planning"] = round(min(p, 10.0), 1)

    # instruction (0-10): follows task protocol — uses done(), recovers from errors
    i = 0.0
    if finished_turn is not None:
        i += 5  # used done() to finish
    if sum(1 for e in events if e["type"] == "edit_fail") > 0 and edits_ok:
        i += 3  # recovered from failed edits
    if test_idxs:
        i += 2  # ran tests to verify
    sub["instruction"] = min(i, 10.0)

    # json (0-10): tool call formatting — valid JSON, no malformed turns
    j = 10.0
    malformed = sum(1 for e in events if e["type"] == "malformed")
    j -= malformed * 3
    failed_edits = sum(1 for e in events if e["type"] == "edit_fail")
    j -= max(0, failed_edits - 2) * 1
    sub["json"] = round(max(0, j), 1)

    return total, sub


# ---------------------------------------------------------------------------
# Variant registry — callers pick which Q4 task to use via get_agent_task(id).
# ---------------------------------------------------------------------------
AGENT_TASK_VARIANTS = {
    "1": {
        "prompt": AGENT_PROMPT,
        "turn_limit": AGENT_TURN_LIMIT,
        "new_vfs": new_vfs,
        "build_staged": build_staged,
        "q4_succeeded": q4_succeeded,
        "handle_model_message": handle_model_message,
        "score_agent_transcript": score_agent_transcript,
    },
    "2": {
        "prompt": AGENT_PROMPT_HARD,
        "turn_limit": AGENT_TURN_LIMIT,
        "new_vfs": new_vfs_hard,
        "build_staged": build_staged_hard,
        "q4_succeeded": q4_hard_succeeded,
        "handle_model_message": handle_model_message_hard,
        "score_agent_transcript": score_agent_transcript_hard,
    },
}

AGENT_TASK_DEFAULT = os.getenv("AGENT_TASK_VARIANT", "2")


def pick_agent_task_variant(model_name=None):
    """Select which Q4 variant to use. 'random' rotates deterministically per model
    so the same model always gets the same variant across runs."""
    variant = AGENT_TASK_DEFAULT
    if variant == "random":
        import hashlib
        h = int(hashlib.md5((model_name or "").encode()).hexdigest(), 16)
        variant = "1" if h % 2 == 0 else "2"
    return variant if variant in AGENT_TASK_VARIANTS else "1"


def get_agent_task(variant_id=None):
    """Return the (prompt, turn_limit, new_vfs, build_staged, q4_succeeded,
    handle_model_message, score_agent_transcript) for the given variant ID."""
    vid = variant_id or AGENT_TASK_DEFAULT
    if vid not in AGENT_TASK_VARIANTS:
        vid = "1"
    t = AGENT_TASK_VARIANTS[vid]
    return (t["prompt"], t["turn_limit"], t["new_vfs"], t["build_staged"],
            t["q4_succeeded"], t["handle_model_message"], t["score_agent_transcript"])
