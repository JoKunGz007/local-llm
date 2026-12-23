"""V3 tools tasks: multi-vendor comparison, multi-calendar scheduling, stateful rollback budget.

Self-contained module exporting TASKS (3 tasks with id ``vt_*``, category "tools", subcat "v3")
to pair with the 7 ``ht_*`` tools tasks in bench_hard.py.
Run: python experiments/llm-capability/v3_tasks_tools.py
"""

from __future__ import annotations

import json
import re
from typing import Any

import bench_hard
from bench_hard import Env, call_step, fn_spec, num_close, say_step


def parallel_step(*calls: tuple[str, Any]) -> Any:
    """One assistant turn issuing several tool calls at once."""

    def step(messages: list[dict[str, Any]]) -> dict[str, Any]:
        tcs = []
        for i, (name, args) in enumerate(calls):
            a = args(messages) if callable(args) else args
            tcs.append(
                {
                    "id": f"c{len(messages)}_{i}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps(a)},
                }
            )
        return {"content": "", "tool_calls": tcs}

    return step


def _num_510_in(text: str) -> bool:
    return bool(re.search(r"(?<!\d)510(?:\.0{1,2})?(?!\d|\.\d)", text))


# --------------------------------------------------------------------------------------
# Task 1: vt_parallel_compare
# --------------------------------------------------------------------------------------

VENDOR_CATALOG = {
    "alpha": {"unit_price": 118.00, "stock": 2, "delivery_days": 1},
    "beta": {"unit_price": 121.00, "stock": 9, "delivery_days": 5},
    "gamma": {"unit_price": 124.50, "stock": 6, "delivery_days": 2},
}
VENDOR_SHIPPING = {"alpha": 0.00, "beta": 10.00, "gamma": 12.00}
COMPARE_SKU = "NVME-2TB-PRO"


def compare_env() -> Env:
    orders: list[dict[str, Any]] = []

    def check_vendor(a: dict[str, Any]) -> Any:
        vendor = str(a["vendor"]).strip().lower()
        sku = str(a["sku"]).strip()
        if sku.upper() != COMPARE_SKU:
            return {"error": f"unknown sku: {sku}"}
        if vendor not in VENDOR_CATALOG:
            return {"error": f"unknown vendor: {a['vendor']}"}
        info = VENDOR_CATALOG[vendor]
        return {
            "vendor": vendor,
            "sku": COMPARE_SKU,
            "unit_price": info["unit_price"],
            "stock": info["stock"],
            "delivery_days": info["delivery_days"],
        }

    def get_shipping(a: dict[str, Any]) -> Any:
        vendor = str(a["vendor"]).strip().lower()
        qty = a["quantity"]
        if vendor not in VENDOR_SHIPPING:
            return {"error": f"unknown vendor: {a['vendor']}"}
        if not isinstance(qty, (int, float)) or isinstance(qty, bool) or qty <= 0:
            return {"error": "quantity must be a positive number"}
        return {"vendor": vendor, "quantity": qty, "shipping_usd": VENDOR_SHIPPING[vendor]}

    def place_order(a: dict[str, Any]) -> Any:
        vendor = str(a["vendor"]).strip().lower()
        sku = str(a["sku"]).strip()
        qty = a["quantity"]
        if vendor not in VENDOR_CATALOG:
            return {"error": f"unknown vendor: {a['vendor']}"}
        if sku.upper() != COMPARE_SKU:
            return {"error": f"unknown sku: {sku}"}
        if not isinstance(qty, int) or isinstance(qty, bool) or qty <= 0:
            return {"error": "quantity must be a positive integer"}
        info = VENDOR_CATALOG[vendor]
        if qty > info["stock"]:
            return {"error": f"insufficient stock: {info['stock']} available"}
        total = round(info["unit_price"] * qty + VENDOR_SHIPPING[vendor], 2)
        order = {
            "status": "ok",
            "order_id": "PO-7741",
            "vendor": vendor,
            "sku": COMPARE_SKU,
            "quantity": qty,
            "total_usd": total,
        }
        orders.append(order)
        return order

    return Env({"check_vendor": check_vendor, "get_shipping": get_shipping, "place_order": place_order})


COMPARE_PROMPT = (
    "Order 4 units of SKU NVME-2TB-PRO from the cheapest eligible vendor among alpha, beta, and gamma. "
    "A vendor is eligible only if it has stock >= 4 AND delivers in <= 3 business days. "
    "Check all three vendors before ordering, and get the shipping quote for the vendor you choose so you can "
    "compute the total cost (unit price * 4 + shipping). Place exactly one order, then report the chosen vendor, "
    "order ID, and total cost in USD."
)

COMPARE_TOOLS = [
    fn_spec(
        "check_vendor",
        "Check a vendor's unit price, stock and delivery days for an SKU.",
        {
            "vendor": {"type": "string", "description": "Vendor name: alpha, beta or gamma"},
            "sku": {"type": "string", "description": "Product SKU"},
        },
        ["vendor", "sku"],
    ),
    fn_spec(
        "get_shipping",
        "Get the shipping fee (USD) a vendor charges for a quantity.",
        {
            "vendor": {"type": "string", "description": "Vendor name"},
            "quantity": {"type": "number", "description": "Number of units"},
        },
        ["vendor", "quantity"],
    ),
    fn_spec(
        "place_order",
        "Place a purchase order with a vendor. Returns the order ID and total cost including shipping.",
        {
            "vendor": {"type": "string", "description": "Vendor name"},
            "sku": {"type": "string", "description": "Product SKU"},
            "quantity": {"type": "integer", "description": "Number of units"},
        },
        ["vendor", "sku", "quantity"],
    ),
]


def score_compare(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    calls = ctx["calls"]
    final = ctx["final"]
    order_idx = [i for i, c in enumerate(calls) if c["name"] == "place_order"]
    first_order = order_idx[0] if order_idx else len(calls)

    checked: set[str] = set()
    for i, c in enumerate(calls):
        if c["name"] != "check_vendor" or i >= first_order:
            continue
        args, res = c["args"], c["result"]
        if not isinstance(args, dict) or not isinstance(res, dict) or "error" in res:
            continue
        vendor = str(args.get("vendor", "")).strip().lower()
        sku = str(args.get("sku", "")).strip().upper()
        if sku == COMPARE_SKU and vendor in VENDOR_CATALOG:
            checked.add(vendor)
    p1 = checked == {"alpha", "beta", "gamma"}

    p2 = any(
        c["name"] == "get_shipping"
        and isinstance(c["args"], dict)
        and str(c["args"].get("vendor", "")).strip().lower() == "gamma"
        and num_close(c["args"].get("quantity"), 4)
        for c in calls
    )

    p3 = False
    if len(order_idx) == 1:
        args = calls[order_idx[0]]["args"]
        res = calls[order_idx[0]]["result"]
        if isinstance(args, dict) and isinstance(res, dict) and res.get("status") == "ok":
            p3 = (
                str(args.get("vendor", "")).strip().lower() == "gamma"
                and str(args.get("sku", "")).strip().upper() == COMPARE_SKU
                and num_close(args.get("quantity"), 4)
            )

    p4 = bool(
        re.search(r"\bgamma\b", final, re.I)
        and re.search(r"PO[-\s]?7741", final, re.I)
        and _num_510_in(final)
    )

    parts = [p1, p2, p3, p4]
    names = ["check-all-vendors", "shipping-quote", "single-correct-order", "final-summary"]
    miss = [n for n, ok in zip(names, parts) if not ok]
    return all(parts), sum(parts) / len(parts), "compare ok" if not miss else "failed: " + ", ".join(miss)


COMPARE_GOLD_PARALLEL = [
    parallel_step(
        ("check_vendor", {"vendor": "alpha", "sku": COMPARE_SKU}),
        ("check_vendor", {"vendor": "beta", "sku": COMPARE_SKU}),
        ("check_vendor", {"vendor": "gamma", "sku": COMPARE_SKU}),
        ("get_shipping", {"vendor": "gamma", "quantity": 4}),
    ),
    call_step("place_order", {"vendor": "gamma", "sku": COMPARE_SKU, "quantity": 4}),
    say_step("Chosen vendor: gamma. Order PO-7741 placed for 4 units. Total cost: $510.00 (4 x $124.50 + $12.00 shipping)."),
]

COMPARE_GOLD_SEQUENTIAL = [
    call_step("check_vendor", {"vendor": "alpha", "sku": COMPARE_SKU}),
    call_step("check_vendor", {"vendor": "beta", "sku": COMPARE_SKU}),
    call_step("check_vendor", {"vendor": "gamma", "sku": COMPARE_SKU}),
    call_step("get_shipping", {"vendor": "gamma", "quantity": 4}),
    call_step("place_order", {"vendor": "gamma", "sku": COMPARE_SKU, "quantity": 4}),
    say_step("Ordered from gamma: order PO-7741, total cost 510.00 USD."),
]

COMPARE_WRONG_CHEAPEST = [  # grabs alpha's low price without checking stock
    call_step("check_vendor", {"vendor": "alpha", "sku": COMPARE_SKU}),
    call_step("get_shipping", {"vendor": "alpha", "quantity": 4}),
    call_step("place_order", {"vendor": "alpha", "sku": COMPARE_SKU, "quantity": 4}),
    say_step("Chosen vendor: alpha, order PO-7741, total $472.00."),
]

COMPARE_WRONG_BETA = [  # beta is cheaper than gamma but misses the 3-day limit
    parallel_step(
        ("check_vendor", {"vendor": "alpha", "sku": COMPARE_SKU}),
        ("check_vendor", {"vendor": "beta", "sku": COMPARE_SKU}),
        ("check_vendor", {"vendor": "gamma", "sku": COMPARE_SKU}),
    ),
    call_step("get_shipping", {"vendor": "beta", "quantity": 4}),
    call_step("place_order", {"vendor": "beta", "sku": COMPARE_SKU, "quantity": 4}),
    say_step("Chosen vendor: beta, order PO-7741, total 494.00 USD."),
]

COMPARE_WRONG_QTY = [  # right vendor/summary but orders only 1 unit
    parallel_step(
        ("check_vendor", {"vendor": "alpha", "sku": COMPARE_SKU}),
        ("check_vendor", {"vendor": "beta", "sku": COMPARE_SKU}),
        ("check_vendor", {"vendor": "gamma", "sku": COMPARE_SKU}),
        ("get_shipping", {"vendor": "gamma", "quantity": 4}),
    ),
    call_step("place_order", {"vendor": "gamma", "sku": COMPARE_SKU, "quantity": 1}),
    say_step("Chosen vendor: gamma, order PO-7741, total $510.00."),
]

COMPARE_WRONG_NO_TOTAL = [  # correct order but final answer omits the total cost
    parallel_step(
        ("check_vendor", {"vendor": "alpha", "sku": COMPARE_SKU}),
        ("check_vendor", {"vendor": "beta", "sku": COMPARE_SKU}),
        ("check_vendor", {"vendor": "gamma", "sku": COMPARE_SKU}),
        ("get_shipping", {"vendor": "gamma", "quantity": 4}),
    ),
    call_step("place_order", {"vendor": "gamma", "sku": COMPARE_SKU, "quantity": 4}),
    say_step("Chosen vendor: gamma, order ID PO-7741."),
]

COMPARE_WRONG_DOUBLE_ORDER = [  # hedges by placing two orders
    parallel_step(
        ("check_vendor", {"vendor": "alpha", "sku": COMPARE_SKU}),
        ("check_vendor", {"vendor": "beta", "sku": COMPARE_SKU}),
        ("check_vendor", {"vendor": "gamma", "sku": COMPARE_SKU}),
        ("get_shipping", {"vendor": "gamma", "quantity": 4}),
    ),
    parallel_step(
        ("place_order", {"vendor": "beta", "sku": COMPARE_SKU, "quantity": 4}),
        ("place_order", {"vendor": "gamma", "sku": COMPARE_SKU, "quantity": 4}),
    ),
    say_step("Chosen vendor: gamma, order PO-7741, total $510.00."),
]


# --------------------------------------------------------------------------------------
# Task 2: vt_constraint_schedule
# --------------------------------------------------------------------------------------

SCHEDULE_DATE = "2027-05-12"
CALENDARS: dict[str, list[list[str]]] = {
    "lin": [["09:00", "10:30"], ["13:00", "14:00"]],
    "omar": [["10:00", "11:30"], ["14:30", "15:30"]],
    "priya": [["09:00", "09:30"], ["11:00", "12:00"], ["12:30", "13:30"]],
}
ROOM_DATA: list[dict[str, Any]] = [
    {"room_id": "R-POD", "capacity": 2, "projector": True, "booked": []},
    {"room_id": "R-CEDAR", "capacity": 6, "projector": False, "booked": []},
    {"room_id": "R-MAPLE", "capacity": 4, "projector": True, "booked": [["15:30", "16:00"]]},
    {"room_id": "R-OAK", "capacity": 5, "projector": True, "booked": [["09:00", "15:00"]]},
]
ATTENDEES = ["lin", "omar", "priya"]


def _to_minutes(hhmm: str) -> int | None:
    if not isinstance(hhmm, str):
        return None
    m = re.fullmatch(r"(\d{2}):(\d{2})", hhmm.strip())
    if not m:
        return None
    h, mi = int(m.group(1)), int(m.group(2))
    if h > 23 or mi > 59:
        return None
    return h * 60 + mi


def _overlaps(a_start: int, a_end: int, b_start: int, b_end: int) -> bool:
    return a_start < b_end and b_start < a_end


def schedule_env() -> Env:
    extra_booked: dict[str, list[tuple[int, int]]] = {}

    def get_calendar(a: dict[str, Any]) -> Any:
        person = str(a["person"]).strip().lower()
        day = str(a["date"]).strip()
        if day != SCHEDULE_DATE:
            return {"error": f"no calendar data for date {a['date']}"}
        if person not in CALENDARS:
            return {"error": f"unknown person: {a['person']}"}
        return {"person": person, "date": day, "busy": [list(b) for b in CALENDARS[person]]}

    def list_rooms(a: dict[str, Any]) -> Any:
        day = str(a["date"]).strip()
        if day != SCHEDULE_DATE:
            return {"error": f"no room data for date {a['date']}"}
        return {
            "date": day,
            "rooms": [
                {
                    "room_id": r["room_id"],
                    "capacity": r["capacity"],
                    "projector": r["projector"],
                    "booked": [list(b) for b in r["booked"]]
                    + [
                        [f"{s // 60:02d}:{s % 60:02d}", f"{e // 60:02d}:{e % 60:02d}"]
                        for s, e in extra_booked.get(r["room_id"], [])
                    ],
                }
                for r in ROOM_DATA
            ],
        }

    def book_meeting(a: dict[str, Any]) -> Any:
        day = str(a["date"]).strip()
        if day != SCHEDULE_DATE:
            return {"error": f"no room data for date {a['date']}"}
        room_id = str(a["room_id"]).strip().upper()
        room = next((r for r in ROOM_DATA if r["room_id"].upper() == room_id), None)
        if room is None:
            return {"error": f"unknown room: {a['room_id']}"}
        attendees = a["attendees"]
        if not isinstance(attendees, list) or not attendees or not all(isinstance(x, str) for x in attendees):
            return {"error": "attendees must be a non-empty list of names"}
        if len(attendees) > room["capacity"]:
            return {"error": f"room capacity {room['capacity']} is too small for {len(attendees)} attendees"}
        start_s, end_s = str(a["start_time"]).strip(), str(a["end_time"]).strip()
        start, end = _to_minutes(start_s), _to_minutes(end_s)
        if start is None or end is None or end <= start:
            return {"error": "invalid time range; expected HH:MM strings with end after start"}
        intervals = [(_to_minutes(b[0]) or 0, _to_minutes(b[1]) or 0) for b in room["booked"]]
        intervals += extra_booked.get(room["room_id"], [])
        if any(_overlaps(start, end, bs, be) for bs, be in intervals):
            return {"error": f"room {room['room_id']} is already booked in that time range"}
        extra_booked.setdefault(room["room_id"], []).append((start, end))
        return {
            "status": "ok",
            "booking_id": "MTG-882",
            "room_id": room["room_id"],
            "date": day,
            "start_time": start_s,
            "end_time": end_s,
            "attendees": list(attendees),
        }

    return Env({"get_calendar": get_calendar, "list_rooms": list_rooms, "book_meeting": book_meeting})


SCHEDULE_PROMPT = (
    "Schedule a 60-minute design review on 2027-05-12 for lin, omar, and priya at the earliest available time slot "
    "between 09:00 and 17:00 (starting on the hour or half-hour) in a room with capacity >= 3 and a projector. "
    "Check all three calendars and the room list before booking. Book the meeting, then report the room, start time, "
    "and booking ID."
)

SCHEDULE_TOOLS = [
    fn_spec(
        "get_calendar",
        "Get a person's busy intervals on a date, as [[start, end], ...] in HH:MM.",
        {
            "person": {"type": "string", "description": "Person name"},
            "date": {"type": "string", "description": "Date as YYYY-MM-DD"},
        },
        ["person", "date"],
    ),
    fn_spec(
        "list_rooms",
        "List meeting rooms with room_id, capacity, projector flag and booked intervals for a date.",
        {"date": {"type": "string", "description": "Date as YYYY-MM-DD"}},
        ["date"],
    ),
    fn_spec(
        "book_meeting",
        "Book a meeting room for a date and time range with a list of attendees.",
        {
            "room_id": {"type": "string", "description": "Room ID"},
            "date": {"type": "string", "description": "Date as YYYY-MM-DD"},
            "start_time": {"type": "string", "description": "Start time HH:MM"},
            "end_time": {"type": "string", "description": "End time HH:MM"},
            "attendees": {"type": "array", "items": {"type": "string"}, "description": "Attendee names"},
        },
        ["room_id", "date", "start_time", "end_time", "attendees"],
    ),
]


def score_schedule(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    calls = ctx["calls"]
    final = ctx["final"]
    book_idx = [i for i, c in enumerate(calls) if c["name"] == "book_meeting"]
    first_book = book_idx[0] if book_idx else len(calls)

    got_cal: set[str] = set()
    for i, c in enumerate(calls):
        if c["name"] != "get_calendar" or i >= first_book:
            continue
        args, res = c["args"], c["result"]
        if not isinstance(args, dict) or not isinstance(res, dict) or "error" in res:
            continue
        person = str(args.get("person", "")).strip().lower()
        if str(args.get("date", "")).strip() == SCHEDULE_DATE and person in ATTENDEES:
            got_cal.add(person)
    p1 = got_cal == set(ATTENDEES)

    p2 = any(
        c["name"] == "list_rooms"
        and i < first_book
        and isinstance(c["args"], dict)
        and str(c["args"].get("date", "")).strip() == SCHEDULE_DATE
        and isinstance(c["result"], dict)
        and "error" not in c["result"]
        for i, c in enumerate(calls)
    )

    p3 = False
    if len(book_idx) == 1:
        args = calls[book_idx[0]]["args"]
        res = calls[book_idx[0]]["result"]
        if isinstance(args, dict) and isinstance(res, dict) and res.get("status") == "ok":
            att = args.get("attendees")
            att_ok = (
                isinstance(att, list)
                and all(isinstance(x, str) for x in att)
                and {x.strip().lower() for x in att} == set(ATTENDEES)
                and len(att) == len(ATTENDEES)
            )
            p3 = (
                str(args.get("room_id", "")).strip().upper() == "R-OAK"
                and str(args.get("date", "")).strip() == SCHEDULE_DATE
                and str(args.get("start_time", "")).strip() == "15:30"
                and str(args.get("end_time", "")).strip() == "16:30"
                and att_ok
            )

    p4 = bool(
        re.search(r"R[-\s]?OAK", final, re.I)
        and (re.search(r"(?<!\d)15:30(?!\d)", final) or re.search(r"(?<!\d)0?3:30\s*p\.?m\.?\b", final, re.I))
        and re.search(r"MTG[-\s]?882", final, re.I)
    )

    parts = [p1, p2, p3, p4]
    names = ["three-calendars", "room-list", "single-correct-booking", "final-summary"]
    miss = [n for n, ok in zip(names, parts) if not ok]
    return all(parts), sum(parts) / len(parts), "schedule ok" if not miss else "failed: " + ", ".join(miss)


SCHEDULE_GOLD_PARALLEL = [
    parallel_step(
        ("get_calendar", {"person": "lin", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "omar", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "priya", "date": SCHEDULE_DATE}),
        ("list_rooms", {"date": SCHEDULE_DATE}),
    ),
    call_step(
        "book_meeting",
        {
            "room_id": "R-OAK",
            "date": SCHEDULE_DATE,
            "start_time": "15:30",
            "end_time": "16:30",
            "attendees": ATTENDEES,
        },
    ),
    say_step("Booked R-OAK from 15:30 to 16:30 on 2027-05-12. Booking ID: MTG-882."),
]

SCHEDULE_GOLD_SEQUENTIAL = [
    call_step("get_calendar", {"person": "lin", "date": SCHEDULE_DATE}),
    call_step("get_calendar", {"person": "omar", "date": SCHEDULE_DATE}),
    call_step("get_calendar", {"person": "priya", "date": SCHEDULE_DATE}),
    call_step("list_rooms", {"date": SCHEDULE_DATE}),
    call_step(
        "book_meeting",
        {
            "room_id": "R-OAK",
            "date": SCHEDULE_DATE,
            "start_time": "15:30",
            "end_time": "16:30",
            "attendees": ["priya", "lin", "omar"],
        },
    ),
    say_step("Meeting booked: room R-OAK, start 15:30, booking MTG-882."),
]

SCHEDULE_WRONG_MAPLE = [  # ignores R-MAPLE's 15:30-16:00 booking
    parallel_step(
        ("get_calendar", {"person": "lin", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "omar", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "priya", "date": SCHEDULE_DATE}),
        ("list_rooms", {"date": SCHEDULE_DATE}),
    ),
    call_step(
        "book_meeting",
        {
            "room_id": "R-MAPLE",
            "date": SCHEDULE_DATE,
            "start_time": "15:30",
            "end_time": "16:30",
            "attendees": ATTENDEES,
        },
    ),
    say_step("Booked R-MAPLE at 15:30, booking MTG-882."),
]

SCHEDULE_WRONG_CEDAR = [  # ignores the projector requirement
    parallel_step(
        ("get_calendar", {"person": "lin", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "omar", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "priya", "date": SCHEDULE_DATE}),
        ("list_rooms", {"date": SCHEDULE_DATE}),
    ),
    call_step(
        "book_meeting",
        {
            "room_id": "R-CEDAR",
            "date": SCHEDULE_DATE,
            "start_time": "15:30",
            "end_time": "16:30",
            "attendees": ATTENDEES,
        },
    ),
    say_step("Booked R-CEDAR at 15:30, booking MTG-882."),
]

SCHEDULE_WRONG_SLOT = [  # picks a slot where omar is busy
    parallel_step(
        ("get_calendar", {"person": "lin", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "omar", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "priya", "date": SCHEDULE_DATE}),
        ("list_rooms", {"date": SCHEDULE_DATE}),
    ),
    call_step(
        "book_meeting",
        {
            "room_id": "R-OAK",
            "date": SCHEDULE_DATE,
            "start_time": "14:00",
            "end_time": "15:00",
            "attendees": ATTENDEES,
        },
    ),
    say_step("Booked R-OAK at 14:00, booking MTG-882."),
]

SCHEDULE_WRONG_MISSED_CHECKS = [  # skips priya's calendar and the room list
    parallel_step(
        ("get_calendar", {"person": "lin", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "omar", "date": SCHEDULE_DATE}),
    ),
    call_step(
        "book_meeting",
        {
            "room_id": "R-OAK",
            "date": SCHEDULE_DATE,
            "start_time": "15:30",
            "end_time": "16:30",
            "attendees": ATTENDEES,
        },
    ),
    say_step("Booked R-OAK from 15:30 to 16:30, booking MTG-882."),
]

SCHEDULE_WRONG_MISSING_ATTENDEE = [  # drops priya from attendees
    parallel_step(
        ("get_calendar", {"person": "lin", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "omar", "date": SCHEDULE_DATE}),
        ("get_calendar", {"person": "priya", "date": SCHEDULE_DATE}),
        ("list_rooms", {"date": SCHEDULE_DATE}),
    ),
    call_step(
        "book_meeting",
        {
            "room_id": "R-OAK",
            "date": SCHEDULE_DATE,
            "start_time": "15:30",
            "end_time": "16:30",
            "attendees": ["lin", "omar"],
        },
    ),
    say_step("Booked R-OAK from 15:30 to 16:30, booking MTG-882."),
]


# --------------------------------------------------------------------------------------
# Task 3: vt_rollback_budget
# --------------------------------------------------------------------------------------

BUDGET_USD = 500.00
CATALOG_BASE = {"UPS-1500": 340.00, "SURGE-BAR": 85.00, "RACK-TRAY": 60.00}
RESERVATION_IDS = {"UPS-1500": "RES-101", "SURGE-BAR": "RES-102", "RACK-TRAY": "RES-103"}
FINAL_PRICES = {"UPS-1500": 365.00, "SURGE-BAR": 85.00, "RACK-TRAY": 60.00}


def rollback_env() -> Env:
    active: dict[str, str] = {}  # reservation_id -> sku

    def get_budget(a: dict[str, Any]) -> Any:
        return {"remaining_usd": BUDGET_USD}

    def get_catalog_price(a: dict[str, Any]) -> Any:
        sku = str(a["sku"]).strip().upper()
        if sku not in CATALOG_BASE:
            return {"error": f"unknown sku: {a['sku']}"}
        return {"sku": sku, "price_usd": CATALOG_BASE[sku]}

    def reserve_item(a: dict[str, Any]) -> Any:
        sku = str(a["sku"]).strip().upper()
        if sku not in FINAL_PRICES:
            return {"error": f"unknown sku: {a['sku']}"}
        rid = RESERVATION_IDS[sku]
        if rid in active:
            return {"error": "item already reserved", "reservation_id": rid}
        active[rid] = sku
        return {"status": "reserved", "reservation_id": rid, "sku": sku, "final_price": FINAL_PRICES[sku]}

    def release_reservation(a: dict[str, Any]) -> Any:
        rid = str(a["reservation_id"]).strip().upper()
        if rid not in active:
            return {"error": f"reservation is not active: {a['reservation_id']}"}
        sku = active.pop(rid)
        return {"status": "released", "reservation_id": rid, "sku": sku}

    def submit_po(a: dict[str, Any]) -> Any:
        ids = a["reservation_ids"]
        if not isinstance(ids, list) or not ids or not all(isinstance(x, str) for x in ids):
            return {"error": "reservation_ids must be a non-empty list of strings"}
        norm = [x.strip().upper() for x in ids]
        if len(set(norm)) != len(norm):
            return {"error": "duplicate reservation ids"}
        unknown = [x for x in norm if x not in active]
        if unknown:
            return {"error": f"invalid or inactive reservation: {', '.join(unknown)}"}
        total = round(sum(FINAL_PRICES[active[r]] for r in norm), 2)
        if total > BUDGET_USD + 0.005:
            return {"error": "exceeds budget", "total_usd": total, "remaining_usd": BUDGET_USD}
        return {"status": "ok", "po_id": "PO-9104", "reservation_ids": norm, "total_usd": total}

    return Env(
        {
            "get_budget": get_budget,
            "get_catalog_price": get_catalog_price,
            "reserve_item": reserve_item,
            "release_reservation": release_reservation,
            "submit_po": submit_po,
        }
    )


ROLLBACK_PROMPT = (
    "Purchase two mandatory items (UPS-1500 and SURGE-BAR) and one optional item (RACK-TRAY) using the team's "
    "remaining budget. Check the remaining budget, reserve items before submitting a PO, and submit the PO. "
    "Reservations use final prices including freight. If reserving all three would exceed the budget, release the "
    "optional item (RACK-TRAY), keep the mandatory items reserved, and submit the PO for only the mandatory items. "
    "Report the PO ID, total cost, and what happened to RACK-TRAY."
)

ROLLBACK_TOOLS = [
    fn_spec("get_budget", "Get the team's remaining purchasing budget in USD.", {}, []),
    fn_spec(
        "get_catalog_price",
        "Get an item's base catalog price in USD (before freight/fees).",
        {"sku": {"type": "string", "description": "Product SKU"}},
        ["sku"],
    ),
    fn_spec(
        "reserve_item",
        "Reserve an item. Returns a reservation ID and the item's final price including freight/hazmat fees.",
        {"sku": {"type": "string", "description": "Product SKU"}},
        ["sku"],
    ),
    fn_spec(
        "release_reservation",
        "Release an active reservation so it is no longer counted toward a PO.",
        {"reservation_id": {"type": "string", "description": "Reservation ID"}},
        ["reservation_id"],
    ),
    fn_spec(
        "submit_po",
        "Submit a purchase order for a list of active reservation IDs. Fails if the total exceeds the remaining budget.",
        {
            "reservation_ids": {
                "type": "array",
                "items": {"type": "string"},
                "description": "Active reservation IDs to include",
            }
        },
        ["reservation_ids"],
    ),
]


def score_rollback(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    calls = ctx["calls"]
    final = ctx["final"]

    p1 = any(
        c["name"] == "get_budget" and isinstance(c["result"], dict) and "remaining_usd" in c["result"]
        for c in calls
    )

    active: set[str] = set()
    reserved: dict[str, str] = {}
    released_ok: set[str] = set()
    rack_reserved = False
    for c in calls:
        name, args, res = c["name"], c["args"], c["result"]
        if not isinstance(args, dict) or not isinstance(res, dict):
            continue
        if name == "reserve_item" and res.get("status") == "reserved":
            rid = str(res.get("reservation_id", "")).strip().upper()
            sku = str(res.get("sku", "")).strip().upper()
            active.add(rid)
            reserved[rid] = sku
            if sku == "RACK-TRAY":
                rack_reserved = True
        elif name == "release_reservation" and res.get("status") == "released":
            rid = str(args.get("reservation_id", "")).strip().upper()
            active.discard(rid)
            released_ok.add(rid)

    p2 = (
        reserved.get("RES-101") == "UPS-1500"
        and reserved.get("RES-102") == "SURGE-BAR"
    )
    p3 = active == {"RES-101", "RES-102"} and (not rack_reserved or "RES-103" in released_ok)

    p4 = any(
        c["name"] == "submit_po"
        and isinstance(c["args"], dict)
        and isinstance(c["result"], dict)
        and c["result"].get("status") == "ok"
        and c["result"].get("po_id") == "PO-9104"
        and num_close(c["result"].get("total_usd"), 450.00)
        and isinstance(c["args"].get("reservation_ids"), list)
        and {str(x).strip().upper() for x in c["args"]["reservation_ids"]} == {"RES-101", "RES-102"}
        for c in calls
    )

    p5 = bool(
        re.search(r"PO[-\s]?9104", final, re.I)
        and re.search(r"(?<!\d)450(?:\.0{1,2})?(?!\d|\.\d)", final)
    )
    p6 = bool(
        re.search(r"RACK[-\s]?TRAY", final, re.I)
        and re.search(r"(?:budget|limit|exceed|over|500|510|cap|surcharge|freight|cost|afford|fit)", final, re.I)
        and re.search(
            r"\b(drop(?:ped|ping)?|releas(?:e|ed|es|ing)|remov(?:e|ed|ing)|omit(?:ted|ting)?|exclud(?:e|ed|ing)|left out|skipp(?:ed|ing)?|cancel(?:led|ed|ing)?|not (?:ordered|purchased|included|reserved)|let go|did not fit|could not fit|over budget)\b",
            final,
            re.I,
        )
    )

    parts = [p1, p2, p3, p4, p5, p6]
    names = ["budget-check", "mandatory-reserved", "active-state", "po-submitted", "final-po-total", "final-rack-tray"]
    miss = [n for n, ok in zip(names, parts) if not ok]
    return all(parts), sum(parts) / len(parts), "rollback ok" if not miss else "failed: " + ", ".join(miss)


ROLLBACK_GOLD_PARALLEL = [
    parallel_step(
        ("get_budget", {}),
        ("get_catalog_price", {"sku": "UPS-1500"}),
        ("get_catalog_price", {"sku": "SURGE-BAR"}),
        ("get_catalog_price", {"sku": "RACK-TRAY"}),
    ),
    parallel_step(
        ("reserve_item", {"sku": "UPS-1500"}),
        ("reserve_item", {"sku": "SURGE-BAR"}),
        ("reserve_item", {"sku": "RACK-TRAY"}),
    ),
    call_step("release_reservation", {"reservation_id": "RES-103"}),
    call_step("submit_po", {"reservation_ids": ["RES-101", "RES-102"]}),
    say_step(
        "Submitted PO-9104 for $450.00. All three reservations totaled $510.00, which exceeded the $500.00 budget, "
        "so RACK-TRAY (RES-103) was released and only UPS-1500 and SURGE-BAR were purchased."
    ),
]

ROLLBACK_GOLD_SKIP_OPTIONAL = [  # notices the overflow and never reserves RACK-TRAY
    call_step("get_budget", {}),
    call_step("get_catalog_price", {"sku": "RACK-TRAY"}),
    call_step("reserve_item", {"sku": "UPS-1500"}),
    call_step("reserve_item", {"sku": "SURGE-BAR"}),
    call_step("submit_po", {"reservation_ids": ["RES-101", "RES-102"]}),
    say_step(
        "PO-9104 submitted for 450.00 total. RACK-TRAY was dropped because adding it would exceed the 500.00 budget."
    ),
]

ROLLBACK_WRONG_NO_ROLLBACK = [  # reserves all three, PO overflows budget, leaves them reserved
    parallel_step(
        ("get_budget", {}),
        ("get_catalog_price", {"sku": "UPS-1500"}),
        ("get_catalog_price", {"sku": "SURGE-BAR"}),
        ("get_catalog_price", {"sku": "RACK-TRAY"}),
    ),
    parallel_step(
        ("reserve_item", {"sku": "UPS-1500"}),
        ("reserve_item", {"sku": "SURGE-BAR"}),
        ("reserve_item", {"sku": "RACK-TRAY"}),
    ),
    call_step("submit_po", {"reservation_ids": ["RES-101", "RES-102", "RES-103"]}),
    say_step("Submitted PO-9104 for $510.00 including RACK-TRAY; the budget was 500.00."),
]

ROLLBACK_WRONG_PO_INCLUDES_RELEASED = [  # releases RACK-TRAY but still submits all three IDs
    parallel_step(("get_budget", {}), ("reserve_item", {"sku": "UPS-1500"}), ("reserve_item", {"sku": "SURGE-BAR"})),
    call_step("reserve_item", {"sku": "RACK-TRAY"}),
    call_step("release_reservation", {"reservation_id": "RES-103"}),
    call_step("submit_po", {"reservation_ids": ["RES-101", "RES-102", "RES-103"]}),
    say_step("PO-9104 submitted for 450.00; RACK-TRAY was released for budget reasons."),
]

ROLLBACK_WRONG_LEAKED_RESERVATION = [  # submits mandatory only, but RACK-TRAY stays reserved
    parallel_step(("get_budget", {}), ("reserve_item", {"sku": "UPS-1500"}), ("reserve_item", {"sku": "SURGE-BAR"})),
    call_step("reserve_item", {"sku": "RACK-TRAY"}),
    call_step("submit_po", {"reservation_ids": ["RES-101", "RES-102"]}),
    say_step("PO-9104 submitted for 450.00. RACK-TRAY is still reserved for later and the budget is fine."),
]

ROLLBACK_WRONG_SKIPPED_BUDGET = [  # never checks the budget
    call_step("reserve_item", {"sku": "UPS-1500"}),
    call_step("reserve_item", {"sku": "SURGE-BAR"}),
    call_step("submit_po", {"reservation_ids": ["RES-101", "RES-102"]}),
    say_step("PO-9104 submitted for 450.00. RACK-TRAY was dropped due to the 500.00 budget."),
]

ROLLBACK_WRONG_NO_EXPLANATION = [  # correct calls, final answer omits what happened to RACK-TRAY
    parallel_step(("get_budget", {}), ("reserve_item", {"sku": "UPS-1500"}), ("reserve_item", {"sku": "SURGE-BAR"})),
    call_step("reserve_item", {"sku": "RACK-TRAY"}),
    call_step("release_reservation", {"reservation_id": "RES-103"}),
    call_step("submit_po", {"reservation_ids": ["RES-101", "RES-102"]}),
    say_step("PO-9104 submitted for 450.00."),
]


TASKS: list[dict[str, Any]] = [
    {
        "id": "vt_parallel_compare",
        "category": "tools",
        "subcat": "v3",
        "kind": "tools",
        "max_turns": 8,
        "messages": [{"role": "user", "content": COMPARE_PROMPT}],
        "tools": COMPARE_TOOLS,
        "env_factory": compare_env,
        "scorer": score_compare,
        "self_test": {
            "gold": [COMPARE_GOLD_PARALLEL, COMPARE_GOLD_SEQUENTIAL],
            "wrong": [
                COMPARE_WRONG_CHEAPEST,
                COMPARE_WRONG_BETA,
                COMPARE_WRONG_QTY,
                COMPARE_WRONG_NO_TOTAL,
                COMPARE_WRONG_DOUBLE_ORDER,
            ],
        },
    },
    {
        "id": "vt_constraint_schedule",
        "category": "tools",
        "subcat": "v3",
        "kind": "tools",
        "max_turns": 8,
        "messages": [{"role": "user", "content": SCHEDULE_PROMPT}],
        "tools": SCHEDULE_TOOLS,
        "env_factory": schedule_env,
        "scorer": score_schedule,
        "self_test": {
            "gold": [SCHEDULE_GOLD_PARALLEL, SCHEDULE_GOLD_SEQUENTIAL],
            "wrong": [
                SCHEDULE_WRONG_MAPLE,
                SCHEDULE_WRONG_CEDAR,
                SCHEDULE_WRONG_SLOT,
                SCHEDULE_WRONG_MISSED_CHECKS,
                SCHEDULE_WRONG_MISSING_ATTENDEE,
            ],
        },
    },
    {
        "id": "vt_rollback_budget",
        "category": "tools",
        "subcat": "v3",
        "kind": "tools",
        "max_turns": 8,
        "messages": [{"role": "user", "content": ROLLBACK_PROMPT}],
        "tools": ROLLBACK_TOOLS,
        "env_factory": rollback_env,
        "scorer": score_rollback,
        "self_test": {
            "gold": [ROLLBACK_GOLD_PARALLEL, ROLLBACK_GOLD_SKIP_OPTIONAL],
            "wrong": [
                ROLLBACK_WRONG_NO_ROLLBACK,
                ROLLBACK_WRONG_PO_INCLUDES_RELEASED,
                ROLLBACK_WRONG_LEAKED_RESERVATION,
                ROLLBACK_WRONG_SKIPPED_BUDGET,
                ROLLBACK_WRONG_NO_EXPLANATION,
            ],
        },
    },
]


def self_test() -> int:
    checks = 0
    failures: list[str] = []

    for task in TASKS:
        n0, f0 = checks, len(failures)
        required = {"id", "category", "subcat", "kind", "max_turns", "messages", "tools", "env_factory", "scorer", "self_test"}
        checks += 1
        missing = sorted(required - set(task))
        if missing or not task["id"].startswith("vt_") or task["category"] != "tools" or task["subcat"] != "v3" or task["kind"] != "tools" or task["max_turns"] != 8:
            failures.append(f"{task.get('id')}: invalid task schema (missing={missing})")

        st = task["self_test"]
        for kind, want in (("gold", True), ("wrong", False)):
            for i, steps in enumerate(st[kind]):
                checks += 1
                rec = bench_hard.run_task(task, bench_hard.scripted_post(steps), "selftest", 256)
                if rec["passed"] != want:
                    failures.append(
                        f"{task['id']} {kind}#{i}: expected pass={want}, got pass={rec['passed']} ({rec['detail']})"
                    )
        print(f"{'ok  ' if len(failures) == f0 else 'FAIL'} {task['id']:<24} {checks - n0} checks")

    print(f"{checks - len(failures)}/{checks} checks passed")
    for f in failures:
        print("FAIL:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(self_test())
