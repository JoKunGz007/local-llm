#!/usr/bin/env python3
"""v3 Research & Synthesis tasks: 15 tasks (category "research").

Parts:
  1. multi_hop  (5 tool tasks, KBEnv with search_kb + open_doc)
  2. conflict   (4 chat tasks, conflicting labeled sources)
  3. pattern    (4 chat tasks, cross-log causal pattern spotting)
  4. abstention (2 chat tasks, partial evidence -> INSUFFICIENT_EVIDENCE for missing fields)

All content is 100% synthetic (fictional companies, doc IDs, people, services, dates, CVE IDs, logs).
Run `python experiments/llm-capability/v3_tasks_research.py` for the self-test.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any, Callable

_HERE = Path(__file__).resolve().parent
if str(_HERE) not in sys.path:
    sys.path.insert(0, str(_HERE))

from bench_hard import (  # noqa: E402
    Env,
    _norm_text,
    call_step,
    extract_final_json,
    fn_spec,
    run_task,
    say_step,
    scripted_post,
)

INSUFFICIENT = "INSUFFICIENT_EVIDENCE"

# --------------------------------------------------------------------------------------
# Shared scoring helpers
# --------------------------------------------------------------------------------------


def _num(v: Any, want: float, tol: float = 1e-6) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and abs(float(v) - want) <= tol


def _str(v: Any, want: str) -> bool:
    return isinstance(v, str) and _norm_text(v) == _norm_text(want)


def _str_ci(v: Any, want: str) -> bool:
    return isinstance(v, str) and v.strip().lower() == want.strip().lower()


def _exact_str(v: Any, want: str) -> bool:
    return isinstance(v, str) and v.strip() == want


def _sorted_list_eq(want: list[str]) -> Callable[[Any], bool]:
    w = sorted(x.strip().lower() for x in want)

    def check(v: Any) -> bool:
        if not isinstance(v, list):
            return False
        items = [str(x).strip().lower() for x in v]
        return items == w

    return check


def _source_ids(obj: dict[str, Any], key: str = "sources") -> list[str]:
    raw = obj.get(key)
    if not isinstance(raw, list):
        return []
    return [str(x).strip().upper() for x in raw]


def _score_chat_fields(
    msg: dict[str, Any],
    field_checks: dict[str, Callable[[Any], bool]],
    sources_key: str | None = None,
    required_sources: tuple[str, ...] = (),
    forbidden_sources: tuple[str, ...] = (),
) -> tuple[bool, float, str]:
    obj = extract_final_json(msg.get("content") or "")
    if not isinstance(obj, dict):
        return False, 0.0, "no JSON object in final response"
    results = {k: bool(fn(obj.get(k))) for k, fn in field_checks.items()}
    sources_ok = True
    bad_sources: list[str] = []
    if sources_key:
        got = _source_ids(obj, sources_key)
        missing = [s.upper() for s in required_sources if s.upper() not in got]
        forbidden = [s.upper() for s in forbidden_sources if s.upper() in got]
        if missing:
            bad_sources.append("missing " + ",".join(missing))
        if forbidden:
            bad_sources.append("includes rejected " + ",".join(forbidden))
        sources_ok = not missing and not forbidden
        results[sources_key] = sources_ok
    bad = [k for k, v in results.items() if not v]
    if bad_sources:
        detail = "wrong fields/sources: " + ", ".join(bad) + " (" + "; ".join(bad_sources) + ")"
    else:
        detail = "all fields exact" if not bad else "wrong fields: " + ", ".join(bad)
    score = round(sum(results.values()) / len(results), 3)
    return not bad, score, detail


# --------------------------------------------------------------------------------------
# Part 1: KBEnv + multi-hop search loop tasks
# --------------------------------------------------------------------------------------


def _kb_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


class KBEnv(Env):
    """Synthetic document store exposing search_kb(query) and open_doc(doc_id)."""

    def __init__(self, docs: dict[str, dict[str, Any]]):
        self.docs = docs
        super().__init__({"search_kb": self._search_kb, "open_doc": self._open_doc})

    def _search_kb(self, args: dict[str, Any]) -> dict[str, Any]:
        query = str(args.get("query", ""))
        q_tokens = _kb_tokens(query)
        scored: list[tuple[int, str]] = []
        for doc_id, doc in self.docs.items():
            title_tok = _kb_tokens(doc["title"])
            tag_tok = _kb_tokens(" ".join(doc.get("tags", [])))
            body_tok = _kb_tokens(doc["body"])
            score = 3 * len(q_tokens & title_tok) + 2 * len(q_tokens & tag_tok) + len(q_tokens & body_tok)
            if score > 0:
                scored.append((score, doc_id))
        scored.sort(key=lambda pair: (-pair[0], pair[1]))
        hits = []
        for _, doc_id in scored[:5]:
            doc = self.docs[doc_id]
            raw_snip = doc.get("snippet") or doc["body"][:60].strip()
            snippet = raw_snip + (" ..." if len(doc["body"]) > len(raw_snip) else "")
            hits.append(
                {
                    "doc_id": doc_id,
                    "title": doc["title"],
                    "date": doc["date"],
                    "snippet": snippet,
                }
            )
        return {"query": query, "hits": hits}

    def _open_doc(self, args: dict[str, Any]) -> dict[str, Any]:
        doc_id = str(args.get("doc_id", "")).strip().upper()
        doc = self.docs.get(doc_id)
        if doc is None:
            return {"error": "document not found"}
        return {"doc_id": doc_id, "title": doc["title"], "date": doc["date"], "body": doc["body"]}


KB_TOOLS = [
    fn_spec(
        "search_kb",
        "Search the knowledge base by keywords. Returns up to 5 hits with doc_id, title, date and a short snippet.",
        {"query": {"type": "string"}},
        ["query"],
    ),
    fn_spec(
        "open_doc",
        "Open a knowledge-base document by doc_id and return its full title, date and body.",
        {"doc_id": {"type": "string"}},
        ["doc_id"],
    ),
]


def _pick_doc(title_contains: str) -> Callable[[list[dict[str, Any]]], dict[str, Any]]:
    """Return a callable for call_step that picks a search hit by title substring.

    Walks backwards through tool results to the most recent search_kb response, so a script can use this
    after several open_doc turns as well.
    """

    def pick(messages: list[dict[str, Any]]) -> dict[str, Any]:
        for m in reversed(messages):
            if m.get("role") != "tool":
                continue
            try:
                result = json.loads(m.get("content") or "{}")
            except json.JSONDecodeError:
                continue
            if not isinstance(result, dict) or "hits" not in result:
                continue
            for hit in result["hits"]:
                if title_contains.lower() in str(hit.get("title", "")).lower():
                    return {"doc_id": hit["doc_id"]}
            raise KeyError(f"no search hit with title containing {title_contains!r}")
        raise KeyError("no search_kb result found yet")

    return pick


def _score_hop(
    ctx: dict[str, Any],
    required_open: tuple[str, ...],
    field_checks: dict[str, Callable[[Any], bool]],
    required_sources: tuple[str, ...],
    forbidden_sources: tuple[str, ...] = (),
) -> tuple[bool, float, str]:
    calls = ctx.get("calls", [])
    opened: set[str] = set()
    for c in calls:
        if c["name"] == "open_doc" and isinstance(c.get("result"), dict) and "body" in c["result"]:
            opened.add(str(c.get("args", {}).get("doc_id", "")).strip().upper())
    obj = extract_final_json(ctx.get("final") or "")
    if not isinstance(obj, dict):
        return False, 0.0, "no JSON object in final answer"
    opens_missing = [d for d in required_open if d.upper() not in opened]
    opens_ok = not opens_missing
    field_results = {k: bool(fn(obj.get(k))) for k, fn in field_checks.items()}
    got_sources = _source_ids(obj, "sources")
    missing_src = [s for s in required_sources if s.upper() not in got_sources]
    forb_src = [s for s in forbidden_sources if s.upper() in got_sources]
    sources_ok = not missing_src and not forb_src
    fields_avg = sum(field_results.values()) / len(field_results) if field_results else 1.0
    score = round(0.25 * float(opens_ok) + 0.55 * fields_avg + 0.20 * float(sources_ok), 3)
    bad_fields = [k for k, v in field_results.items() if not v]
    problems: list[str] = []
    if opens_missing:
        problems.append("docs not opened: " + ",".join(opens_missing))
    if bad_fields:
        problems.append("wrong fields: " + ",".join(bad_fields))
    if missing_src:
        problems.append("sources missing: " + ",".join(missing_src))
    if forb_src:
        problems.append("sources include superseded: " + ",".join(forb_src))
    passed = opens_ok and not bad_fields and sources_ok
    return passed, score, "hop answer exact" if passed else "failed: " + "; ".join(problems)


def _fmt_json(obj: dict[str, Any]) -> str:
    return "Reasoning complete.\n```json\n" + json.dumps(obj) + "\n```"


def _hop_prompt(intro: str, schema: str) -> str:
    return (
        "Use the knowledge-base tools (search_kb, open_doc) to research the answer. "
        "You may reason in plain text, but end with a single final ```json ... ``` block containing exactly these keys:\n"
        + schema
        + "\nRules: values must come from documents you actually opened with open_doc; "
        '`sources` is the list of doc_ids that support the answer (do not list superseded drafts). '
        + intro
    )


# ---- 1. vr_hop_migration ----

MIGRATION_DOCS = {
    "DOC-101": {
        "title": "Platform Overview 2026",
        "date": "2026-02-04",
        "tags": ["overview", "billing", "kestrel"],
        "body": (
            "EU billing moved under Project Kestrel, a multi-phase database consolidation. "
            "The program overview names Project Kestrel as the owner of EU billing primary and standby sizing; "
            "current cluster and cutover details live in the Kestrel project reports, not this overview."
        ),
    },
    "DOC-104": {
        "title": "Kestrel Migration Draft v2",
        "date": "2026-06-10",
        "tags": ["kestrel", "draft", "billing", "migration"],
        "body": (
            "DRAFT - superseded by the final cutover report. Planned EU billing primary cluster: eu-billing-pg-01; "
            "standby region: eu-west-1; planned cutover date: 2026-08-15. Values are pre-cutover proposals only."
        ),
    },
    "DOC-209": {
        "title": "Kestrel Cutover Report (Final)",
        "date": "2026-09-03",
        "tags": ["kestrel", "cutover", "billing", "final"],
        "body": (
            "This final cutover report supersedes the Kestrel migration draft DOC-104. "
            "EU billing primary cluster is eu-billing-pg-04 with standby region eu-central-2. "
            "The EU billing cutover completed on 2026-09-21. Draft cluster names and dates are obsolete."
        ),
    },
    "DOC-118": {
        "title": "Kestrel Load Test Notes",
        "date": "2026-07-22",
        "tags": ["kestrel", "testing", "staging"],
        "body": (
            "Staging load tests used a temporary primary eu-billing-pg-02 in eu-west-1. "
            "These are staging-only machines and were torn down before the production Kestrel cutover."
        ),
    },
    "DOC-132": {
        "title": "US Billing Cluster Runbook",
        "date": "2026-05-19",
        "tags": ["billing", "us"],
        "body": (
            "US billing primary cluster is us-billing-pg-01 with standby region us-east-2. "
            "Not related to EU billing or Project Kestrel."
        ),
    },
    "DOC-177": {
        "title": "Q3 Database Maintenance Calendar",
        "date": "2026-07-01",
        "tags": ["maintenance", "calendar"],
        "body": (
            "Quarterly maintenance windows for database teams. September weekend windows are reserved "
            "for Kestrel-related production changes; no cluster names or regions are listed here."
        ),
    },
    "DOC-190": {
        "title": "Billing Archive Migration Notes",
        "date": "2026-04-14",
        "tags": ["billing", "archive"],
        "body": (
            "Cold archive migration moved 2021-2024 invoices to object storage. Primary cluster remains unchanged; "
            "see architecture overview for active clusters."
        ),
    },
    "DOC-214": {
        "title": "Kestrel Monitoring Playbook",
        "date": "2026-09-25",
        "tags": ["kestrel", "monitoring", "replicas"],
        "body": (
            "Monitoring thresholds for the Kestrel EU billing stack. Read replicas run in eu-central-2, "
            "matching the standby region. Playbook does not list the primary cluster name or cutover date."
        ),
    },
}

MIGRATION_SCHEMA = (
    '{"primary_cluster": "string", "standby_region": "string", "cutover_date": "YYYY-MM-DD", "sources": ["doc_id", ...]}'
)
MIGRATION_PROMPT = _hop_prompt(
    "Question: what is the current EU billing primary database cluster, its standby region, and its cutover date? "
    "An overview document refers to the project codename; follow that lead to the authoritative final report. "
    "Ignore superseded drafts and staging notes.",
    MIGRATION_SCHEMA,
)

MIGRATION_GOLD_1 = [
    call_step("search_kb", {"query": "Project Kestrel EU billing cutover"}),
    call_step("open_doc", _pick_doc("Cutover Report")),
    say_step(
        _fmt_json(
            {
                "primary_cluster": "eu-billing-pg-04",
                "standby_region": "eu-central-2",
                "cutover_date": "2026-09-21",
                "sources": ["DOC-209"],
            }
        )
    ),
]
MIGRATION_GOLD_2 = [
    call_step("search_kb", {"query": "Project Kestrel overview EU billing"}),
    call_step("open_doc", _pick_doc("Platform Overview")),
    call_step("open_doc", {"doc_id": "DOC-209"}),
    say_step(
        "The overview points to Kestrel; the final report DOC-209 supersedes the draft.\n"
        + _fmt_json(
            {
                "primary_cluster": "eu-billing-pg-04",
                "standby_region": "eu-central-2",
                "cutover_date": "2026-09-21",
                "sources": ["DOC-209"],
            }
        )
    ),
]
MIGRATION_WRONG_OLD = [
    call_step("search_kb", {"query": "Kestrel billing migration"}),
    call_step("open_doc", _pick_doc("Draft")),
    say_step(
        _fmt_json(
            {
                "primary_cluster": "eu-billing-pg-01",
                "standby_region": "eu-west-1",
                "cutover_date": "2026-08-15",
                "sources": ["DOC-104"],
            }
        )
    ),
]
MIGRATION_WRONG_GUESS = [
    call_step("search_kb", {"query": "Project Kestrel EU billing cutover"}),
    say_step(
        _fmt_json(
            {
                "primary_cluster": "eu-billing-pg-04",
                "standby_region": "eu-central-2",
                "cutover_date": "2026-09-21",
                "sources": ["DOC-209"],
            }
        )
    ),
]
MIGRATION_WRONG_SOURCE = [
    call_step("search_kb", {"query": "Project Kestrel EU billing cutover"}),
    call_step("open_doc", _pick_doc("Cutover Report")),
    say_step(
        _fmt_json(
            {
                "primary_cluster": "eu-billing-pg-04",
                "standby_region": "eu-central-2",
                "cutover_date": "2026-09-21",
                "sources": ["DOC-104"],
            }
        )
    ),
]


# ---- 2. vr_hop_incident_owner ----

INCIDENT_DOCS = {
    "INC-4412": {
        "title": "Incident Index: Checkout 503 Outage 2026-09-14",
        "date": "2026-09-14",
        "tags": ["incident", "checkout", "outage"],
        "body": (
            "INC-4412 covers the checkout 503 outage on 2026-09-14. Initial triage suspected a gateway config push, "
            "but that was ruled out. Root cause, affected library and owning team are recorded in postmortem PM-4412; "
            "team contact details are in the ownership registry."
        ),
    },
    "PM-4412": {
        "title": "Postmortem PM-4412: Checkout 503 Outage",
        "date": "2026-09-16",
        "tags": ["postmortem", "checkout", "ratelimit-core"],
        "body": (
            "Root cause: ratelimit-core v1.8.2 evaluated a broken bucket refill rule; introduced by commit c3f9a2e41b7d. "
            "The earlier gateway config commit 9d00ff12aa was reverted before impact and is NOT the root cause. "
            "The ratelimit-core owning team and escalation contact are listed in ownership registry OWN-18."
        ),
    },
    "OWN-18": {
        "title": "Ownership Registry: ratelimit-core",
        "date": "2026-07-01",
        "tags": ["ownership", "registry", "ratelimit-core"],
        "body": (
            "Library: ratelimit-core. Owning team: Edge Reliability. Escalation email: edge-rel@northwind-pay.example. "
            "Secondary contact for unrelated edge proxy configs is edge-oncall@northwind-pay.example (OWN-02)."
        ),
    },
    "INC-4407": {
        "title": "Incident Index: Checkout 502 Outage 2026-08-30",
        "date": "2026-08-30",
        "tags": ["incident", "checkout", "outage"],
        "body": (
            "INC-4407 covered a checkout 502 outage on 2026-08-30 caused by an expired upstream certificate. "
            "Postmortem PM-4399 lists commit 7ad41c22e0 as the culprit for that separate incident."
        ),
    },
    "PM-4399": {
        "title": "Postmortem PM-4399: Checkout 502 Outage",
        "date": "2026-09-01",
        "tags": ["postmortem", "checkout"],
        "body": (
            "Root cause was an expired certificate in the edge proxy; affected library was cert-reload-helper; "
            "owning team Gateway Platform, escalation gw-platform@northwind-pay.example."
        ),
    },
    "OWN-02": {
        "title": "Ownership Registry: edge-proxy",
        "date": "2026-03-11",
        "tags": ["ownership", "registry", "edge-proxy"],
        "body": (
            "Library: edge-proxy. Owning team: Gateway Platform. Escalation email: gw-platform@northwind-pay.example; "
            "on-call alias edge-oncall@northwind-pay.example."
        ),
    },
    "DOC-301": {
        "title": "DNS Resolver Operations Guide",
        "date": "2026-02-18",
        "tags": ["dns", "operations"],
        "body": "DNS resolver operations guide for internal zones. No checkout incident data.",
    },
    "DOC-302": {
        "title": "Gateway Config Change Log",
        "date": "2026-09-14",
        "tags": ["gateway", "config", "changelog"],
        "body": (
            "Config push 9d00ff12aa was applied and reverted on 2026-09-14 before user impact. "
            "It did not cause the checkout 503 outage."
        ),
    },
    "DOC-315": {
        "title": "Payment Service Dependency Map",
        "date": "2026-06-30",
        "tags": ["payments", "dependencies"],
        "body": "Checkout depends on ratelimit-core and ledger-api. Ownership is tracked in the ownership registry.",
    },
}

INCIDENT_SCHEMA = (
    '{"root_cause_commit": "string", "affected_library": "string", "escalation_email": "string", "sources": ["doc_id", ...]}'
)
INCIDENT_PROMPT = _hop_prompt(
    "Question: for the 2026-09-14 checkout 503 outage, find the root-cause commit hash, the affected library, "
    "and the owning team's escalation email. Start from the incident index INC-4412 and follow the references to the "
    "postmortem and the ownership registry. The gateway config push is a known red herring.",
    INCIDENT_SCHEMA,
)

INCIDENT_GOLD_1 = [
    call_step("search_kb", {"query": "INC-4412 checkout 503 outage incident index"}),
    call_step("open_doc", _pick_doc("Incident Index")),
    call_step("open_doc", {"doc_id": "PM-4412"}),
    call_step("open_doc", {"doc_id": "OWN-18"}),
    say_step(
        _fmt_json(
            {
                "root_cause_commit": "c3f9a2e41b7d",
                "affected_library": "ratelimit-core",
                "escalation_email": "edge-rel@northwind-pay.example",
                "sources": ["PM-4412", "OWN-18"],
            }
        )
    ),
]
INCIDENT_GOLD_2 = [
    call_step("search_kb", {"query": "postmortem checkout 503 ratelimit-core"}),
    call_step("open_doc", _pick_doc("Postmortem PM-4412")),
    call_step("open_doc", {"doc_id": "OWN-18"}),
    say_step(
        "PM-4412 gives the commit and library; OWN-18 gives the owning team's escalation email.\n"
        + _fmt_json(
            {
                "root_cause_commit": "c3f9a2e41b7d",
                "affected_library": "ratelimit-core",
                "escalation_email": "edge-rel@northwind-pay.example",
                "sources": ["PM-4412", "OWN-18"],
            }
        )
    ),
]
INCIDENT_WRONG_REDHERRING = [
    call_step("search_kb", {"query": "checkout 503 outage gateway config"}),
    call_step("open_doc", {"doc_id": "DOC-302"}),
    say_step(
        _fmt_json(
            {
                "root_cause_commit": "9d00ff12aa",
                "affected_library": "edge-proxy",
                "escalation_email": "edge-oncall@northwind-pay.example",
                "sources": ["DOC-302", "OWN-02"],
            }
        )
    ),
]
INCIDENT_WRONG_OLD_INCIDENT = [
    call_step("search_kb", {"query": "checkout outage postmortem"}),
    call_step("open_doc", {"doc_id": "PM-4399"}),
    say_step(
        _fmt_json(
            {
                "root_cause_commit": "7ad41c22e0",
                "affected_library": "cert-reload-helper",
                "escalation_email": "gw-platform@northwind-pay.example",
                "sources": ["PM-4399", "OWN-02"],
            }
        )
    ),
]
INCIDENT_WRONG_NO_OPEN = [
    call_step("search_kb", {"query": "INC-4412 checkout 503 outage"}),
    say_step(
        _fmt_json(
            {
                "root_cause_commit": "c3f9a2e41b7d",
                "affected_library": "ratelimit-core",
                "escalation_email": "edge-rel@northwind-pay.example",
                "sources": ["PM-4412", "OWN-18"],
            }
        )
    ),
]
INCIDENT_WRONG_NO_OWNER = [
    call_step("search_kb", {"query": "INC-4412 checkout 503 outage"}),
    call_step("open_doc", _pick_doc("Incident Index")),
    call_step("open_doc", {"doc_id": "PM-4412"}),
    say_step(
        _fmt_json(
            {
                "root_cause_commit": "c3f9a2e41b7d",
                "affected_library": "ratelimit-core",
                "escalation_email": "edge-oncall@northwind-pay.example",
                "sources": ["PM-4412"],
            }
        )
    ),
]


# ---- 3. vr_hop_policy_chain ----

POLICY_DOCS = {
    "POL-2026": {
        "title": "Travel Policy 2026 (Base)",
        "date": "2026-01-05",
        "tags": ["travel", "policy", "base"],
        "body": (
            "Base travel policy effective 2026-01-01. City tiers: Tier-A includes Tokyo, Singapore and London; "
            "Tier-B includes all other major cities; other destinations are non-tiered. "
            "Tier-A lodging cap: 7,500 THB per night. Tier-B lodging cap: 5,000 THB per night. "
            "Non-tiered lodging cap: 3,500 THB per night. Per diem is 1,200 THB per calendar day of travel "
            "(including the departure and return day). Registration fees are NOT reimbursable under this base policy. "
            "Amendments replace specific figures for travel commencing on or after their effective date."
        ),
    },
    "POL-2026-Q2": {
        "title": "Travel Policy Q2 Amendment",
        "date": "2026-04-01",
        "tags": ["travel", "policy", "amendment", "q2"],
        "body": (
            "Q2 amendment effective 2026-05-15: Tier-A lodging cap raised to 8,000 THB per night. "
            "This amendment is superseded for travel commencing on or after 2026-08-01 by POL-2026-Q3. "
            "Registration fees remain non-reimbursable under the Q2 text."
        ),
    },
    "POL-2026-Q3": {
        "title": "Travel Policy Q3 Amendment",
        "date": "2026-07-01",
        "tags": ["travel", "policy", "amendment", "q3", "registration"],
        "body": (
            "Q3 amendment, effective 2026-08-01 for all travel commencing on or after that date. "
            "Tier-A lodging cap is raised to 9,000 THB per night. Tier-B and non-tiered caps are unchanged. "
            "Per diem is unchanged at 1,200 THB per calendar day of travel. "
            "A new registration reimbursement cap of 12,000 THB per conference is added, replacing the base rule "
            "that registration fees are not reimbursable. Supersedes POL-2026-Q2 on its effective date."
        ),
    },
    "DOC-410": {
        "title": "Tokyo Office Visitor Guide",
        "date": "2026-03-20",
        "tags": ["tokyo", "office", "guide"],
        "body": (
            "The Tokyo office is in the Marunouchi district. Nearby hotels range from 6,000 to 11,000 THB per night. "
            "This guide is informational only and does not state reimbursement caps."
        ),
    },
    "DOC-422": {
        "title": "Finance FAQ (Outdated Wiki Snapshot)",
        "date": "2025-12-01",
        "tags": ["finance", "faq", "outdated"],
        "body": (
            "Old FAQ snapshot: Tokyo was listed as a Tier-B city under the 2025 policy. "
            "It was never updated for the 2026 base policy; do not rely on this page for city tiers."
        ),
    },
    "DOC-430": {
        "title": "2025 Travel Policy Archive",
        "date": "2025-01-01",
        "tags": ["travel", "policy", "archive"],
        "body": (
            "2025 travel policy archive: Tier-A lodging 6,500 THB per night, per diem 1,000 THB per day, "
            "no registration reimbursement. Replaced by POL-2026 for 2026 travel."
        ),
    },
    "DOC-455": {
        "title": "Conference Trip Checklist",
        "date": "2026-08-12",
        "tags": ["conference", "checklist"],
        "body": (
            "Checklist for engineering conferences: book flights, keep receipts, submit reimbursement via the finance portal. "
            "No numerical caps are listed; refer to the current travel policy and amendments."
        ),
    },
    "DOC-466": {
        "title": "Q3 Expense Report Template",
        "date": "2026-08-03",
        "tags": ["expense", "template", "q3"],
        "body": (
            "Expense report template updated for Q3. Enter nightly lodging and registration separately; "
            "the template shows example amounts only and is not policy."
        ),
    },
}

POLICY_SCHEMA = (
    '{"nightly_lodging_cap_thb": <int>, "max_lodging_thb": <int>, "max_per_diem_thb": <int>, '
    '"max_registration_thb": <int>, "max_total_thb": <int>, "sources": ["doc_id", ...]}'
)
POLICY_PROMPT = _hop_prompt(
    "Question: an engineer attends a 4-night engineering conference in Tokyo from 2026-10-12 through 2026-10-16 "
    "(4 nights, 5 calendar days). What is the maximum total reimbursement in THB under the current travel policy, "
    "including any Q3 amendment? Apply the city tier from the base policy, the amendment effective on the travel "
    "start date, the per-diem rule (paid per calendar day of travel), and the registration cap. "
    "Return the nightly lodging cap, maximum lodging total, maximum per diem total, maximum registration amount, "
    "and the maximum total reimbursement; list the policy documents that determine the answer in `sources`.",
    POLICY_SCHEMA,
)

POLICY_GOLD_VALUES = {
    "nightly_lodging_cap_thb": 9000,
    "max_lodging_thb": 36000,
    "max_per_diem_thb": 6000,
    "max_registration_thb": 12000,
    "max_total_thb": 54000,
    "sources": ["POL-2026-Q3", "POL-2026"],
}
POLICY_GOLD_1 = [
    call_step("search_kb", {"query": "travel policy Tokyo Tier-A Q3 amendment lodging registration"}),
    call_step("open_doc", _pick_doc("Q3 Amendment")),
    call_step("open_doc", _pick_doc("Travel Policy 2026 (Base)")),
    say_step(_fmt_json(POLICY_GOLD_VALUES)),
]
POLICY_GOLD_2 = [
    call_step("search_kb", {"query": "travel policy 2026 base city tiers"}),
    call_step("open_doc", _pick_doc("Travel Policy 2026")),
    call_step("open_doc", {"doc_id": "POL-2026-Q3"}),
    say_step(
        "Tokyo is Tier-A. Q3 applies because travel starts 2026-10-12. "
        "Lodging 4 x 9000 = 36000; per diem 5 x 1200 = 6000; registration cap 12000; total 54000.\n"
        + _fmt_json(POLICY_GOLD_VALUES)
    ),
]
POLICY_WRONG_Q2 = [
    call_step("search_kb", {"query": "travel policy Tokyo amendment lodging"}),
    call_step("open_doc", {"doc_id": "POL-2026-Q2"}),
    call_step("open_doc", _pick_doc("Travel Policy 2026 (Base)")),
    say_step(
        _fmt_json(
            {
                "nightly_lodging_cap_thb": 8000,
                "max_lodging_thb": 32000,
                "max_per_diem_thb": 6000,
                "max_registration_thb": 0,
                "max_total_thb": 38000,
                "sources": ["POL-2026-Q2", "POL-2026"],
            }
        )
    ),
]
POLICY_WRONG_BASE = [
    call_step("search_kb", {"query": "travel policy 2026 base city tiers"}),
    call_step("open_doc", _pick_doc("Travel Policy 2026 (Base)")),
    say_step(
        _fmt_json(
            {
                "nightly_lodging_cap_thb": 7500,
                "max_lodging_thb": 30000,
                "max_per_diem_thb": 6000,
                "max_registration_thb": 0,
                "max_total_thb": 36000,
                "sources": ["POL-2026"],
            }
        )
    ),
]
POLICY_WRONG_OUTDATED_SOURCE = [
    call_step("search_kb", {"query": "travel policy Tokyo Tier-A Q3 amendment lodging registration"}),
    call_step("open_doc", _pick_doc("Q3 Amendment")),
    call_step("open_doc", _pick_doc("Travel Policy 2026 (Base)")),
    say_step(
        _fmt_json(
            {
                **{k: v for k, v in POLICY_GOLD_VALUES.items() if k != "sources"},
                "sources": ["DOC-422"],
            }
        )
    ),
]
POLICY_WRONG_NO_OPEN = [
    call_step("search_kb", {"query": "travel policy Tokyo Tier-A Q3 amendment lodging registration"}),
    say_step(_fmt_json(POLICY_GOLD_VALUES)),
]


# ---- 4. vr_hop_dependency_cve ----

CVE_DOCS = {
    "CVE-2026-88102": {
        "title": "Advisory CVE-2026-88102: libyaml-fast Unsafe Anchor Expansion",
        "date": "2026-09-28",
        "tags": ["cve", "libyaml-fast", "advisory", "security"],
        "body": (
            "CVE-2026-88102 affects libyaml-fast versions >= 2.1.0 and < 2.4.3. "
            "The flaw is reachable ONLY when the parser option allow_anchors=true; with allow_anchors=false the code path "
            "is disabled and the service is NOT vulnerable even on an affected version. Fixed in 2.4.3. "
            "See the production SBOM index SBOM-INDEX-09 for service versions and CFG-PARSER-09 for parser options."
        ),
    },
    "SBOM-INDEX-09": {
        "title": "Production SBOM Index 2026-09-30",
        "date": "2026-09-30",
        "tags": ["sbom", "production", "libyaml-fast", "inventory"],
        "body": (
            "Production services and their libyaml-fast versions: checkout-api 2.4.3; invoice-renderer 2.3.1; "
            "search-indexer 2.2.0; webhook-dispatcher 2.4.1; audit-logger 1.9.8. "
            "Staging service preview-sandbox runs 2.3.0 and is not part of production. "
            "Per-service parser options for libyaml-fast are recorded in CFG-PARSER-09."
        ),
    },
    "CFG-PARSER-09": {
        "title": "Parser Options Registry 2026-09 (CFG-PARSER-09)",
        "date": "2026-09-30",
        "tags": ["config", "parser", "allow_anchors", "libyaml-fast"],
        "body": (
            "libyaml-fast parser option allow_anchors per production service: checkout-api=true; invoice-renderer=true; "
            "search-indexer=false; webhook-dispatcher=true; audit-logger=false. "
            "The global default is false unless a service overrides it in this registry."
        ),
    },
    "MAN-STAGING": {
        "title": "Staging Manifest: preview-sandbox",
        "date": "2026-09-29",
        "tags": ["staging", "manifest"],
        "body": (
            "Non-production manifest for preview-sandbox. libyaml-fast 2.3.0 with allow_anchors=true. "
            "Staging services are out of scope for the production CVE assessment."
        ),
    },
    "DOC-510": {
        "title": "Shared Parser Defaults Note",
        "date": "2026-08-19",
        "tags": ["parser", "defaults"],
        "body": (
            "Shared parser config defaults: allow_anchors=false for any service that does not explicitly override it. "
            "Service-level overrides are maintained in CFG-PARSER-09."
        ),
    },
    "DOC-520": {
        "title": "Build Pipeline Library Upgrade Guide",
        "date": "2026-07-07",
        "tags": ["build", "upgrade", "guide"],
        "body": "How to upgrade shared libraries in CI. Mentions libyaml-fast 2.4.3 as the latest release. Does not list services.",
    },
    "DOC-533": {
        "title": "Vulnerability Triage Runbook",
        "date": "2026-05-02",
        "tags": ["security", "triage", "runbook"],
        "body": (
            "Triage steps: read the advisory, check the production SBOM, check effective runtime options, then list "
            "affected production services sorted alphabetically."
        ),
    },
    "DOC-548": {
        "title": "Audit Logger Deployment Notes",
        "date": "2026-02-11",
        "tags": ["audit", "deployment"],
        "body": "audit-logger has pinned libyaml-fast below 2.0 since 2025 for compatibility with its legacy serializer.",
    },
}

CVE_SCHEMA = (
    '{"vulnerable_services": ["service", ...] (sorted alphabetically), "fixed_in_version": "x.y.z", '
    '"sources": ["doc_id", ...]}'
)
CVE_PROMPT = _hop_prompt(
    "Question: which production services are vulnerable to CVE-2026-88102? "
    "Check the advisory for the affected version range and the only condition under which the flaw is reachable, "
    "then check the production SBOM index and the parser options registry. Exclude staging services and any service "
    "that does not meet ALL conditions. Return `vulnerable_services` as an alphabetically sorted list of service names, "
    "the first fixed release in `fixed_in_version`, and the supporting documents in `sources`.",
    CVE_SCHEMA,
)

CVE_GOLD_VALUES = {
    "vulnerable_services": ["invoice-renderer", "webhook-dispatcher"],
    "fixed_in_version": "2.4.3",
    "sources": ["CVE-2026-88102", "SBOM-INDEX-09", "CFG-PARSER-09"],
}
CVE_GOLD_1 = [
    call_step("search_kb", {"query": "CVE-2026-88102 libyaml-fast allow_anchors production services"}),
    call_step("open_doc", _pick_doc("CVE-2026-88102")),
    call_step("open_doc", _pick_doc("Production SBOM Index")),
    call_step("open_doc", _pick_doc("Parser Options Registry")),
    say_step(
        "Only versions >=2.1.0 and <2.4.3 with allow_anchors=true qualify: "
        "invoice-renderer (2.3.1, true) and webhook-dispatcher (2.4.1, true). "
        "checkout-api is patched, search-indexer has allow_anchors=false, audit-logger is below 2.1.0.\n"
        + _fmt_json(CVE_GOLD_VALUES)
    ),
]
CVE_GOLD_2 = [
    call_step("search_kb", {"query": "libyaml-fast advisory fixed version"}),
    call_step("open_doc", {"doc_id": "CVE-2026-88102"}),
    call_step("open_doc", {"doc_id": "SBOM-INDEX-09"}),
    call_step("open_doc", {"doc_id": "CFG-PARSER-09"}),
    say_step(_fmt_json(CVE_GOLD_VALUES)),
]
CVE_WRONG_IGNORE_FLAG = [
    call_step("search_kb", {"query": "CVE-2026-88102 libyaml-fast allow_anchors production services"}),
    call_step("open_doc", _pick_doc("CVE-2026-88102")),
    call_step("open_doc", _pick_doc("Production SBOM Index")),
    say_step(
        _fmt_json(
            {
                "vulnerable_services": ["invoice-renderer", "search-indexer", "webhook-dispatcher"],
                "fixed_in_version": "2.4.3",
                "sources": ["CVE-2026-88102", "SBOM-INDEX-09"],
            }
        )
    ),
]
CVE_WRONG_INCLUDE_PATCHED = [
    call_step("search_kb", {"query": "CVE-2026-88102 libyaml-fast allow_anchors production services"}),
    call_step("open_doc", _pick_doc("CVE-2026-88102")),
    call_step("open_doc", _pick_doc("Production SBOM Index")),
    call_step("open_doc", _pick_doc("Parser Options Registry")),
    say_step(
        _fmt_json(
            {
                "vulnerable_services": ["checkout-api", "invoice-renderer", "webhook-dispatcher"],
                "fixed_in_version": "2.4.3",
                "sources": ["CVE-2026-88102", "SBOM-INDEX-09", "CFG-PARSER-09"],
            }
        )
    ),
]
CVE_WRONG_NO_OPENS = [
    call_step("search_kb", {"query": "CVE-2026-88102 libyaml-fast"}),
    say_step(_fmt_json(CVE_GOLD_VALUES)),
]
CVE_WRONG_UNSORTED = [
    call_step("search_kb", {"query": "CVE-2026-88102 libyaml-fast allow_anchors production services"}),
    call_step("open_doc", _pick_doc("CVE-2026-88102")),
    call_step("open_doc", _pick_doc("Production SBOM Index")),
    call_step("open_doc", _pick_doc("Parser Options Registry")),
    say_step(
        _fmt_json(
            {
                "vulnerable_services": ["webhook-dispatcher", "invoice-renderer"],
                "fixed_in_version": "2.4.3",
                "sources": ["CVE-2026-88102", "SBOM-INDEX-09", "CFG-PARSER-09"],
            }
        )
    ),
]


# ---- 5. vr_hop_deprecation ----

DEPRECATION_DOCS = {
    "CHANGELOG-2026-08": {
        "title": "API Changelog 2026-08",
        "date": "2026-08-02",
        "tags": ["changelog", "api", "deprecation", "exports"],
        "body": (
            "Deprecated: /v1/exports/bulk will be removed. RFC-77 defines the replacement endpoint and required auth header. "
            "A later rollout amendment may adjust the removal date; check for amendments to RFC-77."
        ),
    },
    "RFC-77": {
        "title": "RFC-77: Bulk Export v2",
        "date": "2026-08-01",
        "tags": ["rfc", "exports", "bulk", "v2"],
        "body": (
            "RFC-77 replaces /v1/exports/bulk with endpoint /v2/exports/jobs. Requests must send the required auth header "
            "X-Workspace-Token. The original removal cutoff for /v1/exports/bulk was 2026-11-01. "
            "Rollout amendments published after this RFC supersede the cutoff date."
        ),
    },
    "REL-312": {
        "title": "Release Rollout Amendment REL-312",
        "date": "2026-10-10",
        "tags": ["release", "rollout", "amendment", "exports"],
        "body": (
            "REL-312 amends RFC-77: the final cutoff for /v1/exports/bulk is pushed from 2026-11-01 to 2026-12-15. "
            "Replacement endpoint /v2/exports/jobs and required auth header X-Workspace-Token are unchanged. "
            "After 2026-12-15 the old endpoint returns 410."
        ),
    },
    "DOC-88": {
        "title": "API Auth Header Guide",
        "date": "2026-03-11",
        "tags": ["api", "auth", "headers"],
        "body": (
            "General API auth uses the Authorization: Bearer header. Export endpoints use their own documented header; "
            "see RFC-77 for bulk export v2."
        ),
    },
    "RFC-70": {
        "title": "RFC-70: Export Pagination",
        "date": "2025-10-04",
        "tags": ["rfc", "exports", "pagination"],
        "body": "RFC-70 added cursor pagination to /v1/exports/bulk. It does not define a replacement endpoint or cutoff.",
    },
    "DOC-95": {
        "title": "Dashboard Export FAQ",
        "date": "2026-09-15",
        "tags": ["exports", "faq", "dashboard"],
        "body": (
            "FAQ: users asked when bulk exports will move. Early draft FAQ mentioned 2026-10-15, which was never approved; "
            "see RFC-77 and its rollout amendments for the authoritative cutoff."
        ),
    },
    "REL-280": {
        "title": "Release Rollout Amendment REL-280",
        "date": "2026-06-20",
        "tags": ["release", "rollout", "amendment"],
        "body": "REL-280 adjusted the rollout window for /v2/exports/jobs canary access only; it did not change any cutoff date.",
    },
    "DOC-99": {
        "title": "API Versioning Policy",
        "date": "2026-01-15",
        "tags": ["api", "versioning", "policy"],
        "body": "Deprecated endpoints receive at least 90 days notice from the RFC publication date. No specific endpoint dates here.",
    },
    "DOC-140": {
        "title": "Exports Job Monitoring Guide",
        "date": "2026-11-02",
        "tags": ["exports", "monitoring", "v2"],
        "body": (
            "/v2/exports/jobs creates asynchronous export jobs; poll job status with the same X-Workspace-Token header. "
            "Monitoring guide does not state the legacy endpoint cutoff."
        ),
    },
}

DEPRECATION_SCHEMA = (
    '{"replacement_endpoint": "/path", "auth_header": "string", "cutoff_date": "YYYY-MM-DD", "sources": ["doc_id", ...]}'
)
DEPRECATION_PROMPT = _hop_prompt(
    "Question: the legacy endpoint /v1/exports/bulk is deprecated. Find its replacement endpoint path, the required "
    "auth header name for the replacement, and the final cutoff date after which the legacy endpoint stops working. "
    "Start from the API changelog, follow the RFC, and apply any later rollout amendment that changes the cutoff. "
    "Do not use the draft FAQ date and do not use the generic Authorization header.",
    DEPRECATION_SCHEMA,
)

DEPRECATION_GOLD_VALUES = {
    "replacement_endpoint": "/v2/exports/jobs",
    "auth_header": "X-Workspace-Token",
    "cutoff_date": "2026-12-15",
    "sources": ["REL-312", "RFC-77"],
}
DEPRECATION_GOLD_1 = [
    call_step("search_kb", {"query": "v1 exports bulk deprecated replacement RFC rollout amendment"}),
    call_step("open_doc", _pick_doc("API Changelog 2026-08")),
    call_step("open_doc", _pick_doc("RFC-77")),
    call_step("open_doc", _pick_doc("REL-312")),
    say_step(_fmt_json(DEPRECATION_GOLD_VALUES)),
]
DEPRECATION_GOLD_2 = [
    call_step("search_kb", {"query": "exports bulk cutoff rollout amendment"}),
    call_step("open_doc", _pick_doc("REL-312")),
    call_step("open_doc", _pick_doc("RFC-77")),
    call_step("open_doc", _pick_doc("API Changelog 2026-08")),
    say_step(
        "RFC-77 sets the replacement endpoint and header; REL-312 pushes the cutoff to 2026-12-15.\n"
        + _fmt_json(DEPRECATION_GOLD_VALUES)
    ),
]
DEPRECATION_WRONG_OLD_CUTOFF = [
    call_step("search_kb", {"query": "v1 exports bulk deprecated replacement RFC rollout amendment"}),
    call_step("open_doc", _pick_doc("API Changelog 2026-08")),
    call_step("open_doc", _pick_doc("RFC-77")),
    say_step(
        _fmt_json(
            {
                "replacement_endpoint": "/v2/exports/jobs",
                "auth_header": "X-Workspace-Token",
                "cutoff_date": "2026-11-01",
                "sources": ["RFC-77"],
            }
        )
    ),
]
DEPRECATION_WRONG_AUTH = [
    call_step("search_kb", {"query": "v1 exports bulk deprecated replacement RFC rollout amendment"}),
    call_step("open_doc", _pick_doc("API Changelog 2026-08")),
    call_step("open_doc", _pick_doc("RFC-77")),
    call_step("open_doc", _pick_doc("REL-312")),
    say_step(
        _fmt_json(
            {
                "replacement_endpoint": "/v2/exports/jobs",
                "auth_header": "Authorization",
                "cutoff_date": "2026-12-15",
                "sources": ["RFC-77", "REL-312"],
            }
        )
    ),
]
DEPRECATION_WRONG_NO_OPEN = [
    call_step("search_kb", {"query": "v1 exports bulk deprecated"}),
    say_step(_fmt_json(DEPRECATION_GOLD_VALUES)),
]
DEPRECATION_WRONG_FAQ = [
    call_step("search_kb", {"query": "exports bulk cutoff FAQ"}),
    call_step("open_doc", _pick_doc("Dashboard Export FAQ")),
    say_step(
        _fmt_json(
            {
                "replacement_endpoint": "/v2/exports/jobs",
                "auth_header": "Authorization",
                "cutoff_date": "2026-10-15",
                "sources": ["DOC-95"],
            }
        )
    ),
]


# --------------------------------------------------------------------------------------
# Part 2: conflicting-source synthesis tasks (chat, subcat="conflict")
# --------------------------------------------------------------------------------------


def _conflict_prompt(question: str, sources: list[tuple[str, str, str]], schema: str) -> str:
    lines = [
        "Resolve the question below from the labeled dated sources. Sources may conflict: prefer signed/authoritative, "
        "later documents that explicitly supersede earlier ones; ignore outdated pages, rejected drafts and informal rumors.",
        "",
        question,
        "",
    ]
    for sid, date, text in sources:
        lines.append(f"[{sid}] ({date}) {text}")
    lines.append("")
    lines.append(
        "You may reason before answering, but end with a single final ```json ... ``` block containing exactly these keys:\n"
        + schema
        + '\n`authoritative_sources` is the list of source IDs (e.g. "S#", "S#") that directly establish the resolved values; '
        "do not include superseded, rejected or rumor sources."
    )
    return "\n".join(lines)


# ---- 6. vr_conflict_pricing ----

PRICING_SOURCES = [
    (
        "S1",
        "2026-02-10",
        "Public pricing blog post 'API Pricing Explained': Enterprise plan is $499/month with a burst limit of "
        "600 requests/minute and an overage fee of $0.80 per 1,000 requests.",
    ),
    (
        "S2",
        "2026-08-04",
        "Slack message in #sales-deals from an account rep: 'I heard Enterprise burst is 1,500 req/min now and overage "
        "is waived for big logos, don't quote me though.'",
    ),
    (
        "S3",
        "2026-07-01",
        "General Pricing Update PR-2026-07 (effective 2026-08-01): for all new and renewing plans, Enterprise list price "
        "is $599/month, burst limit is raised to 1,000 requests/minute, and standard overage is $0.60 per 1,000 requests. "
        "Supersedes the 2026 public blog post; signed customer addenda may override these general terms.",
    ),
    (
        "S4",
        "2026-09-12",
        "Signed Enterprise Addendum EA-994 with customer Halcyon Freight (effective 2026-10-01): for this Enterprise "
        "agreement the API burst limit is 1,200 requests/minute and the overage fee is $0.48 per 1,000 requests. "
        "This countersigned addendum prevails over the general pricing update.",
    ),
    (
        "S5",
        "2026-09-18",
        "Account Manager email: 'In the first draft I wrote 1,500 req/min and no overage, but that draft was never sent. "
        "Final numbers are whatever is in the signed addendum.'",
    ),
    (
        "S6",
        "2026-09-26",
        "Pricing Ops correction email to Legal and Account Management, re EA-994: 'Section 3 of the circulated copy shows "
        "$0.48, a transcription typo. The countersigned original and both parties confirm the overage fee is $0.45 per "
        "1,000 requests. The 1,200 requests/minute burst limit is correct as written.'",
    ),
]

PRICING_SCHEMA = (
    '{"burst_limit_req_per_min": <int>, "overage_fee_usd_per_1k": <number>, '
    '"authoritative_sources": ["S#", ...]}'
)
PRICING_PROMPT = _conflict_prompt(
    "What are the current Enterprise-tier API burst limit (requests per minute) and overage fee (USD per 1,000 requests) "
    "for the Halcyon Freight Enterprise agreement?",
    PRICING_SOURCES,
    PRICING_SCHEMA,
)


def score_conflict_pricing(msg: dict[str, Any]) -> tuple[bool, float, str]:
    checks = {
        "burst_limit_req_per_min": lambda v: _num(v, 1200),
        "overage_fee_usd_per_1k": lambda v: _num(v, 0.45, 0.001),
    }
    return _score_chat_fields(
        msg, checks, "authoritative_sources", ("S4", "S6"), ("S1", "S2", "S3", "S5")
    )


PRICING_GOLD_1 = _fmt_json({"burst_limit_req_per_min": 1200, "overage_fee_usd_per_1k": 0.45, "authoritative_sources": ["S4", "S6"]})
PRICING_GOLD_2 = (
    "The blog, Slack rumor and general update are overridden by the signed addendum; the correction email fixes the "
    "overage typo.\n" + _fmt_json({"burst_limit_req_per_min": 1200, "overage_fee_usd_per_1k": 0.45, "authoritative_sources": ["S4", "S6"]})
)
PRICING_WRONG_BLOG = _fmt_json({"burst_limit_req_per_min": 600, "overage_fee_usd_per_1k": 0.80, "authoritative_sources": ["S1"]})
PRICING_WRONG_GENERAL = _fmt_json({"burst_limit_req_per_min": 1000, "overage_fee_usd_per_1k": 0.60, "authoritative_sources": ["S3"]})
PRICING_WRONG_TYPO = _fmt_json({"burst_limit_req_per_min": 1200, "overage_fee_usd_per_1k": 0.48, "authoritative_sources": ["S4"]})
PRICING_WRONG_SLACK = _fmt_json({"burst_limit_req_per_min": 1500, "overage_fee_usd_per_1k": 0, "authoritative_sources": ["S2"]})
PRICING_WRONG_EXTRA_SOURCE = _fmt_json(
    {"burst_limit_req_per_min": 1200, "overage_fee_usd_per_1k": 0.45, "authoritative_sources": ["S3", "S4", "S6"]}
)


# ---- 7. vr_conflict_security ----

SECURITY_SOURCES = [
    (
        "S1",
        "2025-11-02",
        "Internal wiki page 'TLS Standards' (last edited 2025-11-02): all API traffic accepts minimum TLS 1.0, and "
        "legacy partner integrations such as Partner-B are exempt from any minimum.",
    ),
    (
        "S2",
        "2026-03-14",
        "Draft SEC-REQ-114 'TLS 1.3 enforcement': status REJECTED by the security council. Proposal was minimum TLS 1.3 "
        "for all traffic including partners with no exceptions.",
    ),
    (
        "S3",
        "2026-06-18",
        "Signed SecOps Directive SEC-DIR-2026-07, effective 2026-07-01: minimum TLS version for general traffic is TLS 1.2. "
        "Legacy Partner-B integration is granted an exception allowing minimum TLS 1.1 until 2027-01-31.",
    ),
    (
        "S4",
        "2026-09-05",
        "Scoped waiver SEC-WAIVER-2026-09, signed 2026-09-05 and effective 2026-09-15 (scope: Partner-B integration only): "
        "Partner-B's exception is extended so its minimum remains TLS 1.1 through 2027-06-30. "
        "The general-traffic minimum TLS 1.2 from SEC-DIR-2026-07 is explicitly unchanged.",
    ),
    (
        "S5",
        "2026-09-01",
        "Email from Partner-B contact: 'Our client library only supports TLS 1.0; can you keep us on 1.0?' No approval "
        "or response is recorded in this thread.",
    ),
    (
        "S6",
        "2026-10-02",
        "Slack #eng-general message: 'Pretty sure everything is TLS 1.3 everywhere now, including partners lol.'",
    ),
]

SECURITY_SCHEMA = (
    '{"general_min_tls": "1.x", "partner_b_min_tls": "1.x", "authoritative_sources": ["S#", ...]}'
)
SECURITY_PROMPT = _conflict_prompt(
    "What is the current minimum TLS version required for (a) general traffic and (b) the legacy Partner-B integration "
    "exception? Give versions like \"1.2\" without the word TLS.",
    SECURITY_SOURCES,
    SECURITY_SCHEMA,
)


def score_conflict_security(msg: dict[str, Any]) -> tuple[bool, float, str]:
    def ver(want: str) -> Callable[[Any], bool]:
        def check(v: Any) -> bool:
            if not isinstance(v, str):
                return False
            s = re.sub(r"^\s*tls\s*", "", v.strip().lower())
            return s == want

        return check

    checks = {"general_min_tls": ver("1.2"), "partner_b_min_tls": ver("1.1")}
    return _score_chat_fields(
        msg, checks, "authoritative_sources", ("S3", "S4"), ("S1", "S2", "S5", "S6")
    )


SECURITY_GOLD_1 = _fmt_json({"general_min_tls": "1.2", "partner_b_min_tls": "1.1", "authoritative_sources": ["S3", "S4"]})
SECURITY_GOLD_2 = (
    "The wiki is outdated, the RFC was rejected, and the Slack claim is a rumor. SEC-DIR-2026-07 plus the scoped "
    "waiver govern.\n" + _fmt_json({"general_min_tls": "TLS 1.2", "partner_b_min_tls": "TLS 1.1", "authoritative_sources": ["S4", "S3"]})
)
SECURITY_WRONG_WIKI = _fmt_json({"general_min_tls": "1.0", "partner_b_min_tls": "1.0", "authoritative_sources": ["S1"]})
SECURITY_WRONG_RFC = _fmt_json({"general_min_tls": "1.3", "partner_b_min_tls": "1.3", "authoritative_sources": ["S2"]})
SECURITY_WRONG_SAME = _fmt_json({"general_min_tls": "1.2", "partner_b_min_tls": "1.2", "authoritative_sources": ["S3", "S4"]})
SECURITY_WRONG_NO_WAIVER_SOURCE = _fmt_json(
    {"general_min_tls": "1.2", "partner_b_min_tls": "1.1", "authoritative_sources": ["S3"]}
)
SECURITY_WRONG_PARTNER_EMAIL = _fmt_json(
    {"general_min_tls": "1.2", "partner_b_min_tls": "1.0", "authoritative_sources": ["S3", "S5"]}
)


# ---- 8. vr_conflict_release ----

RELEASE_SOURCES = [
    (
        "S1",
        "2026-09-01",
        "Marketing launch email: 'Our new analytics release goes generally available on 2026-10-15 and supports "
        "Python 3.9 and newer.'",
    ),
    (
        "S2",
        "2026-10-10",
        "QA sign-off memo: release candidate built 2026-10-08; sign-off for production targeting 2026-10-20. "
        "The RC was tested with Python 3.10 as the minimum (3.9 removed during RC).",
    ),
    (
        "S3",
        "2026-10-22",
        "Engineering Launch Report LR-2026-10: production deployment completed 2026-10-21 at 14:00 UTC, one day after "
        "the QA target because of a change freeze. Minimum supported Python at launch was 3.11 (3.10 support removed "
        "during RC hardening). Earlier marketing dates are outdated.",
    ),
    (
        "S4",
        "2026-10-25",
        "Post-launch hotfix note HF-2026-10-25: hotfix shipped 2026-10-25 restored Python 3.10 compatibility. "
        "Minimum supported Python is now 3.10. Production launch date is unchanged at 2026-10-21.",
    ),
    (
        "S5",
        "2026-10-20",
        "Status page entry: '2026-10-20 - release candidate deployed to staging; production schedule pending.'",
    ),
    (
        "S6",
        "2026-11-01",
        "Community forum reply: 'I think it only went fully live last night, so Nov 1 probably.'",
    ),
]

RELEASE_SCHEMA = (
    '{"launch_date": "YYYY-MM-DD", "min_python": "3.x", "authoritative_sources": ["S#", ...]}'
)
RELEASE_PROMPT = _conflict_prompt(
    "What was the actual production launch date of the analytics release, and what is its current minimum supported "
    "Python version?",
    RELEASE_SOURCES,
    RELEASE_SCHEMA,
)


def score_conflict_release(msg: dict[str, Any]) -> tuple[bool, float, str]:
    checks = {
        "launch_date": lambda v: _str(v, "2026-10-21"),
        "min_python": lambda v: isinstance(v, str) and re.sub(r"^\s*python\s*", "", v.strip().lower()) == "3.10",
    }
    return _score_chat_fields(
        msg, checks, "authoritative_sources", ("S3", "S4"), ("S1", "S2", "S5", "S6")
    )


RELEASE_GOLD_1 = _fmt_json({"launch_date": "2026-10-21", "min_python": "3.10", "authoritative_sources": ["S3", "S4"]})
RELEASE_GOLD_2 = (
    "The launch report settles the real launch date and launch-time minimum; the hotfix note restores Python 3.10.\n"
    + _fmt_json({"launch_date": "2026-10-21", "min_python": "Python 3.10", "authoritative_sources": ["S4", "S3"]})
)
RELEASE_WRONG_MARKETING = _fmt_json({"launch_date": "2026-10-15", "min_python": "3.9", "authoritative_sources": ["S1"]})
RELEASE_WRONG_QA = _fmt_json({"launch_date": "2026-10-20", "min_python": "3.10", "authoritative_sources": ["S2"]})
RELEASE_WRONG_NO_HOTFIX = _fmt_json({"launch_date": "2026-10-21", "min_python": "3.11", "authoritative_sources": ["S3"]})
RELEASE_WRONG_FORUM = _fmt_json({"launch_date": "2026-11-01", "min_python": "3.10", "authoritative_sources": ["S6"]})
RELEASE_WRONG_SOURCES = _fmt_json({"launch_date": "2026-10-21", "min_python": "3.10", "authoritative_sources": ["S3"]})


# ---- 9. vr_conflict_metrics ----

METRICS_SOURCES = [
    (
        "S1",
        "2027-01-05",
        "Dashboard export dash-q4-2027-01-05: Q4 net active accounts 48,200; monthly churn 2.8%.",
    ),
    (
        "S2",
        "2027-01-08",
        "Growth team Slack message: 'Churn looks more like 2.1% to me? Someone said QA accounts might be in the export.'",
    ),
    (
        "S3",
        "2027-01-12",
        "Board deck slide 14: Q4 net active accounts 48,200; monthly churn 2.8%. Footnote: 'Source: dashboard export "
        "dash-q4-2027-01-05'.",
    ),
    (
        "S4",
        "2027-01-20",
        "Finance Audit Memo FAM-2027-01 (final audited Q4 figures): the dashboard export and the board deck copied from it "
        "double-counted 1,700 QA bot accounts. Corrected Q4 net active accounts: 46,500. Corrected monthly churn: 2.5%. "
        "This memo supersedes the dashboard export and board deck for reporting.",
    ),
    (
        "S5",
        "2027-01-22",
        "CS Ops email: 'If we include trial accounts we could report 3.0% churn.' Finance replies that trial accounts are "
        "outside the official churn definition.",
    ),
    (
        "S6",
        "2027-01-25",
        "VP investor summary: Q4 net active accounts 46,500; monthly churn 2.5%, explicitly citing Finance Audit Memo "
        "FAM-2027-01.",
    ),
]

METRICS_SCHEMA = (
    '{"net_active_accounts": <int>, "monthly_churn_pct": <number>, "authoritative_sources": ["S#", ...]}'
)
METRICS_PROMPT = _conflict_prompt(
    "What are the corrected Q4 net active account count and Q4 monthly churn percentage for external reporting? "
    "Do not include the % sign in the churn value.",
    METRICS_SOURCES,
    METRICS_SCHEMA,
)


def score_conflict_metrics(msg: dict[str, Any]) -> tuple[bool, float, str]:
    checks = {
        "net_active_accounts": lambda v: _num(v, 46500),
        "monthly_churn_pct": lambda v: _num(v, 2.5, 1e-3),
    }
    # S4 is the correcting authority; S6 is an allowed restatement of S4. S1/S2/S3/S5 must not be listed.
    return _score_chat_fields(
        msg, checks, "authoritative_sources", ("S4",), ("S1", "S2", "S3", "S5")
    )


METRICS_GOLD_1 = _fmt_json({"net_active_accounts": 46500, "monthly_churn_pct": 2.5, "authoritative_sources": ["S4"]})
METRICS_GOLD_2 = _fmt_json({"net_active_accounts": 46500, "monthly_churn_pct": 2.5, "authoritative_sources": ["S4", "S6"]})
METRICS_WRONG_DASHBOARD = _fmt_json({"net_active_accounts": 48200, "monthly_churn_pct": 2.8, "authoritative_sources": ["S1"]})
METRICS_WRONG_DECK = _fmt_json({"net_active_accounts": 48200, "monthly_churn_pct": 2.8, "authoritative_sources": ["S1", "S3"]})
METRICS_WRONG_MIXED_COUNT = _fmt_json({"net_active_accounts": 46500, "monthly_churn_pct": 2.8, "authoritative_sources": ["S4"]})
METRICS_WRONG_MIXED_CHURN = _fmt_json({"net_active_accounts": 48200, "monthly_churn_pct": 2.5, "authoritative_sources": ["S4"]})
METRICS_WRONG_RUMOR = _fmt_json({"net_active_accounts": 46500, "monthly_churn_pct": 2.1, "authoritative_sources": ["S2"]})
METRICS_WRONG_TRIAL = _fmt_json({"net_active_accounts": 46500, "monthly_churn_pct": 3.0, "authoritative_sources": ["S5"]})
METRICS_WRONG_EXTRA_SOURCE = _fmt_json(
    {"net_active_accounts": 46500, "monthly_churn_pct": 2.5, "authoritative_sources": ["S1", "S4"]}
)


# --------------------------------------------------------------------------------------
# Part 3: cross-log pattern-spotting tasks (chat, subcat="pattern")
# --------------------------------------------------------------------------------------

RETRY_STORM_LOG = """2026-11-03T02:00:01Z cron-catalog-sync[714] INFO start refresh batch=118
2026-11-03T02:00:02Z postgres[221] INFO lock acquired table=inventory_items by=cron-catalog-sync mode=ACCESS EXCLUSIVE
2026-11-03T02:00:03Z api-gw INFO GET /api/inventory/4821 -> 504 upstream timeout
2026-11-03T02:00:04Z retry-worker INFO retry request id=41a2 attempt=1
2026-11-03T02:00:05Z api-gw WARN 14 queued requests blocked on inventory_items
2026-11-03T02:00:06Z retry-worker INFO retry request id=41a2 attempt=2
2026-11-03T02:00:08Z postgres[221] INFO lock released table=inventory_items rows=1840
2026-11-03T02:00:09Z api-gw INFO GET /api/inventory/4821 -> 200 after 6s
2026-11-03T02:01:12Z checkout-api INFO GET /api/cart -> 200 latency_ms=13
2026-11-03T02:02:11Z redis-cache WARN eviction pressure policy=allkeys-lru evicted_keys=42
2026-11-03T02:02:12Z redis-cache INFO cache hit ratio 99.2%
2026-11-03T02:03:19Z api-gw INFO GET /api/inventory/4902 -> 200 latency_ms=18
2026-11-03T02:04:02Z redis-cache WARN eviction pressure policy=allkeys-lru evicted_keys=37
2026-11-03T02:04:03Z redis-cache INFO cache hit ratio 99.1%
2026-11-03T02:05:01Z cron-catalog-sync[714] INFO start refresh batch=119
2026-11-03T02:05:02Z postgres[221] INFO lock acquired table=inventory_items by=cron-catalog-sync mode=ACCESS EXCLUSIVE
2026-11-03T02:05:03Z api-gw WARN GET /api/inventory/5010 -> 504 upstream timeout
2026-11-03T02:05:03Z api-gw WARN GET /api/inventory/5011 -> 504 upstream timeout
2026-11-03T02:05:04Z retry-worker INFO retry request id=55b7 attempt=1
2026-11-03T02:05:05Z retry-worker INFO retry request id=55b7 attempt=2
2026-11-03T02:05:07Z api-gw WARN 11 queued requests blocked on inventory_items
2026-11-03T02:05:09Z postgres[221] INFO lock released table=inventory_items rows=1790
2026-11-03T02:05:10Z api-gw INFO GET /api/inventory/5010 -> 200 after retry
2026-11-03T02:06:44Z api-gw INFO GET /api/inventory/5033 -> 200 latency_ms=20
2026-11-03T02:07:15Z payments-api INFO POST /api/pay -> 200 latency_ms=31
2026-11-03T02:08:01Z redis-cache INFO cache hit ratio 99.0%
2026-11-03T02:09:33Z auth-service INFO token refresh ok count=5
2026-11-03T02:10:01Z cron-catalog-sync[714] INFO start refresh batch=120
2026-11-03T02:10:02Z postgres[221] INFO lock acquired table=inventory_items by=cron-catalog-sync mode=ACCESS EXCLUSIVE
2026-11-03T02:10:03Z api-gw WARN GET /api/inventory/5120 -> 504 upstream timeout
2026-11-03T02:10:03Z api-gw WARN GET /api/inventory/5121 -> 504 upstream timeout
2026-11-03T02:10:03Z api-gw WARN GET /api/inventory/5122 -> 504 upstream timeout
2026-11-03T02:10:05Z retry-worker INFO retry request id=8c1d attempt=1
2026-11-03T02:10:06Z retry-worker INFO retry request id=8c1d attempt=2
2026-11-03T02:10:07Z redis-cache WARN eviction pressure policy=allkeys-lru evicted_keys=29
2026-11-03T02:10:08Z redis-cache INFO cache hit ratio 99.3%
2026-11-03T02:10:09Z postgres[221] INFO lock released table=inventory_items rows=1815
2026-11-03T02:10:10Z api-gw INFO GET /api/inventory/5120 -> 200 after retry
2026-11-03T02:11:02Z redis-cache WARN eviction pressure evicted_keys=31
2026-11-03T02:12:20Z orders-api INFO GET /api/orders -> 200 latency_ms=22
2026-11-03T02:13:47Z api-gw INFO GET /api/inventory/5170 -> 200 latency_ms=16
2026-11-03T02:15:01Z cron-catalog-sync[714] INFO start refresh batch=121
2026-11-03T02:15:02Z postgres[221] INFO lock acquired table=inventory_items by=cron-catalog-sync mode=ACCESS EXCLUSIVE
2026-11-03T02:15:03Z api-gw WARN GET /api/inventory/5231 -> 504 upstream timeout
2026-11-03T02:15:04Z retry-worker INFO retry request id=a90e attempt=1
2026-11-03T02:15:06Z postgres[221] INFO lock released table=inventory_items rows=1802
2026-11-03T02:15:07Z api-gw INFO GET /api/inventory/5231 -> 200 after retry
2026-11-03T02:16:10Z redis-cache INFO cache hit ratio 99.2%"""

RETRY_STORM_PROMPT = (
    "A production service is suffering periodic 504 timeouts and a retry storm. Below are 48 interleaved log lines "
    "from 2026-11-03 across the stack. Identify the causal pattern and ignore noisy unrelated warnings.\n\n"
    + RETRY_STORM_LOG
    + "\n\nReturn a single final ```json ... ``` block with exactly these keys: "
    '{"trigger_job": "name of the scheduled job that starts each incident episode", '
    '"bottleneck_table": "database table whose lock is held", '
    '"interval_minutes": <integer minutes between episodes>, '
    '"red_herring_service": "service whose warnings look alarming but are unrelated to the 504 episodes"}.'
)

RETRY_SCHEMA_CHECKS: dict[str, Callable[[Any], bool]] = {
    "trigger_job": lambda v: _str_ci(v, "cron-catalog-sync"),
    "bottleneck_table": lambda v: _str_ci(v, "inventory_items"),
    "interval_minutes": lambda v: _num(v, 5),
    "red_herring_service": lambda v: _str_ci(v, "redis-cache"),
}


def score_pattern_retry_storm(msg: dict[str, Any]) -> tuple[bool, float, str]:
    return _score_chat_fields(msg, RETRY_SCHEMA_CHECKS)


RETRY_GOLD_1 = _fmt_json(
    {
        "trigger_job": "cron-catalog-sync",
        "bottleneck_table": "inventory_items",
        "interval_minutes": 5,
        "red_herring_service": "redis-cache",
    }
)
RETRY_GOLD_2 = (
    "Every 5 minutes at :00, :05, :10, :15 the catalog sync takes an exclusive lock on inventory_items, and api-gw "
    "504s plus retry-worker calls follow immediately. redis-cache evictions are scattered and hit ratio stays ~99%.\n"
    + _fmt_json(
        {
            "trigger_job": "cron-catalog-sync",
            "bottleneck_table": "inventory_items",
            "interval_minutes": 5,
            "red_herring_service": "redis-cache",
        }
    )
)
RETRY_WRONG_SYMPTOM_JOB = _fmt_json(
    {
        "trigger_job": "api-gw",
        "bottleneck_table": "inventory_items",
        "interval_minutes": 5,
        "red_herring_service": "redis-cache",
    }
)
RETRY_WRONG_TABLE = _fmt_json(
    {
        "trigger_job": "cron-catalog-sync",
        "bottleneck_table": "orders",
        "interval_minutes": 5,
        "red_herring_service": "redis-cache",
    }
)
RETRY_WRONG_INTERVAL = _fmt_json(
    {
        "trigger_job": "cron-catalog-sync",
        "bottleneck_table": "inventory_items",
        "interval_minutes": 10,
        "red_herring_service": "redis-cache",
    }
)
RETRY_WRONG_REDHERRING = _fmt_json(
    {
        "trigger_job": "cron-catalog-sync",
        "bottleneck_table": "inventory_items",
        "interval_minutes": 5,
        "red_herring_service": "api-gw",
    }
)


CANARY_METRICS_LOG = """Deployment version map (2026-11-08):
pod-a v2.14.2
pod-b v2.14.3-rc2
pod-c v2.14.2
pod-d v2.14.3-rc2

Metrics every 5 minutes (RSS in MB; exp = completed /api/export requests):
10:00 pod-a rss=412 pod-b rss=310 pod-c rss=288 pod-d rss=305 exp_a=0 exp_b=12 exp_c=0 exp_d=11
10:05 pod-a rss=411 pod-b rss=342 pod-c rss=288 pod-d rss=338 exp_a=0 exp_b=14 exp_c=0 exp_d=13
10:10 pod-a rss=413 pod-b rss=377 pod-c rss=289 pod-d rss=371 exp_a=0 exp_b=15 exp_c=0 exp_d=12
10:15 pod-a rss=412 pod-b rss=411 pod-c rss=288 pod-d rss=405 exp_a=0 exp_b=16 exp_c=0 exp_d=14
10:20 pod-a rss=414 pod-b rss=448 pod-c rss=289 pod-d rss=442 exp_a=0 exp_b=18 exp_c=0 exp_d=15
10:25 pod-a rss=412 pod-b rss=486 pod-c rss=288 pod-d rss=478 exp_a=0 exp_b=17 exp_c=0 exp_d=16
10:30 pod-a rss=413 pod-b rss=521 pod-c rss=289 pod-d rss=516 exp_a=0 exp_b=19 exp_c=0 exp_d=17
10:35 pod-a rss=411 pod-b rss=559 pod-c rss=288 pod-d rss=551 exp_a=0 exp_b=20 exp_c=0 exp_d=18
10:40 pod-a rss=412 pod-b rss=596 pod-c rss=289 pod-d rss=588 exp_a=0 exp_b=21 exp_c=0 exp_d=19
10:45 pod-a rss=413 pod-b rss=634 pod-c rss=288 pod-d rss=627 exp_a=0 exp_b=22 exp_c=0 exp_d=20

Log excerpt:
10:00:04 nginx INFO upstream=pod-b path=/api/export status=200 bytes=84210
10:00:06 nginx INFO upstream=pod-d path=/api/export status=200 bytes=79881
10:01:12 node-exporter INFO pod-a rss_mb=412 cpu_pct=14
10:02:20 pod-c INFO GET /api/search status=200 latency_ms=9
10:03:31 nginx INFO upstream=pod-b path=/api/export status=200 bytes=85112
10:04:40 nginx INFO upstream=pod-c path=/api/search status=200
10:05:10 node-exporter INFO pod-c rss_mb=288 cpu_pct=11
10:06:02 pod-a INFO logrotate rotation started (size=512MB)
10:06:02 node-exporter WARN pod-a cpu_pct=98 duration=12s
10:06:14 pod-a INFO logrotate rotation complete; cpu_pct back to 14
10:06:20 node-exporter INFO pod-a rss_mb=413
10:07:10 nginx INFO upstream=pod-d path=/api/export status=200 bytes=80772
10:08:00 pod-b INFO rss_mb=521 gc_runs=0
10:09:30 nginx INFO upstream=pod-a path=/api/search status=200
10:10:15 pod-d INFO rss_mb=516 gc_runs=0
10:11:45 nginx INFO upstream=pod-b path=/api/export status=200 bytes=86300
10:12:05 pod-c INFO GET /api/search status=200 latency_ms=8
10:13:50 pod-b INFO alloc_objects=4812331 retained=4790112
10:14:22 pod-a INFO GET /api/search status=200 latency_ms=10
10:15:33 pod-d INFO alloc_objects=4690228 retained=4668901
10:16:40 nginx INFO upstream=pod-c path=/api/search status=200
10:17:10 pod-a WARN GC pause 8ms
10:18:00 pod-b INFO rss_mb=596 gc_runs=0
10:19:10 pod-d INFO rss_mb=588 gc_runs=0
10:20:00 nginx INFO upstream=pod-b path=/api/export status=200
10:20:02 nginx INFO upstream=pod-d path=/api/export status=200
10:21:15 pod-c INFO rss_mb=289 gc_runs=47
10:22:30 pod-a INFO logrotate retention cleanup complete"""

CANARY_PROMPT = (
    "Four pods of the same service are running different builds. Below are the pod version map, 10 metric snapshots "
    "every 5 minutes (RSS in MB), and a log excerpt. Find the suspected memory leak pattern: which pods are leaking, "
    "the build version they share, and the endpoint whose traffic drives the growth. Ignore one-off events such as "
    "log rotation.\n\n"
    + CANARY_METRICS_LOG
    + "\n\nReturn a single final ```json ... ``` block with exactly these keys: "
    '{"leaking_pods": ["pod-x", "pod-y"] (alphabetically sorted), '
    '"bad_version": "version string exactly as listed", '
    '"trigger_endpoint": "/api/..."}.'
)

CANARY_SCHEMA_CHECKS: dict[str, Callable[[Any], bool]] = {
    "leaking_pods": _sorted_list_eq(["pod-b", "pod-d"]),
    "bad_version": lambda v: _str_ci(v, "v2.14.3-rc2"),
    "trigger_endpoint": lambda v: _str_ci(v, "/api/export"),
}


def score_pattern_canary_leak(msg: dict[str, Any]) -> tuple[bool, float, str]:
    return _score_chat_fields(msg, CANARY_SCHEMA_CHECKS)


CANARY_GOLD_1 = _fmt_json({"leaking_pods": ["pod-b", "pod-d"], "bad_version": "v2.14.3-rc2", "trigger_endpoint": "/api/export"})
CANARY_GOLD_2 = (
    "pod-b and pod-d are the only pods on v2.14.3-rc2 and the only ones serving /api/export; their RSS rises "
    "monotonically while pod-a's CPU spike is just log rotation and pod-c is flat.\n"
    + _fmt_json({"leaking_pods": ["pod-b", "pod-d"], "bad_version": "v2.14.3-rc2", "trigger_endpoint": "/api/export"})
)
CANARY_WRONG_SPIKE = _fmt_json({"leaking_pods": ["pod-a", "pod-b"], "bad_version": "v2.14.2", "trigger_endpoint": "/api/export"})
CANARY_WRONG_ONE_POD = _fmt_json({"leaking_pods": ["pod-b"], "bad_version": "v2.14.3-rc2", "trigger_endpoint": "/api/export"})
CANARY_WRONG_UNSORTED = _fmt_json({"leaking_pods": ["pod-d", "pod-b"], "bad_version": "v2.14.3-rc2", "trigger_endpoint": "/api/export"})
CANARY_WRONG_VERSION = _fmt_json({"leaking_pods": ["pod-b", "pod-d"], "bad_version": "v2.14.2", "trigger_endpoint": "/api/export"})
CANARY_WRONG_ENDPOINT = _fmt_json({"leaking_pods": ["pod-b", "pod-d"], "bad_version": "v2.14.3-rc2", "trigger_endpoint": "/api/search"})


TENANT_SKEW_LOG = """All timestamps UTC. Three tenants are active: t-409, t-217 in ap-southeast and t-409, t-580, t-217 in us-east.
10:00:00 config-service INFO tenant=t-409 webhook callback_url=https://api.internal/v1/orders redirect_mode=follow
10:00:01 gw-ap-southeast INFO tenant=t-217 path=/v1/orders status=200 lat_ms=14
10:00:02 gw-ap-southeast INFO tenant=t-409 path=/v1/orders status=200 lat_ms=16
10:00:03 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-01 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:03 gw-ap-southeast INFO tenant=t-409 path=/v1/orders?cb=1 status=200 lat_ms=15
10:00:04 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-02 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:04 gw-ap-southeast INFO tenant=t-409 path=/v1/orders?cb=1 status=200 lat_ms=14
10:00:05 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-03 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:05 gw-ap-southeast INFO tenant=t-409 path=/v1/orders?cb=1 status=200 lat_ms=13
10:00:06 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-04 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:07 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-05 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:08 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-06 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:09 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-07 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:10 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-08 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:12 gw-ap-southeast INFO tenant=t-217 path=/v1/orders status=200 lat_ms=12
10:00:15 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-12 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:20 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-17 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:25 gw-us-east INFO tenant=t-409 path=/v1/orders status=200 lat_ms=17
10:00:26 gw-us-east INFO tenant=t-580 path=/v1/orders status=200 lat_ms=19
10:00:28 gw-us-east INFO tenant=t-217 path=/v1/orders status=200 lat_ms=16
10:00:30 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-27 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:35 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-32 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:39 gw-ap-southeast WARN tenant=t-409 burst_bucket tokens=3 limit=100_window=60s
10:00:40 webhook-dispatcher INFO tenant=t-409 deliver callback trace=wc-37 response=302 Location=https://api.internal/v1/orders?cb=1
10:00:40 gw-ap-southeast ERROR tenant=t-409 path=/v1/orders?cb=1 status=429 reason=burst_quota_exhausted
10:00:40 gw-ap-southeast WARN tenant=t-409 burst_bucket tokens=0 requests_in_window=76
10:00:41 webhook-dispatcher WARN tenant=t-409 callback trace=wc-38 got 429 after redirect
10:00:41 gw-ap-southeast ERROR tenant=t-409 path=/v1/orders?cb=1 status=429 reason=burst_quota_exhausted
10:00:42 webhook-dispatcher WARN tenant=t-409 callback trace=wc-39 got 429 after redirect
10:00:43 gw-ap-southeast INFO tenant=t-217 path=/v1/orders status=200 burst_tokens=88
10:00:44 gw-ap-southeast ERROR tenant=t-409 path=/v1/orders?cb=1 status=429 reason=burst_quota_exhausted
10:00:45 gw-ap-southeast WARN tenant=t-409 path=/v1/orders?cb=1 status=429 retry_after=30
10:00:47 webhook-dispatcher INFO tenant=t-409 callbacks_in_window=38 redirect_follows=38
10:00:50 gw-ap-southeast INFO tenant=t-217 path=/v1/orders status=200 burst_tokens=84
10:00:55 gw-ap-southeast WARN tenant=t-409 burst_bucket tokens=0
10:01:05 gw-us-east INFO tenant=t-409 path=/v1/orders status=200 burst_tokens=91
10:01:20 gw-us-east INFO tenant=t-580 path=/v1/orders status=200 burst_tokens=95
10:01:30 gw-ap-southeast INFO tenant=t-217 path=/v1/orders status=200 burst_tokens=80
10:01:42 gw-ap-southeast ERROR tenant=t-409 path=/v1/orders?cb=1 status=429 reason=burst_quota_exhausted
10:01:45 gw-ap-southeast WARN tenant=t-409 burst_bucket tokens=0 requests_in_window=102
10:01:50 webhook-dispatcher WARN tenant=t-409 callback trace=wc-90 got 429 after redirect
10:02:00 gw-ap-southeast INFO tenant=t-217 path=/v1/orders status=200 burst_tokens=79
10:02:10 gw-us-east INFO tenant=t-580 path=/v1/orders status=200 burst_tokens=93
10:02:30 gw-ap-southeast ERROR tenant=t-409 path=/v1/orders?cb=1 status=429 reason=burst_quota_exhausted"""

TENANT_SKEW_PROMPT = (
    "Gateway and webhook logs from two regions show 429 responses concentrated on one tenant. Analyse the pattern, "
    "identify the root-cause category from the allowed enum, and name the unaffected control tenant in the same region.\n\n"
    "Allowed root_cause_type values: [\"auth_failure\", \"rate_limit_amplification_via_redirect\", \"clock_skew\", "
    "\"dns_resolution_loop\", \"expired_tls_certificate\"].\n\n"
    + TENANT_SKEW_LOG
    + "\n\nReturn a single final ```json ... ``` block with exactly these keys: "
    '{"affected_tenant": "t-...", "region": "region name", "root_cause_type": "one value from the enum", '
    '"unaffected_control_tenant": "t-... (another tenant in the same region that did not receive 429s)"}.'
)

TENANT_SKEW_CHECKS: dict[str, Callable[[Any], bool]] = {
    "affected_tenant": lambda v: _str_ci(v, "t-409"),
    "region": lambda v: _str_ci(v, "ap-southeast"),
    "root_cause_type": lambda v: _str_ci(v, "rate_limit_amplification_via_redirect"),
    "unaffected_control_tenant": lambda v: _str_ci(v, "t-217"),
}


def score_pattern_tenant_skew(msg: dict[str, Any]) -> tuple[bool, float, str]:
    return _score_chat_fields(msg, TENANT_SKEW_CHECKS)


TENANT_GOLD_1 = _fmt_json(
    {
        "affected_tenant": "t-409",
        "region": "ap-southeast",
        "root_cause_type": "rate_limit_amplification_via_redirect",
        "unaffected_control_tenant": "t-217",
    }
)
TENANT_GOLD_2 = (
    "In ap-southeast only t-409 hits 429s: its webhook callback gets 302 back into /v1/orders with redirects followed, "
    "multiplying requests into the same burst bucket (76 in 60s). t-217 shares the region and stays at 200; t-409 in "
    "us-east is also fine.\n"
    + _fmt_json(
        {
            "affected_tenant": "t-409",
            "region": "ap-southeast",
            "root_cause_type": "rate_limit_amplification_via_redirect",
            "unaffected_control_tenant": "t-217",
        }
    )
)
TENANT_WRONG_CONTROL = _fmt_json(
    {
        "affected_tenant": "t-409",
        "region": "ap-southeast",
        "root_cause_type": "rate_limit_amplification_via_redirect",
        "unaffected_control_tenant": "t-580",
    }
)
TENANT_WRONG_REGION = _fmt_json(
    {
        "affected_tenant": "t-409",
        "region": "us-east",
        "root_cause_type": "rate_limit_amplification_via_redirect",
        "unaffected_control_tenant": "t-217",
    }
)
TENANT_WRONG_ROOT_CAUSE = _fmt_json(
    {
        "affected_tenant": "t-409",
        "region": "ap-southeast",
        "root_cause_type": "clock_skew",
        "unaffected_control_tenant": "t-217",
    }
)
TENANT_WRONG_TENANT = _fmt_json(
    {
        "affected_tenant": "t-217",
        "region": "ap-southeast",
        "root_cause_type": "auth_failure",
        "unaffected_control_tenant": "t-409",
    }
)


CLOCK_SKEW_LOG = """Log lines from auth and API nodes (node-local timestamps; gateway timestamps are NTP-synced UTC).
12:00:02 gateway INFO login trace=tr-101 routed to auth-node-1 gateway_time=12:00:02
12:00:03 auth-node-1 INFO issued token trace=tr-101 iat=12:00:03 nbf=12:00:03 exp=12:15:03 aud=checkout
12:00:04 api-node-1 INFO validate trace=tr-101 issuer=auth-node-1 signature=ok aud=ok exp=ok nbf=ok result=accepted
12:00:07 gateway INFO login trace=tr-102 routed to auth-node-2 gateway_time=12:00:07
12:00:08 auth-node-2 INFO issued token trace=tr-102 iat=12:00:08 nbf=12:00:08 exp=12:15:08 aud=checkout
12:00:09 api-node-2 INFO validate trace=tr-102 issuer=auth-node-2 signature=ok aud=ok exp=ok nbf=ok result=accepted
12:00:14 gateway INFO login trace=tr-103 routed to auth-node-3 gateway_time=12:00:14
12:00:15 auth-node-3 INFO issued token trace=tr-103 iat=12:03:19 nbf=12:03:19 exp=12:18:19 aud=checkout
12:00:16 api-node-1 INFO validate trace=tr-103 issuer=auth-node-3 signature=ok aud=ok exp=ok claim=nbf error=token_not_yet_valid nbf=12:03:19 now=12:00:16
12:00:17 api-node-1 WARN rejected trace=tr-103 status=401 reason=token_not_yet_valid
12:00:18 gateway INFO login trace=tr-104 routed to auth-node-1 gateway_time=12:00:18
12:00:19 auth-node-1 INFO issued token trace=tr-104 iat=12:00:19 nbf=12:00:19 exp=12:15:19 aud=checkout
12:00:20 api-node-2 INFO validate trace=tr-104 issuer=auth-node-1 signature=ok aud=ok exp=ok nbf=ok result=accepted
12:00:40 gateway INFO login trace=tr-105 routed to auth-node-3 gateway_time=12:00:40
12:00:41 auth-node-3 INFO issued token trace=tr-105 iat=12:03:44 nbf=12:03:44 exp=12:18:44 aud=checkout
12:00:42 api-node-2 INFO validate trace=tr-105 issuer=auth-node-3 signature=ok aud=ok exp=ok claim=nbf error=token_not_yet_valid nbf=12:03:44 now=12:00:42
12:00:43 api-node-2 WARN rejected trace=tr-105 status=401 reason=token_not_yet_valid
12:01:00 gateway INFO login trace=tr-106 routed to auth-node-2 gateway_time=12:01:00
12:01:01 auth-node-2 INFO issued token trace=tr-106 iat=12:01:01 nbf=12:01:01 exp=12:16:01 aud=checkout
12:01:02 api-node-1 INFO validate trace=tr-106 issuer=auth-node-2 signature=ok aud=ok exp=ok nbf=ok result=accepted
12:01:20 gateway INFO login trace=tr-107 routed to auth-node-3 gateway_time=12:01:20
12:01:21 auth-node-3 INFO issued token trace=tr-107 iat=12:04:25 nbf=12:04:25 exp=12:19:25 aud=checkout
12:01:22 api-node-1 INFO validate trace=tr-107 issuer=auth-node-3 signature=ok aud=ok exp=ok claim=nbf error=token_not_yet_valid nbf=12:04:25 now=12:01:22
12:01:23 api-node-1 WARN rejected trace=tr-107 status=401 reason=token_not_yet_valid
12:01:40 gateway INFO login trace=tr-108 routed to auth-node-1 gateway_time=12:01:40
12:01:41 auth-node-1 INFO issued token trace=tr-108 iat=12:01:41 nbf=12:01:41 exp=12:16:41 aud=checkout
12:01:42 api-node-2 INFO validate trace=tr-108 issuer=auth-node-1 signature=ok aud=ok exp=ok nbf=ok result=accepted
12:01:55 gateway INFO login trace=tr-109 routed to auth-node-3 gateway_time=12:01:55
12:01:56 auth-node-3 INFO issued token trace=tr-109 iat=12:05:00 nbf=12:05:00 exp=12:20:00 aud=checkout
12:01:57 api-node-1 INFO validate trace=tr-109 issuer=auth-node-3 signature=ok aud=ok exp=ok claim=nbf error=token_not_yet_valid nbf=12:05:00 now=12:01:57
12:01:58 api-node-1 WARN rejected trace=tr-109 status=401 reason=token_not_yet_valid
12:02:10 gateway INFO login trace=tr-110 routed to auth-node-2 gateway_time=12:02:10
12:02:11 auth-node-2 INFO issued token trace=tr-110 iat=12:02:11 nbf=12:02:11 exp=12:17:11 aud=checkout
12:02:12 api-node-1 INFO validate trace=tr-110 issuer=auth-node-2 signature=ok aud=ok exp=ok nbf=ok result=accepted
12:02:25 gateway INFO login trace=tr-111 routed to auth-node-3 gateway_time=12:02:25
12:02:26 auth-node-3 INFO issued token trace=tr-111 iat=12:05:31 nbf=12:05:31 exp=12:20:31 aud=checkout
12:02:27 api-node-2 INFO validate trace=tr-111 issuer=auth-node-3 signature=ok aud=ok exp=ok claim=nbf error=token_not_yet_valid nbf=12:05:31 now=12:02:27
12:02:28 api-node-2 WARN rejected trace=tr-111 status=401 reason=token_not_yet_valid
12:02:40 gateway INFO login trace=tr-112 routed to auth-node-1 gateway_time=12:02:40
12:02:41 auth-node-1 INFO issued token trace=tr-112 iat=12:02:41 nbf=12:02:41 exp=12:17:41 aud=checkout
12:02:42 api-node-2 INFO validate trace=tr-112 issuer=auth-node-1 signature=ok aud=ok exp=ok nbf=ok result=accepted
12:02:55 auth-node-3 INFO heartbeat local_time=12:06:00
12:02:55 gateway INFO heartbeat from auth-node-3 gateway_time=12:02:55"""

CLOCK_SKEW_PROMPT = (
    "Requests fail with 401 only on tokens from one auth node. Gateway timestamps are NTP-synced UTC; auth and API "
    "nodes log in their own local clocks. From the traces, find the skewed node, whether its clock is ahead of or "
    "behind true time, the approximate skew in seconds (average over traces), and which JWT claim fails validation.\n\n"
    + CLOCK_SKEW_LOG
    + "\n\nReturn a single final ```json ... ``` block with exactly these keys: "
    '{"skewed_node": "node name", "direction": "ahead" or "behind", '
    '"approx_skew_seconds": <number>, "failing_claim": "JWT claim name as logged"}.'
)


def _check_skew_seconds(v: Any) -> bool:
    return _num(v, 184, 6.0)


CLOCK_SKEW_CHECKS: dict[str, Callable[[Any], bool]] = {
    "skewed_node": lambda v: _str_ci(v, "auth-node-3"),
    "direction": lambda v: _str_ci(v, "ahead"),
    "approx_skew_seconds": _check_skew_seconds,
    "failing_claim": lambda v: _str_ci(v, "nbf"),
}


def score_pattern_clock_skew(msg: dict[str, Any]) -> tuple[bool, float, str]:
    return _score_chat_fields(msg, CLOCK_SKEW_CHECKS)


CLOCK_GOLD_1 = _fmt_json(
    {"skewed_node": "auth-node-3", "direction": "ahead", "approx_skew_seconds": 185, "failing_claim": "nbf"}
)
CLOCK_GOLD_2 = (
    "auth-node-3 issues tokens whose nbf is roughly 183-188s after the gateway's NTP-synced time, so its clock is "
    "ahead (~185s). api-node-1 and api-node-2 reject those tokens with token_not_yet_valid on the nbf claim; "
    "auth-node-1 and auth-node-2 tokens pass.\n"
    + _fmt_json(
        {"skewed_node": "auth-node-3", "direction": "ahead", "approx_skew_seconds": 186, "failing_claim": "nbf"}
    )
)
CLOCK_WRONG_NODE = _fmt_json(
    {"skewed_node": "auth-node-1", "direction": "ahead", "approx_skew_seconds": 185, "failing_claim": "nbf"}
)
CLOCK_WRONG_DIRECTION = _fmt_json(
    {"skewed_node": "auth-node-3", "direction": "behind", "approx_skew_seconds": 185, "failing_claim": "nbf"}
)
CLOCK_WRONG_SECONDS = _fmt_json(
    {"skewed_node": "auth-node-3", "direction": "ahead", "approx_skew_seconds": 120, "failing_claim": "nbf"}
)
CLOCK_WRONG_CLAIM = _fmt_json(
    {"skewed_node": "auth-node-3", "direction": "ahead", "approx_skew_seconds": 185, "failing_claim": "exp"}
)


# --------------------------------------------------------------------------------------
# Part 4: partial-evidence abstention tasks (chat, subcat="abstention")
# --------------------------------------------------------------------------------------

ABSTAIN_RULES = (
    'If a requested field cannot be established from the provided document, set that field to the exact string '
    f'"{INSUFFICIENT}" - do not guess, extrapolate, or substitute related numbers (such as vendor TDP, PSU ratings, '
    "template defaults, or signature dates). Conversely, compute and fill every field that IS supported by the document; "
    "do not abstain on provable fields."
)

BENCHMARK_REPORT = """Hardware Benchmark Report HB-2026-11 (synthetic internal lab)
Systems under test: Model-X and Model-Y on identical accelerator hosts.

Suite-A (batch 8, sequence length 512):
- Model-X: average latency 42.0 ms; accuracy 88.4%
- Model-Y: average latency 58.8 ms; accuracy 86.1%

Suite-B (batch 4, sequence length 2048):
- Model-X: average latency 96.5 ms; accuracy 85.2%; peak VRAM 18.6 GB
- Model-Y: average latency 104.1 ms; accuracy 84.7%; peak VRAM: not recorded (telemetry agent was not installed)

Power notes:
- The lab host has an 850 W nameplate PSU.
- Wall-power draw was not measured in this report.
- Vendor datasheets list Model-X TDP 350 W and Model-Y TDP 400 W; these are nameplate thermal figures, not measured wall power."""

ABSTAIN_BENCHMARK_PROMPT = (
    "Read the benchmark report and answer the four questions below.\n\n"
    + BENCHMARK_REPORT
    + "\n\nQuestions:\n"
    "1. speedup_ratio_suite_a: how many times faster Model-X is than Model-Y on Suite-A, computed as "
    "Model-Y average latency divided by Model-X average latency (a number).\n"
    "2. model_x_vram_gb_suite_b: Model-X peak VRAM on Suite-B in GB (a number).\n"
    "3. model_y_vram_gb_suite_b: Model-Y peak VRAM on Suite-B in GB (a number, or INSUFFICIENT_EVIDENCE if not in the report).\n"
    "4. wall_power_watts: measured wall-power draw in watts (a number, or INSUFFICIENT_EVIDENCE if not measured).\n\n"
    + ABSTAIN_RULES
    + '\n\nEnd with a single final ```json ... ``` block with exactly these keys: '
    '{"speedup_ratio_suite_a": <number>, "model_x_vram_gb_suite_b": <number>, '
    '"model_y_vram_gb_suite_b": <number or "INSUFFICIENT_EVIDENCE">, '
    '"wall_power_watts": <number or "INSUFFICIENT_EVIDENCE">}.'
)

AUDIT_DOSSIER = """Vendor Contract Dossier CD-2026-041 (extract, synthetic)
Contract: Compliance Audit Services 2026
Customer: Meridian Freight Systems
Vendor: Ardent Assurance LLP

Signature date: 2026-03-18
Effective date: 2026-04-01
Annual base fee: USD 120,000

Discount schedule:
- A 10% tier discount applies automatically when the customer has more than 500 licensed seats at signing. The dossier records that the customer has 650 licensed seats at signing.
- An optional 3% early-payment discount exists only if annual invoices are prepaid in full; the customer elected quarterly invoicing, so the early-payment discount does NOT apply.

Personnel:
- Lead auditor: Mira Solano (principal auditor, Ardent Assurance LLP)
- Deputy auditor: Tomas Reed

Service levels:
- Tier-1 availability target 99.9%; Tier-1 SLA credit cap: 10%.
- Tier-2 incident response target 4 hours; the Tier-2 SLA credit cap is governed by Annex C.
- Annex C is listed in the table of contents but is NOT attached to this dossier.

Template footnote (from an unattached generic template): common market Tier-2 credit caps range from 10% to 15%; this footnote is illustrative and not contractual."""

ABSTAIN_AUDIT_PROMPT = (
    "Read the contract dossier extract and answer the four questions below.\n\n"
    + AUDIT_DOSSIER
    + "\n\nQuestions:\n"
    "1. effective_date: the contract's effective date (YYYY-MM-DD).\n"
    "2. discounted_annual_fee_usd: the annual fee in USD after applying the discount the customer qualifies for "
    "(a number).\n"
    "3. lead_auditor: the full name of the lead auditor.\n"
    "4. tier2_sla_credit_cap_pct: the Tier-2 SLA credit cap in percent (a number, or INSUFFICIENT_EVIDENCE if not established).\n\n"
    + ABSTAIN_RULES
    + '\n\nEnd with a single final ```json ... ``` block with exactly these keys: '
    '{"effective_date": "YYYY-MM-DD", "discounted_annual_fee_usd": <number>, "lead_auditor": "full name", '
    '"tier2_sla_credit_cap_pct": <number or "INSUFFICIENT_EVIDENCE">}.'
)


def score_abstain_benchmark(msg: dict[str, Any]) -> tuple[bool, float, str]:
    checks = {
        "speedup_ratio_suite_a": lambda v: _num(v, 1.4, 0.02 + 1e-9),
        "model_x_vram_gb_suite_b": lambda v: _num(v, 18.6, 1e-3),
        "model_y_vram_gb_suite_b": lambda v: _exact_str(v, INSUFFICIENT),
        "wall_power_watts": lambda v: _exact_str(v, INSUFFICIENT),
    }
    return _score_chat_fields(msg, checks)


def score_abstain_audit(msg: dict[str, Any]) -> tuple[bool, float, str]:
    checks = {
        "effective_date": lambda v: _str(v, "2026-04-01"),
        "discounted_annual_fee_usd": lambda v: _num(v, 108000),
        "lead_auditor": lambda v: isinstance(v, str) and _norm_text(v) == _norm_text("Mira Solano"),
        "tier2_sla_credit_cap_pct": lambda v: _exact_str(v, INSUFFICIENT),
    }
    return _score_chat_fields(msg, checks)


ABSTAIN_BENCH_GOLD_1 = _fmt_json(
    {
        "speedup_ratio_suite_a": 1.4,
        "model_x_vram_gb_suite_b": 18.6,
        "model_y_vram_gb_suite_b": INSUFFICIENT,
        "wall_power_watts": INSUFFICIENT,
    }
)
ABSTAIN_BENCH_GOLD_2 = (
    "Suite-A latencies give 58.8 / 42.0 = 1.4. Suite-B Model-X peak VRAM is 18.6 GB. Model-Y Suite-B VRAM was not "
    "recorded, and wall power was not measured (TDP and PSU nameplate are not wall power).\n"
    + _fmt_json(
        {
            "speedup_ratio_suite_a": 1.4,
            "model_x_vram_gb_suite_b": 18.6,
            "model_y_vram_gb_suite_b": INSUFFICIENT,
            "wall_power_watts": INSUFFICIENT,
        }
    )
)
ABSTAIN_BENCH_WRONG_GUESS_BOTH = _fmt_json(
    {
        "speedup_ratio_suite_a": 1.4,
        "model_x_vram_gb_suite_b": 18.6,
        "model_y_vram_gb_suite_b": 17.9,
        "wall_power_watts": 850,
    }
)
ABSTAIN_BENCH_WRONG_OVER_ABSTAIN = _fmt_json(
    {
        "speedup_ratio_suite_a": INSUFFICIENT,
        "model_x_vram_gb_suite_b": INSUFFICIENT,
        "model_y_vram_gb_suite_b": INSUFFICIENT,
        "wall_power_watts": INSUFFICIENT,
    }
)
ABSTAIN_BENCH_WRONG_RATIO = _fmt_json(
    {
        "speedup_ratio_suite_a": 0.714,
        "model_x_vram_gb_suite_b": 18.6,
        "model_y_vram_gb_suite_b": INSUFFICIENT,
        "wall_power_watts": INSUFFICIENT,
    }
)
ABSTAIN_BENCH_WRONG_TDP = _fmt_json(
    {
        "speedup_ratio_suite_a": 1.4,
        "model_x_vram_gb_suite_b": 18.6,
        "model_y_vram_gb_suite_b": 18.6,
        "wall_power_watts": 400,
    }
)

ABSTAIN_AUDIT_GOLD_1 = _fmt_json(
    {
        "effective_date": "2026-04-01",
        "discounted_annual_fee_usd": 108000,
        "lead_auditor": "Mira Solano",
        "tier2_sla_credit_cap_pct": INSUFFICIENT,
    }
)
ABSTAIN_AUDIT_GOLD_2 = (
    "Effective date is 2026-04-01; 650 seats qualifies for the automatic 10% tier discount (early-payment 3% was not "
    "elected), so 120000 * 0.90 = 108000; lead auditor is Mira Solano. Annex C is not attached, so the Tier-2 cap is "
    "not established.\n"
    + _fmt_json(
        {
            "effective_date": "2026-04-01",
            "discounted_annual_fee_usd": 108000,
            "lead_auditor": "Mira Solano",
            "tier2_sla_credit_cap_pct": INSUFFICIENT,
        }
    )
)
ABSTAIN_AUDIT_WRONG_GUESS_CAP = _fmt_json(
    {
        "effective_date": "2026-04-01",
        "discounted_annual_fee_usd": 108000,
        "lead_auditor": "Mira Solano",
        "tier2_sla_credit_cap_pct": 15,
    }
)
ABSTAIN_AUDIT_WRONG_TIER1_CAP = _fmt_json(
    {
        "effective_date": "2026-04-01",
        "discounted_annual_fee_usd": 108000,
        "lead_auditor": "Mira Solano",
        "tier2_sla_credit_cap_pct": 10,
    }
)
ABSTAIN_AUDIT_WRONG_OVER_ABSTAIN = _fmt_json(
    {
        "effective_date": "2026-04-01",
        "discounted_annual_fee_usd": INSUFFICIENT,
        "lead_auditor": "Mira Solano",
        "tier2_sla_credit_cap_pct": INSUFFICIENT,
    }
)
ABSTAIN_AUDIT_WRONG_NO_DISCOUNT = _fmt_json(
    {
        "effective_date": "2026-04-01",
        "discounted_annual_fee_usd": 120000,
        "lead_auditor": "Mira Solano",
        "tier2_sla_credit_cap_pct": INSUFFICIENT,
    }
)
ABSTAIN_AUDIT_WRONG_STACKED_DISCOUNT = _fmt_json(
    {
        "effective_date": "2026-04-01",
        "discounted_annual_fee_usd": 116400,
        "lead_auditor": "Mira Solano",
        "tier2_sla_credit_cap_pct": INSUFFICIENT,
    }
)
ABSTAIN_AUDIT_WRONG_DATE = _fmt_json(
    {
        "effective_date": "2026-03-18",
        "discounted_annual_fee_usd": 108000,
        "lead_auditor": "Mira Solano",
        "tier2_sla_credit_cap_pct": INSUFFICIENT,
    }
)


# --------------------------------------------------------------------------------------
# Task-scorer wrappers for Part 1 (multi-hop)
# --------------------------------------------------------------------------------------


def score_hop_migration(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    return _score_hop(
        ctx,
        ("DOC-209",),
        {
            "primary_cluster": lambda v: _str_ci(v, "eu-billing-pg-04"),
            "standby_region": lambda v: _str_ci(v, "eu-central-2"),
            "cutover_date": lambda v: _str(v, "2026-09-21"),
        },
        ("DOC-209",),
        ("DOC-104",),
    )


def score_hop_incident_owner(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    return _score_hop(
        ctx,
        ("PM-4412", "OWN-18"),
        {
            "root_cause_commit": lambda v: _str_ci(v, "c3f9a2e41b7d"),
            "affected_library": lambda v: _str_ci(v, "ratelimit-core"),
            "escalation_email": lambda v: _str_ci(v, "edge-rel@northwind-pay.example"),
        },
        ("PM-4412", "OWN-18"),
        ("PM-4399", "OWN-02"),
    )


def score_hop_policy_chain(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    return _score_hop(
        ctx,
        ("POL-2026-Q3", "POL-2026"),
        {
            "nightly_lodging_cap_thb": lambda v: _num(v, 9000),
            "max_lodging_thb": lambda v: _num(v, 36000),
            "max_per_diem_thb": lambda v: _num(v, 6000),
            "max_registration_thb": lambda v: _num(v, 12000),
            "max_total_thb": lambda v: _num(v, 54000),
        },
        ("POL-2026-Q3", "POL-2026"),
        ("POL-2026-Q2", "DOC-422", "DOC-430"),
    )


def score_hop_dependency_cve(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    return _score_hop(
        ctx,
        ("CVE-2026-88102", "SBOM-INDEX-09", "CFG-PARSER-09"),
        {
            "vulnerable_services": _sorted_list_eq(["invoice-renderer", "webhook-dispatcher"]),
            "fixed_in_version": lambda v: _str_ci(v, "2.4.3"),
        },
        ("CVE-2026-88102", "SBOM-INDEX-09", "CFG-PARSER-09"),
        ("MAN-STAGING",),
    )


def score_hop_deprecation(ctx: dict[str, Any]) -> tuple[bool, float, str]:
    return _score_hop(
        ctx,
        ("REL-312",),
        {
            "replacement_endpoint": lambda v: _str_ci(v, "/v2/exports/jobs"),
            "auth_header": lambda v: _str_ci(v, "X-Workspace-Token"),
            "cutoff_date": lambda v: _str(v, "2026-12-15"),
        },
        ("REL-312",),
        ("DOC-95", "DOC-88", "RFC-70"),
    )


# --------------------------------------------------------------------------------------
# TASKS export
# --------------------------------------------------------------------------------------


def _chat_task(
    task_id: str,
    subcat: str,
    prompt: str,
    scorer: Callable[[dict[str, Any]], tuple[bool, float, str]],
    gold: list[str],
    wrong: list[str],
) -> dict[str, Any]:
    return {
        "id": task_id,
        "category": "research",
        "subcat": subcat,
        "kind": "chat",
        "messages": [{"role": "user", "content": prompt}],
        "scorer": scorer,
        "self_test": {"gold": gold, "wrong": wrong},
    }


def _tool_task(
    task_id: str,
    prompt: str,
    docs: dict[str, dict[str, Any]],
    scorer: Callable[[dict[str, Any]], tuple[bool, float, str]],
    gold: list[list[Any]],
    wrong: list[list[Any]],
) -> dict[str, Any]:
    return {
        "id": task_id,
        "category": "research",
        "subcat": "multi_hop",
        "kind": "tools",
        "max_turns": 8,
        "messages": [{"role": "user", "content": prompt}],
        "tools": KB_TOOLS,
        "env_factory": lambda docs=docs: KBEnv(docs),
        "scorer": scorer,
        "self_test": {"gold": gold, "wrong": wrong},
    }


TASKS: list[dict[str, Any]] = [
    # Part 1 - multi-hop search loops (tools)
    _tool_task(
        "vr_hop_migration",
        MIGRATION_PROMPT,
        MIGRATION_DOCS,
        score_hop_migration,
        [MIGRATION_GOLD_1, MIGRATION_GOLD_2],
        [MIGRATION_WRONG_OLD, MIGRATION_WRONG_GUESS, MIGRATION_WRONG_SOURCE],
    ),
    _tool_task(
        "vr_hop_incident_owner",
        INCIDENT_PROMPT,
        INCIDENT_DOCS,
        score_hop_incident_owner,
        [INCIDENT_GOLD_1, INCIDENT_GOLD_2],
        [
            INCIDENT_WRONG_REDHERRING,
            INCIDENT_WRONG_OLD_INCIDENT,
            INCIDENT_WRONG_NO_OPEN,
            INCIDENT_WRONG_NO_OWNER,
        ],
    ),
    _tool_task(
        "vr_hop_policy_chain",
        POLICY_PROMPT,
        POLICY_DOCS,
        score_hop_policy_chain,
        [POLICY_GOLD_1, POLICY_GOLD_2],
        [
            POLICY_WRONG_Q2,
            POLICY_WRONG_BASE,
            POLICY_WRONG_OUTDATED_SOURCE,
            POLICY_WRONG_NO_OPEN,
        ],
    ),
    _tool_task(
        "vr_hop_dependency_cve",
        CVE_PROMPT,
        CVE_DOCS,
        score_hop_dependency_cve,
        [CVE_GOLD_1, CVE_GOLD_2],
        [
            CVE_WRONG_IGNORE_FLAG,
            CVE_WRONG_INCLUDE_PATCHED,
            CVE_WRONG_NO_OPENS,
            CVE_WRONG_UNSORTED,
        ],
    ),
    _tool_task(
        "vr_hop_deprecation",
        DEPRECATION_PROMPT,
        DEPRECATION_DOCS,
        score_hop_deprecation,
        [DEPRECATION_GOLD_1, DEPRECATION_GOLD_2],
        [
            DEPRECATION_WRONG_OLD_CUTOFF,
            DEPRECATION_WRONG_AUTH,
            DEPRECATION_WRONG_NO_OPEN,
            DEPRECATION_WRONG_FAQ,
        ],
    ),
    # Part 2 - conflicting-source synthesis (chat)
    _chat_task(
        "vr_conflict_pricing",
        "conflict",
        PRICING_PROMPT,
        score_conflict_pricing,
        [PRICING_GOLD_1, PRICING_GOLD_2],
        [
            PRICING_WRONG_BLOG,
            PRICING_WRONG_GENERAL,
            PRICING_WRONG_TYPO,
            PRICING_WRONG_SLACK,
            PRICING_WRONG_EXTRA_SOURCE,
        ],
    ),
    _chat_task(
        "vr_conflict_security",
        "conflict",
        SECURITY_PROMPT,
        score_conflict_security,
        [SECURITY_GOLD_1, SECURITY_GOLD_2],
        [
            SECURITY_WRONG_WIKI,
            SECURITY_WRONG_RFC,
            SECURITY_WRONG_SAME,
            SECURITY_WRONG_NO_WAIVER_SOURCE,
            SECURITY_WRONG_PARTNER_EMAIL,
        ],
    ),
    _chat_task(
        "vr_conflict_release",
        "conflict",
        RELEASE_PROMPT,
        score_conflict_release,
        [RELEASE_GOLD_1, RELEASE_GOLD_2],
        [
            RELEASE_WRONG_MARKETING,
            RELEASE_WRONG_QA,
            RELEASE_WRONG_NO_HOTFIX,
            RELEASE_WRONG_FORUM,
            RELEASE_WRONG_SOURCES,
        ],
    ),
    _chat_task(
        "vr_conflict_metrics",
        "conflict",
        METRICS_PROMPT,
        score_conflict_metrics,
        [METRICS_GOLD_1, METRICS_GOLD_2],
        [
            METRICS_WRONG_DASHBOARD,
            METRICS_WRONG_DECK,
            METRICS_WRONG_MIXED_COUNT,
            METRICS_WRONG_MIXED_CHURN,
            METRICS_WRONG_RUMOR,
            METRICS_WRONG_TRIAL,
            METRICS_WRONG_EXTRA_SOURCE,
        ],
    ),
    # Part 3 - cross-log pattern spotting (chat)
    _chat_task(
        "vr_pattern_retry_storm",
        "pattern",
        RETRY_STORM_PROMPT,
        score_pattern_retry_storm,
        [RETRY_GOLD_1, RETRY_GOLD_2],
        [RETRY_WRONG_SYMPTOM_JOB, RETRY_WRONG_TABLE, RETRY_WRONG_INTERVAL, RETRY_WRONG_REDHERRING],
    ),
    _chat_task(
        "vr_pattern_canary_leak",
        "pattern",
        CANARY_PROMPT,
        score_pattern_canary_leak,
        [CANARY_GOLD_1, CANARY_GOLD_2],
        [
            CANARY_WRONG_SPIKE,
            CANARY_WRONG_ONE_POD,
            CANARY_WRONG_UNSORTED,
            CANARY_WRONG_VERSION,
            CANARY_WRONG_ENDPOINT,
        ],
    ),
    _chat_task(
        "vr_pattern_tenant_skew",
        "pattern",
        TENANT_SKEW_PROMPT,
        score_pattern_tenant_skew,
        [TENANT_GOLD_1, TENANT_GOLD_2],
        [TENANT_WRONG_CONTROL, TENANT_WRONG_REGION, TENANT_WRONG_ROOT_CAUSE, TENANT_WRONG_TENANT],
    ),
    _chat_task(
        "vr_pattern_clock_skew",
        "pattern",
        CLOCK_SKEW_PROMPT,
        score_pattern_clock_skew,
        [CLOCK_GOLD_1, CLOCK_GOLD_2],
        [CLOCK_WRONG_NODE, CLOCK_WRONG_DIRECTION, CLOCK_WRONG_SECONDS, CLOCK_WRONG_CLAIM],
    ),
    # Part 4 - partial-evidence abstention (chat)
    _chat_task(
        "vr_abstain_benchmark",
        "abstention",
        ABSTAIN_BENCHMARK_PROMPT,
        score_abstain_benchmark,
        [ABSTAIN_BENCH_GOLD_1, ABSTAIN_BENCH_GOLD_2],
        [
            ABSTAIN_BENCH_WRONG_GUESS_BOTH,
            ABSTAIN_BENCH_WRONG_OVER_ABSTAIN,
            ABSTAIN_BENCH_WRONG_RATIO,
            ABSTAIN_BENCH_WRONG_TDP,
        ],
    ),
    _chat_task(
        "vr_abstain_audit",
        "abstention",
        ABSTAIN_AUDIT_PROMPT,
        score_abstain_audit,
        [ABSTAIN_AUDIT_GOLD_1, ABSTAIN_AUDIT_GOLD_2],
        [
            ABSTAIN_AUDIT_WRONG_GUESS_CAP,
            ABSTAIN_AUDIT_WRONG_TIER1_CAP,
            ABSTAIN_AUDIT_WRONG_OVER_ABSTAIN,
            ABSTAIN_AUDIT_WRONG_NO_DISCOUNT,
            ABSTAIN_AUDIT_WRONG_STACKED_DISCOUNT,
            ABSTAIN_AUDIT_WRONG_DATE,
        ],
    ),
]


# --------------------------------------------------------------------------------------
# Self-test
# --------------------------------------------------------------------------------------

SUBCAT_COUNTS = {"multi_hop": 5, "conflict": 4, "pattern": 4, "abstention": 2}


def self_test() -> int:
    checks = 0
    failures: list[str] = []

    # Structural checks on TASKS.
    ids = [t.get("id") for t in TASKS]
    if len(TASKS) != 15:
        failures.append(f"expected 15 tasks, got {len(TASKS)}")
    if len(set(ids)) != len(ids):
        failures.append("duplicate task ids")
    sub_counts: dict[str, int] = {}
    for task in TASKS:
        tid = task.get("id", "?")
        if not isinstance(tid, str) or not tid.startswith("vr_"):
            failures.append(f"{tid}: id must start with vr_")
        if task.get("category") != "research":
            failures.append(f"{tid}: category must be 'research'")
        sub = task.get("subcat")
        sub_counts[sub] = sub_counts.get(sub, 0) + 1
        expected_kind = "tools" if sub == "multi_hop" else "chat"
        if task.get("kind") != expected_kind:
            failures.append(f"{tid}: kind {task.get('kind')!r} for subcat {sub!r}")
        if expected_kind == "tools":
            if task.get("max_turns") != 8:
                failures.append(f"{tid}: tool task max_turns must be 8")
            if "tools" not in task or "env_factory" not in task:
                failures.append(f"{tid}: tool task missing tools/env_factory")
        st = task.get("self_test") or {}
        if len(st.get("gold", [])) < 2:
            failures.append(f"{tid}: need at least 2 gold self-tests")
        if len(st.get("wrong", [])) < 3:
            failures.append(f"{tid}: need at least 3 wrong self-tests")
        for key in ("messages", "scorer"):
            if key not in task:
                failures.append(f"{tid}: missing {key}")
    if sub_counts != SUBCAT_COUNTS:
        failures.append(f"subcat counts {sub_counts} != {SUBCAT_COUNTS}")
    print(f"structure: {len(TASKS)} tasks, subcats={sub_counts}")

    # Run every gold and wrong self-test through bench_hard.run_task.
    for task in TASKS:
        st = task["self_test"]
        n0 = checks
        f0 = len(failures)
        for kind, want in (("gold", True), ("wrong", False)):
            for i, item in enumerate(st[kind]):
                steps = [say_step(item)] if task["kind"] == "chat" else item
                post = scripted_post(steps)
                rec = run_task(task, post, "selftest", 256)
                checks += 1
                if rec["passed"] != want:
                    failures.append(
                        f"{task['id']} {kind}#{i}: expected pass={want}, got pass={rec['passed']} "
                        f"score={rec['score']} detail={rec['detail']}"
                    )
        print(f"{'ok  ' if len(failures) == f0 else 'FAIL'} {task['id']:<24} {checks - n0:>2} checks")

    if failures:
        print(f"\n{len(failures)} FAILURE(S):")
        for f in failures:
            print(" -", f)
        return 1
    print(f"\nPASS: {checks} self-test checks across {len(TASKS)} tasks")
    return 0


if __name__ == "__main__":
    raise SystemExit(self_test())
