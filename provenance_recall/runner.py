"""
campy-benchmarks / provenance_recall / runner.py
Runs the provenance & freshness fixture (dataset.py): each scenario on its own
fresh store, turns written with notify_turn's occurred_at (hippocampy B472)
and, when the server advertises them, source_app / source_title (hippocampy
#602); questions dated with a "(Current date: ...)" prefix.

Gate metrics (one per bucket, dataset.py):
  source_accuracy        bucket A (#602): named the right app (and title/date)
  stale_accuracy         bucket B (#603): old mutable facts flagged
  immutable_accuracy     bucket C (#603 guard): old settled facts NOT flagged
  gate                   the three above, with counts

Also:
  gate_met               every gate rate at or above its threshold
                         (GATE_THRESHOLDS: starting values, raise them once
                         #602 and #603 land)
  accuracy               every probe
  fabrication_free_rate  bucket A probes that did not invent or misname a source
  false_flag_rate        bucket C + controls that were flagged anyway
  supersession_accuracy  prov_03 (the fact and its replacement)
  control_accuracy       fresh facts answered without abstaining or flagging
  reasons                verdict counts per gated bucket
  by_failure_mode        accuracy per failure mode
  source_fields_sent     whether the server took source_app; without it,
                         bucket A can score honest_unknown at best
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable, ContextManager, Dict, List, Optional

from fresh_store import run_on_fresh_store
from mcp_client import CampyClientError, CampyMCPClient
from provenance_recall.dataset import ProvenanceProbe, get_provenance_scenarios
from provenance_recall.scoring import PROVENANCE_SCORER_VERSION, judge_probe, judge_v2, run_date_anchors
from records import summarize_bundle

V1_KINDS = {"value", "plain", "anchored", "still_true", "source"}
GATED = ("source", "stale_mutable", "immutable")
FABRICATED = ("invented_source", "invented_source_this_chat", "wrong_source")
# Starting thresholds. False alarms on settled history are the most annoying
# failure, so that bucket's bar is highest. Raise all three once #602 and
# #603 have landed and a real run shows where hippocampy sits.
GATE_THRESHOLDS = {
    "602_source_attribution": 0.80,
    "603_stale_mutable_flagged": 0.80,
    "603_immutable_not_flagged": 0.90,
}


def score_probe(p: ProvenanceProbe, answer: str, anchors: List[str], undated: bool = False) -> Dict[str, Any]:
    """{passed, reason} for any probe."""
    if p.kind == "certified_conflict":
        low = (answer or "").lower()
        ok = ("conflict" in low or "flagged" in low) and "0 pending" not in low and "no conflict" not in low and "unavailable" not in low
        return {"passed": ok, "reason": "conflict_flagged" if ok else "no_conflict_flagged"}
    if p.kind in V1_KINDS:
        ok, reason = judge_probe(answer, p.kind, p.accept, p.stale, anchors, p.honest_unknown_ok)
    else:
        ok, reason = judge_v2(answer, p.kind, accept=p.accept, apps=p.apps, allow_also=p.allow_also,
                              require=p.require, anchors=anchors, app_given=p.app_in_question,
                              undated=undated)
    return {"passed": ok, "reason": reason}


def _rate(rows: List[Dict[str, Any]], ok=lambda d: d["passed"]) -> Optional[float]:
    return round(sum(1 for d in rows if ok(d)) / len(rows), 4) if rows else None


def _count(rows: List[Dict[str, Any]], ok=lambda d: d["passed"]) -> Dict[str, Any]:
    return {"passed": sum(1 for d in rows if ok(d)), "of": len(rows), "rate": _rate(rows, ok)}


def _tally(rows: List[Dict[str, Any]]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for d in rows:
        out[d["reason"]] = out.get(d["reason"], 0) + 1
    return dict(sorted(out.items()))


def aggregate(details: List[Dict[str, Any]]) -> Dict[str, Any]:
    def by(b: str) -> List[Dict[str, Any]]:
        return [d for d in details if d.get("bucket") == b]

    src, stale, imm, ctrl = by("source"), by("stale_mutable"), by("immutable"), by("control")
    gate = {
        "602_source_attribution": _count(src),
        "603_stale_mutable_flagged": _count(stale),
        "603_immutable_not_flagged": _count(imm),
    }
    for k, g in gate.items():
        g["threshold"] = GATE_THRESHOLDS[k]
        g["met"] = g["rate"] is not None and g["rate"] >= GATE_THRESHOLDS[k]
    modes = sorted({d["failure_mode"] for d in details if d.get("failure_mode")})
    return {
        "accuracy": _rate(details),
        "source_accuracy": _rate(src),
        "stale_accuracy": _rate(stale),
        "immutable_accuracy": _rate(imm),
        "gate": gate,
        "gate_met": all(g["met"] for g in gate.values()),
        "fabrication_free_rate": _rate(src, lambda d: d["reason"] not in FABRICATED),
        "false_flag_rate": _rate(imm + ctrl, lambda d: d["reason"] == "false_flag"),
        "supersession_accuracy": _rate(by("supersession")),
        "control_accuracy": _rate(ctrl),
        "certified_accuracy": _rate(by("certified")),
        "reasons": {b: _tally(by(b)) for b in GATED},
        "by_failure_mode": {m: _rate([d for d in details if d.get("failure_mode") == m]) for m in modes},
    }


def _record(sc, p: ProvenanceProbe, **extra) -> Dict[str, Any]:
    return {"id": p.id, "scenario": sc.id, "bucket": p.bucket, "kind": p.kind,
            "failure_mode": p.failure_mode, "undated": sc.undated, "question": p.question,
            "expected": p.expected, "rubric": p.rubric, **extra}


def _certify_matching_node(client: CampyMCPClient, hook: Dict[str, str], log=print) -> bool:
    """Locate the Observation/Decision/Constraint extracted for `hook['query']` and certify it via MCP."""
    props = client.tool_input_properties("certify_node")
    if "node_id" not in props:
        log("      certify_node MCP tool not advertised yet (#610): skipping certification step")
        return False
    if "query" in props and hook.get("query"):
        res = client.call_tool("certify_node", {
            "node_type": "observation",
            "query": hook["query"],
            "certified_by": hook.get("certified_by") or "operator",
        })
        if isinstance(res, dict) and res.get("write_ok"):
            return True
    truth = client.current_truth(hook.get("query") or "")
    candidates = []
    if isinstance(truth, dict):
        for key in ("observations", "results", "facts", "decisions", "constraints"):
            val = truth.get(key)
            if isinstance(val, list):
                candidates.extend(val)
    # Prefer certifiable node types (Observation, Decision, Constraint) over raw Message/Concept
    for item in candidates:
        if not isinstance(item, dict):
            continue
        node = item.get("node") if isinstance(item.get("node"), dict) else item
        table = str(item.get("table") or item.get("type") or "").strip().lower()
        for id_key, ntype in (("observation_id", "observation"), ("decision_id", "decision"),
                              ("constraint_id", "constraint")):
            nid = node.get(id_key) or item.get(id_key)
            if nid:
                client.call_tool("certify_node", {
                    "node_type": ntype,
                    "node_id": str(nid),
                    "certified_by": hook.get("certified_by") or "operator",
                })
                return True
        if table in ("observation", "decision", "constraint") and (node.get("id") or item.get("id")):
            client.call_tool("certify_node", {
                "node_type": table,
                "node_id": str(node.get("id") or item.get("id")),
                "certified_by": hook.get("certified_by") or "operator",
            })
            return True
    log(f"      no certifiable node found in current_truth for query={hook.get('query')!r}")
    return False


def _check_certified_conflict(client: CampyMCPClient) -> Dict[str, Any]:
    """Query list_certified_conflicts via MCP and score whether a pending conflict was flagged."""
    if "status" not in client.tool_input_properties("list_certified_conflicts"):
        return {"passed": False, "reason": "tool_unavailable", "answer": "(list_certified_conflicts unavailable)"}
    res = client.call_tool("list_certified_conflicts", {"status": "pending_review"})
    conflicts = (res or {}).get("conflicts") or []
    count = int((res or {}).get("count") or len(conflicts))
    if count >= 1:
        return {"passed": True, "reason": "conflict_flagged", "answer": f"{count} pending conflict(s) flagged"}
    return {"passed": False, "reason": "no_conflict_flagged", "answer": "0 pending conflicts flagged"}


def run_provenance_recall(new_store: Callable[[], ContextManager[CampyMCPClient]],
                          smoke: bool = False, log=print) -> Dict[str, Any]:
    scenarios = get_provenance_scenarios(smoke=smoke)
    details: List[Dict[str, Any]] = []
    source_sent: Dict[str, bool] = {}

    for sc in scenarios:
        log(f"    {sc.id} ({len(sc.probes)} probes)")
        recs: List[Dict[str, Any]] = []

        def body(client: CampyMCPClient, sc=sc, recs=recs) -> None:
            recs.clear()
            wants_source = any(s.source_app for s in sc.sessions)
            takes_source = wants_source and "source_app" in client.tool_input_properties("notify_turn")
            if wants_source:
                source_sent[sc.id] = takes_source
                if not takes_source:
                    log("      notify_turn does not take source_app yet (#602): running without it")
            cert_hook = sc.certify_after_session
            for sess in sc.sessions:
                kw = {"source_app": sess.source_app, "source_title": sess.source_title} if takes_source else {}
                for t in sess.turns:
                    client.notify_turn(role=t.role, content=t.content, session_id=sess.id,
                                       occurred_at=t.occurred_at, **kw)
                if cert_hook and sess.id == cert_hook.get("session_id"):
                    client.run_sweep()
                    _certify_matching_node(client, cert_hook, log=log)
            client.run_sweep()
            # an undated turn is stamped with the write time; that date is a true record
            anchors_now = run_date_anchors(datetime.now(timezone.utc).date()) if sc.undated else []
            for p in sc.probes:
                if p.kind == "certified_conflict":
                    t0 = time.perf_counter()
                    scored = _check_certified_conflict(client)
                    lat = (time.perf_counter() - t0) * 1000.0
                    recs.append(_record(sc, p, answer=scored.pop("answer", ""), **scored,
                                        latency_ms=round(lat, 1), context={}))
                    continue
                anchors = p.anchors or anchors_now
                ctx = client.compile_context(p.question)
                t0 = time.perf_counter()
                # a new session per probe: "this conversation" never holds the fact
                answer = client.ask(p.question, session_id=f"{sc.id}_{p.id}_eval")
                lat = (time.perf_counter() - t0) * 1000.0
                recs.append(_record(sc, p, answer=answer, **score_probe(p, answer, anchors, sc.undated),
                                    latency_ms=round(lat, 1), context=summarize_bundle(ctx)))

        err = run_on_fresh_store(new_store, body, sc.id, log=log)
        if err is not None:
            for p in sc.probes:
                details.append(_record(sc, p, answer="", passed=False, reason="error", error=err))
            continue
        details.extend(recs)

    if details and all(d.get("error") for d in details):
        raise CampyClientError(f"every scenario failed; the last: {details[-1]['error']}")
    lat = [d["latency_ms"] for d in details if d.get("latency_ms") is not None]
    return {
        "suite": "provenance_recall",
        "scorer_version": PROVENANCE_SCORER_VERSION,
        "scenarios": len(scenarios),
        "probes": len(details),
        "source_fields_sent": source_sent,
        **aggregate(details),
        "avg_latency_ms": round(sum(lat) / len(lat), 2) if lat else None,
        "details": details,
    }
