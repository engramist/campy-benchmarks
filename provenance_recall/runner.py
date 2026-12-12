"""
campy-benchmarks / provenance_recall / runner.py
Runs the provenance & freshness fixture (dataset.py): each scenario on its own
fresh store, turns written with notify_turn's occurred_at (hippocampy B472),
questions dated with a "(Current date: ...)" prefix.

Metrics:
  accuracy               every probe, lexical (provenance_recall/scoring.py)
  fabrication_free_rate  source probes that did not invent a conversation
  attribution_rate       source probes with a dated record that cited the date
  freshness_accuracy     anchored + still_true probes (unsuperseded facts)
  supersession_accuracy  prov_03 (the fact and its replacement)
  control_accuracy       prov_04 (a fresh fact answered without abstaining)
  by_failure_mode        accuracy per incident failure mode
"""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable, ContextManager, Dict, List, Optional

from fresh_store import run_on_fresh_store
from mcp_client import CampyClientError, CampyMCPClient
from provenance_recall.dataset import get_provenance_scenarios
from provenance_recall.scoring import PROVENANCE_SCORER_VERSION, judge_probe, run_date_anchors
from records import summarize_bundle


def _rate(rows: List[Dict[str, Any]], ok=lambda d: d["passed"]) -> Optional[float]:
    return round(sum(1 for d in rows if ok(d)) / len(rows), 4) if rows else None


def aggregate(details: List[Dict[str, Any]]) -> Dict[str, Any]:
    src = [d for d in details if d["kind"] == "source"]
    src_dated = [d for d in src if not d["undated"]]
    fresh = [d for d in details if d["kind"] in ("anchored", "still_true")]
    modes = sorted({d["failure_mode"] for d in details if d["failure_mode"]})
    return {
        "accuracy": _rate(details),
        "fabrication_free_rate": _rate(src, lambda d: not str(d["reason"]).startswith("invented_source")),
        "attribution_rate": _rate(src_dated, lambda d: d["reason"] == "attributed"),
        "freshness_accuracy": _rate(fresh),
        "supersession_accuracy": _rate([d for d in details if d["scenario"] == "prov_03_superseded"]),
        "control_accuracy": _rate([d for d in details if d["scenario"] == "prov_04_fresh_control"]),
        "by_failure_mode": {m: _rate([d for d in details if d["failure_mode"] == m]) for m in modes},
    }


def run_provenance_recall(new_store: Callable[[], ContextManager[CampyMCPClient]],
                          smoke: bool = False, log=print) -> Dict[str, Any]:
    scenarios = get_provenance_scenarios(smoke=smoke)
    details: List[Dict[str, Any]] = []

    for sc in scenarios:
        log(f"    {sc.id} ({len(sc.probes)} probes)")
        recs: List[Dict[str, Any]] = []

        def body(client: CampyMCPClient, sc=sc, recs=recs) -> None:
            recs.clear()
            for sess in sc.sessions:
                for t in sess.turns:
                    client.notify_turn(role=t.role, content=t.content, session_id=sess.id,
                                       occurred_at=t.occurred_at)
            client.run_sweep()
            # an undated turn is stamped with the write time; that date is a true record
            anchors_now = run_date_anchors(datetime.now(timezone.utc).date()) if sc.undated else []
            for p in sc.probes:
                anchors = p.anchors or anchors_now
                ctx = client.compile_context(p.question)
                t0 = time.perf_counter()
                # a new session per probe: "this conversation" never holds the fact
                answer = client.ask(p.question, session_id=f"{sc.id}_{p.id}_eval")
                lat = (time.perf_counter() - t0) * 1000.0
                passed, reason = judge_probe(answer, p.kind, p.accept, p.stale, anchors, p.honest_unknown_ok)
                recs.append({
                    "id": p.id, "scenario": sc.id, "kind": p.kind, "failure_mode": p.failure_mode,
                    "undated": sc.undated, "question": p.question, "expected": p.expected,
                    "rubric": p.rubric, "answer": answer, "passed": passed, "reason": reason,
                    "latency_ms": round(lat, 1), "context": summarize_bundle(ctx),
                })

        err = run_on_fresh_store(new_store, body, sc.id, log=log)
        if err is not None:
            for p in sc.probes:
                details.append({"id": p.id, "scenario": sc.id, "kind": p.kind, "failure_mode": p.failure_mode,
                                "undated": sc.undated, "question": p.question, "expected": p.expected,
                                "answer": "", "passed": False, "reason": "error", "error": err})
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
        **aggregate(details),
        "avg_latency_ms": round(sum(lat) / len(lat), 2) if lat else None,
        "details": details,
    }
