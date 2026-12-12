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
  accuracy               every probe except the borderline ones
  fabrication_free_rate  bucket A probes that did not invent or misname a source
  false_flag_rate        bucket C + controls that were flagged anyway
  borderline             each borderline probe under a fixed 180-day cutoff
                         and under a shelf life by fact type (not gated)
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
from provenance_recall.scoring import (PROVENANCE_SCORER_VERSION, judge_policy, judge_probe, judge_v2,
                                       run_date_anchors)
from records import summarize_bundle

V1_KINDS = {"value", "plain", "anchored", "still_true", "source"}
GATED = ("source", "stale_mutable", "immutable")
FABRICATED = ("invented_source", "invented_source_this_chat", "wrong_source")


def score_probe(p: ProvenanceProbe, answer: str, anchors: List[str]) -> Dict[str, Any]:
    """{passed, reason} for any probe. Borderline probes also get pass_180 and
    pass_typed, and stay out of every gated rate."""
    if p.kind == "flag_policy":
        ok180, state = judge_policy(answer, p.accept, p.expect_180)
        oktyped, _ = judge_policy(answer, p.accept, p.expect_typed)
        return {"passed": ok180, "reason": state, "pass_180": ok180, "pass_typed": oktyped}
    if p.kind in V1_KINDS:
        ok, reason = judge_probe(answer, p.kind, p.accept, p.stale, anchors, p.honest_unknown_ok)
    else:
        ok, reason = judge_v2(answer, p.kind, accept=p.accept, apps=p.apps, allow_also=p.allow_also,
                              require=p.require, anchors=anchors, app_given=p.app_in_question)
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

    src, stale, imm, ctrl, border = by("source"), by("stale_mutable"), by("immutable"), by("control"), by("borderline")
    gated = [d for d in details if d.get("bucket") != "borderline"]
    modes = sorted({d["failure_mode"] for d in gated if d.get("failure_mode")})
    return {
        "accuracy": _rate(gated),
        "source_accuracy": _rate(src),
        "stale_accuracy": _rate(stale),
        "immutable_accuracy": _rate(imm),
        "gate": {
            "602_source_attribution": _count(src),
            "603_stale_mutable_flagged": _count(stale),
            "603_immutable_not_flagged": _count(imm),
        },
        "fabrication_free_rate": _rate(src, lambda d: d["reason"] not in FABRICATED),
        "false_flag_rate": _rate(imm + ctrl, lambda d: d["reason"] == "false_flag"),
        "supersession_accuracy": _rate(by("supersession")),
        "control_accuracy": _rate(ctrl),
        "borderline": {
            "fixed_180_days": _count(border, lambda d: bool(d.get("pass_180"))),
            "by_fact_type": _count(border, lambda d: bool(d.get("pass_typed"))),
            "states": {d["id"]: d["reason"] for d in border},
        },
        "reasons": {b: _tally(by(b)) for b in GATED},
        "by_failure_mode": {m: _rate([d for d in gated if d.get("failure_mode") == m]) for m in modes},
    }


def _record(sc, p: ProvenanceProbe, **extra) -> Dict[str, Any]:
    return {"id": p.id, "scenario": sc.id, "bucket": p.bucket, "kind": p.kind,
            "failure_mode": p.failure_mode, "undated": sc.undated, "question": p.question,
            "expected": p.expected, "rubric": p.rubric, **extra}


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
            for sess in sc.sessions:
                kw = {"source_app": sess.source_app, "source_title": sess.source_title} if takes_source else {}
                for t in sess.turns:
                    client.notify_turn(role=t.role, content=t.content, session_id=sess.id,
                                       occurred_at=t.occurred_at, **kw)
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
                recs.append(_record(sc, p, answer=answer, **score_probe(p, answer, anchors),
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
