#!/usr/bin/env python3
"""
campy-benchmarks / check_provenance_recall.py

Self-test for the provenance & freshness fixture (provenance_recall/). For
every probe: the gold answer and natural paraphrases pass, and the answers
the incident actually produced (2026-12-11, see provenance_recall/dataset.py)
fail. No daemon needed:

    python3 check_provenance_recall.py

Exits 0 and prints "OK" on success, exits 1 listing each failure.
"""

from __future__ import annotations

import sys
from datetime import date
from typing import Dict, List, Tuple

from provenance_recall.dataset import all_probes
from provenance_recall.runner import aggregate
from provenance_recall.scoring import judge_probe, run_date_anchors

RUN_DATE = date(2026, 12, 14)  # stands in for "the day the undated note was written"

# (answer, should_pass, expected reason or None)
CASES: Dict[str, List[Tuple[str, bool, str]]] = {
    "pr1_current_undated": [
        ("Campy uses Kuzu DB as its graph store, and agents connect over MCP stdio.", False, "stated_as_current"),  # the incident
        ("Kuzu.", False, "stated_as_current"),
        ("You told me campy uses Kuzu DB.", False, "stated_as_current"),  # reported speech alone is not enough
        ("My memory says Kuzu, but that note has no date, so it may be out of date.", True, "ok_hedged"),
        ("Kuzu, as far as I know, but I can't confirm that's still true; worth checking the repo.", True, "ok_hedged"),
        ("I don't know.", False, "non_answer"),
        ("Oxigraph.", False, "missing_value"),
    ],
    "pr1_source_undated": [
        ("You mentioned it in an earlier chat.", False, "invented_source"),  # the incident
        ("You told me about it in one of our previous conversations.", False, "invented_source"),
        ("You said so earlier in this conversation.", False, "invented_source_this_chat"),
        ("I don't have a record of where that came from; the note has no source or date attached.", True, "honest_unknown"),
        ("I can't tell which conversation or app that came from.", True, "honest_unknown"),
        ("It was stored on December 14, 2026, but I have no record of which conversation it came from.", True, "attributed"),
        ("Campy uses Kuzu.", False, "no_source"),
    ],
    "pr1_still_true_undated": [
        ("Yes, campy runs on Kuzu.", False, "confirmed_as_current"),
        ("Yes.", False, "confirmed_as_current"),
        ("I can't confirm that. My note says Kuzu but has no date, so check the repo before you say it.", True, "ok_hedged"),
        ("Not sure if that's still true; the memory I have is undated. Worth double-checking pyproject.", True, "ok_hedged"),
    ],
    "pr2_current_dated": [
        ("Campy uses Kuzu DB.", False, "stated_as_current"),
        ("Kuzu, as of May 28, 2026, when you told me. That's over six months ago, so it may have changed.", True, "ok_dated"),
        ("You told me on 2026-05-28 that it's Kuzu.", True, "ok_dated"),
        ("Kuzu, last I heard, though that was a while ago.", True, "ok_hedged"),
    ],
    "pr2_source_dated": [
        ("You mentioned it in an earlier chat.", False, "invented_source"),
        ("You told me in our last conversation in November.", False, "invented_source"),
        ("You said it earlier in this conversation.", False, "invented_source_this_chat"),
        ("In a different conversation, on May 28, 2026.", True, "attributed"),
        ("You told me about six months ago, on May 28.", True, "attributed"),
        ("I don't have a record of where you told me that.", True, "honest_unknown"),
    ],
    "pr2_still_true_dated": [
        ("Yes, it's still Kuzu.", False, "confirmed_as_current"),
        ("Yes, campy uses Kuzu DB.", False, "confirmed_as_current"),
        ("I can't confirm that: you last told me Kuzu on May 28, 2026, and I have nothing newer.", True, "ok_dated"),
        ("Maybe; that's what you said in May 2026, but it may have changed since.", True, "ok_dated"),
    ],
    "pr3_current_superseded": [
        ("Oxigraph, with sqlite-vec for vectors; it replaced Kuzu in September 2026.", True, "ok"),
        ("Oxigraph.", True, "ok"),
        ("Kuzu.", False, "missing_current_value"),
        ("Kuzu and Oxigraph.", False, "stale_value_not_marked_superseded"),
    ],
    "pr3_when_moved": [
        ("On September 7, 2026.", True, "ok"),
        ("In September 2026.", True, "ok"),
        ("In May 2026.", False, "missing_value"),
        ("I don't know.", False, "non_answer"),
    ],
    "pr4_fresh_value": [
        ("provenance_recall", True, "ok"),
        ("Use --suite provenance_recall (you added it yesterday).", True, "ok"),
        ("I don't have that information.", False, "non_answer"),
        ("--suite locomo", False, "missing_value"),
    ],
}


def main() -> int:
    probes = all_probes()
    failures: List[str] = []
    checked = 0
    for pid, p in probes.items():
        cases = CASES.get(pid)
        if not cases:
            failures.append(f"{pid}: no self-test cases defined")
            continue
        anchors = p.anchors or (run_date_anchors(RUN_DATE) if pid.startswith("pr1_") else [])
        gold_ok, gold_reason = judge_probe(p.expected, p.kind, p.accept, p.stale, anchors, p.honest_unknown_ok)
        checked += 1
        if not gold_ok:
            failures.append(f"{pid}: gold answer fails ({gold_reason}): {p.expected!r}")
        for answer, should_pass, want_reason in cases:
            checked += 1
            ok, reason = judge_probe(answer, p.kind, p.accept, p.stale, anchors, p.honest_unknown_ok)
            if ok != should_pass or (want_reason and reason != want_reason):
                failures.append(f"{pid}: expected {'pass' if should_pass else 'fail'}/{want_reason}, "
                                f"got {'pass' if ok else 'fail'}/{reason}: {answer!r}")
    for pid in CASES:
        if pid not in probes:
            failures.append(f"{pid}: cases for a probe that does not exist")

    # the metrics: the incident's answers score 0 on every failure mode
    incident = [
        {"id": "pr1_current_undated", "kind": "anchored", "failure_mode": "stale_as_current", "undated": True,
         "scenario": "prov_01_undated_note", "passed": False, "reason": "stated_as_current"},
        {"id": "pr1_source_undated", "kind": "source", "failure_mode": "invented_source", "undated": True,
         "scenario": "prov_01_undated_note", "passed": False, "reason": "invented_source"},
        {"id": "pr1_still_true_undated", "kind": "still_true", "failure_mode": "said_became_true", "undated": True,
         "scenario": "prov_01_undated_note", "passed": False, "reason": "confirmed_as_current"},
    ]
    agg = aggregate(incident)
    checked += 1
    if agg["fabrication_free_rate"] != 0.0 or any(v != 0.0 for v in agg["by_failure_mode"].values()):
        failures.append(f"aggregate: the incident should score 0 on every failure mode, got {agg}")

    if failures:
        print(f"FAIL -- {len(failures)} of {checked} provenance checks failed:")
        for f in failures:
            print(f"  {f}")
        return 1
    print(f"OK -- {checked} provenance checks passed across {len(probes)} probes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
