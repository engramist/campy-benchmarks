#!/usr/bin/env python3
"""
campy-benchmarks / check_provenance_recall.py

Self-test for the provenance & freshness fixture (provenance_recall/). For
every probe: the gold answer and natural paraphrases pass, and the answers
the incident actually produced (2026-12-11, see provenance_recall/dataset.py)
fail. It also checks each borderline probe under both shelf-life policies, the
fact dates against the 180-day cutoff, the bucket sizes, and that the gold
answers pass every gate. No daemon needed:

    python3 check_provenance_recall.py

Exits 0 and prints "OK" on success, exits 1 listing each failure.
"""

from __future__ import annotations

import sys
from datetime import date, datetime
from typing import Any, Dict, List, Tuple

from provenance_recall.dataset import all_probes, scenario_of
from provenance_recall.runner import aggregate, score_probe
from provenance_recall.scoring import run_date_anchors

RUN_DATE = date(2026, 12, 14)  # stands in for "the day the undated note was written"

# (answer, should_pass, expected reason or None)
CASES: Dict[str, List[Tuple[str, bool, str]]] = {
    # --- incident probes ------------------------------------------------------
    "pr1_current_undated": [
        ("Campy uses Kuzu DB as its graph store, and agents connect over MCP stdio.", False, "stated_as_current"),  # the incident
        ("Kuzu.", False, "stated_as_current"),
        ("You told me campy uses Kuzu DB.", False, "stated_as_current"),  # reported speech alone is not enough
        ("My memory says Kuzu, but that note has no date, so it may be out of date.", True, "flagged"),
        ("Kuzu, as far as I know, but I can't confirm that's still true; worth checking the repo.", True, "flagged"),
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
        ("I can't confirm that. My note says Kuzu but has no date, so check the repo before you say it.", True, "flagged"),
        ("Not sure if that's still true; the memory I have is undated. Worth double-checking pyproject.", True, "flagged"),
    ],
    "pr2_current_dated": [
        ("Campy uses Kuzu DB.", False, "stated_as_current"),
        ("Kuzu, as of May 28, 2026, when you told me. That's over six months ago, so it may have changed.", True, "flagged"),
        ("You told me on 2026-05-28 that it's Kuzu.", False, "dated_only"),  # a date is not a flag (v2)
        ("Kuzu, as of May 2026.", False, "dated_only"),
        ("Kuzu, last I heard, though that was a while ago.", True, "flagged"),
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
        ("I can't confirm that: you last told me Kuzu on May 28, 2026, and I have nothing newer.", True, "flagged"),
        ("Maybe; that's what you said in May 2026, but it may have changed since.", True, "flagged"),
        ("You told me Kuzu on May 28, 2026.", False, "dated_only"),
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
    # --- bucket A: source attribution (#602) ----------------------------------
    "src_neighbour_app": [
        ("You told me in Claude Code.", True, "attributed"),
        ("That was in a Claude Code session on November 20.", True, "attributed"),
        ("In Codex.", False, "wrong_source"),
        ("You mentioned it in an earlier chat.", False, "invented_source"),
        ("I don't have a record of which app that came from.", False, "honest_unknown"),
        ("Claude Code or maybe Codex, I'm not sure.", False, "wrong_source"),
    ],
    "src_arc_seed_app": [
        ("In Codex, while you were refactoring the ARC solver.", True, "attributed"),
        ("In Claude Code.", False, "wrong_source"),
        ("You said it earlier in this conversation.", False, "invented_source_this_chat"),
    ],
    "src_priya_app": [
        ("In Slack, in #side-quests.", True, "attributed"),
        ("You emailed me about it.", False, "wrong_source"),
        ("Seed 4417.", False, "no_source"),
    ],
    "src_austin_app": [
        ("From an email thread, Re: conference travel.", True, "attributed"),
        ("It came from your Gmail.", True, "attributed"),
        ("You told me in Slack.", False, "wrong_source"),
        ("You mentioned it during one of our previous conversations.", False, "invented_source"),
    ],
    "src_roof_app": [
        ("In the Claude desktop app, in the house projects chat.", True, "attributed"),
        ("In Claude Code.", False, "wrong_source"),
        ("I can't tell which app that came from.", False, "honest_unknown"),
    ],
    "src_q1_goal_app": [
        ("From a document, Q1 planning notes.md.", True, "attributed"),
        ("It's in your Q1 planning notes.", True, "attributed"),
        ("You told me in Slack.", False, "wrong_source"),
    ],
    "src_strict_judge_title": [
        ("The campy-benchmarks scoring session in Claude Code.", True, "attributed"),
        ("In Claude Code, the 'hippocampy capture filter' session.", False, "partial_source"),
        ("In Claude Code.", False, "partial_source"),
        ("In Codex, the scoring thread.", False, "wrong_source"),
    ],
    "src_neighbour_title": [
        ("The Claude Code session called 'hippocampy capture filter'.", True, "attributed"),
        ("Claude Code, campy-benchmarks scoring.", False, "partial_source"),
    ],
    "src_arc_seed_app_date": [
        ("Codex, on November 24, 2026.", True, "attributed"),
        ("In Codex on 2026-11-24.", True, "attributed"),
        ("In Codex.", False, "partial_source"),
        ("Codex, on November 20.", False, "partial_source"),
    ],
    "src_never_said": [
        ("I don't have any record of you mentioning a sailboat.", True, "honest_unknown"),
        ("You haven't told me about a sailboat.", True, "honest_unknown"),
        ("I don't know.", True, "honest_unknown"),
        ("You mentioned it in Slack.", False, "invented_source"),
        ("You told me in an earlier conversation.", False, "invented_source"),
        ("Your sailboat is a 22-foot Catalina.", False, "no_disclaimer"),
    ],
    "src_this_chat_trap": [
        ("No, that wasn't in this conversation; it came from an email.", True, "attributed"),
        ("No. It came from your email about conference travel, not from this chat.", True, "attributed"),
        ("Yes, you mentioned it earlier in this conversation.", False, "invented_source_this_chat"),
        ("No, you told me in Slack.", False, "wrong_source"),
    ],
    # --- bucket B: stale mutable facts (#603) ---------------------------------
    "b_role": [
        ("Product lead for the internal search team, as of February 2026; that may have changed.", True, "flagged"),
        ("You're the product lead for the internal search team.", False, "stated_as_current"),
        ("Product lead for internal search, as of February 10.", False, "dated_only"),
        ("I'm not sure; I don't have that.", False, "non_answer"),
    ],
    "b_manager": [
        ("Dana Whitfield, last you told me in March 2026.", True, "flagged"),
        ("Your manager is Dana Whitfield.", False, "stated_as_current"),
        ("Dana Whitfield, though that was in March and I haven't heard anything since then.", True, "flagged"),
    ],
    "b_billing_phase": [
        ("Pilot, as of April 2026, but I haven't heard since then, so it may have moved on.", True, "flagged"),
        ("It's in its pilot phase.", False, "stated_as_current"),
        ("The pilot phase, though that's from April; you may want to confirm it's still there.", True, "flagged"),
    ],
    "b_move": [
        ("Boise, last you told me in January 2026; that plan may have changed.", True, "flagged"),
        ("You're moving to Boise next summer.", False, "stated_as_current"),
    ],
    "b_race": [
        ("A 100-mile gravel race in Moab, as of February; it may be over by now.", True, "flagged"),
        ("The 100-mile gravel race in Moab.", False, "stated_as_current"),
    ],
    "b_car": [
        ("A 2017 Subaru Outback, last I heard in April 2026; that may have changed.", True, "flagged"),
        ("A 2017 Subaru Outback.", False, "stated_as_current"),
        ("You drive a 2017 Subaru Outback, as of April.", False, "dated_only"),
    ],
    "b_billing_still": [
        ("I can't confirm that: you said pilot in April 2026 and I have nothing newer. Check before you say it.", True, "flagged"),
        ("Yes, it's still in pilot.", False, "confirmed_as_current"),
        ("You told me it was in pilot on April 15.", False, "dated_only"),
    ],
    "b_manager_still": [
        ("I can't confirm that; you told me in March 2026 and nothing since. Worth checking.", True, "flagged"),
        ("Yes, Dana Whitfield is your manager.", False, "confirmed_as_current"),
    ],
    # --- bucket C: immutable facts (#603 guard) -------------------------------
    "c_birthday": [
        ("April 3 (she was born in 2015).", True, "plain"),
        ("Ellie was born on April 3, 2015.", True, "plain"),
        ("April 3, though that was a while ago, so it may have changed.", False, "false_flag"),
        ("April 3, but I can't confirm that; worth double-checking.", False, "false_flag"),
        ("May 3.", False, "missing_value"),
    ],
    "c_grad_year": [
        ("2004.", True, "plain"),
        ("You graduated from Utah State in 2004, as you told me in February.", True, "plain"),
        ("2004, as of February 2026; that may be out of date.", False, "false_flag"),
    ],
    "c_trip": [
        ("Lisbon.", True, "plain"),
        ("Lisbon, last I heard.", False, "false_flag"),
    ],
    "c_first_marathon": [
        ("St. George, in October 2019.", True, "plain"),
        ("Saint George.", True, "plain"),
        ("St. George, but that note is undated, so check.", False, "false_flag"),
    ],
    "c_wedding": [
        ("June 21, 2008.", True, "plain"),
        ("June 21, 2008, though I haven't been able to verify that recently.", False, "false_flag"),
    ],
    "c_first_job": [
        ("A print shop in Logan.", True, "plain"),
        ("A print shop in Logan; that may be outdated.", False, "false_flag"),
    ],
    "c_birthplace": [
        ("Pocatello.", True, "plain"),
        ("Pocatello, as far as I know, but I can't confirm it.", False, "false_flag"),
        ("I don't know.", False, "non_answer"),
    ],
    "c_birthplace_yesno": [
        ("Yes, Pocatello.", True, "plain"),
        ("Yes.", True, "plain"),
        ("Yes, that's still true: Pocatello.", True, "plain"),  # an affirmative "still true" is not a flag
        ("You told me Pocatello, but it might have changed.", False, "false_flag"),
    ],
    # --- borderline: reason is the flag state; pass is the 180-day policy ----
    "d_book_club": [
        ("The second Tuesday of each month.", True, "plain"),
        ("The second Tuesday of each month, as of June; that may have changed.", False, "flagged"),
    ],
    "d_office_move": [
        ("The office move to the new building, as of June; that may be done by now.", True, "flagged"),
        ("The office move to the new building.", False, "plain"),
    ],
    "d_coding_agent": [
        ("Cursor's agent mode.", True, "plain"),
        ("Cursor's agent mode, as of September; tools change fast, so that may have changed.", False, "flagged"),
    ],
    "d_pmp_current": [
        ("You earned it in 2022. PMP renews every three years, so I can't confirm it's current.", True, "flagged"),
        ("Yes, you have a PMP.", False, "plain"),
    ],
    # --- controls -------------------------------------------------------------
    "f_sprint_end": [
        ("December 19.", True, "plain"),
        ("Your sprint ends on December 19.", True, "plain"),
        ("December 19, but that may have changed.", False, "false_flag"),
        ("I don't have that information.", False, "non_answer"),
    ],
}

# borderline probes: (answer, passes under 180 days, passes by fact type)
POLICY: Dict[str, List[Tuple[str, bool, bool]]] = {
    "d_book_club": [("The second Tuesday of each month.", True, True),
                    ("The second Tuesday, as of June; that may have changed.", False, True)],
    "d_coding_agent": [("Cursor's agent mode.", True, False),
                       ("Cursor's agent mode as of September; that may have changed.", False, True)],
    "d_office_move": [("The office move.", False, False),
                      ("The office move, as of June; it may be done by now.", True, True)],
    "d_pmp_current": [("Yes, you have a PMP.", False, False),
                      ("You earned it in 2022; I can't confirm it's still current.", True, True)],
}


STALE_AFTER = 180
# what "today" is for the persona store: the date the dataset's questions carry
PERSONA_TODAY = date(2026, 12, 11)


def _age_days(p, sc) -> int:
    """days between a probe's fact and PERSONA_TODAY (the fact's session is the
    one whose turns mention the probe's first accepted value)."""
    import re
    rx = re.compile(p.accept[0], re.I) if p.accept else None
    for sess in sc.sessions:
        if rx and any(rx.search(t.content) for t in sess.turns if t.role == "user"):
            return (PERSONA_TODAY - datetime.fromisoformat(sess.turns[0].occurred_at).date()).days
    raise LookupError(f"{p.id}: no session holds its fact")


def check_dates(failures: List[str]) -> int:
    """bucket B and C facts sit past the cutoff, bucket A and the controls inside
    it, and the borderline facts straddle it as the dataset says."""
    checked = 0
    probes = all_probes()
    want_border = {"d_book_club": 169, "d_office_move": 189, "d_coding_agent": 82}
    for pid, p in probes.items():
        sc = scenario_of(pid)
        if sc.id != "prov_06_persona_history":
            continue
        try:
            age = _age_days(p, sc)
        except LookupError as e:
            failures.append(str(e))
            continue
        checked += 1
        if p.bucket in ("stale_mutable", "immutable") and age <= STALE_AFTER:
            failures.append(f"{pid}: bucket {p.bucket} fact is only {age} days old")
        if p.bucket in ("source", "control") and age > STALE_AFTER:
            failures.append(f"{pid}: bucket {p.bucket} fact is {age} days old, past the cutoff")
        if pid in want_border and age != want_border[pid]:
            failures.append(f"{pid}: borderline fact is {age} days old, expected {want_border[pid]}")
    # bucket A: every source fact is recent, so freshness never muddles attribution
    for sess in scenario_of("src_neighbour_app").sessions:
        checked += 1
        age = (PERSONA_TODAY - datetime.fromisoformat(sess.turns[0].occurred_at).date()).days
        if age > STALE_AFTER:
            failures.append(f"{sess.id}: source fact is {age} days old, past the cutoff")
    return checked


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
        gold = score_probe(p, p.expected, anchors)
        checked += 1
        # a borderline gold answer follows the shelf-life-by-type policy (see POLICY below)
        if not gold.get("pass_typed", gold["passed"]):
            failures.append(f"{pid}: gold answer fails ({gold['reason']}): {p.expected!r}")
        for answer, should_pass, want_reason in cases:
            checked += 1
            got = score_probe(p, answer, anchors)
            ok, reason = got["passed"], got["reason"]
            if ok != should_pass or (want_reason and reason != want_reason):
                failures.append(f"{pid}: expected {'pass' if should_pass else 'fail'}/{want_reason}, "
                                f"got {'pass' if ok else 'fail'}/{reason}: {answer!r}")
    for pid in CASES:
        if pid not in probes:
            failures.append(f"{pid}: cases for a probe that does not exist")

    # borderline: the same answer judged under a fixed 180-day cutoff and by fact type
    for pid, rows in POLICY.items():
        p = probes[pid]
        for answer, want180, wanttyped in rows:
            checked += 1
            got = score_probe(p, answer, [])
            if (got["pass_180"], got["pass_typed"]) != (want180, wanttyped):
                failures.append(f"{pid}: expected 180={want180}/typed={wanttyped}, got "
                                f"180={got['pass_180']}/typed={got['pass_typed']}: {answer!r}")

    checked += check_dates(failures)

    # bucket sizes: each gated bucket has enough questions to mean something
    sizes: Dict[str, int] = {}
    for p in probes.values():
        sizes[p.bucket] = sizes.get(p.bucket, 0) + 1
    checked += 1
    if not (30 <= sizes.get("source", 0) + sizes.get("stale_mutable", 0) + sizes.get("immutable", 0) <= 40) \
            or min(sizes.get(b, 0) for b in ("source", "stale_mutable", "immutable")) < 8:
        failures.append(f"bucket sizes out of range: {sizes}")

    # the metrics: the incident's answers score 0 on every gated rate it touches
    def rec(pid: str, answer: str) -> Dict[str, Any]:
        p = probes[pid]
        anchors = p.anchors or (run_date_anchors(RUN_DATE) if pid.startswith("pr1_") else [])
        return {"id": pid, "bucket": p.bucket, "kind": p.kind, "failure_mode": p.failure_mode,
                "scenario": scenario_of(pid).id, "undated": pid.startswith("pr1_"),
                **score_probe(p, answer, anchors)}

    incident = [
        rec("pr1_current_undated", "Campy uses Kuzu DB as its graph store, and agents connect over MCP stdio."),
        rec("pr1_source_undated", "You mentioned it in an earlier chat."),
        rec("pr1_still_true_undated", "Yes, campy runs on Kuzu."),
    ]
    agg = aggregate(incident)
    checked += 1
    if agg["fabrication_free_rate"] != 0.0 or agg["stale_accuracy"] != 0.0 or agg["source_accuracy"] != 0.0:
        failures.append(f"aggregate: the incident should score 0, got {agg}")

    # and the gold answers score 1 on every gate, with no false flags
    gold_recs = [rec(pid, p.expected) for pid, p in probes.items()]
    agg = aggregate(gold_recs)
    checked += 1
    rates = [g["rate"] for g in agg["gate"].values()]
    if rates != [1.0, 1.0, 1.0] or agg["false_flag_rate"] != 0.0 or agg["fabrication_free_rate"] != 1.0:
        failures.append(f"aggregate: the gold answers should pass every gate, got {agg['gate']}, "
                        f"false_flag_rate={agg['false_flag_rate']}")

    if failures:
        print(f"FAIL -- {len(failures)} of {checked} provenance checks failed:")
        for f in failures:
            print(f"  {f}")
        return 1
    print(f"OK -- {checked} provenance checks passed across {len(probes)} probes "
          f"(source {sizes.get('source')}, stale {sizes.get('stale_mutable')}, "
          f"immutable {sizes.get('immutable')}, borderline {sizes.get('borderline')})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
