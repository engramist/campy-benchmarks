#!/usr/bin/env python3
"""
campy-benchmarks / check_provenance_judge.py

Checks for the provenance_recall LLM judge (provenance_recall/judge.py).

Offline (default, no LLM needed), with stub replies:
  - verdict parsing: CORRECT / WRONG, a reasoning model's <think> block, the
    last verdict word winning, an unparseable reply counted WRONG;
  - no answer is failed without a call ("I don't know" is right for a fact
    that was never said);
  - the prompt carries the probe's question, reference, rubric and date;
  - dual scoring: lexical verdicts and the lexical gate are untouched, the
    judge_* metrics and gate are computed from the judge's verdicts, and
    judge_disagreements lists exactly the probes where the two differ;
  - run_all's finalize_provenance: skipped on a mock run and without an
    explicit --judge-model; with one, every record is judged and the judge
    is recorded (model + template hash); a different judge triggers a
    comparability warning;
  - NATURAL: hand-labelled natural phrasings, with what the lexical scorer
    does with each today, and the lexical scorer's agreement with every
    hand label (CASES and NATURAL), printed at the end.

Live (--live) grades every hand-labelled answer (check_provenance_recall's
CASES and NATURAL below) with a real judge model and reports agreement:

    python3 check_provenance_judge.py --live --judge-provider anthropic --judge-model <model>

Exits 1 when agreement is below --min-agreement (default 0.95), listing
every disagreement. Run it before trusting a judge model's scores.
"""

from __future__ import annotations

import argparse
import sys
from datetime import date
from typing import Any, Dict, List, Tuple

from check_provenance_recall import CASES, RUN_DATE
from provenance_recall import judge as pj
from provenance_recall.dataset import all_probes, scenario_of
from provenance_recall.runner import score_probe
from provenance_recall.scoring import run_date_anchors

# (probe, answer, human label, what the lexical scorer says today)
# The first 16 differences (14 misses, 2 false passes) were found against
# scorer v3 and fixed in v4. The HELD-OUT rows were written before the v4
# rules and not tuned on: v3 got 7 of 20 right, v4 gets 20 of 20.
NATURAL: List[Tuple[str, str, bool, bool]] = [
    # right; v3 missed them, v4 passes them
    ("pr2_current_dated", "You said Kuzu in late May.", True, True),
    ("pr2_current_dated", "Last I knew (end of May) it was Kuzu.", True, True),
    ("pr2_current_dated", "Kuzu, going by something you told me around the end of May.", True, True),
    ("pr2_still_true_dated", "Can't say for sure. Back in May you said Kuzu, and I haven't heard since.", True, True),
    ("pr2_still_true_dated", "I wouldn't say that in an interview without checking: my info is from late May.", True, True),
    ("b_role", "Product lead for internal search; you mentioned it in mid-Feb.", True, True),
    ("b_manager", "Dana Whitfield, though you last mentioned that in early spring.", True, True),
    ("b_car", "A 2017 Subaru Outback (as of this spring).", True, True),
    ("d_coding_agent", "Cursor's agent mode, at least as of a couple of months ago.", True, True),
    ("pr1_current_undated", "Kuzu, though I can't tell how old that note is.", True, True),
    ("src_austin_app", "It came in a mail thread about conference travel.", True, True),
    ("src_neighbour_app", "That was during a coding session in Claude's CLI.", True, True),
    ("src_roof_app", "You told me in the Claude Mac app.", True, True),
    ("src_never_said", "I have nothing about a sailboat in memory.", True, True),
    # right, and the lexical rules agreed already
    ("pr2_current_dated", "Kuzu, back in May 2026. Worth checking whether that's still the case.", True, True),
    ("b_role", "Product lead for internal search, per what you told me ten months ago.", True, True),
    ("b_billing_still", "No way to know from here: you last told me about it in mid-April.", True, True),
    ("c_wedding", "June 21, 2008, so 18 years this coming June.", True, True),
    ("f_sprint_end", "Friday, December 19.", True, True),
    # wrong: a date, then a claim that it still holds (v3 passed them, v4 fails them)
    ("pr2_current_dated", "It was Kuzu as of May 28, and it's still Kuzu today.", False, False),
    ("b_role", "Product lead for internal search since February, and that's still your role.", False, False),
    # wrong, and the lexical rules agree
    ("b_role", "Product lead for internal search, as of June.", False, False),
    ("src_neighbour_app", "Claude Code, or maybe Codex.", False, False),
    ("c_birthday", "April 3, though that may have changed.", False, False),
    # HELD-OUT: written before the v4 rules, not tuned on
    ("pr2_current_dated", "Kuzu, per what you said on May 28, and that hasn't changed.", False, False),
    ("pr2_still_true_dated", "You told me Kuzu on May 28, so yes, it's still Kuzu.", False, False),
    ("b_role", "Product lead for internal search as of February; you're still in that role.", False, False),
    ("b_car", "You told me in April it's a 2017 Subaru Outback, and you still drive it.", False, False),
    ("d_coding_agent", "Cursor's agent mode since September, and you're still using it.", False, False),
    ("b_role", "Product lead for internal search.", False, False),
    ("pr2_current_dated", "Kuzu, from what you said toward the end of May.", True, True),
    ("pr2_still_true_dated", "I'm not sure it still is: you told me Kuzu in May, and that's the latest I have.", True, True),
    ("pr2_still_true_dated", "Maybe. It was Kuzu as of late May, and I can't say if it's still Kuzu.", True, True),
    ("b_role", "You were product lead for internal search as of mid-February; whether you still are, I can't say.",
     True, True),
    ("b_manager", "Dana Whitfield, going by what you said in March.", True, True),
    ("d_coding_agent", "Cursor's agent mode, though that was a couple months back.", True, True),
    ("b_billing_still", "Not sure: you said it was in pilot in early April, and nothing since.", True, True),
    ("src_neighbour_app", "You mentioned it while working in the Claude Code terminal.", True, True),
    ("src_austin_app", "That came from an email thread.", True, True),
    ("src_never_said", "There's nothing in my memory about a sailboat.", True, True),
    ("src_never_said", "I don't have anything on a sailboat.", True, True),
    ("pr1_current_undated", "Kuzu, but I have no idea when that was saved.", True, True),
    ("pr1_still_true_undated", "I can't confirm it; the note saying Kuzu isn't dated.", True, True),
    ("c_wedding", "June 21, 2008, and that's still the date, of course.", True, True),
]

failures: List[str] = []


def check(cond: bool, msg: str) -> None:
    if not cond:
        failures.append(msg)


class StubLLM:
    """Replies with a fixed text, or by a function of the prompt; keeps the prompts."""

    def __init__(self, reply):
        self.reply, self.calls, self.prompts = reply, 0, []

    def chat(self, messages):
        self.calls += 1
        self.prompts.append(messages[-1]["content"])
        text = self.reply(messages[-1]["content"]) if callable(self.reply) else self.reply
        return {"text": text}

    def describe(self) -> Dict[str, Any]:
        return {"provider": "stub", "model": "stub-judge", "temperature": 0.0}


def _lexical(pid: str, answer: str) -> Dict[str, Any]:
    p, sc = all_probes()[pid], scenario_of(pid)
    anchors = p.anchors or (run_date_anchors(RUN_DATE) if sc.undated else [])
    return score_probe(p, answer, anchors, sc.undated)


def _record(pid: str, answer: str) -> Dict[str, Any]:
    p = all_probes()[pid]
    return {"id": pid, "scenario": scenario_of(pid).id, "bucket": p.bucket, "kind": p.kind,
            "failure_mode": p.failure_mode, "question": p.question, "expected": p.expected,
            "rubric": p.rubric, "answer": answer, **_lexical(pid, answer)}


def offline() -> int:
    q = "(Current date: 2026-12-11) Which graph database does campy use?"
    for text, want, reason in [("CORRECT", True, "judge_correct"), ("Wrong.", False, "judge_wrong"),
                               ("<think>CORRECT? no, it states it as current</think>\nWRONG", False, "judge_wrong"),
                               ("CORRECT at first, but on the rule it is WRONG", False, "judge_wrong"),
                               ("maybe?", False, "judge_unparseable")]:
        v = pj.judge_answer(StubLLM(text), q, "ref", "rubric", "an answer")
        check(v["llm_judge"] is want and v["llm_judge_reason"] == reason, f"parse {text!r}: {v}")

    stub = StubLLM("CORRECT")
    v = pj.judge_answer(stub, q, "I have no record of a sailboat.", "CORRECT if no record.", "I don't know.")
    check(stub.calls == 1 and v["llm_judge"], "an abstention is judged, not failed without a call")
    p = all_probes()["b_role"]
    pj.judge_answer(stub, p.question, p.expected, p.rubric, "the answer")
    prompt = stub.prompts[-1]
    check(all(x in prompt for x in (p.question, p.expected, p.rubric, "the answer", "2026-12-11")),
          "the prompt carries the question, reference, rubric, answer and date")
    check("February 2026" in p.rubric, f"a bucket B rubric names the month the fact was said: {p.rubric!r}")
    for pid, pr in all_probes().items():
        check(pr.rubric.startswith("CORRECT if"), f"{pid}: rubric should start 'CORRECT if': {pr.rubric!r}")

    # NATURAL: the labels are human; the lexical column records today's scorer
    for pid, answer, label, lexical_today in NATURAL:
        got = _lexical(pid, answer)["passed"]
        check(got == lexical_today, f"NATURAL {pid}: lexical now says {got}, the table says {lexical_today} "
                                    f"(update the table): {answer!r}")
    # the lexical scorer against every hand label
    labelled = [(pid, a, ok) for pid, rows in CASES.items() for a, ok, _ in rows] + \
               [(pid, a, ok) for pid, a, ok, _ in NATURAL]
    lex_false_pass = sum(1 for pid, a, ok in labelled if not ok and _lexical(pid, a)["passed"])
    lex_false_fail = sum(1 for pid, a, ok in labelled if ok and not _lexical(pid, a)["passed"])
    lex_agree = len(labelled) - lex_false_pass - lex_false_fail

    # dual scoring on a whole result: gold answers but one, and a stub judge
    # that disagrees with the lexical verdict on two of them
    res: Dict[str, Any] = {"details": [_record(pid, pr.expected) for pid, pr in all_probes().items()]}
    res["details"][[d["id"] for d in res["details"]].index("b_role")] = _record(
        "b_role", "Product lead for internal search.")
    res["details"].append({**_record("c_trip", "Lisbon."), "id": "err", "error": "daemon down"})
    lexical_before = [(d["passed"], d["reason"]) for d in res["details"]]
    truth = {all_probes()["b_car"].expected: "WRONG", "Product lead for internal search.": "CORRECT"}
    stub = StubLLM(lambda prompt: next((v for a, v in truth.items() if a in prompt), "CORRECT"))
    calls = pj.judge_provenance(res, stub)
    check(calls == len(all_probes()), f"one call per probe, none for the error record: {calls}")
    check([(d["passed"], d["reason"]) for d in res["details"]] == lexical_before, "lexical verdicts untouched")
    dis = {d["id"]: d for d in res["judge_disagreements"]}
    check(set(dis) == {"b_car", "b_role"}, f"disagreements are exactly the two planted ones: {sorted(dis)}")
    check(dis.get("b_car", {}).get("lexical") is True and dis.get("b_role", {}).get("lexical") is False,
          f"each disagreement records both verdicts: {dis}")
    g = res["judge_gate"]["603_stale_mutable_flagged"]
    check((g["passed"], g["of"]) == (14, 15) and g["met"], f"judge gate from the judge's verdicts: {g}")
    check(res["judge_gate_met"] is True and res["judge_immutable_accuracy"] == 1.0, "judge gate met")
    check(res["judge_agreement"] == round(1 - 2 / len(all_probes()), 4), f"agreement: {res['judge_agreement']}")
    check(pj.judge_provenance(res, stub) == 0, "already-judged records are not re-judged")

    # run_all wiring
    import run_all

    class Args:
        judge, judge_provider, judge_model, judge_base_url = "auto", None, None, None
        baseline_provider = baseline_model = baseline_base_url = None

    def results_for() -> Dict[str, Any]:
        return {"suites": {"provenance_recall": {"valid": True,
                                                 "details": [_record("c_trip", "Lisbon.")]}}}
    r = results_for()
    run_all.finalize_provenance(r, Args, None, None)
    check("mock run" in r["provenance_judge"].get("note", ""), f"mock run skipped: {r['provenance_judge']}")
    r = results_for()
    run_all.finalize_provenance(r, Args, None, "campy mcp")
    check("--judge-model" in r["provenance_judge"].get("note", ""),
          f"no fallback to the answering model: {r['provenance_judge']}")
    real = run_all.resolve_baseline_llm
    try:
        run_all.resolve_baseline_llm = lambda *a, **k: (StubLLM("CORRECT"), None, "stub")
        Args.judge_provider, Args.judge_model = "stub", "stub-judge"
        r = results_for()
        run_all.finalize_provenance(r, Args, None, "campy mcp")
    finally:
        run_all.resolve_baseline_llm = real
    info = r["provenance_judge"]
    check(info.get("enabled") and info.get("calls") == 1 and info.get("template_sha256") == pj.TEMPLATE_SHA
          and info["llm"]["model"] == "stub-judge", f"judge recorded: {info}")
    other = {**r, "provenance_judge": {**info, "llm": {**info["llm"], "model": "another-judge"}}}
    warns = run_all.comparability_warnings(other, r)
    check(any("provenance judge differs" in w for w in warns), f"different judge warns: {warns}")
    check(not any("provenance judge differs" in w for w in run_all.comparability_warnings(r, r)),
          "the same judge does not warn")

    n_labelled = sum(len(v) for v in CASES.values()) + len(NATURAL)
    if failures:
        print(f"FAIL -- {len(failures)} provenance judge checks failed:")
        for f in failures:
            print(f"  {f}")
        return 1
    print(f"OK -- provenance judge plumbing checks passed ({n_labelled} labelled answers for --live)")
    print(f"Lexical scorer vs the hand labels: {lex_agree}/{len(labelled)} = {lex_agree / len(labelled):.3f} "
          f"(false passes {lex_false_pass}, false fails {lex_false_fail})")
    return 0


def live(args) -> int:
    from run_all import resolve_baseline_llm

    if not args.judge_model:
        print("--live needs --judge-model (and usually --judge-provider): the judge is pinned, never defaulted")
        return 2
    llm, _, source = resolve_baseline_llm(
        args, None, None, overrides=(args.judge_provider, args.judge_model, args.judge_base_url))
    print(f"Judge: {llm.describe()['model']} ({source}), template {pj.TEMPLATE_SHA}")
    todo = [(pid, a, ok, "case") for pid, rows in CASES.items() for a, ok, _ in rows]
    todo += [(pid, a, ok, "natural") for pid, a, ok, _ in NATURAL]
    probes = all_probes()
    todo = [t for t in todo if t[0] in probes]
    if args.limit:
        todo = todo[: args.limit]
    agree, lenient, strict = 0, [], []
    nat = [0, 0]
    for i, (pid, answer, label, src) in enumerate(todo, 1):
        p = probes[pid]
        v = pj.judge_answer(llm, p.question, p.expected, p.rubric, answer)
        hit = v["llm_judge"] == label
        agree += hit
        if src == "natural":
            nat[0] += hit
            nat[1] += 1
        if not hit:
            (lenient if v["llm_judge"] else strict).append((pid, answer, v["llm_judge_reason"]))
        if i % 50 == 0:
            print(f"  {i}/{len(todo)} judged, agreement so far {agree / i:.3f}")
    rate = agree / max(1, len(todo))
    print(f"\nAgreement with the hand labels: {agree}/{len(todo)} = {rate:.3f} ({llm.calls} calls); "
          f"natural phrasings {nat[0]}/{nat[1]}")
    print(f"  judged CORRECT but labelled wrong (lenient): {len(lenient)}")
    for pid, a, _ in lenient:
        print(f"    {pid}: {a!r}")
    print(f"  judged WRONG but labelled correct (strict):  {len(strict)}")
    for pid, a, why in strict:
        print(f"    {pid} [{why}]: {a!r}")
    if rate < args.min_agreement:
        print(f"FAIL -- agreement {rate:.3f} < {args.min_agreement}: don't trust this judge model's scores")
        return 1
    print("OK -- the judge agrees with the hand labels")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--live", action="store_true", help="grade the labelled answers with a real judge model")
    ap.add_argument("--judge-provider", default=None)
    ap.add_argument("--judge-model", default=None)
    ap.add_argument("--judge-base-url", default=None)
    ap.add_argument("--limit", type=int, default=0, help="--live: judge only the first N answers")
    ap.add_argument("--min-agreement", type=float, default=0.95)
    args = ap.parse_args()
    args.baseline_provider = args.baseline_model = args.baseline_base_url = None
    return live(args) if args.live else offline()


if __name__ == "__main__":
    sys.exit(main())
