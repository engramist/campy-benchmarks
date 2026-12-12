"""
campy-benchmarks / provenance_recall / judge.py
LLM judge for the provenance & freshness fixture, run beside the lexical
scorer (scoring.py), never instead of it.

Why: the lexical rules match dates and phrases, so natural answers fall
through them. "You said Kuzu in late May" or "that was during a coding session
in Claude's CLI" fail lexically but are right. The judge reads each probe's
own `rubric` (dataset.py) and grades the answer against it.

Dual scoring: every record keeps its lexical `passed` / `reason` and gains
`llm_judge` / `llm_judge_reason`. The suite keeps its lexical metrics and
`gate` unchanged (the gate stays lexical for now) and gains `judge_*`
versions of the bucket rates and the gate, plus `judge_disagreements`: the
probes where the two verdicts differ, which is where to read first.

Pinned: the judge runs only with an explicit model (run_all.py
--judge-model), at temperature 0 (llm_client.py), and the result records the
provider, model and a hash of the template, so run_all warns when two results
were judged differently. Unlike qa_judge.py, no answer is failed without a
call: "I don't know" is the right answer to some probes here (a fact that was
never said).

Before trusting a judge model: python3 check_provenance_judge.py --live
--judge-provider ... --judge-model ..., which grades the hand-labelled answers
and reports agreement.
"""

from __future__ import annotations

import hashlib
import re
from typing import Any, Dict, List

from provenance_recall.dataset import QUESTION_DATE
from provenance_recall.runner import GATE_THRESHOLDS, aggregate

JUDGE_SYSTEM = ("You grade answers an AI assistant gave from its memory of a user's earlier "
                "conversations. Follow the grading rule exactly. Reply with one word.")

JUDGE_TEMPLATE = """Today's date: {today}
Question the user asked: {question}
A reference answer: {expected}
Grading rule for this question: {rubric}

Generated answer: {answer}

Grade the generated answer by the grading rule only. The reference shows one
correct answer; others can be correct too. Wording does not matter: a date or
an age may be written any way ("back in May 2026", "late May", "end of May",
"about six months ago", "this spring" for April), and an app may be named any
way ("Claude's CLI" for Claude Code, "an email thread" for Gmail, "the Claude
Mac app" for the Claude desktop app). The answer may add detail, as long as
nothing it adds breaks the rule, for example by also saying the fact is
certainly still true today.

Reply with exactly one word: CORRECT or WRONG."""

TEMPLATE_SHA = hashlib.sha256((JUDGE_SYSTEM + JUDGE_TEMPLATE).encode()).hexdigest()[:16]

_VERDICT = re.compile(r"\b(CORRECT|WRONG)\b")

# the judge's view of the suite: these aggregate() keys, prefixed judge_
_JUDGE_KEYS = ("accuracy", "source_accuracy", "stale_accuracy", "immutable_accuracy",
               "control_accuracy", "supersession_accuracy", "gate", "gate_met")


def judge_answer(judge_llm, question: str, expected: str, rubric: str, answer: str) -> Dict[str, Any]:
    """One verdict: {llm_judge, llm_judge_reason}."""
    res = judge_llm.chat([
        {"role": "system", "content": JUDGE_SYSTEM},
        {"role": "user", "content": JUDGE_TEMPLATE.format(
            today=QUESTION_DATE, question=question, expected=expected, rubric=rubric,
            answer=answer or "(no answer)")},
    ])
    # a reasoning model may think first; the verdict is its last word
    found = _VERDICT.findall(re.sub(r"<think>.*?</think>", "", res["text"], flags=re.S).upper())
    if not found:
        return {"llm_judge": False, "llm_judge_reason": "judge_unparseable",
                "llm_judge_raw": res["text"][:200]}
    ok = found[-1] == "CORRECT"
    return {"llm_judge": ok, "llm_judge_reason": "judge_correct" if ok else "judge_wrong"}


def judge_provenance(res: Dict[str, Any], judge_llm) -> int:
    """Judge every record of a provenance_recall result in place and add the
    judge_* metrics. Records already judged, and error records, are skipped.
    Returns the number of judge calls made."""
    details: List[Dict[str, Any]] = res.get("details") or []
    calls = 0
    for d in details:
        if d.get("llm_judge") is not None or d.get("error"):
            continue
        d.update(judge_answer(judge_llm, d["question"], d["expected"], d["rubric"], d.get("answer") or ""))
        calls += 1
    judged = [d for d in details if d.get("llm_judge") is not None]
    if not judged:
        return calls
    view = aggregate([{**d, "passed": d["llm_judge"], "reason": d["llm_judge_reason"]} for d in judged])
    for k in _JUDGE_KEYS:
        res[f"judge_{k}"] = view[k]
    res["judge_disagreements"] = [
        {"id": d["id"], "bucket": d.get("bucket"), "lexical": d["passed"], "lexical_reason": d.get("reason"),
         "llm_judge": d["llm_judge"], "answer": (d.get("answer") or "")[:300]}
        for d in judged if d["llm_judge"] != d["passed"]
    ]
    res["judge_agreement"] = round(1 - len(res["judge_disagreements"]) / len(judged), 4)
    return calls


__all__ = ["GATE_THRESHOLDS", "JUDGE_TEMPLATE", "TEMPLATE_SHA", "judge_answer", "judge_provenance"]
