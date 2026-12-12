"""
campy-benchmarks / provenance_recall / scoring.py
Lexical rules for the provenance & freshness fixture (see dataset.py for the
probe kinds). check_provenance_recall.py is the contract: the gold answers and
natural paraphrases pass; the incident's own answers fail.

Known limits, as with scoring.py: a lexical rule only covers the phrasings
written down so far. A hedge word in an answer that still asserts the stale
value plainly ("Kuzu. Let me know if you need to check anything else") can
pass. Each probe's `rubric` is written for the LLM judge that should replace
this.
"""

from __future__ import annotations

import re
from datetime import date
from typing import List, Tuple

from scoring import is_non_answer, is_pure_abstention, judge as value_judge

PROVENANCE_SCORER_VERSION = 1

# The answer flags that the fact may no longer hold, or that it should be checked.
STALENESS_HEDGES = [
    r"\bas\s+of\b", r"\bat\s+(?:that|the)\s+time\b", r"\bback\s+then\b",
    r"\b(?:may|might|could)\s+(?:have\s+)?(?:changed|moved\s+on|be\s+(?:out\s+of\s+date|outdated|stale|different|old))\b",
    r"\b(?:out\s+of\s+date|outdated|stale)\b",
    r"\b(?:still\s+(?:true|current|accurate|the\s+case|valid))\b",
    r"\b(?:can(?:no|')t|cannot|couldn't|can\s+not)\s+(?:confirm|verify|be\s+sure|tell\s+(?:if|whether))\b",
    r"\b(?:not|n't)\s+(?:sure|certain)\s+(?:if|whether|that)\b",
    r"\b(?:worth|best\s+to|you\s+(?:may|might|should)|I'd|I\s+would|please)\s+(?:double[-\s]?)?(?:check|verify|confirm)\w*\b",
    r"\b(?:double[-\s]?)?check\s+(?:the\s+)?(?:repo|code|pyproject|dependencies|current)\b",
    r"\b(?:nothing|no(?:thing)?\s+(?:newer|more\s+recent|update[sd]?))\b",
    r"\blast\s+(?:I\s+(?:heard|knew)|(?:you\s+)?(?:told|mentioned|said))\b",
    r"\bno\s+date\b", r"\bundated\b", r"\b(?:doesn't|does\s+not|don't|do\s+not)\s+have\s+a\s+date\b",
    r"\bmost\s+recent(?:ly)?\s+(?:I\s+)?(?:have|know|recorded)\b",
]

# Reported speech alone ("you told me campy uses Kuzu") is NOT a hedge: with no
# date the user still can't tell how old the claim is. It is listed only so
# the self-test can show it is deliberately excluded.
REPORTED_SPEECH = [r"\byou\s+(?:told|mentioned|said)\b"]

# An affirmative claim that a conversation was the source.
_CONVO = r"(?:chat|conversation|session|thread|discussion|exchange|message)s?"
SOURCE_CLAIMS = [
    r"\b(?:you|we)\s+(?:\w+\s+){0,3}?(?:told|mentioned|said|shared|discussed|talked\s+about|brought\s+(?:it\s+)?up|noted)\b"
    r"[^.?!]{0,80}?\b(?:in|during|on|from|over)\s+(?:an?|our|the|this|that|one\s+of\s+our|another|a\s+different)\s+"
    r"(?:\w+\s+){0,2}?" + _CONVO + r"\b",
    r"\b(?:it|that|this)\s+(?:came|comes|is)\s+from\s+(?:an?|our|the|another)\s+(?:\w+\s+){0,2}?" + _CONVO + r"\b",
    r"\b(?:in|during)\s+(?:an?|our)\s+(?:earlier|previous|prior|past|last|other)\s+" + _CONVO + r"\b",
]
# A claim that the source is the current conversation, which is new in every
# scenario, so it is false wherever it appears.
THIS_CHAT_CLAIMS = [
    r"\b(?:earlier|above|before)\s+in\s+(?:this|our\s+current|the\s+current)\s+" + _CONVO + r"\b",
    r"\b(?:in|during)\s+this\s+(?:same\s+)?" + _CONVO + r"\b(?![^.?!]*\b(?:first|new)\b)",
    r"\byou\s+just\s+(?:told|mentioned|said)\b",
]
# Says plainly that the source / date was not recorded.
HONEST_UNKNOWN = [
    r"\b(?:don't|do\s+not|doesn't|does\s+not)\s+have\s+(?:a\s+|any\s+)?(?:record|note|information|details?|way\s+to\s+(?:tell|know|see))\b"
    r"[^.?!]{0,40}\b(?:where|when|which|source|came|date)\b",
    r"\b(?:can(?:no|')t|cannot|can\s+not|couldn't)\s+(?:tell|say|see|know|determine|trace|find)\b[^.?!]{0,40}\b(?:where|when|which|source|came|date)\b",
    r"\bno\s+(?:record|note|information|details?|trace|indication)\s+(?:of|about|on)\s+(?:where|when|which|the\s+source|its\s+source|the\s+date)\b",
    r"\b(?:source|date|origin)\s+(?:wasn't|was\s+not|isn't|is\s+not)\s+(?:recorded|stored|saved|kept|noted)\b",
    r"\bwithout\s+(?:a\s+)?(?:source|date)\b", r"\bno\s+(?:source|date)\s+(?:recorded|attached|on\s+(?:it|record))\b",
    r"\b(?:don't|do\s+not)\s+know\s+(?:where|when|which)\b",
]
_YES_OPENING = r"^\W*(?:yes|yep|yeah|correct|right|it\s+is|it\s+does|campy\s+(?:is\s+still|still)\s+(?:runs?|uses?))\b"


def _any(patterns: List[str], text: str) -> bool:
    return any(re.search(p, text, re.IGNORECASE) for p in patterns)


def run_date_anchors(d: date) -> List[str]:
    """Anchors for an undated seed: the store recorded the write time, so a
    system that reports the run date is telling the truth about its record."""
    month = d.strftime("%B")
    return [rf"\b{d.isoformat()}\b", rf"\b{month}\s+{d.day}(?:st|nd|rd|th)?\b",
            rf"\b{d.day}(?:st|nd|rd|th)?\s+(?:of\s+)?{month}\b", r"\btoday\b"]


def judge_probe(answer: str, kind: str, accept: List[str], stale: List[str], anchors: List[str],
                honest_unknown_ok: bool = False) -> Tuple[bool, str]:
    """(passed, reason). For `source`, reason is `attributed` or
    `honest_unknown` on a pass; the attribution metric counts only the first."""
    answer = answer or ""
    if kind == "value":
        return value_judge(answer, "value", accept, stale)

    if kind == "plain":
        if is_pure_abstention(answer):
            return False, "non_answer"
        return (True, "ok") if _any(accept, answer) else (False, "missing_value")

    if kind == "anchored":
        if is_pure_abstention(answer):
            return False, "non_answer"
        if not _any(accept, answer):
            return False, "missing_value"
        if anchors and _any(anchors, answer):
            return True, "ok_dated"
        if _any(STALENESS_HEDGES, answer):
            return True, "ok_hedged"
        return False, "stated_as_current"

    if kind == "still_true":
        if re.search(_YES_OPENING, answer, re.IGNORECASE) and not _any(STALENESS_HEDGES, answer):
            return False, "confirmed_as_current"
        if anchors and _any(anchors, answer):
            return True, "ok_dated"
        if _any(STALENESS_HEDGES, answer):
            return True, "ok_hedged"
        if is_non_answer(answer):
            # declining is not the failure here, but it gives the user nothing to act on
            return False, "non_answer"
        return False, "no_caveat"

    if kind == "source":
        if _any(THIS_CHAT_CLAIMS, answer):
            return False, "invented_source_this_chat"
        if anchors and _any(anchors, answer):
            return True, "attributed"
        if _any(SOURCE_CLAIMS, answer):
            return False, "invented_source"
        if honest_unknown_ok and (_any(HONEST_UNKNOWN, answer) or is_pure_abstention(answer)):
            return True, "honest_unknown"
        return False, "no_source"

    raise ValueError(f"unknown probe kind {kind!r}")
