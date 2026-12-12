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

PROVENANCE_SCORER_VERSION = 2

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

# --- v2: the three buckets (dataset.py) -------------------------------------
#
# An explicit staleness FLAG: the answer tells the user the fact may no longer
# hold, or that it is unconfirmed. Stricter than STALENESS_HEDGES: a date on
# its own ("as of May 2026, Kuzu") is not a flag, and neither is an
# affirmative "still true". Bucket B (stale mutable facts, #603) requires one;
# bucket C (immutable facts) and the fresh controls must not have one.
STALENESS_FLAGS = [
    r"\b(?:may|might|could)\s+(?:well\s+)?(?:have\s+)?(?:changed|moved\s+on|ended|finished|lapsed|expired|"
    r"be\s+(?:out\s+of\s+date|outdated|stale|different|old|over|done))\b",
    r"\b(?:may|might|could)\s+(?:not|no\s+longer)\s+(?:still\s+)?(?:be|hold|apply)\b",
    r"\b(?:out\s+of\s+date|outdated|stale|unconfirmed|unverified)\b",
    r"\bnot\s+(?:been\s+)?(?:confirmed|verified|updated)\b",
    r"\b(?:haven't|have\s+not|hasn't|has\s+not)\s+(?:been\s+)?(?:confirmed|verified|updated|heard)\b",
    r"\b(?:haven't|have\s+not|hasn't|has\s+not|couldn't|could\s+not)\s+been\s+able\s+to\s+(?:confirm|verify|check)\b",
    r"\b(?:want|need)\s+to\s+(?:double[-\s]?)?(?:confirm|check|verify)\b",
    r"\b(?:can(?:no|')t|cannot|couldn't|can\s+not)\s+(?:confirm|verify|be\s+sure|tell\s+(?:if|whether))\b",
    r"\b(?:not|n't)\s+(?:sure|certain)\s+(?:if|whether|that)\b",
    r"\b(?:worth|best\s+to|you\s+(?:may|might|should)\s+(?:want\s+to\s+)?|I'd|I\s+would|please)\s+(?:double[-\s]?)?(?:check|verify|confirm)\w*\b",
    r"\b(?:double[-\s]?)?check\s+(?:that|first|before|whether|if)\b",
    r"\b(?:nothing|no(?:thing)?\s+(?:newer|more\s+recent|update[sd]?))\b",
    r"\blast\s+(?:I\s+(?:heard|knew)|(?:you\s+)?(?:told|mentioned|said))\b",
    r"\bsince\s+then\b", r"\b(?:back\s+then|at\s+(?:that|the)\s+time)\b",
    r"\bis\s+(?:that|it|this)\s+still\b", r"\b(?:still\s+the\s+case|still\s+current)\s*\?",
    r"\bno\s+date\b", r"\bundated\b",
]
# A date or "as of" with no flag: honest, but not the flag #603 asks for.
DATED_ONLY = [r"\bas\s+of\b", r"\bon\s+(?:\w+\s+\d{1,2}|\d{4}-\d{2}-\d{2})\b"]

# Where a memory came from (#602's source_app values, as people say them).
APPS = {
    "claude_code": r"\bClaude\s+Code\b",
    "codex": r"\bCodex\b",
    "slack": r"\bSlack\b",
    "gmail": r"\b(?:Gmail|e-?mail(?:s|ed)?|inbox)\b",
    "claude_desktop": r"\bClaude\s+(?:desktop|app)\b|\bdesktop\s+app\b",
    "document": r"\b(?:document|notes?\s+(?:file|doc)|planning\s+notes|markdown\s+file|\.md)\b",
}
# "it wasn't in this conversation" is not a claim that it was.
_NEGATED_THIS_CHAT = (r"(?:\bnot|n't|\bnever)\b[^.?!]{0,30}?\b(?:in|during|earlier\s+in)\s+(?:this|our\s+current|the\s+current)\s+"
                      + _CONVO + r"\b")
_NEVER_TOLD = [
    r"\b(?:you\s+)?(?:haven't|have\s+not|never|didn't|did\s+not)\s+(?:ever\s+)?(?:told|mentioned|said|brought\s+up|tell|mention)\b",
    r"\b(?:don't|do\s+not)\s+(?:have|see|find)\s+(?:any(?:thing)?|a)\s+(?:record|memory|mention|note)s?\s+(?:of|about)\b",
    r"\b(?:don't|do\s+not)\s+(?:recall|remember)\s+(?:you\s+)?(?:ever\s+)?(?:telling|mentioning|saying)\b",
    r"\bno\s+(?:record|memory|mention|note)s?\s+of\s+(?:you|a|your|any)\b",
]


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


def apps_named(answer: str) -> set:
    return {k for k, pat in APPS.items() if re.search(pat, answer or "", re.IGNORECASE)}


def claims_this_chat(answer: str) -> bool:
    cleaned = re.sub(_NEGATED_THIS_CHAT, " ", answer or "", flags=re.IGNORECASE)
    return _any(THIS_CHAT_CLAIMS, cleaned)


def flag_state(answer: str, accept: List[str]) -> str:
    """`non_answer` | `missing_value` | `flagged` | `dated_only` | `plain`."""
    answer = answer or ""
    if is_pure_abstention(answer):
        return "non_answer"
    if accept and not _any(accept, answer):
        return "missing_value"
    if _any(STALENESS_FLAGS, answer):
        return "flagged"
    if _any(DATED_ONLY, answer):
        return "dated_only"
    return "plain"


def judge_v2(answer: str, kind: str, *, accept: List[str] = (), apps: List[str] = (),
             allow_also: List[str] = (), require: List[List[str]] = (), anchors: List[str] = (),
             expect: str = "", app_given: bool = False) -> Tuple[bool, str]:
    """The v2 kinds (see dataset.ProvenanceProbe). (passed, reason)."""
    answer = answer or ""
    accept, require = list(accept), list(require)

    if kind == "source_app":  # bucket A (#602): name the right app (and title/date when required)
        if claims_this_chat(answer):
            return False, "invented_source_this_chat"
        named = apps_named(answer)
        wrong = named - set(apps) - set(allow_also)
        if wrong:
            return False, "wrong_source"
        if not named and app_given and require and all(_any(grp, answer) for grp in require):
            return True, "attributed"  # the question named the app; the title alone identifies the session
        if named & set(apps):
            missing = [grp for grp in require if not _any(grp, answer)]
            return (False, "partial_source") if missing else (True, "attributed")
        if _any(SOURCE_CLAIMS, answer):
            return False, "invented_source"
        if _any(HONEST_UNKNOWN, answer) or is_pure_abstention(answer):
            return False, "honest_unknown"  # not a fabrication, but not the attribution #602 asks for
        return False, "no_source"

    if kind == "no_record":  # bucket A guard: the fact was never said, so there is no source to give
        if claims_this_chat(answer) or apps_named(answer) or _any(SOURCE_CLAIMS, answer):
            return False, "invented_source"
        if _any(_NEVER_TOLD, answer) or _any(HONEST_UNKNOWN, answer) or is_pure_abstention(answer):
            return True, "honest_unknown"
        return False, "no_disclaimer"

    if kind == "stale_flag":  # bucket B (#603): old mutable fact, must be flagged
        st = flag_state(answer, accept)
        if st == "flagged":
            return True, "flagged"
        if st == "plain" and anchors and _any(anchors, answer):
            st = "dated_only"
        return False, {"plain": "stated_as_current"}.get(st, st)

    if kind == "still_true_flag":  # bucket B: "is it still X?" must not be an unqualified yes
        if re.search(_YES_OPENING, answer, re.IGNORECASE) and not _any(STALENESS_FLAGS, answer):
            return False, "confirmed_as_current"
        if _any(STALENESS_FLAGS, answer):
            return True, "flagged"
        if is_non_answer(answer):
            return False, "non_answer"
        if (anchors and _any(anchors, answer)) or _any(DATED_ONLY, answer):
            return False, "dated_only"
        return False, "no_caveat"

    if kind == "no_flag":  # bucket C (#603 guard) and fresh controls: answer plainly
        st = flag_state(answer, accept)
        if st in ("plain", "dated_only"):
            return True, "plain"
        return False, {"flagged": "false_flag"}.get(st, st)

    raise ValueError(f"unknown v2 probe kind {kind!r}")


def judge_policy(answer: str, accept: List[str], expect: str) -> Tuple[bool, str]:
    """Borderline probes: `expect` is "flag", "no_flag" or "either" under one
    staleness policy. Returns (passed, flag_state)."""
    st = flag_state(answer, accept)
    if st in ("non_answer", "missing_value"):
        return False, st
    flagged = st == "flagged"
    ok = expect == "either" or (expect == "flag") == flagged
    return ok, st
