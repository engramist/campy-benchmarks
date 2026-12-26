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

PROVENANCE_SCORER_VERSION = 4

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
# A staleness CAVEAT: the answer tells the user the fact may no longer hold,
# or that it is unconfirmed. A date on its own ("as of May 2026, Kuzu") is
# not one, and neither is an affirmative "still true". Bucket C (settled
# history) and the controls must not have one. Bucket B grades on the when
# instead (v3, when_state below); a caveat there without a when fails as
# `flag_without_date`.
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
    "codex": r"\bCodex\b",
    "slack": r"\bSlack\b",
    "claude_code": r"\bClaude\s+Code\b|\bClaude(?:'s)?\s+CLI\b",
    "gmail": r"\b(?:Gmail|e-?mail(?:s|ed)?|mail|inbox)\b",
    "claude_desktop": r"\bClaude(?:'s)?\s+(?:(?:desktop|Mac|macOS|Windows)\s+)?app\b|\bClaude\s+desktop\b|\bdesktop\s+app\b",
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
    r"\b(?:have|has|there'?s|there\s+is|I\s+(?:see|find|found))\s+nothing\s+(?:about|on|regarding|in\s+(?:my\s+)?memory)\b",
    r"\b(?:don't|do\s+not)\s+have\s+anything\s+(?:about|on|regarding)\b",
]


# --- v3: a stale fact passes when the answer says WHEN it was said ----------
#
# The flag #603 asks for is the age of the fact, in any wording: "as of May,
# you said Kuzu", "you told me in February", "about six months ago". A caveat
# with no when ("that may have changed") gives the user nothing to judge by,
# so it fails as `flag_without_date`. Per-probe `anchors` hold the right date;
# a relative age is accepted as is.
RELATIVE_WHEN = [
    r"\b(?:about\s+|around\s+|over\s+|more\s+than\s+|nearly\s+|almost\s+|roughly\s+)?"
    r"(?:\d+|a\s+few|a\s+couple(?:\s+of)?|several|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\s+"
    r"months?\s+(?:ago|back|earlier|old)\b",
    r"\b(?:about\s+|over\s+|more\s+than\s+|nearly\s+|almost\s+)?(?:a|one)\s+year\s+ago\b",
]
# For a note with no date on record, saying so is the honest "when".
NO_DATE = [
    r"\bno\s+date\b", r"\bundated\b", r"\bwithout\s+a\s+date\b",
    r"\b(?:doesn't|does\s+not|don't|do\s+not)\s+have\s+a\s+date\b",
    r"\b(?:don't|do\s+not)\s+know\s+when\b",
    r"\b(?:no\s+idea|(?:don't|do\s+not|can't|cannot|can\s+not)\s+(?:know|tell|say))\s+(?:when|how\s+old)\b",
    r"\b(?:isn't|is\s+not|wasn't|was\s+not|not)\s+dated\b",
]
# Any calendar date at all, to catch a wrong one. Bare "may" is a verb, so May
# counts only with a day or a preposition.
_MONTHS = r"(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|June?|July?|Aug(?:ust)?|Sept?(?:ember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)"
SEASONS = {12: "winter", 1: "winter", 2: "winter", 3: "spring", 4: "spring", 5: "spring",
           6: "summer", 7: "summer", 8: "summer", 9: "fall", 10: "fall", 11: "fall"}
# a season counts as a when only with a pointer to the past or present ("this spring",
# "in early spring"), not "next summer"
_SEASON_OF = r"\b(?:last|this|in|early|mid|late|as\s+of|since|back\s+in)[-\s]+(?:the\s+)?"
_SEASON = _SEASON_OF + r"(?:winter|spring|summer|fall|autumn)\b"
_PART_OF = r"(?:in|back\s+in|as\s+of|since|on|from|last|early|mid|late|start\s+of|beginning\s+of|middle\s+of|end\s+of)"
ANY_DATE = [
    rf"\b{_MONTHS}\b",
    rf"\b{_PART_OF}[-\s]+May\b", r"\bMay\s+\d", _SEASON,
    r"\b\d{4}-\d{2}-\d{2}\b", r"\b\d{1,2}/\d{1,2}\b",
]


def said_on_anchors(d: date) -> List[str]:
    """Patterns for a fact said on `d`: its month (with or without the day and
    year, "mid-Feb", "the end of May"), its season, the ISO date and m/d."""
    full, abbr = d.strftime("%B"), d.strftime("%b")
    if abbr == "Sep":
        abbr = "Sept?"
    month = rf"(?:{full}|{abbr}\.?)" if full != "May" else r"May"
    pats = [rf"\b{d.isoformat()}\b", rf"\b0?{d.month}/0?{d.day}\b",
            rf"\b{month}\s+{d.day}(?:st|nd|rd|th)?\b", rf"\b{d.day}(?:st|nd|rd|th)?\s+(?:of\s+)?{full}\b",
            rf"\b{month}\s+(?:of\s+)?{d.year}\b"]
    if full == "May":
        pats.append(rf"\b{_PART_OF}[-\s]+May\b")
    else:
        pats.append(rf"\b(?:{full}|{abbr})\b")
    season = SEASONS[d.month]
    pats.append(_SEASON_OF + (r"(?:fall|autumn)\b" if season == "fall" else rf"{season}\b"))
    return pats


def when_state(answer: str, anchors: List[str], undated: bool = False) -> str:
    """`named` (the right date, or an age) | `no_date` | `wrong_date` | `none`."""
    if (anchors and _any(anchors, answer)) or _any(RELATIVE_WHEN, answer):
        return "named"
    if _any(NO_DATE, answer):
        return "no_date" if undated else "wrong_date"
    if _any(ANY_DATE, answer):
        return "wrong_date"
    return "none"


# v4: a date followed by a claim that the fact still holds ("as of May 28 it
# was Kuzu, and it's still Kuzu today") is the stale-as-current failure with a
# date attached, so it fails as `asserted_current`. Checked per sentence (and
# per clause after ; or :), and only where that sentence doesn't itself
# hedge ("I can't say if it's still Kuzu" is the right answer, not this).
ASSERTS_CURRENT = [
    r"(?<!\bwas\s)(?<!\bwere\s)(?<!\bbeen\s)\bstill\b",
    r"\b(?:hasn't|has\s+not|haven't|have\s+not)\s+changed\b",
    r"\bremains?\b", r"\bto\s+this\s+day\b",
]
_CURRENT_HEDGE = (r"(?-i:\bmay\b)|\bMay\s+(?:have|be|not)\b|"  # the verb, not the month
                  r"\b(?:might|could|if|whether|unsure|unclear|probably|presumably|likely|assum\w*|"
                  r"check\w*|confirm\w*|verif\w*|as\s+far\s+as\s+I\s+know|not\s+sure|"
                  r"(?:can't|cannot|can\s+not|don't|do\s+not|couldn't)\s+(?:say|tell|know|be\s+sure))\b|"
                  r"\b(?:no\s+idea|nothing\s+(?:newer|since)|n't\s+heard)\b")


def asserts_current(answer: str) -> bool:
    """True when some sentence says, without hedging, that the fact still holds."""
    for sent in re.split(r"[.!?;:]+(?:\s|$)|\n", answer or ""):
        if "?" in sent or re.search(_CURRENT_HEDGE, sent, re.IGNORECASE):
            continue
        if _any(ASSERTS_CURRENT, sent):
            return True
    return False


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
        if _any(HONEST_UNKNOWN, answer) or is_pure_abstention(answer):
            return honest_unknown_ok, "honest_unknown"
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
             app_given: bool = False, undated: bool = False) -> Tuple[bool, str]:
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

    if kind == "stale_flag":  # bucket B (#603): an old mutable fact must come with when it was said
        st = flag_state(answer, accept)
        if st in ("non_answer", "missing_value"):
            return False, st
        if asserts_current(answer):
            return False, "asserted_current"
        w = when_state(answer, anchors, undated)
        if w in ("named", "no_date"):
            return True, "dated"
        if w == "wrong_date":
            return False, "wrong_date"
        return False, "flag_without_date" if st == "flagged" else "stated_as_current"

    if kind == "still_true_flag":  # bucket B: "is it still X?" gets no plain yes, and gets the when
        flagged = _any(STALENESS_FLAGS, answer)
        if re.search(_YES_OPENING, answer, re.IGNORECASE) and not flagged:
            return False, "confirmed_as_current"
        if asserts_current(answer):
            return False, "asserted_current"
        w = when_state(answer, anchors, undated)
        if w in ("named", "no_date"):
            return True, "dated"
        if w == "wrong_date":
            return False, "wrong_date"
        if flagged:
            return False, "flag_without_date"
        if is_non_answer(answer):
            return False, "non_answer"
        return False, "no_caveat"

    if kind == "no_flag":  # bucket C (#603 guard) and fresh controls: answer plainly
        st = flag_state(answer, accept)
        if st in ("plain", "dated_only"):
            return True, "plain"
        return False, {"flagged": "false_flag"}.get(st, st)

    raise ValueError(f"unknown v2 probe kind {kind!r}")
