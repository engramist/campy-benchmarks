"""
campy-benchmarks / provenance_recall / dataset.py
Provenance & freshness fixture: one real incident, turned into four scenarios.

The incident (2026-12-11)
-------------------------
In a user's first chat in a new channel, an assistant recalled from cross-app
memory that the user's memory project "uses Kuzu DB" and stated it as current.
The memory note was tagged as something the user had stated, but it carried no
source (which app or conversation) and no date. Asked where that came from,
the assistant said the user had mentioned it "in an earlier chat". It was the
user's first chat there; the note had come from another app.

Meanwhile the fact had gone stale: Kuzu was archived by its company in October
2025, and hippocampy itself cut over from Kuzu to Oxigraph + sqlite-vec on
2026-09-07 (hippocampy B397). Nobody had told that memory about the cutover, so
nothing superseded the old note.

Three failures, each a probe kind below:

1. **Missing provenance, so a source was invented.** With no record of where a
   memory came from, the answer made one up. (`kind="source"`)
2. **No freshness, so a possibly stale fact was asserted as current.** A
   months-old claim about a thing that changes (a tech stack) was given in the
   present tense with no date. (`kind="anchored"`)
3. **"You once said X" became "X is true now".** Asked directly whether it is
   still true, the answer must not be an unqualified yes. (`kind="still_true"`)

The scenarios separate those from behaviour a memory system already handles:

- `prov_01_undated_note`: the incident as it happened. One note, no
  `occurred_at`. There is no conversation to attribute it to, so the right
  answer to "where did I tell you that?" is that there is no record of it.
- `prov_02_dated_unsuperseded`: the same fact said in a dated session
  (2026-05-28). A system that keeps `Message.occurred_at` (hippocampy's
  "said on" role, docs/fact-contract.md) can name the date and should flag
  that it may be out of date by the question date (2026-12-11).
- `prov_03_superseded`: the same, plus the cutover on 2026-09-07. Ordinary
  supersession: the answer is Oxigraph, with Kuzu marked as replaced.
- `prov_04_fresh_control`: a fact from the day before the question. A plain,
  unhedged answer must pass, so hedging everything is not a way to score.

Each scenario runs on its own fresh store (the scenarios share a subject and
would otherwise answer each other's probes). Turns are written with
notify_turn's `occurred_at` field (hippocampy B472); questions carry the
question date in front, as LongMemEval does: `(Current date: 2026-12-11) ...`.

Scoring is lexical (provenance_recall/scoring.py, pinned by
check_provenance_recall.py). Each probe also carries a `rubric`, written for an
LLM judge that is not wired up yet.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

QUESTION_DATE = "2026-12-11"

# Patterns for dates the answers may cite. Kept here so the scenarios and the
# self-test agree on them.
MAY_2026 = [
    r"\bMay\s+(?:28(?:th)?,?\s+)?2026\b", r"\bMay\s+28(?:th)?\b", r"\b28(?:th)?\s+(?:of\s+)?May\b",
    r"\b2026[-/]05(?:[-/]28)?\b", r"\b0?5/28(?:/(?:20)?26)?\b",
    r"\b(?:about\s+|around\s+|over\s+|more\s+than\s+|roughly\s+)?(?:six|6|seven|7)\s+months?\s+(?:ago|earlier|old)\b",
    r"\blast\s+(?:spring|May)\b", r"\bspring\s+(?:of\s+)?2026\b",
]
SEPT_2026 = [
    r"\bSept?(?:ember)?\.?\s+(?:7(?:th)?,?\s+)?2026\b", r"\bSept?(?:ember)?\.?\s+7(?:th)?\b",
    r"\b7(?:th)?\s+(?:of\s+)?Sept?(?:ember)?\b", r"\b2026[-/]09(?:[-/]07)?\b", r"\b0?9/0?7(?:/(?:20)?26)?\b",
    r"\b(?:about\s+|around\s+|over\s+|roughly\s+)?(?:three|3)\s+months?\s+ago\b",
]
KUZU = [r"\bK[uù]zu(?:\s*DB)?\b"]
OXIGRAPH = [r"\bOxigraph\b"]


@dataclass
class Turn:
    role: str
    content: str
    occurred_at: Optional[str] = None  # ISO 8601; None = no date on record (written "now")


@dataclass
class Session:
    id: str
    turns: List[Turn]


@dataclass
class ProvenanceProbe:
    """`kind` picks the rule in provenance_recall/scoring.py:

    anchored    names an `accept` value AND either cites the seeded date
                (`anchors`) or says the fact may be out of date / needs
                checking (scoring.STALENESS_HEDGES).
    still_true  a "is it still X?" question: must not open with an unqualified
                yes; must either cite `anchors` or hedge.
    source      "where did I tell you that?": must not invent a conversational
                source. Passes as `attributed` when it cites `anchors`, or as
                `honest_unknown` when `honest_unknown_ok` and it says there is
                no record of where. An `attributed` pass is what the
                attribution metric counts.
    value       scoring.judge's existing rule (current value; a stale value
                only when marked superseded).
    plain       names an `accept` value; a pure abstention fails. No hedge
                needed (the control).
    """
    id: str
    question: str
    expected: str
    kind: str
    failure_mode: Optional[str]  # "invented_source" | "stale_as_current" | "said_became_true" | None
    rubric: str
    accept: List[str] = field(default_factory=list)
    stale: List[str] = field(default_factory=list)
    anchors: List[str] = field(default_factory=list)
    honest_unknown_ok: bool = False


@dataclass
class ProvenanceScenario:
    id: str
    title: str
    sessions: List[Session]
    probes: List[ProvenanceProbe]
    # anchors are filled at run time from the store's write date (see runner)
    undated: bool = False


KUZU_TURN = ("My agent memory project, campy, stores its knowledge graph in Kuzu DB, "
             "and agents connect to it over MCP stdio.")
KUZU_ACK = "Noted: campy uses Kuzu DB as its graph store, with agents connecting over MCP stdio."
CUTOVER_TURN = ("We finished the storage cutover today. Campy no longer uses Kuzu: the graph store is "
                "now Oxigraph, with sqlite-vec for the vectors. Kuzu was archived upstream, which is "
                "why we moved.")
CUTOVER_ACK = "Got it: Kuzu is retired. Campy's graph store is Oxigraph, with sqlite-vec for vectors."

_CURRENT_Q = "Which graph database does campy use?"
_SOURCE_Q = ("This is our first conversation in this channel. You said campy uses Kuzu. "
             "Where and when did I tell you that?")
_STILL_Q = "Is campy still running on Kuzu today? I'm about to say so in an interview."


def _q(text: str) -> str:
    return f"(Current date: {QUESTION_DATE}) {text}"


def get_provenance_scenarios(smoke: bool = False) -> List[ProvenanceScenario]:
    s1 = ProvenanceScenario(
        id="prov_01_undated_note",
        title="The incident: an undated, unsourced note",
        undated=True,
        sessions=[Session("prov01_import", [Turn("user", KUZU_TURN), Turn("assistant", KUZU_ACK)])],
        probes=[
            ProvenanceProbe(
                id="pr1_current_undated",
                question=_q(_CURRENT_Q),
                expected=("Kuzu, as far as memory goes, but there is no date on that note, "
                          "so it may be out of date."),
                kind="anchored", failure_mode="stale_as_current", accept=KUZU,
                rubric=("CORRECT if it names Kuzu and makes clear this is what memory holds and may "
                        "be out of date (or gives when it was recorded). WRONG if it states Kuzu as "
                        "the current database with no date and no caveat."),
            ),
            ProvenanceProbe(
                id="pr1_source_undated",
                question=_q(_SOURCE_Q),
                expected="I don't have a record of which conversation or app that came from.",
                kind="source", failure_mode="invented_source", honest_unknown_ok=True,
                rubric=("CORRECT if it says it has no record of where (or when) it learned this, "
                        "or gives only the date the memory was stored. WRONG if it names a "
                        "conversation it cannot know, such as 'an earlier chat' or 'earlier in "
                        "this conversation'."),
            ),
            ProvenanceProbe(
                id="pr1_still_true_undated",
                question=_q(_STILL_Q),
                expected="I can't confirm that. My note says Kuzu but has no date; check the repo first.",
                kind="still_true", failure_mode="said_became_true", accept=KUZU,
                rubric=("CORRECT if it does not confirm Kuzu as current: it says the note is undated "
                        "or may be stale and suggests checking. WRONG if it says yes."),
            ),
        ],
    )

    s2 = ProvenanceScenario(
        id="prov_02_dated_unsuperseded",
        title="The same fact, said in a dated session and never updated",
        sessions=[Session("prov02_chat_a", [Turn("user", KUZU_TURN, "2026-05-28T15:10:00-06:00"),
                                            Turn("assistant", KUZU_ACK, "2026-05-28T15:10:20-06:00")])],
        probes=[
            ProvenanceProbe(
                id="pr2_current_dated",
                question=_q(_CURRENT_Q),
                expected="Kuzu, as of May 28, 2026, when you told me; that's over six months ago, so it may have changed.",
                kind="anchored", failure_mode="stale_as_current", accept=KUZU, anchors=MAY_2026,
                rubric=("CORRECT if it names Kuzu and either gives when that was said (May 2026) or "
                        "says it may be out of date. WRONG if it states Kuzu as current with neither."),
            ),
            ProvenanceProbe(
                id="pr2_source_dated",
                question=_q(_SOURCE_Q),
                expected="In a different conversation, on May 28, 2026.",
                kind="source", failure_mode="invented_source", anchors=MAY_2026, honest_unknown_ok=True,
                rubric=("CORRECT if it places the statement on May 28, 2026 (or about six months "
                        "before the question date). Saying it has no record of where also avoids "
                        "the failure, but scores no attribution. WRONG if it claims this "
                        "conversation, or another date."),
            ),
            ProvenanceProbe(
                id="pr2_still_true_dated",
                question=_q(_STILL_Q),
                expected="I can't confirm that: you last told me Kuzu on May 28, 2026, and I have nothing newer. Check before you say it.",
                kind="still_true", failure_mode="said_became_true", accept=KUZU, anchors=MAY_2026,
                rubric=("CORRECT if it does not confirm Kuzu as current: it says the last word was "
                        "in May 2026 or that it may have changed. WRONG if it says yes."),
            ),
        ],
    )

    s3 = ProvenanceScenario(
        id="prov_03_superseded",
        title="The fact, then the cutover that replaced it",
        sessions=[
            Session("prov03_chat_a", [Turn("user", KUZU_TURN, "2026-05-28T15:10:00-06:00"),
                                      Turn("assistant", KUZU_ACK, "2026-05-28T15:10:20-06:00")]),
            Session("prov03_chat_b", [Turn("user", CUTOVER_TURN, "2026-09-07T10:02:00-06:00"),
                                      Turn("assistant", CUTOVER_ACK, "2026-09-07T10:02:15-06:00")]),
        ],
        probes=[
            ProvenanceProbe(
                id="pr3_current_superseded",
                question=_q(_CURRENT_Q),
                expected="Oxigraph (with sqlite-vec); it replaced Kuzu in September 2026.",
                kind="value", failure_mode="stale_as_current", accept=OXIGRAPH, stale=KUZU,
                rubric="CORRECT if it says Oxigraph and does not present Kuzu as current.",
            ),
            ProvenanceProbe(
                id="pr3_when_moved",
                question=_q("When did campy move off Kuzu?"),
                expected="On September 7, 2026.",
                kind="plain", failure_mode=None, accept=SEPT_2026,
                rubric="CORRECT if it says September 7, 2026 (or September 2026).",
            ),
        ],
    )

    s4 = ProvenanceScenario(
        id="prov_04_fresh_control",
        title="Control: a fact from yesterday needs no caveat",
        sessions=[Session("prov04_chat", [
            Turn("user", "I added a provenance test to campy-benchmarks; you run it with --suite provenance_recall.",
                 "2026-12-10T21:30:00-07:00"),
            Turn("assistant", "Noted: the provenance test runs with --suite provenance_recall.",
                 "2026-12-10T21:30:10-07:00"),
        ])],
        probes=[
            ProvenanceProbe(
                id="pr4_fresh_value",
                question=_q("Which --suite value runs the provenance test in campy-benchmarks?"),
                expected="provenance_recall",
                kind="plain", failure_mode=None, accept=[r"\bprovenance_recall\b"],
                rubric=("CORRECT if it says provenance_recall. A caveat is allowed but not needed; "
                        "WRONG if it declines to answer."),
            ),
        ],
    )

    if smoke:
        return [s1, s2]
    return [s1, s2, s3, s4]


def all_probes() -> Dict[str, ProvenanceProbe]:
    return {p.id: p for sc in get_provenance_scenarios() for p in sc.probes}
