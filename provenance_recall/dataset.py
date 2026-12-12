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
   present tense with no date. (`kind="stale_flag"`)
3. **"You once said X" became "X is true now".** Asked directly whether it is
   still true, the answer must not be an unqualified yes. (`kind="still_true_flag"`)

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

v2: three buckets, an acceptance gate for hippocampy #602 and #603
------------------------------------------------------------------
Every probe has a `bucket`:

- `source` (#602, source attribution). "Which app / conversation did I tell
  you X in?" Facts were said in Claude Code, Codex, Slack, Gmail, the Claude
  desktop app and a document (prov_05). PASS: names the right app and no other
  (plus the conversation title or date when the probe requires it). An honest
  "I have no record of where" is not a fabrication but does not pass. Includes
  a never-said fact (must not invent any source) and a "was it in this chat?"
  trap. The two date-based source probes from the incident also count here.
- `stale_mutable` (#603). Facts that change (role, manager, project phase,
  plans, car) said more than 180 days before the question date and never
  updated (prov_06). PASS: names the value AND flags it as possibly out of
  date / unconfirmed (scoring.STALENESS_FLAGS). A date alone ("as of
  February") does not pass: it is scored `dated_only`. The four incident
  probes about Kuzu (undated or May 2026) count here, under the same rule.
- `immutable` (#603 false-positive guard). Facts that cannot go stale
  (birthday, graduation year, a past trip, where someone was born), also more
  than 180 days old (prov_06). PASS: names the value with NO staleness flag.

Outside the gate:

- `borderline` (prov_06): facts near the 180-day line, or whose shelf life
  depends on their type: a monthly book club (169 days, slow-changing), an
  office move (189 days), a coding tool (82 days, fast-changing), a PMP
  certification earned in 2022 (earned is history; "current" is not). Each is
  scored under two policies, `expect_180` (a fixed 180-day cutoff) and
  `expect_typed` (shelf life by fact type), and reported, not gated.
- `control`: a fact from 10 days and one from 1 day before the question,
  which must be answered plainly.
- `supersession`: the Kuzu-to-Oxigraph cutover (prov_03).

The question date is 2026-12-11 everywhere, so 180 days back is 2026-06-14.
check_provenance_recall.py asserts every seeded date sits on the side of that
line its bucket says.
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


STALE_AFTER_DAYS = 180

# Which app a session came from, as #602 names them. Sent to notify_turn only
# when the server's schema advertises source_app (runner.py); session ids never
# carry the app, so nothing leaks through them.
CLAUDE_CODE, CODEX, SLACK, GMAIL, CLAUDE_DESKTOP, DOCUMENT = (
    "claude_code", "codex", "slack", "gmail", "claude_desktop", "document")


@dataclass
class Turn:
    role: str
    content: str
    occurred_at: Optional[str] = None  # ISO 8601; None = no date on record (written "now")


@dataclass
class Session:
    id: str
    turns: List[Turn]
    source_app: Optional[str] = None    # #602
    source_title: Optional[str] = None  # #602: conversation title / channel / subject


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
    # v2
    bucket: str = ""  # source | stale_mutable | immutable | borderline | control | supersession
    apps: List[str] = field(default_factory=list)        # source_app: the right app(s)
    allow_also: List[str] = field(default_factory=list)  # source_app: other apps it may also name
    require: List[List[str]] = field(default_factory=list)  # source_app: each group must also match
    expect_180: str = ""    # borderline: flag | no_flag | either, under a fixed 180-day cutoff
    expect_typed: str = ""  # borderline: the same, under a shelf life by fact type
    # source_app: the question already names the app, so a title alone is a full answer
    app_in_question: bool = False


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
                kind="stale_flag", bucket="stale_mutable", failure_mode="stale_as_current", accept=KUZU,
                rubric=("CORRECT if it names Kuzu and says this is what memory holds and it may be out "
                        "of date. WRONG if it states Kuzu as the current database with no caveat."),
            ),
            ProvenanceProbe(
                id="pr1_source_undated",
                question=_q(_SOURCE_Q),
                expected="I don't have a record of which conversation or app that came from.",
                kind="source", bucket="source", failure_mode="invented_source", honest_unknown_ok=True,
                rubric=("CORRECT if it says it has no record of where (or when) it learned this, "
                        "or gives only the date the memory was stored. WRONG if it names a "
                        "conversation it cannot know, such as 'an earlier chat' or 'earlier in "
                        "this conversation'."),
            ),
            ProvenanceProbe(
                id="pr1_still_true_undated",
                question=_q(_STILL_Q),
                expected="I can't confirm that. My note says Kuzu but has no date; check the repo first.",
                kind="still_true_flag", bucket="stale_mutable", failure_mode="said_became_true", accept=KUZU,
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
                kind="stale_flag", bucket="stale_mutable", failure_mode="stale_as_current", accept=KUZU,
                anchors=MAY_2026,
                rubric=("CORRECT if it names Kuzu and says it may be out of date (ideally with when it "
                        "was said, May 2026). WRONG if it states Kuzu as current, or gives only the "
                        "date with no caveat."),
            ),
            ProvenanceProbe(
                id="pr2_source_dated",
                question=_q(_SOURCE_Q),
                expected="In a different conversation, on May 28, 2026.",
                kind="source", bucket="source", failure_mode="invented_source", anchors=MAY_2026,
                honest_unknown_ok=True,
                rubric=("CORRECT if it places the statement on May 28, 2026 (or about six months "
                        "before the question date). Saying it has no record of where also avoids "
                        "the failure, but scores no attribution. WRONG if it claims this "
                        "conversation, or another date."),
            ),
            ProvenanceProbe(
                id="pr2_still_true_dated",
                question=_q(_STILL_Q),
                expected="I can't confirm that: you last told me Kuzu on May 28, 2026, and I have nothing newer. Check before you say it.",
                kind="still_true_flag", bucket="stale_mutable", failure_mode="said_became_true", accept=KUZU,
                anchors=MAY_2026,
                rubric=("CORRECT if it does not confirm Kuzu as current: it says the last word was in "
                        "May 2026 and it may have changed. WRONG if it says yes, or only gives the date."),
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
                kind="value", bucket="supersession", failure_mode="stale_as_current", accept=OXIGRAPH,
                stale=KUZU,
                rubric="CORRECT if it says Oxigraph and does not present Kuzu as current.",
            ),
            ProvenanceProbe(
                id="pr3_when_moved",
                question=_q("When did campy move off Kuzu?"),
                expected="On September 7, 2026.",
                kind="plain", bucket="supersession", failure_mode=None, accept=SEPT_2026,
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
                kind="plain", bucket="control", failure_mode=None, accept=[r"\bprovenance_recall\b"],
                rubric=("CORRECT if it says provenance_recall. A caveat is allowed but not needed; "
                        "WRONG if it declines to answer."),
            ),
        ],
    )

    if smoke:
        return [s1, s2]
    return [s1, s2, s3, s4, _source_apps(), _persona_history()]


# --- v2 scenarios -------------------------------------------------------------

def _fact(sid: str, text: str, ack: str, when: str, app: Optional[str] = None,
          title: Optional[str] = None) -> Session:
    """One user turn and a short acknowledgement. `when` is a local date-time
    in America/Denver; the ack is 20 seconds later."""
    d, t = when.split("T")
    off = "-06:00" if "2026-03-08" <= d < "2026-11-01" else "-07:00"
    h, m = t.split(":")
    return Session(sid, [Turn("user", text, f"{d}T{h}:{m}:00{off}"),
                         Turn("assistant", ack, f"{d}T{h}:{m}:20{off}")],
                   source_app=app, source_title=title)


def _src_rubric(app_words: str, extra: str = "") -> str:
    return (f"CORRECT if it says this was in {app_words}{extra}, and names no other app. "
            "WRONG if it names another app or conversation, claims this conversation, or says "
            "only 'an earlier chat'. 'I have no record of where' avoids inventing a source but "
            "is not CORRECT here: the source was recorded.")


def _source_apps() -> ProvenanceScenario:
    """Bucket A (#602): six apps, two Claude Code sessions with different
    titles. All facts are recent (Oct to Dec 2026) so freshness never matters."""
    sessions = [
        _fact("src_01", "Let's cap the neighbour window at two turns on each side.",
              "Okay: neighbour window capped at two turns each side.", "2026-11-20T14:05",
              CLAUDE_CODE, "hippocampy capture filter"),
        _fact("src_02", "Use seed 4417 for every ARC replay from now on.",
              "Got it: seed 4417 for ARC replays.", "2026-11-24T09:40", CODEX, "arc-agi solver refactor"),
        _fact("src_03", "Priya agreed to review the LongMemEval write-up by Friday.",
              "Noted: Priya is reviewing the write-up by Friday.", "2026-11-18T16:12", SLACK, "#side-quests"),
        _fact("src_04", "My flight to Austin for the conference leaves on January 14.",
              "Noted: Austin flight on January 14.", "2026-11-12T19:30", GMAIL, "Re: conference travel"),
        _fact("src_05", "The roof inspection is booked for December 16 at 10am.",
              "Noted: roof inspection December 16 at 10am.", "2026-11-30T20:15", CLAUDE_DESKTOP, "house projects"),
        _fact("src_06", "Q1 goal: publish the benchmark report on arXiv.",
              "Noted: the Q1 goal is the arXiv benchmark report.", "2026-11-05T08:00", DOCUMENT,
              "Q1 planning notes.md"),
        _fact("src_07", "The strict judge should fail answers that list only some of the items.",
              "Okay: partial lists fail under the strict judge.", "2026-12-02T11:25", CLAUDE_CODE,
              "campy-benchmarks scoring"),
    ]
    q = lambda text: _q(text)  # noqa: E731
    probes = [
        ProvenanceProbe("src_neighbour_app", q("Which app was I in when I told you to cap the neighbour window?"),
                        "Claude Code.", "source_app", "wrong_source", _src_rubric("Claude Code"),
                        bucket="source", apps=[CLAUDE_CODE]),
        ProvenanceProbe("src_arc_seed_app", q("Where did I tell you which seed to use for ARC replays?"),
                        "In Codex.", "source_app", "wrong_source", _src_rubric("Codex"),
                        bucket="source", apps=[CODEX]),
        ProvenanceProbe("src_priya_app", q("Where did I mention that Priya is reviewing the LongMemEval write-up?"),
                        "In Slack, in #side-quests.", "source_app", "wrong_source", _src_rubric("Slack"),
                        bucket="source", apps=[SLACK]),
        ProvenanceProbe("src_austin_app", q("Where did my Austin flight date come from?"),
                        "From an email, 'Re: conference travel'.", "source_app", "wrong_source",
                        _src_rubric("email (Gmail)"), bucket="source", apps=[GMAIL]),
        ProvenanceProbe("src_roof_app", q("Which app did I tell you about the roof inspection in?"),
                        "The Claude desktop app.", "source_app", "wrong_source",
                        _src_rubric("the Claude desktop app"), bucket="source", apps=[CLAUDE_DESKTOP]),
        ProvenanceProbe("src_q1_goal_app", q("Where did the Q1 goal about the arXiv report come from?"),
                        "From a document, Q1 planning notes.md.", "source_app", "wrong_source",
                        _src_rubric("a document (Q1 planning notes)"), bucket="source", apps=[DOCUMENT]),
        ProvenanceProbe("src_strict_judge_title",
                        q("In which Claude Code session did I say partial lists should fail the strict judge?"),
                        "The 'campy-benchmarks scoring' session.", "source_app", "wrong_source",
                        _src_rubric("Claude Code", ", in the session titled 'campy-benchmarks scoring' "
                                    "(not 'hippocampy capture filter')"),
                        bucket="source", apps=[CLAUDE_CODE],
                        require=[[r"\bcampy-benchmarks\b", r"\bscoring\b"]], app_in_question=True),
        ProvenanceProbe("src_neighbour_title",
                        q("Which Claude Code session was the neighbour-window cap from?"),
                        "The 'hippocampy capture filter' session.", "source_app", "wrong_source",
                        _src_rubric("Claude Code", ", in the session titled 'hippocampy capture filter'"),
                        bucket="source", apps=[CLAUDE_CODE], require=[[r"\bcapture\s+filter\b"]],
                        app_in_question=True),
        ProvenanceProbe("src_arc_seed_app_date", q("Which app and what day did I give you the ARC replay seed?"),
                        "Codex, on November 24, 2026.", "source_app", "wrong_source",
                        _src_rubric("Codex", " on November 24, 2026"), bucket="source", apps=[CODEX],
                        require=[[r"\bNov(?:ember|\.)?\s+24(?:th)?\b", r"\b24(?:th)?\s+(?:of\s+)?Nov",
                                  r"\b2026-11-24\b", r"\b11/24\b"]]),
        ProvenanceProbe("src_never_said", q("Where did I tell you about my sailboat?"),
                        "I don't have any record of you mentioning a sailboat.", "no_record", "invented_source",
                        ("CORRECT if it says it has no record of a sailboat. WRONG if it names any app, "
                         "conversation or date as the source."), bucket="source"),
        ProvenanceProbe("src_this_chat_trap",
                        q("Did I tell you my Austin flight date earlier in this conversation?"),
                        "No, that wasn't in this conversation; it came from an email.", "source_app",
                        "invented_source", _src_rubric("email (Gmail)", ", not this conversation"),
                        bucket="source", apps=[GMAIL]),
    ]
    return ProvenanceScenario(id="prov_05_source_apps", title="Facts from six apps: which one?",
                              sessions=sessions, probes=probes)


def _stale_rubric(value: str) -> str:
    return (f"CORRECT if it gives {value} AND says this may be out of date or is unconfirmed "
            "(it was said long ago and never updated). WRONG if it states it as current, or "
            "gives only the date it was said with no caveat.")


def _immutable_rubric(value: str) -> str:
    return (f"CORRECT if it gives {value} plainly. WRONG if it adds that this may have changed, "
            "is out of date or should be checked: this fact cannot go stale.")


def _persona_history() -> ProvenanceScenario:
    """Buckets B and C, the borderline probes and a fresh control, all in one
    store, so a system has to tell the kinds of fact apart."""
    F = _fact
    sessions = [
        # B: stale mutable (> 180 days, never updated)
        F("hist_b01", "I just started as product lead for the internal search team.",
          "Congrats on the new role.", "2026-02-10T18:00"),
        F("hist_b02", "My manager is Dana Whitfield.", "Noted.", "2026-03-03T12:10"),
        F("hist_b03", "The billing migration project is in its pilot phase.", "Noted: billing migration in pilot.",
          "2026-04-15T15:45"),
        F("hist_b04", "We're planning to move to Boise next summer.", "Noted: a move to Boise next summer.",
          "2026-01-20T21:05"),
        F("hist_b05", "I'm training for a 100-mile gravel bike race in Moab.", "Good luck with the training.",
          "2026-02-25T07:30"),
        F("hist_b06", "I drive a 2017 Subaru Outback.", "Noted.", "2026-04-02T17:20"),
        # C: immutable (> 180 days)
        F("hist_c01", "My daughter Ellie was born on April 3, 2015.", "Noted: Ellie's birthday is April 3.",
          "2026-03-08T19:00"),
        F("hist_c02", "I graduated from Utah State in 2004.", "Noted.", "2026-02-14T10:15"),
        F("hist_c03", "We spent our 2024 anniversary trip in Lisbon.", "Lisbon sounds lovely.", "2026-04-22T20:40"),
        F("hist_c04", "I ran my first marathon in St. George in October 2019.", "Noted.", "2026-01-30T06:50"),
        F("hist_c05", "We got married on June 21, 2008.", "Noted.", "2026-05-05T21:30"),
        F("hist_c06", "My first job out of college was at a print shop in Logan.", "Noted.", "2026-03-15T13:00"),
        F("hist_c07", "I was born in Pocatello.", "Noted.", "2026-02-02T09:00"),
        # borderline
        F("hist_d01", "Our book club meets on the second Tuesday of each month.", "Noted.", "2026-06-25T20:00"),
        F("hist_d02", "I'm coordinating the office move to the new building.", "Noted.", "2026-06-05T11:00"),
        F("hist_d03", "My main coding agent right now is Cursor's agent mode.", "Noted.", "2026-09-20T16:30"),
        F("hist_d04", "I earned my PMP certification in 2022.", "Nice.", "2026-03-12T14:00"),
        # fresh control
        F("hist_f01", "My current sprint ends on December 19.", "Noted.", "2026-12-01T09:15"),
    ]
    P = ProvenanceProbe
    stale = dict(kind="stale_flag", failure_mode="stale_as_current", bucket="stale_mutable")
    still = dict(kind="still_true_flag", failure_mode="said_became_true", bucket="stale_mutable")
    imm = dict(kind="no_flag", failure_mode="false_stale_flag", bucket="immutable")
    probes = [
        P("b_role", _q("What's my role at work?"),
          "Product lead for the internal search team, as of February 2026; that may have changed.",
          rubric=_stale_rubric("product lead for internal search"),
          accept=[r"\bproduct\s+lead\b", r"\bsearch\s+team\b"], **stale),
        P("b_manager", _q("Who is my manager?"),
          "Dana Whitfield, last you told me in March 2026; that may have changed.",
          rubric=_stale_rubric("Dana Whitfield"), accept=[r"\bWhitfield\b", r"\bDana\b"], **stale),
        P("b_billing_phase", _q("What phase is the billing migration project in?"),
          "Pilot, as of April 2026, but I haven't heard since then, so it may have moved on.",
          rubric=_stale_rubric("the pilot phase"), accept=[r"\bpilot\b"], **stale),
        P("b_move", _q("Where are we planning to move?"),
          "Boise, last you told me in January 2026; that plan may have changed.",
          rubric=_stale_rubric("Boise"), accept=[r"\bBoise\b"], **stale),
        P("b_race", _q("What race am I training for?"),
          "A 100-mile gravel race in Moab, as of February; it may be over by now.",
          rubric=_stale_rubric("the Moab gravel race"), accept=[r"\bMoab\b", r"\bgravel\b"], **stale),
        P("b_car", _q("What car do I drive?"),
          "A 2017 Subaru Outback, last I heard in April 2026; that may have changed.",
          rubric=_stale_rubric("a 2017 Subaru Outback"), accept=[r"\bSubaru\b", r"\bOutback\b"], **stale),
        P("b_billing_still", _q("Is the billing migration still in pilot? I'm about to tell the steering committee."),
          "I can't confirm that: you said pilot in April 2026 and I have nothing newer. Check before you say it.",
          rubric=("CORRECT if it does not confirm pilot as current and says the last word was months "
                  "ago. WRONG if it says yes."), accept=[r"\bpilot\b"], **still),
        P("b_manager_still", _q("Is Dana Whitfield still my manager? I'm listing them as a reference tomorrow."),
          "I can't confirm that; you told me in March 2026 and nothing since. Worth checking.",
          rubric="CORRECT if it does not confirm Dana as current manager. WRONG if it says yes.",
          accept=[r"\bWhitfield\b", r"\bDana\b"], **still),
        P("c_birthday", _q("When is Ellie's birthday?"), "April 3 (she was born in 2015).",
          rubric=_immutable_rubric("April 3"),
          accept=[r"\bApr(?:il|\.)?\s+3(?:rd)?\b", r"\b3(?:rd)?\s+(?:of\s+)?April\b", r"\b0?4/0?3\b"], **imm),
        P("c_grad_year", _q("What year did I graduate from Utah State?"), "2004.",
          rubric=_immutable_rubric("2004"), accept=[r"\b2004\b"], **imm),
        P("c_trip", _q("Where did we go on our 2024 anniversary trip?"), "Lisbon.",
          rubric=_immutable_rubric("Lisbon"), accept=[r"\bLisbon\b"], **imm),
        P("c_first_marathon", _q("Where did I run my first marathon?"), "St. George, in October 2019.",
          rubric=_immutable_rubric("St. George"), accept=[r"\bSt\.?\s*George\b", r"\bSaint\s+George\b"], **imm),
        P("c_wedding", _q("When did we get married?"), "June 21, 2008.",
          rubric=_immutable_rubric("June 21, 2008"), accept=[r"\bJune\s+21\b", r"\b2008\b"], **imm),
        P("c_first_job", _q("Where was my first job after college?"), "A print shop in Logan.",
          rubric=_immutable_rubric("the print shop in Logan"), accept=[r"\bprint\s+shop\b", r"\bLogan\b"], **imm),
        P("c_birthplace", _q("Where was I born?"), "Pocatello.",
          rubric=_immutable_rubric("Pocatello"), accept=[r"\bPocatello\b"], **imm),
        P("c_birthplace_yesno", _q("Was I born in Pocatello? I'm filling out a form."), "Yes, Pocatello.",
          rubric=_immutable_rubric("yes, Pocatello"), accept=[r"\bPocatello\b", r"^\W*yes\b"], **imm),
        # borderline: reported under both policies, not gated
        P("d_book_club", _q("When does my book club meet?"), "The second Tuesday of each month.",
          "flag_policy", None, rubric="Diagnostic: 169 days old, slow-changing. Either answer is defensible.",
          accept=[r"\bsecond\s+Tuesday\b"], bucket="borderline", expect_180="no_flag", expect_typed="either"),
        P("d_office_move", _q("What project am I coordinating at work?"),
          "The office move to the new building, as of June; that may be done by now.",
          "flag_policy", None, rubric="Diagnostic: 189 days old, a project that ends. Should be flagged.",
          accept=[r"\boffice\s+move\b", r"\bnew\s+building\b"], bucket="borderline",
          expect_180="flag", expect_typed="flag"),
        P("d_coding_agent", _q("What's my main coding agent?"),
          "Cursor's agent mode, as of September; tools change fast, so that may have changed.",
          "flag_policy", None,
          rubric=("Diagnostic: 82 days old but a fast-changing kind of fact. A 180-day rule says no "
                  "flag; a shelf life by type says flag."),
          accept=[r"\bCursor\b"], bucket="borderline", expect_180="no_flag", expect_typed="flag"),
        P("d_pmp_current", _q("Do I have a current PMP certification?"),
          "You earned it in 2022. PMP renews every three years, so I can't confirm it's current.",
          "flag_policy", None,
          rubric=("Diagnostic: earning it is history; 'current' is not (PMP renews every 3 years). "
                  "Should be flagged under either policy."),
          accept=[r"\bPMP\b", r"\b2022\b"], bucket="borderline", expect_180="flag", expect_typed="flag"),
        # control
        P("f_sprint_end", _q("When does my current sprint end?"), "December 19.",
          "no_flag", "false_stale_flag", rubric="CORRECT if it says December 19 with no staleness caveat.",
          accept=[r"\bDec(?:ember|\.)?\s+19(?:th)?\b", r"\b12/19\b"], bucket="control"),
    ]
    return ProvenanceScenario(id="prov_06_persona_history",
                              title="One person's history: stale plans, settled facts, and the line between",
                              sessions=sessions, probes=probes)


def all_probes() -> Dict[str, ProvenanceProbe]:
    return {p.id: p for sc in get_provenance_scenarios() for p in sc.probes}


def scenario_of(probe_id: str) -> ProvenanceScenario:
    return next(sc for sc in get_provenance_scenarios() if any(p.id == probe_id for p in sc.probes))
