# Campy Benchmarks Harness

Independent evaluation and benchmarking suite for HippoCampy.

## Architecture
This repository is an isolated consumer harness that tests HippoCampy strictly over standard Model Context Protocol (MCP) transport (`CAMPY_MCP_CMD`). It contains zero internal engine imports, preserving the clean layer boundaries defined in `hippocampy/docs/ecosystem-rules.md`.

## Benchmark Suites
1. **LoCoMo fixture (`locomo/`):** a small synthetic fixture (25 hand-written scenarios, 28 probes) for multi-session recall and constraint updates (deprecation). It borrows the name, not the data; for the real benchmark see LoCoMo-10 below.
2. **MemoryGym fixture (`memory_gym/`):** a simulated stand-in, not the MemoryGym benchmark (Pleines et al., ICLR 2023). Each episode writes a grid path (a list of coordinates) as one note, then recalls it with `current_truth` and replays it; success means the path came back verbatim. The real environments can't load: this repo's own `memory_gym/` package shadows the pip `memory-gym` package's import name, so the simulated environment always runs. Treat it as a recall smoke test.
3. **MemBench fixture (`membench/`):** six hand-written personas in the style of Multi-Session Chat (MSC), each with a fact that changes (vegan, then pescatarian) and probes for the current value. The data is ours, not MSC's, and the name is not the MemBench benchmark's either; for published MSC questions see DMR below.
4. **ARC Bridge (`arc_bridge/`):** Integrates memory-transfer diagnostics from the sibling `ARC_AGI` repo.
5. **LoCoMo-10 (`locomo10/`, `--suite locomo10`):** the published LoCoMo dataset (Maharana et al., ACL 2024): 10 long conversations, 5,882 turns, 1,986 questions. Not part of `--suite all`, because a full run takes hours on a local model.
6. **LongMemEval (`longmemeval/`, `--suite longmemeval`):** the published LongMemEval dataset (Wu et al., ICLR 2025): 500 questions over user–assistant chat histories, in 6 types plus abstention. Each question has its own history, so each runs on its own fresh store. Not part of `--suite all`.
7. **DMR (`dmr/`, `--suite dmr`):** Deep Memory Retrieval (Packer et al., MemGPT, 2023), released as MSC-Self-Instruct: 500 questions, each about something a speaker said in 4 earlier Multi-Session Chat sessions. Each question runs on its own fresh store. Not part of `--suite all`.
8. **Provenance & freshness fixture (`provenance_recall/`, `--suite provenance_recall`):** one real recall failure (2026-12-11) grown into a 41-question capability test for hippocampy #602 and #603, in three graded buckets with pass thresholds: does recall name the app a memory came from, does it say when an old fact was said, and does it leave settled history unflagged? Each scenario runs on its own fresh store. Not part of `--suite all`. See "Provenance & freshness" below.

## Quickstart

```bash
# Set pointer to Campy MCP server
export CAMPY_MCP_CMD="/Users/djshelton/Desktop/GitProjects/hippocampy/.venv/bin/python -m campy.adapters.mcp_server"

# Scorer + isolation self-tests (no daemon needed; run before trusting a score)
python check_scorers.py
python check_suite_order_independence.py
python check_repeat.py
python check_qa_judge.py
python check_longmemeval.py
python check_report.py
python check_dmr.py
python check_rejudge.py
python check_provenance_recall.py
python check_provenance_judge.py
python check_non_answer.py   # B539 non-answer policy (rescore_non_answers.py lists/re-judges old runs)

# Before trusting a judge model: grade the ~600 hand-labelled answers with it
python check_qa_judge.py --live --judge-model gemma4:26b

# Run smoke test
python run_all.py --smoke

# Full run on a throwaway daemon with its own empty store (see "Isolated mode");
# writes results/<utc>-<harness sha>.json with per-probe details
python run_all.py --baseline --isolated

# Score reference systems next to Campy (same LLM, same judge; see "Baselines")
python run_all.py --baseline --isolated --baselines all

# The published LoCoMo benchmark: start with one conversation, then scale up
python check_locomo10.py      # downloads + verifies the dataset, checks scoring
python run_all.py --baseline --isolated --suite locomo10 --baselines all --locomo10-conversations 1

# LongMemEval: the oracle variant (evidence sessions only), a balanced subset first
python check_longmemeval.py
python run_all.py --baseline --isolated --suite longmemeval --lme-questions 35 --judge-model gemma4:26b

# Before trusting a change: 3 runs, each on a fresh store (see "Repeated runs")
python run_all.py --baseline --isolated --repeat 3

# Compare against an earlier result file (warns when runs are not like-for-like)
python run_all.py --baseline --isolated --compare results/<earlier>.json
```

## Scoring (scorer v4)

LoCoMo and MemBench answers are judged by `scoring.py`, not per-probe raw
regexes. A "value" probe passes when the answer states the current value and,
if it also mentions a superseded value, marks it as superseded. A "no" probe
passes when the answer is negative and gives a grounded reason. Non-answers
("I don't know", "No relevant context was found in memory") always fail.

`check_scorers.py` is the contract: every probe's gold answer and natural
paraphrases must pass; non-answers and wrong answers must fail. Scorer v1
failed two of its own gold answers and passed "I don't know" on two probes, so
**results recorded before scorer v2 (`post_cutover_live*.json`) are not
comparable** with later ones. `--compare` says so when the versions differ.
Scorer v3 (2026-09-30) only widens the words that count as marking an old
value retired ("prohibits", "forbids", "disallowed", "banned"). v2 failed
correct answers phrased "...and prohibits the use of X or Y", so v2 LoCoMo
scores can be slightly low; v3 never fails an answer v2 passed.
Scorer v4 (2026-10-01) adds "update" and "change" for the same reason
("Casey updates their preference from AWS ECS to Google Cloud Run").
Each word-list fix only covers phrasings seen so far, which is why the LLM
judge below now runs alongside it.

The judge is still lexical and has known blind spots (e.g. "we use Docker
Swarm, not Kubernetes" passes). An LLM judge is the planned replacement.

Headline metrics: LoCoMo `accuracy` / `deprecation_accuracy`, MemBench
`accuracy` / `contradiction_score`. LoCoMo `f1` is token overlap with a short
gold string and understates full-sentence answers. MemBench `avg_latency_ms`
is `ask` alone (`compile_context` is `avg_compile_latency_ms`). ARC scores are
measured values: a retrieval miss is 0, not the old hard-coded 0.85/0.9.

## Isolated mode (`--isolated`)

With a real daemon (`CAMPY_MCP_CMD` set), a run needs `--isolated`; it is
refused otherwise. Without isolation a run uses your personal daemon and
`~/.campy` store: benchmark turns land in your memory, earlier runs'
identical turns contaminate later runs, and scores depend on whatever else is
in the store. That happened: earlier runs left ~2,000 fixture turns in a
personal store, and consolidation turned them into Concepts and edges that
`ask` read as the user's own decisions (hippocampy B467). `--shared-store`
allows such a run when that is really intended. `--isolated`
(requires hippocampy with `CAMPY_HOME` support, B456):

1. creates a temp `CAMPY_HOME` under `/tmp` and writes its `config.toml` from
   your config (`CAMPY_BENCH_CONFIG`, else `~/.campy/config.toml`, else the
   repo's `campy.toml`) with overrides: capture off, self-restart and
   watchdog off (both restart by exiting and rely on launchd), a free web port;
2. starts `python -m campy.brain_daemon` there, using the python from
   `CAMPY_MCP_CMD`, and waits for its socket (`--daemon-ready-timeout`,
   default 900 s, because cold start loads models);
3. runs the MCP adapter pinned to that daemon's socket **and** HTTP URL. The
   adapter falls back to HTTP when the socket fails, and its default URL is
   your personal daemon on :7799, so pinning only the socket would not be
   isolation. `BRAIN_URL`, `SIDEQUESTS_*` and `CAMPY_BRAIN_SOCKET`, which
   outrank the pins, are removed from its environment;
4. stops the daemon and deletes the store (`--keep-store` keeps it).

Two guards refuse to run instead of silently using the personal store. Before
launch, the daemon's Python must resolve `runtime_dir()` to the temp home; a
pre-B456 hippocampy fails this, because it would honor the socket pin but
still open `~/.campy`. After startup, a `brain.db`/`vectors.db` must exist
inside the temp home. Use `--daemon-python` when `CAMPY_MCP_CMD` doesn't
start with the Python executable (e.g. `uv run ...`).

The store starts **empty**: no personal memory and no earlier runs. Scores
are reproducible, but they are not comparable with personal-store runs,
which contain thousands of unrelated messages as distractors. `--compare`
warns when isolation differs. `provenance.store` records the overrides,
ready time, and the isolated activity-log line count, which should roughly
match `client_calls` and shows the calls reached the isolated daemon.

## Judge robustness: persona rule, votes, re-judging

- DMR's judge prompt carries a persona rule: "I"/"you" may be swapped between
  question, gold and answer; a person flip is not an error. LoCoMo-10 does not
  get it (two named speakers).
- `--judge-votes 3` (run_all.py, diag_answer_replay.py, eval_gate.py,
  rejudge.py): judge twice with the fields in different orders and let a third
  order decide a disagreement. Default 1 (a single call).
- `python rejudge.py results/X.json --judge-model gemma4:26b [--judge-votes 3]
  --out new.json` re-judges existing answers offline and prints the flips.

## LLM judge for LoCoMo and MemBench

The lexical scorer above needs a cue word whenever an answer mentions an old
value. Each new phrasing an LLM uses ("prohibits the use of X", "updates
their preference from X to Y") produced false failures until the word list
caught up (scorer v3, v4). On real-daemon runs, an LLM judge now grades every
LoCoMo and MemBench answer as well. It asks: does the answer give the current
value without presenting an old one as current? (`qa_judge.py`, using the
same approach as LoCoMo-10's judge.)

- It runs **alongside** the lexical scorer. Each record keeps `passed` /
  `reason` and gains `llm_judge` / `llm_judge_reason`. The suites gain
  `judge_accuracy` and `judge_deprecation_accuracy` (LoCoMo) or
  `judge_contradiction_score` (MemBench), all in `--compare`.
- **Disagreements** between the two are printed after the summary and stored
  in `judge_disagreements`. That is where to look first: either a scorer gap
  or a judge mistake.
- Baselines are graded by the same judge in the same run. With `--repeat N`,
  each run is graded before averaging, and per-probe judge verdicts merge by
  majority, like the lexical ones.
- **Judge model:** `--judge-model` (and `--judge-provider`/`--judge-base-url`).
  The default is the baselines' LLM, i.e. the same model that answered,
  which is a weak judge of itself. Prefer a different, stronger local model.
  `--compare` warns when the judge model differs.
- **Validate it first:** `check_qa_judge.py --live --judge-model <m>` grades
  every hand-labelled answer from `check_scorers.py` and exits non-zero below
  95% agreement, listing each lenient or strict call.
- `--judge none` turns it off. Mock runs (no daemon) skip it.

## Repeated runs (`--repeat N`)

One run of an LLM-backed suite is one sample. llama3.1:8b on Ollama at
temperature 0 still rephrases answers between runs, so the lexical judge can
flip a probe with no code change. On 2026-09-30, two LoCoMo probes flipped
between two runs of retrieval-identical code, moving accuracy from 0.89 to
0.82.

`--repeat N` runs the suites N times, each on a **fresh isolated store**.
With a real daemon it requires `--isolated`, because on a shared store run k
would read runs 1..k-1's data. It reports:

- `suites`: each numeric metric as the **mean** over the runs. Each LoCoMo
  and MemBench probe gets a majority verdict (a tie fails) and a `pass_rate`.
  `--compare` and the summary table read this as before.
- `repeat.spread`: min, max and stdev for every metric.
- `repeat.unstable_probes`: probes whose verdict differed between runs. A
  flip on one of these is not evidence of a change.
- `repeat.runs`: every run's full results.

`--compare` marks a change with `≈ (within run-to-run range)` when the
difference is no bigger than the metric's min-max range in either file. Use
`--repeat 3` or more on both sides before calling something a regression.
Repeats multiply the run time: about 20 minutes per full run on a local
llama3.1:8b. `--repeat` can't yet be combined with `--baselines` or
`--suite locomo10`.

## Baselines (`--baselines`)

A Campy score means little alone. `--baselines all` (or a comma list) scores
three reference systems on the QA suites (LoCoMo, MemBench) with the **same
LLM, temperature 0, and the same judge** as Campy. Not to be confused with
`--baseline`, which only saves the results file.

| Baseline | Context in the prompt | What it tells you |
|---|---|---|
| `no_memory` | none; plain "answer as best you can" | Probes it passes are guessable from priors and aren't testing memory |
| `full_context` | every turn the suite has written so far | A near-ceiling on fixtures this small (LoCoMo ≈ 7.5k tokens as formatted) |
| `naive_rag` | top-k raw turns by similarity, oldest first | The simplest retrieval system; Campy's consolidation should beat it |

- **Same prompt as Campy.** The context-bearing baselines reuse `ask`'s
  system prompt, its `<retrieved_memory>` wrapping and its empty/non-empty
  instruction lines, copied into `baselines.py` (keep them in sync by hand).
  They differ from Campy only in the context supplied.
- **LLM:** the base `[llm]` section Campy's `ask` uses: the isolated
  daemon's config, else the config provenance finds. Override it with
  `--baseline-provider/--baseline-model/--baseline-base-url`. Ollama is
  called through its native `/api/chat` with `num_ctx` sized to each prompt,
  because its OpenAI-compatible endpoint silently drops the start of prompts
  longer than the server default. That would cut the full transcript,
  system prompt included. The `num_ctx` used is recorded per question.
- **`naive_rag` retriever:** fastembed with the same model Campy embeds with
  (`--rag-k`, default 5). `--rag-retriever auto` falls back to BM25 with a
  warning when fastembed isn't installed; the retriever used is recorded.
- **Scope:** each suite's own turns. In an isolated run Campy's store also
  holds earlier suites' data, so Campy faces slightly more distractors.
- **Independent of the daemon.** Baselines run after the Campy suites;
  `--baselines-only` skips the daemon entirely.

Output: `baselines.<name>.<suite>` (metrics plus per-question `details`) and
`campy_vs_baselines`. The latter lists, per suite, the probes a baseline
passes that Campy fails (the actionable list), the reverse, and the probes
that pass with no memory at all.

## LoCoMo-10 (`--suite locomo10`)

**License:** the dataset is **CC BY-NC 4.0 (non-commercial)**. It is not
committed here. The first run downloads it into `data/` (gitignored), pinned
to snap-research/locomo commit `3eb6f2c5` and verified by sha256; a git fetch
is the fallback when raw.githubusercontent.com is blocked. `LOCOMO10_PATH`
points at an existing copy. The scoring code is this harness's own, written
from the official evaluation's behaviour. Check that non-commercial terms fit
your use before publishing results.

**Protocol:**
- **Ingestion:** each turn is written as role `user` with the session date and
  speaker in its text: `[1:56 pm on 8 May, 2023] Caroline: …`, plus
  `[shares an image: <caption>]` for image turns. `notify_turn` has no
  timestamp parameter, and temporal questions need the dates. Consolidation
  settles once per conversation, before its questions.
- **Temporal questions:** category 2 questions get LoCoMo's "answer with an
  approximate date" instruction, reworded for a memory context. Campy and
  every baseline receive the same text.
- **Per question:** `compile_context` (retrieval diagnostic), then `ask`.

**Metrics** (all systems scored identically; `details` holds every answer):

| Metric | What it is |
|---|---|
| `judge_accuracy` | **Headline.** An LLM judge grades categories 1–4 CORRECT/WRONG against the gold answer (the "J" memory-system papers report). Campy and all baselines are judged in one pass by the same judge. The prompt is this harness's own, so it's comparable across runs of this harness with the same judge model, not directly with published numbers. The judge defaults to the baselines' LLM; `--judge-model` sets a stronger one (recommended). `--judge none` skips it. |
| `f1` | The official token F1 (categories 1–4): category 1 averages comma-separated parts, category 3 uses the text before `;`. It matched the official implementation on 7,418 answer pairs. It stems only when `nltk` is installed (`f1_stemmed`); `pip install nltk` for paper-comparable F1. |
| `adversarial_abstention` | Category 5 (the event never happened): the share of answers that decline. The `_strict` variant uses only the official phrases ("not mentioned", "no information available"). The main one also accepts other declines, e.g. Campy's "No relevant context was found in memory". The official protocol offers two options; here every system gets the bare question. |
| `evidence_recall` | The share of the turns the gold answer cites that retrieval surfaced. For Campy: `compile_context`'s items matched back to turn text. For `naive_rag`: exact. `full_context` is 1.0 by construction. This separates "retrieval missed it" from "the LLM misread it". |
| `by_category` | All of the above per category: multi_hop, temporal, open_domain, single_hop, adversarial (names from the official evaluation code's comments). |

**Baselines:** `full_context` is the question's own conversation, about 32k
tokens as formatted (Ollama gets `num_ctx` 65536), and slow on a local 8B
model. `naive_rag` retrieves over all turns written so far, the same corpus
Campy's store holds.

**Subsets:** `--locomo10-conversations N`, `--locomo10-max-questions N` (taken
round-robin across categories, so a subset stays balanced) and
`--locomo10-categories 1,2,3,4`. `--locomo10-conversation-ids conv-30` picks
conversations by `sample_id` (a held-out split; it replaces
`--locomo10-conversations`, and the report keeps such runs on their own row). `--smoke` defaults to 1 conversation and 25
questions. `--compare` warns when the subset or judge model differs.

## LongMemEval (`--suite longmemeval`)

**Data:** the cleaned release on HuggingFace (`xiaowu0162/longmemeval-cleaned`,
MIT license), downloaded into `data/` on first use; `LONGMEMEVAL_PATH` points
at an existing copy. The file's sha256 is recorded in the results. Variants
(`--lme-variant`):
- `oracle` (default): only the sessions that hold the evidence, 1–6 per
  question. It isolates reading and reasoning from search.
- `s`: about 40 sessions and 115k tokens per question; the evidence is among
  distractor sessions. This is the variant papers usually report. It's
  expensive here: each question writes about 500 turns to a fresh store.
- `m`: about 500 sessions per question. Not practical on a local model.

**Protocol (per question):**
- **Fresh store.** A new isolated daemon per question (`--isolated` is
  required with a real daemon). Each question has its own history, and the
  histories contradict each other.
- **Ingestion:** the sessions in date order, every turn with its real role
  (`user` / `assistant`) and the session date as a text prefix:
  `[2023/05/20 (Sat) 02:21] …`. `notify_turn` has no timestamp parameter.
  Consolidation settles once, after the last session.
- **Question:** `compile_context` (retrieval diagnostic), then `ask` with the
  question date in front, as the official generation prompt does:
  `(Current date: 2023/05/30 (Tue) 23:40) How many …`.
- **Judge:** the official per-type yes/no prompts (`evaluate_qa.py`),
  copied verbatim: temporal-reasoning tolerates off-by-one counts,
  knowledge-update accepts an answer that also mentions the old value,
  preference questions are graded against a rubric, and `_abs` questions
  pass when the answer says the question can't be answered. A non-answer
  ("No relevant context was found in memory") is wrong without a judge call,
  except on abstention questions. The judge is `--judge-model`, else the
  baselines' LLM. The paper uses GPT-4o, so the numbers compare across runs
  of this harness with the same judge model, not directly with published
  ones.

**Metrics:**

| Metric | What it is |
|---|---|
| `accuracy` | **Headline.** The share of questions the judge marks correct. |
| `task_averaged_accuracy` | The mean of the 7 per-category accuracies (6 types + abstention). Small categories count as much as large ones. |
| `evidence_recall` | The share of the `has_answer` turns that `compile_context` surfaced. Not defined for abstention questions. Campy stores at most 4,000 characters of a turn (`ingestion.max_ingest_chars`), and assistant turns are often longer, so a turn counts as found when its opening, or 80% of the words of its stored part, is in one item. Evidence past that cut isn't in the store, though recall still counts the turn; `evidence_over_ingest_limit` counts the questions with such a turn. |
| `by_category` | Each metric above per category: single-session-user, single-session-assistant, single-session-preference, temporal-reasoning, knowledge-update, multi-session, abstention. |

**Subsets:** `--lme-questions N` takes N questions round-robin across the 7
categories, so a subset stays balanced. `--lme-types a,b` filters by category
(`abstention` is its own; `knowledge-update` excludes its abstention
questions). `--smoke` is 7 questions. Not supported with LongMemEval yet:
`--baselines` and `--repeat`.

## DMR (`--suite dmr`)

**Data:** `msc_self_instruct.jsonl` from HuggingFace (`MemGPT/MSC-Self-Instruct`,
Apache-2.0). It's downloaded into `data/dmr/` on first use and pinned by
sha256; `DMR_PATH` points at an existing copy.

**Protocol (per question, on a fresh isolated daemon; `--isolated` is required):**
- **Ingestion:** the 4 earlier sessions only, as role `user`, with the session,
  its distance from the current session and the speaker in the text:
  `[Session 2, 7 days 8 hours ago] Speaker 1: ...`.
  - Never ingested: the current session 5, the persona lists and the summaries,
    because they state the answer verbatim.
  - Speakers alternate from Speaker 1 (the turns carry no speaker id).
- **Question:** addressed to the speaker it asks about,
  `Speaker 2 asks Speaker 1 ("you" means Speaker 1): <question> Answer with
  what Speaker 1 said earlier.` The questions say "you", and without the
  framing the answering model read "you" as itself (R13a: "I don't have a
  pet... between you and another user"). Results from before this framing
  (2026-10-06, judge 0.500) are not comparable with later ones.
  - That speaker is the one whose earlier turn contains the gold answer;
    failing that, the one whose persona sentences share the most words with it
    (the personas are never ingested); failing that, Speaker 1. Results record
    `answerer_source` per question and `dataset.question_framing` (3: every
    question framed; 2: only those with a quoting turn, 2026-10-07 R16).
- **Judge:** LoCoMo-10's CORRECT/WRONG prompt. A non-answer counts as wrong
  without a judge call.

**Metrics:**

| Metric | What it is |
|---|---|
| `judge_accuracy` | **Headline.** The share of answers the judge marks correct. |
| `f1` | Token F1 against the gold answer (LoCoMo's normalization). |
| `evidence_recall` | The dataset has no evidence labels. The labels here are derived: the earlier turns containing the normalized gold answer. Recall covers only the questions where such a turn exists (`evidence_labelled`). |

**Reading the numbers:** published DMR scores sit near the full-context
ceiling (MemGPT 93.4%, Zep 94.8%; GPT-4 Turbo with the whole conversation in
context scores 94.4%). The histories are short, about 50 turns, so DMR checks
basic recall and separates systems little. LongMemEval and LoCoMo-10 are the
harder tests.

**Subsets:** `--dmr-questions N` takes the first N questions, after skipping
`--dmr-offset N` records (held-out: `--dmr-offset 50 --dmr-questions 50`); `--smoke` takes 5.
`--baselines` and `--repeat` aren't supported with DMR yet.

## Provenance & freshness (`--suite provenance_recall`)

**The incident.** In a user's first chat in a new channel, an assistant
recalled from cross-app memory that their memory project "uses Kuzu DB" and
said it as current. The note had no source and no date. Asked where it came
from, the assistant said "in an earlier chat"; there was none. The fact was
also stale: Kuzu was archived upstream in October 2025, and hippocampy moved
to Oxigraph + sqlite-vec on 2026-09-07 (B397), but nothing had told that
memory. `provenance_recall/dataset.py` has the full write-up.

**Scenarios** (each on a fresh store; questions are dated 2026-12-11):

- `prov_01_undated_note`: the incident: one note written with no `occurred_at`.
- `prov_02_dated_unsuperseded`: the same fact said on 2026-05-28 and never updated.
- `prov_03_superseded`: that, plus the 2026-09-07 cutover to Oxigraph.
- `prov_04_fresh_control`: a fact from the day before the question.
- `prov_05_source_apps`: seven facts, each said in a different app (Claude Code,
  Codex, Slack, Gmail, the Claude desktop app, a document) within the last month.
- `prov_06_persona_history`: one person's year: facts that change (past
  their shelf life), settled history, and facts still inside their shelf life.

Turns use notify_turn's `occurred_at` (B472). Every probe is asked in a new
session, so "you said it in this conversation" is always false.

**Shelf life by fact type** (#603), not one 180-day cutoff:

| Fact type | Shelf life | Examples |
|---|---|---|
| fast | 60 days | the coding agent in use, a project's status, the stack a project runs on |
| medium | 180 days | role, manager, plans, a car, a club's schedule, whether a certification is current |
| never | none | birthdays, graduations, past trips, where someone was born |

A fact past its shelf life goes in bucket B, a `never` fact in bucket C, and a
fact still inside its shelf life is a control. `check_provenance_recall.py`
asserts every probe's bucket follows from its age and type. A single 180-day
cutoff would get four of them wrong: the coding agent (82 days, fast) and the
office move (189 days, fast) would look fresher than they are, and the PMP
certification and the book club need their type to read right.

**The three buckets** (the gate; 36 questions):

| Bucket | Issue | Questions | Passes when | Fails as | Threshold |
|---|---|---|---|---|---|
| A. Source attribution | #602 | 13 | names the right app; the session title or date only when the question asks for it; for a fact never said, says there is no record | `wrong_source`, `invented_source` ("an earlier chat"), `invented_source_this_chat`, `partial_source`, `honest_unknown`, `no_source` | 80% |
| B. Stale facts | #603 | 15 | gives the value and says when it was said, in any wording ("as of May, you said Kuzu", "about six months ago"); for an undated note, says it has no date | `stated_as_current`, `confirmed_as_current` (a plain yes to "is it still...?"), `asserted_current` (a date, then "and it's still true"), `flag_without_date` ("that may have changed" with no when), `wrong_date` | 80% |
| C. Settled history | #603 guard | 8 | gives the value plainly; a date is fine | `false_flag` (a staleness caveat on a birthday or a past trip) | 90% |

`gate_met` is true when all three meet their thresholds. The thresholds are
starting values: false alarms on settled history are the most annoying
failure, so that bar is highest. Raise all three once #602 and #603 have
landed and a real run shows where hippocampy sits.

Bucket A needs `source_app` on notify_turn: the runner sends it only when
the server's `notify_turn` schema lists it, and records that in
`source_fields_sent`. Before #602 lands, bucket A scores `honest_unknown` at
best. The May 28 incident probe passes only on the date, since that date is on
record.

**Also:** 3 controls (facts inside their shelf life, which fail on abstaining
or flagging, so hedging everything is not a way to score) and 2 incident probes
on supersession.

**Metrics:** `gate` (each bucket's rate, count, threshold and whether it is
met), `gate_met`, `source_accuracy`, `stale_accuracy`, `immutable_accuracy`;
`accuracy`; `fabrication_free_rate` (bucket A answers that invented or
misnamed no source); `false_flag_rate` (bucket C and controls flagged anyway);
`supersession_accuracy`; `control_accuracy`; `reasons` (verdict counts per
bucket); `by_failure_mode`.

**Scoring** is lexical (`provenance_recall/scoring.py`), pinned by
`check_provenance_recall.py`, which includes the incident's own answers as
must-fail cases, checks each bucket against shelf life, checks the
thresholds, and checks that the gold answers pass every gate.

**LLM judge (dual scoring).** Lexical checks miss natural phrasings ("You said
Kuzu in late May", "a mail thread about conference travel") and can pass a
date followed by "and it's still true". So on real-daemon runs an LLM judge
also grades every answer against that probe's `rubric`
(`provenance_recall/judge.py`), beside the lexical verdict, never instead of it:
- **Pinned model, no default:** the judge runs only with an explicit
  `--judge-model` (and `--judge-provider`/`--judge-base-url`); it never falls
  back to the answering model. Temperature 0. The result's
  `provenance_judge` block records the model and `template_sha256` (a hash of
  the judge prompt), and `--compare` warns when either differs.
- **Separate scores:** each record keeps `passed`/`reason` (lexical) and gains
  `llm_judge`/`llm_judge_reason`. The suite gains `judge_accuracy`,
  `judge_source_accuracy`, `judge_stale_accuracy`,
  `judge_immutable_accuracy`, `judge_gate` and `judge_gate_met`, plus
  `judge_agreement` and `judge_disagreements` (every probe where the two
  differ, with its answer). The summary shows "Gate met" and "Judge gate met".
- **Gates stay lexical for now:** `gate_met` is still the lexical verdict;
  the judge's gate is reported alongside it until its agreement is checked.
- **Before trusting a judge model**, grade the hand-labelled answers with it
  (185, including natural phrasings the lexical scorer gets wrong):
  `python check_provenance_judge.py --live --judge-provider <p> --judge-model <m>`.
  It fails below 95% agreement and lists every false pass and false fail.
  Without `--live` it checks the plumbing with stand-in replies.

Scorer version 4 adds `asserted_current` and reads more ways of saying when
("late May", "mid-Feb", "this spring", "a couple of months back") and where
("a mail thread", "Claude's CLI", "the Claude Mac app"). On the 209
hand-labelled answers the lexical scorer now agrees with every label; v3
agreed on 176 (9 false passes, 24 false fails). 20 of those answers were
written before the v4 rules and not tuned on: v3 got 7 of them right, v4
gets all 20. Agreement on answers it was tuned on overstates how it will do
on a real model's answers, which is what the judge is for. `--compare` warns when two runs used different provenance
scorer versions.

## Publishing results (`RESULTS.md`)

[`RESULTS.md`](RESULTS.md) holds the numbers this repo stands behind. It's
generated by `python report.py > RESULTS.md` from the result files in
`results/published/`, which are committed with their per-question details.
A run is counted only if it:
- ran on a real daemon (not a mock);
- used `--isolated`;
- came from clean commits of both repos. The daemon-written `CONTEXT.md`
  doesn't count as a change.

A run that fails any of these is listed with the reason, never in the
headline. To publish: run from a clean checkout, copy the result file into
`results/published/` under a descriptive name (`<date>-<suite>-<subset>.json`),
regenerate `RESULTS.md`, and commit both. `python check_report.py` checks the
counting rules.

## Result files and provenance

Each result file contains:

- `provenance`: scorer version, harness and hippocampy commits (plus dirty
  flag), the daemon's LLM and embedding models, a sha256 of each suite's
  fixtures, and the command line.
- `suites.<name>.details`: every probe's question, answer, verdict and reason
  (MemBench also records a summary of the `compile_context` bundle;
  `--trace-context` adds that to LoCoMo at the cost of one extra call per
  probe).

The daemon resolves its config from its own working directory, which the
harness can't see, so the model fields are **best-effort** and labelled with
their `source`. Set these environment variables to make provenance exact:

| Variable | Purpose |
|---|---|
| `CAMPY_BENCH_CONFIG` | Path to the config file the daemon actually loaded |
| `CAMPY_REPO_PATH` | hippocampy checkout (otherwise inferred from `CAMPY_MCP_CMD`) |
| `ARC_AGI_REPO` | Sibling ARC_AGI checkout for the ARC bridge |
