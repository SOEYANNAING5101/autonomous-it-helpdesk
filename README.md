# IT Helpdesk Agent

An AI agent that completes a Tier-1 IT support workflow end to end: it answers staff IT
questions from a support manual, checks ticket status, and opens a structured support
ticket, with human approval for ticket escalation and when the answer is not inside the manual.

Built as a **LangGraph state machine** over hybrid retrieval (vector + BM25 + RRF) against
PostgreSQL/pgvector. The agent is deliberately **closed-book**: it answers only from the
organisation's own documents, never from the model's general knowledge.

> Status: working prototype. It runs against a live database and real LLM APIs, but it has
> not been deployed to production. See [What remained](#what-remained).

---

## The problem

Tier-1 IT support is mostly repetitive lookups against documentation, plus ticket
administration. A general chatbot can't do this safely: it will confidently answer from
training data that has nothing to do with your systems, and it can't be held accountable
to a source. This agent is scoped so that every answer traces back to a company document,
and every state-changing action passes a human.

---

## Architecture

```mermaid
flowchart TD
    U([user message]) --> RW[rewrite<br/><i>resolve follow-ups from memory</i>]
    RW --> TR{triage<br/><i>LLM router</i>}

    TR -->|question| RE[retrieve<br/><i>vector + BM25 + RRF<br/>+ neighbour expansion</i>]
    TR -->|status| CK[check_ticket<br/><i>PostgreSQL</i>]
    TR -->|escalate| DR[draft_ticket<br/><i>extract + recall profile</i>]
    TR -->|chitchat| CH[short scoped reply]
    TR -->|out_of_scope| OS[fixed refusal<br/><i>no LLM call</i>]

    RE --> GE[generate<br/><i>grounded answer</i>]
    GE --> GU{guard<br/><i>is_answerable?</i>}
    GU -->|yes| RS
    GU -->|no — escalate| DR

    DR --> HA[["⏸ HUMAN APPROVAL<br/>validate · edit · cancel"]]
    HA -->|approved| CR[create_ticket<br/><i>PostgreSQL</i>]
    HA -->|rejected| RS
    CR --> RS

    CK --> RS
    CH --> RS
    OS --> RS
    RS[respond<br/><i>reply + record turn</i>] --> E([END])

    style GU fill:#ffe6e6,stroke:#c00
    style HA fill:#fff4d6,stroke:#d90
    style E fill:#eee
```

## Two pipelines

The system has an **offline** half that builds the knowledge base and an **online** half
that answers questions. They're separate folders and run independently.

### 1. Ingestion — runs once, offline (`pipeline/`)

Turns a PDF manual into a searchable, enriched vector store.

| Step | How | Output |
|---|---|---|
| **Parse** | LlamaParse (agentic tier) | PDF → clean markdown |
| **Chunk** | header-aware + recursive splitter | chunks that respect section structure |
| **Enrich** | GPT-4o-mini | adds a summary, hypothetical questions and key entities to each chunk |
| **Embed & load** | `text-embedding-3-small` → pgvector | `documents` table with an HNSW index |

*Why enrich?* The embedded text includes the questions a user might ask, which closes the
vocabulary gap between how people phrase problems and how manuals phrase solutions. Only
the original content is shown to the model — the enrichment exists purely to improve recall.

### 2. Retrieval + agent — runs on every message (`retrieval/`, `agent/`, `graph.py`)

| Step | What happens |
|---|---|
| **Search** | dense (pgvector/HNSW) and sparse (BM25) search run over the same corpus |
| **Fuse** | Reciprocal Rank Fusion merges the two rankings into one |
| **Widen** | neighbouring chunks are pulled in and ordered by document position |
| **Generate** | a grounded answer, plus an `is_answerable` flag |
| **Act** | answer the user, or escalate to a ticket behind human approval |

---

## How it works

**Hybrid retrieval.** Dense vector search (`text-embedding-3-small`, pgvector + HNSW) runs
alongside BM25 keyword search. The two rankings are merged with **Reciprocal Rank Fusion**,
so a chunk ranking well on *either* signal surfaces.

**Neighbour expansion.** Fixed-size chunking splits multi-step procedures, so a hit can
begin at "step 4". After fusion, the adjacent chunks of each hit are pulled in and ordered
by document position, so procedures reach the model whole.

**Groundedness guard.** Generation is constrained to the retrieved context and returns a
structured response including an `is_answerable` flag. If the retrieved documents don't
support an answer, the agent does **not** answer — it routes to escalation.

**Human-in-the-loop.** The graph *pauses* (LangGraph interrupt) before any ticket is
written. The reviewer sees the drafted ticket, can **edit any field**, and must approve.
Rejection clears the pause and the agent continues normally. No state-changing action
happens without a person.

**Memory.** Both kinds of memory live in PostgreSQL, so the app process keeps no
conversation state of its own. A `PostgresSaver` checkpointer saves each conversation
under its `thread_id` (with a sliding-window reducer), so a chat resumes after a restart.
A ticket awaiting approval survives a crash too: reopening the session brings the review
back. A separate `PostgresStore` keeps the user's profile (username, contact number) across conversations, so the
agent stops re-asking for name and contact.

---

## Engineering decisions

**Deterministic code vs. the model.** Retrieval, RRF scoring, routing logic and every
database query are plain code, correctness there must be guaranteed. The model is used
only for language tasks: intent classification, query rewriting, answer
generation, and field extraction. Committing a ticket requires a human.

**Guard (online) vs. evaluation (offline).** The same judge idea is used twice, in
different places. At runtime, a cheap self-reported `is_answerable` flag gates every answer.
Offline, a separate LLM-as-judge call scores faithfulness in batch to produce a quality metric. Running
the full judge on every live answer would double cost and latency for no runtime benefit.

**Validation before action.** Ticket fields are typed and validated with Pydantic (enum
urgency, email/phone format). Missing required fields are **collected by asking the user**,
with each entry re-validated — never guessed, never left blank, never a dead end.

**Scope enforced at the router.** Out-of-scope requests return a **fixed string with no LLM
call**, so an injection can't change the refusal text. The router is still a model, so it can pick the wrong route.

**Observability.** Every turn is logged to `logs/turns.json` with its route, outcome,
latency, LLM call count, token usage and computed cost. A module-level accumulator
collects usage from each OpenAI call across all four modules, and the record is written
in a `finally` block so turns that abort early are still logged. `summarize_logs.py`
aggregates it into per-route latency and cost.

---

## Evaluation

I test the agent with 43 labelled questions. One command runs everything and saves the
scores to `eval/results.json`:

| Test | Questions | Run it alone |
|---|---|---|
| Routing | 43 | `python -m eval.routing` |
| Search | 23 | `python -m eval.search` |
| Answers | 30 | `python -m eval.answers` |
| **All of them** | | `python -m eval.run` |
| Prompt injection (run separately) | 4 | `python -m eval.attacks` |

| Score | Before | After |
|---|---|---|
| Routing | 98% | **100%** |
| Search recall | 85% | **98%** |
| Search precision | 15% | 13% |
| Grounded in the manual | 93% | **97%** |
| Answers the question | 93% | 93% |
| `is_answerable` is correct | 83% | **97%** |
| Ragas faithfulness | 98% | 94% |

### What I changed
- **Removed query expansion.** An LLM added keywords to every search, but recall moved between
  85% and 91% from run to run. Without it, recall was 94% in both runs, with one less LLM call.
- **Raised `top_k` from 5 to 8.** Recall went from 94% to 98%. Precision fell a little, but the
  answers did not get worse.
- **Made the router choose by the action.** HR questions are now out of scope, while "lock a
  wallet while the user is on leave" is still an IT question.

### What I learned
- **Neighbouring chunks:** without them, recall fell from 100% to 82% on 5 questions, so I kept them.
- **Testing the judge:** I check it against 6 answers I labelled myself, because a wrong judge gives wrong scores.
- **Ragas:** faithfulness stays close to my own judge. Answer relevancy scored some bad answers
  highly, because it rewards staying on topic, so I only record it.

### Limits
- The test set is small, uses one manual, and was also used to tune the agent, so new
  questions may score lower. One question is about 3% of the answer scores.
- One step of "Setting policy priorities" can't be found, because identical chunks are stored only once.
- Vague questions such as "card not working" still need a clarifying question.

### Performance
Measured with GPT-4o mini, before the move to GPT-6 Luna and before query expansion was removed.
Graph steps and LLM calls are also traced in LangSmith.

Instrumented per turn (`monitoring.py` → `logs/turns.json`, aggregated by
`summarize_logs.py`). Measured over a 19-turn session covering all five routes:

| Metric | Value |
|---|---|
| Median latency | ~6.6 s (wall-clock) |
| LLM calls per turn | ~4 |
| Tokens per turn | ~1,400 |
| Cost per turn | ~$0.0002 |
| Session cost (19 turns) | ~$0.005 |

| Route | Turns | Median latency | Cost per turn |
|---|---|---|---|
| `question` | 10 | ~7.9 s | $0.00034 |
| `escalate` | 2 | ~9.2 s | $0.00018 |
| `status` | 3 | ~3.9 s | $0.00015 |
| `chitchat` | 2 | ~3.8 s | $0.00013 |
| `out_of_scope` | 2 | ~2.3 s | $0.00010 |

**Reading the numbers:**

- **Latency is call count, not model speed.** Every turn runs rewrite → triage; the
  question path adds expand → embed → generate. Four sequential round-trips at
  ~1.5 s each explains the ~6.6 s median. Merging rewrite and triage into a single
  call is the obvious optimisation.
- **`out_of_scope` is the cheapest and fastest route** — the refusal is a fixed string
  with no generation, so only rewrite and triage run. It was made deterministic so it
  can't have its text changed by an injection; it turns out that's also the cheapest path in the system.
- **`escalate` latency is misleading** — the timer wraps the whole turn, so it includes
  the human typing a name, contact and approval. Its *system* time is lower than
  `question`'s, since it does no retrieval. Splitting system time from wall-clock time
  is a known gap in the instrumentation.
- **Cost is dominated by retrieval**, which carries about 13 document chunks into the
  generation prompt. At ~$0.0002 per turn, a 1,000-turn day costs about $0.20.

---

## Project structure

```
it-helpdesk-agent/
├── graph.py              # the LangGraph agent: state, nodes, routing, interrupt
├── app.py                # CLI runner: slot-filling, review/edit, approval
├── pipeline/             # offline ingestion: parse → chunk → enrich → embed → load
├── retrieval/            # hybrid search: vector + BM25, RRF, neighbours
├── agent/                # grounded generation, query rewriting, ticket operations
├── config.py             # model name and settings, in one place
├── eval/                 # routing, search and answer tests, run together or alone
└── ingestion/            # runtime DB connection and BM25 index loading
```

---

## Setup

**Requires:** Python 3.11+, a PostgreSQL database with the `pgvector` extension
(this was built on [Neon](https://neon.tech)), an OpenAI API key, and a LlamaCloud key
for PDF parsing.

```bash
pip install -r requirements.txt
cp .env.example .env        # then fill in your keys
```

Create the tables:

```sql
CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE documents (
    id            SERIAL PRIMARY KEY,
    content       TEXT,
    metadata      JSONB,
    content_hash  TEXT UNIQUE,
    embedding     VECTOR(1536)
);
CREATE INDEX ON documents USING hnsw (embedding vector_cosine_ops);
CREATE SEQUENCE IF NOT EXISTS ticket_number_seq START 1001;

CREATE TABLE support_tickets (
    ticket_id     UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    ticket_number VARCHAR(20) UNIQUE DEFAULT ('INC' || nextval('ticket_number_seq')),
    username      VARCHAR(255),
    contact_no    VARCHAR(50),
    urgency       VARCHAR(50),
    status        VARCHAR(50) DEFAULT 'active',
    case_history  TEXT,
    created_at    TIMESTAMP DEFAULT NOW()
);
```

Build the knowledge base (place your own PDF in `data/raw_pdfs/` first):

```bash
python pipeline/parse_pdf.py     # parse PDF → markdown
python pipeline/chunker.py         # markdown → chunks
python -m pipeline.enricher        # add summaries, questions, entities
python pipeline/cloud_ingest.py    # embed → load into pgvector
```

Run:

```bash
python app.py                      # the agent
python -m eval.run      # routing, search and answer score
```

---

## What remained

Honest list of what would be needed for production:

- **Document-level permissions** — retrieval currently returns any chunk to any user;
  production needs an ACL filter so users only see documents they're cleared for
- **Authentication** — user identity is a constant; the Store is already namespaced by
  user, so this means reading the id from the auth token instead
- **Clarifying questions** for vague queries instead of escalating straight to a ticket
- **Alerting** on top of the existing logging — thresholds on latency, cost and error rate
- **Chunking experiments** — 256 characters chunks split procedures: without neighbouring chunks, recall fell from 100% to 82% on 5 questions. 512 with a larger overlap is worth testing. 
- **Session ownership**: anyone with a session ID can open that conversation; production
  needs a check that the session belongs to the signed-in user
- **False facts in documents** — injection tests cover hidden instructions, but a wrong
  fact in a manual would be repeated, so new documents need a review before loading
- **API and deployment** — it currently runs only from the command line
- **Retention and deletion** — stored profiles need a TTL and a "forget me" path
- **More tests** — follow-up questions and ticket details have no tests yet. The rewrite step sometimes adds details the user didn't say

---

## Stack

Python · LangGraph · OpenAI (GPT-6 Luna, text-embedding-3-small) · PostgreSQL + pgvector ·
rank-bm25 · Pydantic · LlamaParse · Ragas