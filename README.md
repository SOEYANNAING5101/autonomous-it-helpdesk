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
| **Expand** | an LLM adds technical synonyms to the user's query |
| **Search** | dense (pgvector/HNSW) and sparse (BM25) search run over the same corpus |
| **Fuse** | Reciprocal Rank Fusion merges the two rankings into one |
| **Widen** | neighbouring chunks are pulled in and ordered by document position |
| **Generate** | a grounded answer, plus an `is_answerable` flag |
| **Act** | answer the user, or escalate to a ticket behind human approval |

---

## How it works

**Hybrid retrieval.** Dense vector search (`text-embedding-3-small`, pgvector + HNSW) runs
alongside BM25 keyword search. The two rankings are merged with **Reciprocal Rank Fusion**,
so a chunk ranking well on *either* signal surfaces. The query is first expanded with
technical synonyms by an LLM to close the vocabulary gap between how users phrase problems
and how manuals phrase solutions.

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
only for language tasks: intent classification, query rewriting and expansion, answer
generation, and field extraction. Committing a ticket requires a human.

**Guard (online) vs. evaluation (offline).** The same judge idea is used twice, in
different places. At runtime, a cheap self-reported `is_answerable` flag gates every answer.
Offline, a separate LLM-as-judge call scores faithfulness in batch to produce a quality metric. Running
the full judge on every live answer would double cost and latency for no runtime benefit.

**Validation before action.** Ticket fields are typed and validated with Pydantic (enum
urgency, email/phone format). Missing required fields are **collected by asking the user**,
with each entry re-validated — never guessed, never left blank, never a dead end.

**Scope enforced at the router.** Out-of-scope requests return a **fixed string with no LLM
call**, so the refusal cannot be prompt-injected regardless of input.

**Observability.** Every turn is logged to `logs/turns.json` with its route, outcome,
latency, LLM call count, token usage and computed cost. A module-level accumulator
collects usage from each OpenAI call across all four modules, and the record is written
in a `finally` block so turns that abort early are still logged. `summarize_logs.py`
aggregates it into per-route latency and cost.

---

## Evaluation

I test the agent with 31 labelled questions. Each part is scored separately.

| What I measure | Score (3 runs) |
|---|---|
| Routing | 97% |
| Search recall | 96–99% |
| Grounded in the manual | 95–100% |
| Answers the question | 95–100% |

Search is scored on 14 questions and answers on 20.

### What I learned
- **Neighbouring chunks:** without them, recall fell from 100% to 82% on 5 questions, so I kept them.
- **Testing the judge:** I checked it against 6 answers I labelled myself, because a wrong judge gives wrong scores.
- **Ragas:** faithfulness matched my 6 labels, but answer relevancy scored some bad answers highly, so I kept my own check.

### Limits
- The test set is small and uses one manual, and scores move a little between runs.
- Vague questions such as "card not working" still need a clarifying question.

### Performance Measured with GPT-4o mini, before the move to GPT-6 Luna.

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
  can't be prompt-injected; it turns out that's also the cheapest path in the system.
- **`escalate` latency is misleading** — the timer wraps the whole turn, so it includes
  the human typing a name, contact and approval. Its *system* time is lower than
  `question`'s, since it does no retrieval. Splitting system time from wall-clock time
  is a known gap in the instrumentation.
- **Cost is dominated by retrieval**, which carries about 13 document chunks into the
  generation prompt. At ~$0.0002 per turn, a 1,000-turn day costs about $0.20.

**The two mismatches were informative, not defects:**

- *"How do I fix error 804?"* : the manual **cross-references** a separate Error Message
  Reference Guide rather than containing the fix, so the agent correctly reported it
  couldn't answer. A topic appearing in the corpus doesn't make a question answerable.
- *"card not working"* : a terse query retrieved related procedures but no troubleshooting
  content, so the guard escalated. This is a real limitation: vague queries should trigger a
  **clarifying question** before escalation.

Faithfulness measures groundedness, not completeness. Retrieval precision and
answer-relevance metrics would be the next additions.

---

## Project structure

```
it-helpdesk-agent/
├── graph.py              # the LangGraph agent: state, nodes, routing, interrupt
├── app.py                # CLI runner: slot-filling, review/edit, approval
├── pipeline/             # offline ingestion: parse → chunk → enrich → embed → load
├── retrieval/            # hybrid search: expansion, vector + BM25, RRF, neighbours
├── agent/                # grounded generation, query rewriting, ticket operations
├── eval/                 # LLM-as-judge faithfulness + answerability harness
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
python -m eval.rag_evaluator       # routing, search and answer score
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
- **Retrieval metrics** — context precision/recall alongside faithfulness
- **Chunking experiments** — 256 characters chunks split procedures: without neighbouring chunks, recall fell from 100% to 82% on 5 questions. 512 with a larger overlap is worth testing. 
- **Session ownership**: anyone with a session ID can open that conversation; production
  needs a check that the session belongs to the signed-in user
- **Guardrails** — tests for prompt injection, including instructions hidden in documents
- **API and deployment** — it currently runs only from the command line
- **Retention and deletion** — stored profiles need a TTL and a "forget me" path
- **More tests** — follow-up questions, ticket details and prompt injection are not tested yet
- **Follow-up questions** — the rewrite step sometimes adds details the user didn't say, and it has no test yet

---

## Stack

Python · LangGraph · OpenAI (GPT-6 Luna, text-embedding-3-small) · PostgreSQL + pgvector ·
rank-bm25 · Pydantic · LlamaParse · Ragas