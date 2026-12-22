# PrepCoach · card-free recruiter demo — ₹0/month

## Decision

Deploy the existing Streamlit UI and Python service together on Streamlit Community Cloud. Use the owner's Groq Free key in app secrets. Recruiters open the public streamlit.app URL without signing in or supplying a key. Use a public GitHub repository, the included HTTPS subdomain and free accounts without payment methods. [Streamlit signup](https://docs.streamlit.io/deploy/streamlit-community-cloud/get-started/quickstart) · [Groq billing](https://console.groq.com/docs/billing-faqs)

## What actually runs

```mermaid
flowchart LR
  Browser --> Streamlit
  Streamlit --> Service
  FastAPI --> Service
  Service --> Planner --> Retriever --> Interviewer
  Retriever --> Chroma
  Interviewer --> Chroma
  Interviewer --> Groq
  Service --> Evaluator --> Groq
  Evaluator --> History
  Service --> GapAnalysis --> Roadmap --> Chroma
  JobsJSONL --> GapAnalysis
  Service --> SQLite
```

| Path and entry point | Deployment significance |
|---|---|
| `app/ui/app.py` · `main`, `_start_interview`, `_submit_answer` | Streamlit sidebar selects role, difficulty, topic, rounds and mock mode. Dataset is fixed to demo. Callbacks invoke Python service functions directly. Browser session state holds the displayed interview. No separate frontend build, API URL or second web worker is needed. |
| `app/api/main.py` · `app` | Independent synchronous FastAPI surface for health, start, answer, load, latest and list. Keep it available for private use. Public API parity would require ownership checks on every route. The parameterized GET route precedes the literal latest route and can match “latest” as an ID. |
| `scripts/run_interview.py`, `app/main.py:run_pipeline` | CLI interview and standalone question generation respectively. The latter's executable example explicitly enables advanced retrieval. Neither starts the web UI. |
| `app/services/interview_service.py` · `begin_interview`, `answer_interview`, `_enrich_state` | Start saves state before and after creating the first question. Answer loads state, evaluates, saves, starts the next round if needed, then enriches against a job. These separately committed transitions can race or be interrupted. Even a completed-session submission can re-run enrichment. |
| `app/agents/graph.py`, `app/agents/planner.py` | Planner chooses the next round from state and skills. Retriever gets technical context. Interviewer generates one structured question. Wait returns control to the caller. Evaluator scores and appends a round. The service invokes node functions imperatively through `start_round` and `submit_answer`. `build_graph` separately defines a compiled LangGraph. |
| `app/generation/question_generator.py:generate_question_set`, `app/evaluation/evaluator.py:evaluate_answer` | Both validate model JSON with Pydantic and allow three parse attempts. Scoring weights are 40% correctness, 25% completeness, 15% clarity and 20% alignment. Graph fallbacks produce a deterministic question or heuristic evaluation. Successful HTTP or UI rendering alone cannot establish that AI worked. |
| `app/coaching/skill_gap.py`, `app/coaching/coach.py:build_learning_roadmap`, `app/data_access.py` | Job matching reads processed JSONL. Coaching builds rule-based tasks and retrieves technical resources for up to five gaps. Enrichment runs once history exists. Mock skips interview retrieval and Groq, but coach resource lookup can still initialize embeddings. Its exception handler can return an empty resource list. |
| `app/schemas/interview_state.py:InterviewState`, `app/memory/db.py:save_session` | Full serialized state, including questions, answers, scores and flags, goes to SQLite alongside rounds and skill snapshots. Structured history supplies context across turns. Streamlit currently lacks an owner-verified resume flow after browser state loss. |
| `scripts/ingest{,_dev,_demo}.py`, `app/ingestion/`, `app/rag/` | Offline loaders, chunking and vector writes. Scripts for filtering jobs, normalizing questions, building technical docs and preparing profiles belong to data preparation. `schemas/` holds data contracts, `docs/` design notes, `tests/` unit tests. Local venvs, raw data, backup index, temporary memory, developer scripts and existing interview records are outside the release payload. |

**Retrieval.** `scripts/ingest_demo.py` maps three committed JSONL files to `job_descriptions`, `interview_questions` and `technical_docs`. `ingest_target` drops blank content, adds type metadata, chunks and optionally resets before indexing. `recursive_chunk_text` defaults to 700 characters. The 150-character overlap setting influences separator selection, but the next span starts at the previous end. Changing this behavior would require a new index. `vectordb.create_collection` uses batches of 128 and persistent LangChain Community Chroma. Repeated ordinary ingestion can append duplicates. Rebuilding in place can leave a partially replaced index.

`embeddings._get_embedding_model` lazily caches normalized BGE vectors, batch size 64, selecting CUDA if available and CPU otherwise. `retriever.retrieve` supports dense search, lexical BM25 fusion, Groq multi-query expansion, metadata filters, reranking, parent retrieval and compression. Live graph and coach calls explicitly disable hybrid, multi-query and rerank. Graph retrieves top five out of twenty candidates from technical docs. Generation performs a second retrieval with its own query. Coaching requests three of five. `reranker._get_reranker` loads MiniLM lazily and scores query-document pairs only on paths that request it.

**Documentation differences.** The detailed README correctly describes imperative routing and dense-only interview retrieval. The Phase 0 architecture and README introduction overstate cross-collection retrieval in the live loop. Coaching is service-layer work after answered rounds, including intermediate rounds. The example environment's advanced flags affect standalone generation. A dataset selection changes job lookup but all profiles address the same configured vector directory. `LLM_MODEL_FALLBACK` is defined and never selected by `groq_llm._build_llm`. The tests README describes future tests although six test modules exist.

## Readiness and resource envelope

| Local measurement | Result and interpretation |
|---|---|
| Offline BGE query in a fresh Windows Python process | One trial with cached weights, HF offline and two OpenMP threads. Import through first 768-dimensional query took **93.37 s**. A second short query took **0.087 s**. This measures neither full Streamlit startup nor Groq latency. Working-set sampling failed, so RAM figures below are estimates. Prewarm before sending recruiters to the app. |
| Source JSONL rows (jobs / questions / tech docs) | Full 3,137 / 6,944 / 5. Demo 600 / 2,200 / 12. Dev 250 / 1,200 / 12. Demo inputs total 3,923,578 bytes. Row counts precede chunking. |
| Index inspection by read-only SQLite | Existing `vectorstore/` is 332,298,552 bytes, three collections of dimension 768 and 6,410 embedding rows in total. Backup directory is 352,110,388 bytes. Counts alone cannot establish source profile or model revision. Build a fresh release artifact. |
| Local storage | Inner Windows venv 1,916,159,648 bytes. Session DB 155,648 bytes. Cached model weight files 437,955,512 bytes (BGE) and 90,870,598 bytes (reranker). Image layers, OS libraries and peak RAM must be budgeted separately. |
| Python compatibility evidence | Inner venv records Python 3.10.11, ChromaDB 1.5.9, sentence-transformers 5.5.1, torch 2.12.1, transformers 5.9.0, langchain-community 0.4.2, langchain-groq 1.1.2, langchain-huggingface 1.2.2 and Pydantic 2.13.4. These are observed Windows installs, not proof of a compatible Linux ARM lock. Outer workspace venv is a different environment. |

## Platform choice and monthly cost

| Component | Selection and operating limit | Monthly bill |
|---|---|---:|
| UI, interview service, public URL and TLS | Streamlit Community Cloud. Published approximate 0.078–2 CPU cores, 690 MB–2.7 GB RAM, up to 50 GB disk. Apps sleep after 12 hours without traffic. Plan for one active inference and temporary local files. [Host limits](https://docs.streamlit.io/deploy/streamlit-community-cloud/manage-your-app) | ₹0 |
| Embeddings, hybrid search, reranking | Local CPU BGE, BM25 and MiniLM. Start with one thread, lazy loading and eight candidates reranked to three. The two weight files alone total about 504 MiB. Estimated process footprint 1.5–3 GiB requires an actual peak-memory test. | ₹0 |
| Corpus and session storage | Prebuild all three Chroma collections locally. Keep a verified public release artifact for recovery. Use local SQLite for short-lived private interview state and quota counters. No durable cross-restart history guarantee. | ₹0 |
| Source and artifact delivery | Public GitHub repository and release assets, local build and tests. No external registry, rented runner or custom domain needed. | ₹0 |
| Generation and scoring | Owner-managed Groq Free organization with no payment method. Reject excess calls. No visitor key required. | ₹0 |
| **Total** | **No subscription, card or promotional credit required.** | **₹0/month** |

Oracle requires a verification card. A new Hugging Face Docker Space requires a subscription. Render Free and Railway Free offer roughly 0.5 GB of RAM, too little for the measured weights plus Python and Chroma. Keep the fallback on Streamlit to preserve a single public link. [Oracle signup](https://www.oracle.com/cloud/free/) · [Spaces rules](https://huggingface.co/docs/hub/en/spaces-overview) · [Render resources](https://render.com/docs/compute-plans) · [Railway Free](https://docs.railway.com/pricing/free-plan)

## Grounding and session lifetime

Enable the existing hybrid and cross-encoder paths explicitly in the interview graph. Retrieve once and share the selected context with generation and evaluation. Keep multi-query available in standalone mode. Pin the corpus and model revisions. Keep the session database out of public release assets, scope reads and writes to a server-issued owner identity, and expire interview history after 24 hours or earlier if the host resets. Cache public corpus results only.

## Groq Free admission policy

Use the owner's server-side key in a dedicated **Free** organization. The configured Llama 3.3 70B model was withdrawn from free/developer use. Set LLM_MODEL to openai/gpt-oss-120b and verify JSON parsing and score consistency before launch. Groq publishes 10 requests/minute, 100/day, 8,000 tokens/minute and 200,000/day for this model on Free. Apply the lower of those values and the actual organization's limits. [Model retirement](https://console.groq.com/docs/deprecations) · [Groq limits](https://console.groq.com/docs/rate-limits)

- Offer three rounds per visitor and two starts per browser owner per hour. Allow up to eight live starts per day globally, one in-flight provider call, and give an immediate busy message when occupied. Browser limits discourage casual abuse. The global limit still holds when a visitor resets their browser.
- A normal three-round interview uses six calls, so eight completed interviews use about 48. At an **assumed** 1,500 input and 300 output tokens/call that is about 86,400 tokens/day. Parse retries and reasoning output can raise consumption. Suggested independent application ceilings are 8 requests/minute, 80/day, 6,000 tokens/minute and 160,000/day. Enforce them on starts, answers, repairs and expansion through the common provider wrapper.
- In a short SQLite transaction, reserve a request and a conservative bound on input plus capped output before each attempt. Trim retrieved text, cap answers at 2,000 characters, set a tested output-token limit, disable SDK automatic retries and allow at most one budgeted JSON repair. Reconcile actual usage including reasoning when available. Keep the reservation on an ambiguous timeout. Do not hold a write transaction during inference. Deduplicate double submissions by owner, session and round version.
- Respect provider reset headers and Retry-After. When a limit, missing ledger or provider error blocks live processing, preserve the round and offer a retry later or an explicitly labeled deterministic question/heuristic score. Allow existing mock mode without a key. A degraded result must be identifiable in history. Never switch to a paid API. Store counters in local SQLite across ordinary Streamlit reruns. On first deployment or ledger loss, initialize a new ledger with a timestamp and conservatively pause live calls for one full provider daily window; show the reopening time. Preserve that timestamp across reruns. A host reset can extend the pause. Provider-side Free limits remain independent of local state.

## Required changes after approval

All paths are relative to the inner Git root, agentic-interview-coach/. Its working tree contains important untracked UI, LLM, retrieval and test modules. Review a clean clone before release.

| Priority and files | Proposed modification and reason |
|---|---|
| Required · app/config.py, .env.example, .gitignore | Make VECTORSTORE_DIR configurable, set MEMORY_DB_PATH outside the repository, add demo limits and supported model ID. Ignore .env, .streamlit/secrets.toml, runtime files and private backups. Review staged files for credentials. |
| Required · requirements.txt and new requirements-linux-amd64.lock | Resolve a supported Python/CPU Torch combination for Linux x86-64. Verify native Chroma, tokenizers, SQLite, Pydantic and LangChain wrapper compatibility. Install a single CPU backend, omit CUDA and offline-only preparation tools from the deployed environment. Keep dependencies needed by hybrid search, reranking and the shared service. |
| Required · app/agents/graph.py, app/generation/question_generator.py, app/rag/retriever.py | Pass explicit hybrid and rerank settings into live retrieval, cap candidates, and accept pre-retrieved context in generation while preserving standalone generation behavior. Surface retrieval failure distinctly. |
| Required · app/rag/embeddings.py, app/rag/reranker.py, app/rag/bm25_retriever.py, app/rag/vectordb.py | Keep existing lazy model singletons. Serialize first load and retrieval work, cap CPU threads and rerank batch size, and reuse the active technical-doc BM25 index. Avoid loading all three collections into RAM or sharing mutable collection selection across concurrent calls. Cache by index revision. |
| Required · app/llm/groq_llm.py, app/evaluation/evaluator.py, app/generation/question_generator.py, new app/services/demo_limits.py | Put all provider calls through quota reservation, timeouts, token caps and retry accounting. Keep untrusted answers and retrieved text separate from rubric instructions and validate structured results. |
| Required · app/services/interview_service.py, app/memory/db.py, app/ui/app.py | Enforce round, input and owner limits in the service. Make repeated submissions idempotent. Add mode, quota and expiry messages, safe callback errors and private resume. Store answers only in the user's session, keep secrets and exception text out of the UI. |
| Private API · app/api/main.py | Leave this process unexposed for the demo. Before ever enabling public API access, remove client-selected DB paths, require owner checks on reads and writes, restrict list/latest and register literal latest before the session-ID route. |
| Required · scripts/ingest_demo.py and new scripts/verify_release.py | Reuse existing ingestion with a fresh output directory. Add manifest and read-only checks for model dimension, collection counts and expected fixture hits. Keep sensitive session files outside the index artifact. |
| Operations · app/ui/app.py, .streamlit/config.toml | Initialize the verified corpus before the first interview. Keep model handles process-wide and exclude secrets from logs. Use Community Cloud for process management and HTTPS. |
| Verification · new tests/test_public_demo.py | Cover hybrid and reranked grounding, idempotency, owner isolation, quota and retry races, expiry and both fallback paths. Preserve the existing six unit suites. |

## Deployment procedure after approval

Review untracked runtime files, test a clean Linux clone with the CPU lock and run the six existing unittest suites. Create a Groq Free key in the owner account. Keep the public app accessible without viewer authentication.

1. Build the demo Chroma artifact on a compatible Linux x86-64 system. Package only the closed, verified index and manifest. Publish them as a public GitHub Release asset after reviewing corpus redistribution rights. The measured index is under the 2 GiB per-asset limit. Download only from the pinned release, check its checksum and safely extract once per fresh filesystem into an app-writable directory. Load public model snapshots by pinned revision. [GitHub release limits](https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases)
2. Add a Community Cloud compatible CPU requirements entry point and a startup initializer called before service imports in app/ui/app.py. Set the temporary paths for Chroma and SQLite. Select the approved GitHub branch, app/ui/app.py and tested Python version in Community Cloud. Put the owner's key and model ID in Advanced settings → Secrets. Use the provided public streamlit.app URL. [Deployment](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy) · [Secrets](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/secrets-management)
3. Limit inference to one visitor at a time and one CPU thread. Measure RSS on first embedding, first rerank, first coaching lookup and a repeated session. If this exceeds the host envelope, first test sequential model loading with actual unloading between stages, then CPU int8 export of the same models with ranking-parity tests. Lower batch sizes before changing algorithms. Weights alone are about 504 MiB combined; Python, Torch, Chroma and activation memory can take the total beyond the published maximum.
## Free fallback if memory tests fail

If the original models still cannot fit, use the same Community Cloud deployment and precompute ranked results offline for the finite role/topic/difficulty and coaching queries **only where exact query coverage is verified**, keyed by query, corpus revision, model and settings. This retains real precomputed hybrid/reranked grounding on covered queries, but arbitrary new queries lose on-demand reranking. Display that limitation and test coverage before sharing. Keep real Groq evaluation available within quota.
## Publication and recovery

Explain session lifetime at start. The versioned corpus survives rebuilds in the release asset; personal sessions and local counters may disappear. Never upload the session DB to GitHub. Apply the missing-ledger policy above. Before sharing the link, complete three grounded rounds in a signed-out browser, inspect reranker results, verify coaching, exercise quota exhaustion and confirm session isolation. Reboot and verify the corpus restores from its checksum-pinned artifact. Roll back by redeploying the previous Git revision and matching index manifest.
