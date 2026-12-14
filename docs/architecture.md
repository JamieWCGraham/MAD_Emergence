# Architecture and implementation plan

Project C is a **local-first** research instrument for multi-agent language-model dynamics. There is
no authentication, hosted database, or cloud service. The Python research engine is independent of
FastAPI and the frontend; every experiment can be run from the CLI.

## Components

```
                  ┌──────────────────────────── backend/src/project_c ───────────────────────────┐
 YAML / UI config │ schemas ─► experiments.setup (validate, prepare, manifest)                    │
        │         │                │                                                              │
        ▼         │                ▼                                                              │
  CLI / FastAPI ──┼──► experiments.runner ──► dynamics.synchronous ──► inference.<provider>      │
                  │        │  (resume, events)     │  prompts, parse, evaluate     mock|ollama|vllm│
                  │        ▼                       ▼                                              │
                  │     storage.store        agents / topology / benchmarks / evaluation / metrics│
                  │  SQLite + JSONL ─► storage.tables (Parquet) ─► storage.analytics (DuckDB)     │
                  └───────────────────────────────────────────────────────────────────────────────┘
        ▲
        │ REST + Server-Sent Events (localhost only)
  frontend/ (Next.js App Router, Tailwind, shadcn/ui, React Flow, Plotly.js, TanStack Query)
```

| Layer | Module | Responsibility |
|-------|--------|----------------|
| Config | `schemas/config.py` | Strict Pydantic experiment definition (unknown keys rejected). API keys are never persisted. |
| Inference | `inference/` | `InferenceProvider` ABC; `mock`, `ollama` and `vllm` (both OpenAI-compatible). Unsupported capabilities (e.g. logprobs on Ollama) are recorded on each response, never silently dropped. No retries and no model substitution. A Hugging Face Transformers provider for hidden states/logits/interventions is a future implementation of the same interface (Milestone 5). |
| Agents | `agents/` | `Agent` (own state/history), population builder, model registry (`configs/models.yaml`). |
| Topology | `topology/` | Adjacency generation and diagnostics. Convention: `A[i,j]=1` ⇔ agent *i* receives from agent *j*. |
| Dynamics | `dynamics/` | Versioned prompts; synchronous freeze → plan → generate → parse → commit rounds. |
| Evaluation | `evaluation/` | Deterministic answer extraction/normalisation; parse failures are explicit. |
| Metrics | `metrics/` | Pure functions (entropy, consensus, plurality vote, correction/corruption, …) + run aggregation. |
| Storage | `storage/` | SQLite index, append-only JSONL, derived Parquet, DuckDB analytics. |
| API | `api/` | FastAPI app, background run manager, SSE. |

## Storage model

Everything about a run lives in one self-contained directory, with relative paths only, so a
`results/` folder can be copied between a laptop and a RunPod volume and used unchanged
(`tests/test_analytics.py::test_results_directory_is_portable`).

```
results/
  index.sqlite                       run index, status, summary (metadata + checkpoint status)
  runs/<run_id>/
    config.json                      immutable configuration snapshot (written read-only)
    manifest.json                    reproducibility manifest: git commit, provider/model versions,
                                     prompt template version, benchmark revision, seeds,
                                     adjacency matrix, population, graph diagnostics, sessions
    questions.json                   benchmark items used (ground truth for analysis only)
    trajectories.jsonl               APPEND-ONLY source of truth: one record per (question, round)
                                     with exact prompts, raw outputs, parsed answers, tokens, timing
    events.jsonl                     progress events (replayed by the SSE endpoint)
    metrics.json                     computed metrics with definitions
    data/*.parquet                   DERIVED structured datasets (regenerable):
        turns, turn_text, question_rounds, round_metrics, edges
```

* **SQLite** – run index, status, summaries; resume/checkpoint status. Runs left `running` by a dead
  process are marked `interrupted` (resumable) at startup.
* **JSONL** – append-only raw inference records. A (question, round) record is written only after
  the whole round is committed, so it doubles as the resume checkpoint. A torn final line from a crash is dropped on resume.
* **Parquet** – structured datasets written when a run finishes (zstd). `turn_text.parquet` holds
  the heavy text (exact prompts, raw outputs) separately from the analysis-friendly `turns.parquet`.
* **DuckDB** – analytical SQL over all runs (`project-c query "…"`, `POST /analytics/query`). The API
  mode loads the small tables into memory and disables external file access so submitted SQL
  cannot read arbitrary files; the CLI's default *direct* mode queries Parquet in place (scales
  beyond memory and includes `turn_text`).
* Nothing is ever overwritten: run IDs are unique, `config.json` is read-only, resumption only appends.

## Synchronous dynamics

Each round: (1) freeze all committed agent states into immutable snapshots; (2) build **every**
prompt from those snapshots (own previous response + previous-round responses of in-neighbours);
(3) generate concurrently under a semaphore; (4) parse + evaluate; (5) commit all agents at once and
persist. Because all prompts are built before any call starts, a current-round response cannot reach
another agent's prompt, whatever the concurrency or completion order
(`tests/test_dynamics.py::test_no_current_round_response_leaks_into_synchronous_update`).
Prompt builders accept only question *text*; ground truth is structurally unreachable from prompts
(`test_ground_truth_never_reaches_inference_requests`).

## Frontend

A client-rendered research workbench: **Builder** (live network preview from `/experiments/validate`,
node inspector, estimated calls, save/load configs, custom questions), **Run page** with *Live*
(SSE progress, correctness-coloured network, agent inspector), *Trajectory explorer* (answer
trajectories, Plotly answer-transition heatmap, exact prompts) and *Analysis* (Plotly charts), and
**History**. Plotly.js is used for all scientific plots; React Flow only for the interaction graph.

## Implementation plan

| Milestone | Status | Scope |
|-----------|--------|-------|
| 1. Local vertical slice | **implemented** | mock + Ollama (+ vLLM-compatible) providers; four-agent synchronous debate; ring / fully-connected / custom topologies; custom + bundled synthetic questions; builder, live, trajectory, analysis, history UI; JSONL+SQLite+Parquet+DuckDB persistence; resume; CLI; tests |
| 2. Benchmarks | next | GSM8K adapter (`datasets`), independent-sampling / private-revision / budget-matched conditions, pairwise error correlation, bootstrap confidence intervals (Plotly error bands), export polish |
| 3. Collective dynamics | planned | ER / Watts–Strogatz / SBM graphs, larger heterogeneous populations, parameter sweeps (Plotly sweep plots), batching |
| 4. Cloud inference | planned | vLLM throughput/cost benchmarking, model-family batching, ≥4 families (see `runpod_vllm.md`) |
| 5. Interpretability | deferred | Hidden states, logits, interventions — only after behavioural results are validated |

Intentionally out of scope for Milestone 1: GSM8K, additional graph families, baselines other than debate, bootstrap CIs (none are reported rather than fabricated), mechanistic interpretability.
