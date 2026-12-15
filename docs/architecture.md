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
(3) generate concurrently through the `InferenceRouter` (per-endpoint concurrency limits, routing to
the endpoint serving each model, explicit retries; see `runpod_vllm.md`); (4) parse + evaluate; (5) commit all agents at once and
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
| 2. Benchmark experimentation | **implemented** (back end, CLI, API, UI) | GSM8K + MMLU-Pro adapters with deterministic sampling and question pinning; conditions `debate` / `independent` / `independent_matched` / `private_revision` with paired round 0 and call/token matching; question-level bootstrap CIs, paired differences, McNemar; pairwise error correlation, near-consensus; suites, `compare`, `freeze`, raw exports; vLLM trio (Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B) with manual RunPod guide |
| 3. Basic cloud inference | **partly brought forward** | vLLM provider, per-endpoint concurrency, structured outputs, Qwen2.5 / Llama-3.1 / Gemma-2 registry entries and the manual RunPod guide exist (see `runpod_vllm.md`). Remaining: throughput and cost measurement |
| 4. Expanded collective dynamics | planned | ER / Watts–Strogatz / SBM graphs, larger heterogeneous populations, spectral diagnostics, parameter sweeps (Plotly sweep plots). Question-level bootstrap intervals for benchmark metrics were pulled into Milestone 2 |
| 5. Scientific extensions | deferred | Empirical influence matrices, logit beliefs, hidden states, interventions — only after behavioural results are validated |

Intentionally out of scope so far: additional graph families, parameter sweeps, automated GPU provisioning, mechanistic interpretability.

## Milestone 2 additions

* `schemas/config.py`: `dynamics.condition`, `benchmark.question_ids`, `analysis` (bootstrap settings), `aggregation.near_consensus_thresholds`, `ModelSpec.system_role`. All new fields have defaults that reproduce Milestone 1 behaviour, so old configs and runs load unchanged (SQLite is migrated in place on open).
* `dynamics/`: `plan_round` is condition-aware. Controls reuse the same freeze / plan / concurrent-generate / commit loop; they differ only in which messages a prompt contains (`private_revision`: own previous response; `independent*`: none) and run on the effective empty graph (the configured adjacency stays in the manifest).
* `benchmarks/`: `gsm8k.py`, `mmlu_pro.py` share `hf.py` (pinned revision, cached parquet). `load_benchmark` pins `question_ids` when given.
* `metrics/uncertainty.py` (cluster bootstrap, paired difference, exact McNemar), `metrics/core.py` (+ error correlation), `metrics/summary.py` (per-round metrics with intervals, pooled vote, cumulative compute, headline).
* `experiments/compare.py` (aligned series, paired statistics, compute-matched points), `experiments/suite.py` (base config + dotted-path variants), `storage/export.py` (JSON / JSONL / CSV / Parquet / checksummed bundle).
* API: `GET /compare?ids=a,b&reference=a&format=json|csv`, `GET /conditions`, `/experiments/{id}/export?format=bundle`. CLI: `compare`, `export`, `freeze`, `suite`.
* Inference is unchanged apart from `system_role` handling: the vLLM provider, per-endpoint concurrency and structured output already existed and were reused.
* `launcher.py` (`project-c up`, `make up` / `make go`): starts Ollama (tuned settings), the API and the UI as child processes only when their ports are free, submits `--run` experiments through the API so they are live in the UI, runs `--suite` in-process, and stops only what it started.
