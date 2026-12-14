# MAD_Emergence · Project C

A research codebase dedicated to the study of emergent phenomena in LLM multi-agent debate.

**Question:** under what conditions do interactions between language models improve collective
reasoning, and when do they amplify errors and produce biased consensus?

Project C is a local, reproducible workbench: a Python research engine (CLI-first), a FastAPI
service, and a Next.js frontend for configuring experiments, watching dynamics live, and inspecting
every agent's trajectory and exact prompts. Everything runs on your machine; no cloud accounts, auth,
or paid APIs are required (a deterministic mock provider needs no models at all).

Docs: [architecture & plan](docs/architecture.md) · [methodological assumptions](docs/methodology.md) · [RunPod + vLLM](docs/runpod_vllm.md)

## Install (macOS)

```bash
brew install uv node ollama          # prerequisites
ollama serve                         # in its own terminal (or: brew services start ollama)
ollama pull qwen3:4b
ollama pull gemma3:4b

make setup                           # uv sync (backend) + npm install (frontend)
make doctor                          # checks Python, Node, Ollama, models, generation
```

## Run

```bash
make smoke-test      # deterministic mock experiment, no models needed (runs twice, compares)
make test            # backend tests (no live inference) + frontend type-check and lint
make dev             # API on http://127.0.0.1:8000 and UI on http://localhost:3000
```

Open <http://localhost:3000>. The builder defaults to the **mock** provider so it works immediately;
switch **Provider → Ollama** to use `qwen3:4b` and `gemma3:4b` (the model fields are free text with suggestions from
`configs/models.yaml` and from the models Ollama reports as installed).

To see live progress with the mock provider, slow it down: `PROJECT_C_MOCK_LATENCY_S=0.5 make dev`.

### First experiment (acceptance walk-through)

1. Builder → provider *Ollama*, two model families (e.g. `qwen3:4b` ×2 and `gemma3:4b` ×2), topology *Ring* or *Fully connected*.
2. Dataset → *Custom questions*, enter a problem (optionally ` => ground truth`), 2 debate rounds, **Run experiment**.
3. The run page shows live progress, the network coloured by correctness, and the agent inspector (peer responses received, revised response, exact prompt, correctness transition).
4. *Trajectory explorer* → answer trajectories and the answer-transition heatmap; *Analysis* → Plotly charts.
5. Export JSON / JSONL / CSV / Parquet from the run header; *Duplicate* reopens the config in the builder; *History* lists, resumes and exports runs.

## CLI (every experiment runs without the UI)

```bash
cd backend
uv run project-c run ../configs/experiments/mock_ring_smoke.yaml        # offline
uv run project-c run ../configs/experiments/local_ring_synthetic.yaml   # Ollama
uv run project-c run <config> --validate-only                           # resolved preview
uv run project-c list
uv run project-c resume <run_id>                                        # after cancel/crash
uv run project-c query "SELECT run_id, round, individual_accuracy, mean_consensus FROM round_metrics"
uv run project-c export-parquet [run_id ...]                            # regenerate Parquet
```
(or `make run CONFIG=configs/experiments/<file>.yaml`)

## Data layout and analysis

Each run is a self-contained directory under `results/runs/<run_id>/` (config snapshot, reproducibility
manifest with adjacency matrix and seeds, append-only `trajectories.jsonl` with raw prompts/responses,
derived Parquet datasets). `results/index.sqlite` indexes runs. DuckDB queries across all runs:

```sql
SELECT family, round, avg(correct::int) AS acc, count(*) AS n
FROM turns GROUP BY ALL ORDER BY ALL;
-- tables: runs, turns, question_rounds, round_metrics, edges (+ turn_text with the CLI)
```

## API (localhost only)

`GET /health` · `/models` · `/benchmarks` · `/topologies` · `POST /experiments/validate` ·
`POST /experiments` · `GET /experiments[/{id}[/metrics|/trajectories|/events|/export]]` ·
`POST /experiments/{id}/cancel|resume` · `GET /analytics/tables` · `POST /analytics/query`.
Live progress is server-sent events. Interactive docs: <http://127.0.0.1:8000/docs>.

## Repository layout

```
backend/src/project_c/   api, inference, agents, topology, dynamics, benchmarks,
                         evaluation, metrics, experiments, storage, schemas
backend/tests/           63 tests, none require live inference
frontend/                Next.js App Router, Tailwind, shadcn/ui, React Flow, Plotly.js, TanStack Query
configs/                 models.yaml, experiments/*.yaml
docs/  results/  notebooks/  scripts/
```

## Status

Milestone 1 (local vertical slice) is implemented; see [docs/architecture.md](docs/architecture.md)
for the plan. Not yet implemented: GSM8K, baselines other than debate, other graph families,
confidence intervals, mechanistic interpretability. This code has been tested with the mock
provider and a fake Ollama server; it has **not** been run against real Ollama models in this environment.
