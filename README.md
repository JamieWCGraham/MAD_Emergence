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

**One command** starts Ollama (if needed), the API and the UI, and opens the browser:

```bash
make up                                                    # services only; Ctrl-C stops what it started
make go                                                    # ...and run a local Ollama debate live in the UI
make go CONFIG=configs/experiments/mock_ring_smoke.yaml    # no models needed
make go-suite SUITE=configs/suites/mock_conditions.yaml    # a whole suite; runs appear in History
# equivalent: cd backend && uv run project-c up [--run CONFIG | --suite SUITE] [--pull] [--exit-when-done]
```

Services that are already running are reused and never stopped by `up`; missing Ollama models are
reported with their `ollama pull` command (or downloaded with `--pull`). Logs: `.cache/logs/`.
Run `env | grep PROJECT_C`: if `PROJECT_C_RESULTS_DIR` is set, that is where results go (`up` prints it).

Individual pieces:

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

### UI for experiments and comparison

The builder has an **Experimental condition** selector and GSM8K. **History** filters by
condition / benchmark / status, shows the headline vote with its interval, and lets you tick runs
and open **Compare** (`/compare`): accuracy against round, cumulative calls and cumulative tokens
with bootstrap bands, a paired-difference plot, entropy, erroneous consensus, error correlation,
correction/corruption, and the compute-matched table; CSV download included. A run's *Analysis* tab
adds interval bands and a pairwise error-correlation heatmap, and *Trajectory explorer* opens with an
all-questions overview (corrections/corruptions per round and a question x round correctness
heatmap). Raw data: JSON / JSONL / CSV / Parquet / checksummed **Bundle** exports.

## Ollama and vLLM

Both providers use one interface (OpenAI-compatible API). In the builder pick **Provider → vLLM**, or
set `inference.provider: vllm` with a `base_url`, `api_key_env` and the served model id. The same
config can also add named `endpoints` so agents of different models are served by different servers,
turn on JSON-schema output (`structured_output`), and set `max_retries` and `context_length`.
Runs record engine version, checkpoint, quantization and every inference parameter in the manifest.
Setup, semantics and an example config: [docs/runpod_vllm.md](docs/runpod_vllm.md) and
`configs/experiments/vllm_hetero_example.yaml`. Check a server with
`uv run project-c doctor --provider vllm --base-url http://localhost:8000/v1 --model <id>`.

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

### Benchmark experiments (Milestone 2)

```bash
cd backend
uv run project-c suite ../configs/suites/mock_conditions.yaml            # offline: all conditions + comparison
uv run project-c suite ../configs/suites/mad_replication_gsm8k.yaml --dry-run   # call estimates, no inference
uv run project-c suite ../configs/suites/mad_replication_gsm8k.yaml      # debate vs controls on GSM8K (needs models)
uv run project-c compare <run_id> <run_id> ... --reference <run_id> --csv cmp.csv --json cmp.json
uv run project-c export <run_id> --out run.zip                           # checksummed raw bundle (config, JSONL, Parquet, CSV)
uv run project-c freeze <run_id> --out frozen.yaml                       # pin the exact questions for exact re-runs
```
(`make suite SUITE=... [ONLY=a,b]`, `make suite-dry`, `make suite-smoke`.)

A **suite** is a base config plus variants (dotted-path overrides) so that conditions differ in
exactly one thing. Conditions: `debate`, `independent` (one sample per agent),
`independent_matched` (call-matched independent sampling + voting), `private_revision` (own
previous answer only). Benchmarks: `synthetic`, `custom`, `gsm8k`, `mmlu_pro`. See
[docs/methodology.md](docs/methodology.md) for definitions, uncertainty and what the replication
suites do and do not claim.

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
`POST /experiments/{id}/cancel|resume` · `GET /compare?ids=a,b[&reference=a&format=csv]` · `GET /conditions` ·
`GET /analytics/tables` · `POST /analytics/query`. Export formats: `json`, `jsonl`, `csv`, `parquet`, `bundle`.
Live progress is server-sent events. Interactive docs: <http://127.0.0.1:8000/docs>.

## Repository layout

```
backend/src/project_c/   api, inference, agents, topology, dynamics, benchmarks,
                         evaluation, metrics, experiments, storage, schemas
backend/tests/           none require live inference (fake Ollama/vLLM servers on localhost)
frontend/                Next.js App Router, Tailwind, shadcn/ui, React Flow, Plotly.js, TanStack Query
configs/                 models.yaml, experiments/*.yaml
docs/  results/  notebooks/  scripts/
```

## Status

Milestones 1 (local vertical slice) and 2 (benchmark experimentation: GSM8K/MMLU-Pro, controls,
statistics, comparison, exports, vLLM trio) are implemented in the back end, CLI and API with
automated tests; see [docs/architecture.md](docs/architecture.md). Not yet implemented: other graph
families and sweeps, automated GPU provisioning, mechanistic interpretability. Everything has been
tested with the mock provider and fake Ollama/vLLM servers; **no real model has been run** in this
environment, and the replication suites reproduce published *designs*, not published numbers.
