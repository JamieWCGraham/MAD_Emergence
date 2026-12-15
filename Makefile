.PHONY: up go go-suite setup doctor dev api web ollama ollama-mmlu test lint smoke-test run suite suite-dry suite-smoke

CONFIG ?= configs/experiments/mock_ring_smoke.yaml

## Install backend (uv) and frontend (npm) dependencies.
setup:
	cd backend && uv sync
	cd frontend && npm install

## Check Python, Node, Ollama, installed models and endpoint connectivity.
doctor:
	cd backend && uv run project-c doctor

## ONE COMMAND: start Ollama (if needed), the API and the UI, and open the browser. Ctrl-C stops them.
##   make up
## ONE COMMAND: the same, then run an experiment live in the UI (CONFIG) or a suite (SUITE):
##   make go                                              # local Ollama debate (qwen3:4b + gemma3:4b)
##   make go CONFIG=configs/experiments/mock_ring_smoke.yaml   # no models needed
##   make go-suite SUITE=configs/suites/mock_conditions.yaml
up:
	cd backend && uv run project-c up

go:
	cd backend && uv run project-c up --run ../$(or $(CONFIG),configs/experiments/local_ring_synthetic.yaml)

go-suite:
	cd backend && uv run project-c up --suite ../$(or $(SUITE),configs/suites/mock_conditions.yaml)

## Start the API (127.0.0.1:8000) and the frontend (http://localhost:3000).
dev:
	@trap 'kill 0' INT TERM EXIT; \
	(cd backend && uv run project-c serve --host 127.0.0.1 --port 8000) & \
	(cd frontend && npm run dev) & \
	wait

## Ollama tuned for experiments: 4 parallel requests, 8k context (needed for long reasoning + debate
## prompts), both models resident. Stop the background service first: `brew services stop ollama`.
ollama:
	OLLAMA_NUM_PARALLEL=4 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_MAX_LOADED_MODELS=2 \
	OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve

## Ollama for the MMLU-Pro configs (qwen2.5:7b + llama3.1:8b + gemma2:9b all resident, 8k context,
## 2 parallel requests per model). Stop the background service first: `brew services stop ollama`.
ollama-mmlu:
	OLLAMA_NUM_PARALLEL=2 OLLAMA_CONTEXT_LENGTH=8192 OLLAMA_MAX_LOADED_MODELS=3 \
	OLLAMA_FLASH_ATTENTION=1 OLLAMA_KV_CACHE_TYPE=q8_0 ollama serve

api:
	cd backend && uv run project-c serve

web:
	cd frontend && npm run dev

## Backend tests (no live inference) plus frontend type-check and lint.
test:
	cd backend && uv run pytest -q
	cd frontend && npx tsc --noEmit && npm run lint

lint:
	cd backend && uv run ruff check . && uv run ruff format --check .

## Deterministic mock experiment (runs twice and verifies identical trajectories).
smoke-test:
	cd backend && uv run project-c smoke

## Run any experiment config from the CLI: make run CONFIG=configs/experiments/local_ring_synthetic.yaml
run:
	cd backend && uv run project-c run ../$(CONFIG)

SUITE ?= configs/suites/mock_conditions.yaml

## Run a suite (a base config + controlled variants) and print the paired comparison:
## make suite SUITE=configs/suites/mad_replication_gsm8k.yaml [ONLY=debate,independent_matched]
suite:
	cd backend && uv run project-c suite ../$(SUITE) $(if $(ONLY),--only $(ONLY),)

## Validate a suite and print call estimates without any inference.
suite-dry:
	cd backend && uv run project-c suite ../$(SUITE) --dry-run

## Offline end-to-end check of all conditions, comparison and CIs (mock provider, no models).
suite-smoke:
	cd backend && uv run project-c suite ../configs/suites/mock_conditions.yaml --results-dir "$$(mktemp -d)"
