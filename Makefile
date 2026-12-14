.PHONY: setup doctor dev api web ollama test lint smoke-test run

CONFIG ?= configs/experiments/mock_ring_smoke.yaml

## Install backend (uv) and frontend (npm) dependencies.
setup:
	cd backend && uv sync
	cd frontend && npm install

## Check Python, Node, Ollama, installed models and endpoint connectivity.
doctor:
	cd backend && uv run project-c doctor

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
