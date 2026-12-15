# vLLM (and RunPod) setup

Ollama and vLLM sit behind one inference interface. Both are driven through their OpenAI-compatible
`/v1/chat/completions` API, so switching provider only changes the `inference` block of an
experiment config (or **Provider** in the builder). No cloud account is needed to try it: any
machine that can run `vllm serve` works, and the test suite uses fake servers.

## 1. Serve a model

```bash
vllm serve Qwen/Qwen3-4B --max-model-len 8192 --api-key "$VLLM_API_KEY"
```

* The model id in the experiment config must equal the served name (`/v1/models`).
* One vLLM server serves one model. For a heterogeneous population, run one server per model
  (other ports or pods) and declare each as an endpoint (section 3).
* Nothing in this repository provisions GPUs or pods. Deployment is manual (section 7); the
  framework only needs the URLs and keys of servers you started.

## 2. Single-endpoint config

```yaml
inference:
  provider: vllm
  base_url: http://localhost:8000/v1
  api_key_env: VLLM_API_KEY      # name of the env var; the key itself is never written to disk
  max_concurrency: 32            # in-flight requests per endpoint; vLLM batches them
  context_length: 8192           # declared; checked against the server's max_model_len
  max_retries: 2                 # identical request re-sent on timeout / 5xx / malformed body
  structured_output: true        # JSON-schema output (same request format on Ollama)
population:
  models:
    - {id: Qwen/Qwen3-4B, count: 8}
```

Check the endpoint first: `uv run project-c doctor --provider vllm --base-url http://localhost:8000/v1 --model Qwen/Qwen3-4B`.

Keys: `api_key_env` (or `PROJECT_C_API_KEY` for the default endpoint) is read at run time. A named
`api_key_env` that is unset fails the run instead of silently going unauthenticated.

## 3. Heterogeneous endpoints

```yaml
inference:
  provider: ollama                       # default endpoint
  base_url: http://localhost:11434/v1
  max_concurrency: 2
  endpoints:
    gpu_qwen:
      provider: vllm
      base_url: http://localhost:8001/v1
      api_key_env: QWEN_KEY
      max_concurrency: 32
      quantization: awq                  # declared (vLLM does not report it)
population:
  models:
    - {id: gemma3:4b, count: 2}                       # default endpoint (Ollama)
    - {id: Qwen/Qwen3-4B, count: 2, endpoint: gpu_qwen}
```

The global `PROJECT_C_API_KEY` is only ever sent to the default endpoint. See
`configs/experiments/vllm_hetero_example.yaml`.

## 4. Behaviour you should know about

| Topic | Behaviour |
|---|---|
| Rounds | Strictly synchronous. All agents' prompts are built from frozen previous-round state, their calls run concurrently, and the round commits only when all have finished. |
| Concurrency | `max_concurrency` limits in-flight requests **per endpoint**, so a fast vLLM server and a slow local Ollama model are throttled independently. |
| Sampling | `temperature`, `top_p`, `max_tokens` and a per-request `seed` are sent on both providers. `logprobs` (vLLM only) and `context_length` are recorded as unsupported on Ollama, on each turn. |
| Context length | Cannot be set per request. vLLM: fixed by `--max-model-len`; a declared value above it aborts the run before any inference. Ollama: set `OLLAMA_CONTEXT_LENGTH` (see `make ollama`). Turns where prompt + `max_tokens` exceeds the declared window raise a `context_budget` warning. |
| Structured output | `inference.structured_output: true` sends a `json_schema` response format (`{"reasoning", "answer"}`) and appends a format instruction to each system prompt. Answers are canonicalised as in free-text mode. A reply that violates the schema is a parse failure, not a fallback. Needs Ollama >= 0.5. |
| Failures | Timeouts, connection errors, 429/5xx and malformed bodies are retried up to `max_retries` times with exponential backoff (`retry_backoff_s`). The request is never altered. Every failed attempt is stored in the turn (`retry_log`), emitted as a `retry` warning event, and counted in the session's `inference_stats`. 4xx errors and parse failures are never retried. After the last attempt the turn is recorded as `error`; the run continues. |
| Fail fast | Before any inference the runner verifies that every endpoint serves its models (vLLM) and that declared context lengths are achievable. |

## 5. Reproducibility record

`manifest.json` stores, per endpoint (`endpoints`, plus `provider_info` for the default endpoint):
engine version, served checkpoint (`root`) and `max_model_len` (vLLM) or digest and quantization
level (Ollama), and the *declared* quantization, context length and concurrency. Each session
repeats this snapshot, and a resume warns if an engine version changed. `inference` holds the full
inference settings (secrets excluded), and every turn's `request_params` holds the exact
model, temperature, top_p, max_tokens, seed, context length and response format.

vLLM does not report weight quantization over its API, so `quantization` is declared by you. Pin
checkpoints with `--revision` when serving.

## 6. Running everything on a pod

```bash
git clone <repo> && cd MAD_Emergence && make setup
cd backend && uv run project-c run ../configs/experiments/<config>.yaml
rsync -av pod:MAD_Emergence/results/ results/    # runs are self-contained
```

## 7. Manual RunPod deployment (Qwen2.5-7B, Llama-3.1-8B, Gemma-2-9B)

This is the deployment behind `configs/suites/vllm_mmlu_pro_hetero.yaml` and the
`mad_replication_*` suites when run on vLLM. You do everything by hand in the RunPod console;
costs accrue while a pod runs, so **stop or terminate pods when idle**.

### 7.1 Size it

| Model (Hugging Face id) | Weights (bf16, approx.) | Gated | Notes |
|---|---|---|---|
| `Qwen/Qwen2.5-7B-Instruct` | ~15 GB | no | 32k native context; we cap at 8192 |
| `meta-llama/Llama-3.1-8B-Instruct` | ~16 GB | yes (accept the licence on Hugging Face) | 128k native context; cap at 8192 |
| `google/gemma-2-9b-it` | ~18.5 GB | yes (accept the licence) | fixed 8k context; **no system role** (handled by `system_role: merge_into_user`) |

Weights are only the floor: add the KV cache (grows with concurrent sequences x context) and CUDA
overhead. Two layouts work:

* **One pod per model** (simplest, most robust): a 24 GB GPU (e.g. RTX 4090 / L4 / A5000-class) fits
  each model at `--max-model-len 8192` with a modest KV cache; a 48 GB GPU leaves room for
  `max_concurrency: 32`. Three pods, three URLs.
* **One 80 GB GPU, three servers** (cheapest hardware-hours): the weights total ~50 GB, which leaves
  roughly 25 to 30 GB for three KV caches and overhead. Give each server a fraction of GPU memory with
  `--gpu-memory-utilization` (the fractions are of the *whole* GPU, so keep the sum below ~0.9; e.g.
  `0.27`, `0.28`, `0.33` for Qwen, Llama, Gemma), start them **one at a time** (a server profiles free memory at
  startup and misreads it while another is still loading), and lower `max_concurrency` if requests queue or
  the server reports KV-cache preemption. These numbers are starting points, not measured
  guarantees: check the server log for "GPU KV cache size" and adjust.

Check current GPU availability and prices in the console; they change.

### 7.2 Create the pod(s)

1. RunPod console -> Pods -> Deploy. Choose the GPU, then the template/image **`vllm/vllm-openai`**
   (pin a tag, e.g. the vLLM version you tested; the run manifest records the engine version).
2. Give the pod a **container disk / volume of at least 60 GB** for three models (about 20 GB each
   including caches) and, optionally, mount a network volume at `/workspace` so downloaded weights
   survive stopping the pod (set `HF_HOME=/workspace/hf`).
3. Expose HTTP port **8000** (more ports, e.g. 8001/8002, for the single-GPU layout) and TCP
   port 22 if you want SSH tunnels.
4. Environment variables: `HF_TOKEN=<your token>` (needed for Llama and Gemma) and, per model, the API
   key you will pass to `--api-key`. Never put keys in experiment configs; configs only name the
   environment variable (`api_key_env`).
5. Set the container start command (or run in a terminal once the pod is up) to the model's command.

### 7.3 Start the servers

One pod per model (port 8000 on each):

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct      --max-model-len 8192 --api-key "$QWEN_KEY"  --port 8000
vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 8192 --api-key "$LLAMA_KEY" --port 8000
vllm serve google/gemma-2-9b-it          --max-model-len 8192 --api-key "$GEMMA_KEY" --port 8000
```

One GPU, three servers (start each, wait until it logs that the application has started, then the next):

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct --max-model-len 8192 --gpu-memory-utilization 0.27 --api-key "$QWEN_KEY"  --port 8001 &
vllm serve meta-llama/Llama-3.1-8B-Instruct --max-model-len 8192 --gpu-memory-utilization 0.28 --api-key "$LLAMA_KEY" --port 8002 &
vllm serve google/gemma-2-9b-it --max-model-len 8192 --gpu-memory-utilization 0.33 --api-key "$GEMMA_KEY" --port 8003 &
```

Notes: `--max-model-len 8192` must match `context_length` in the config (a declared value above what
a server reports aborts the run before any inference). Use a recent vLLM release for Gemma-2; older releases needed
a special attention backend for its logit soft-capping, so watch the startup log for errors. Pin the
checkpoint with `--revision <commit>` for strict reproducibility. Structured outputs
(`structured_output: true`) use vLLM's guided JSON decoding, which is built in.

### 7.4 Connect from your machine

* **SSH tunnel** (RunPod "SSH over exposed TCP" connection string):
  `ssh -N -L 8001:localhost:8000 root@<pod-ip> -p <tcp-port> -i ~/.ssh/id_ed25519`
  (one tunnel per pod, local ports 8001, 8002, 8003), or
* **RunPod proxy URL** `https://<pod-id>-8000.proxy.runpod.net/v1`. Proxy URLs are reachable by
  anyone who has the URL, so always run the servers with `--api-key`. The proxy limits long-running
  requests (about 100 seconds per HTTP request at the time of writing), so prefer tunnels for
  long generations or keep `max_tokens` modest.

Then export the keys and verify each endpoint before spending GPU time on a suite:

```bash
export QWEN_KEY=... LLAMA_KEY=... GEMMA_KEY=...
cd backend
PROJECT_C_API_KEY="$QWEN_KEY"  uv run project-c doctor --provider vllm --base-url http://localhost:8001/v1 --model Qwen/Qwen2.5-7B-Instruct
PROJECT_C_API_KEY="$LLAMA_KEY" uv run project-c doctor --provider vllm --base-url http://localhost:8002/v1 --model meta-llama/Llama-3.1-8B-Instruct
PROJECT_C_API_KEY="$GEMMA_KEY" uv run project-c doctor --provider vllm --base-url http://localhost:8003/v1 --model google/gemma-2-9b-it
```

(`doctor` takes its key from `PROJECT_C_API_KEY`, so set it per command; experiments instead use each
endpoint's `api_key_env`.) A successful check lists the model and a test generation.

### 7.5 Run

```bash
make suite SUITE=configs/suites/vllm_mmlu_pro_hetero.yaml     # edit base_url / sample_size first
cd backend && uv run project-c suite ../configs/suites/vllm_mmlu_pro_hetero.yaml --dry-run   # call estimates only
```

Start with `--dry-run`, then a small `sample_size` (e.g. 20) to check throughput and parse
coverage before the full sample. Runs resume (`project-c resume <id>`) if a pod is preempted or a
tunnel drops. Results are written locally, so stopping the pod loses nothing.

### 7.6 Checklist and gotchas

* Each server's `--api-key` matches the env var named by that endpoint's `api_key_env`.
* `/v1/models` lists the exact id used in the config (use `--served-model-name` only if you also change the config).
* Gated models: 401/403 at startup means the token has not been granted access.
* Out-of-memory at startup: lower `--max-model-len` or `--gpu-memory-utilization` contention, or move a model to its own GPU.
* Many 429/5xx in the run log or slow rounds: lower `max_concurrency`; retries re-send the identical request, so the data stays valid but time grows.
* Stop pods when finished. Automated provisioning (starting/stopping pods from this tool) is intentionally not implemented.
