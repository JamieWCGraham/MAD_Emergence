# RunPod + vLLM migration guide

The research engine talks to any OpenAI-compatible endpoint, so moving from local Ollama to a cloud
GPU only changes `inference` in the experiment config. Datasets are portable: a `results/`
directory contains no absolute paths (see `architecture.md`).

## Option A — vLLM on RunPod, engine and UI stay on your Mac (recommended)

1. Create a RunPod GPU pod (e.g. 1×A100/L40S) with a vLLM template, or the `vllm/vllm-openai` image.
   Expose port 8000 and set a start command, for example:
   ```bash
   vllm serve Qwen/Qwen3-4B --max-model-len 8192 --api-key "$VLLM_API_KEY"
   ```
   One vLLM server serves one model; run one server per model family (different ports/pods) for heterogeneous populations.
2. Reach it securely, e.g. an SSH tunnel to the pod, or RunPod's proxy URL:
   ```bash
   ssh -N -L 8000:localhost:8000 root@<pod-ip> -p <ssh-port>
   ```
3. Export the key locally (never stored in results): `export PROJECT_C_API_KEY=...`
4. Use a config such as:
   ```yaml
   inference:
     provider: vllm
     base_url: http://localhost:8000/v1
     max_concurrency: 32          # vLLM batches concurrent requests; raise this
   population:
     models:
       - id: Qwen/Qwen3-4B       # must equal the served model name
         count: 8
   ```
   Check the endpoint first: `curl localhost:8000/v1/models`, or the Builder's endpoint hint.

## Option B — run everything on the pod

```bash
git clone <repo> && cd project-c && make setup
cd backend && uv run project-c run ../configs/experiments/<config>.yaml
```
Copy the results back (`rsync -av pod:project-c/results/ results/`). Because runs are self-contained
and Parquet is derived data, `project-c query` and the UI work on the copied directory immediately;
`project-c export-parquet` regenerates the Parquet files from the JSONL if needed.

## Notes

* vLLM supports token log-probabilities (`inference.collect_logprobs: true`); Ollama does not, and records `logprobs` as unsupported.
* Model checkpoint revisions are recorded best-effort in `manifest.json` (`provider_info`). Pin revisions with `--revision` when serving.
* Heterogeneous populations across several vLLM servers need per-model endpoints, which is planned for Milestone 4 (today one config targets one `base_url`).
* Stop pods when idle; throughput/cost benchmarking is a Milestone 4 task.
