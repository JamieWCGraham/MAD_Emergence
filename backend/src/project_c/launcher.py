"""``project-c up``: start everything (Ollama, API, UI) and optionally run an experiment or suite.

One command replaces three terminals::

    project-c up                                   # services only, opens the UI
    project-c up --run configs/experiments/local_ring_synthetic.yaml
    project-c up --suite configs/suites/mad_replication_gsm8k.yaml

What it does, in order:

1. Ollama: if any config needs it (or none is given and the binary exists) and nothing answers on
   its port, start ``ollama serve`` with the tuned settings from the Makefile. A server that is
   already running is reused untouched. Missing models are reported with their ``ollama pull``
   command (or pulled with ``--pull``).
2. API (uvicorn) and the Next.js UI (``npm run dev``; ``npm install`` on first use), each only if
   its port is not already serving. Logs go to ``.cache/logs/``.
3. With ``--run`` the experiment is submitted through the API, so it is live in the UI; progress is
   shown here and the run page opens in the browser. With ``--suite`` the suite runs in this
   process and its runs appear in History.
4. Services stay up until Ctrl-C (or exit after the run with ``--exit-when-done``). Only processes
   started by this command are stopped; anything that was already running is left alone.

Nothing here provisions cloud resources.
"""

from __future__ import annotations

import argparse
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import webbrowser
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from project_c.paths import repo_root, results_dir
from project_c.schemas.config import ExperimentConfig

OLLAMA_URL = "http://127.0.0.1:11434"
DEFAULT_API_PORT = 8000
DEFAULT_WEB_PORT = 3000


# ---- small helpers -------------------------------------------------------------------------
def port_open(port: int, host: str = "127.0.0.1", timeout: float = 0.3) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def http_ok(url: str, timeout: float = 2.0) -> bool:
    try:
        return httpx.get(url, timeout=timeout).status_code < 500
    except httpx.HTTPError:
        return False


def wait_until(check, timeout: float, what: str, proc: subprocess.Popen | None = None) -> None:
    """Poll ``check()`` until true; fail early if the process we started has already exited."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if check():
            return
        if proc is not None and proc.poll() is not None:
            raise RuntimeError(f"{what} exited with code {proc.returncode} while starting")
        time.sleep(0.4)
    raise RuntimeError(f"{what} did not become ready within {timeout:.0f}s")


def ollama_models_needed(configs: list[ExperimentConfig]) -> list[str]:
    """Distinct model ids served by Ollama endpoints (default or named) across the configs."""
    needed: list[str] = []
    for cfg in configs:
        for spec in cfg.population.models:
            ep = cfg.inference.endpoints.get(spec.endpoint) if spec.endpoint else None
            provider = ep.provider if ep else cfg.inference.provider
            if provider == "ollama" and spec.id not in needed:
                needed.append(spec.id)
    return needed


def ollama_env(n_models: int) -> dict[str, str]:
    """Same settings as `make ollama` (2 models) / `make ollama-mmlu` (3 models)."""
    big = n_models >= 3
    return {
        "OLLAMA_NUM_PARALLEL": "2" if big else "4",
        "OLLAMA_CONTEXT_LENGTH": "8192",
        "OLLAMA_MAX_LOADED_MODELS": str(max(2, min(n_models, 4))),
        "OLLAMA_FLASH_ATTENTION": "1",
        "OLLAMA_KV_CACHE_TYPE": "q8_0",
    }


def installed_ollama_models() -> list[str]:
    r = httpx.get(f"{OLLAMA_URL}/api/tags", timeout=5)
    r.raise_for_status()
    return [m["name"] for m in r.json().get("models", [])]


def model_installed(model: str, installed: list[str]) -> bool:
    return model in installed or (":" not in model and f"{model}:latest" in installed)


@dataclass
class Services:
    """Processes this command started (and therefore stops)."""

    log_dir: Path
    procs: dict[str, subprocess.Popen] = field(default_factory=dict)

    def start(self, name: str, cmd: list[str], *, cwd: Path, env: dict[str, str] | None = None):
        self.log_dir.mkdir(parents=True, exist_ok=True)
        log = open(self.log_dir / f"{name}.log", "ab")  # noqa: SIM115 - closed at process exit
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env={**os.environ, **(env or {})},
            stdout=log,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            start_new_session=True,  # own process group: stop npm/uvicorn children together
        )
        self.procs[name] = proc
        return proc

    def stop_all(self) -> None:
        for proc in reversed(list(self.procs.values())):
            if proc.poll() is None:
                _signal_group(proc, signal.SIGTERM)
        deadline = time.monotonic() + 8
        for proc in self.procs.values():
            while proc.poll() is None and time.monotonic() < deadline:
                time.sleep(0.1)
            if proc.poll() is None:
                _signal_group(proc, signal.SIGKILL)
        self.procs.clear()


def _signal_group(proc: subprocess.Popen, sig: int) -> None:
    try:
        os.killpg(os.getpgid(proc.pid), sig)
    except (ProcessLookupError, PermissionError):
        pass


def say(msg: str = "") -> None:
    print(msg, flush=True)


# ---- individual services -------------------------------------------------------------------
def ensure_ollama(services: Services, models: list[str], *, required: bool, pull: bool) -> None:
    running = http_ok(f"{OLLAMA_URL}/api/version")
    if not running:
        binary = shutil.which("ollama")
        if binary is None:
            if required:
                raise RuntimeError(
                    "this config needs Ollama, which is not installed (brew install ollama)"
                )
            say("  ollama   not installed: skipping (the mock and vLLM providers still work)")
            return
        services.start("ollama", [binary, "serve"], cwd=repo_root(), env=ollama_env(len(models)))
        wait_until(
            lambda: http_ok(f"{OLLAMA_URL}/api/version"), 40, "ollama", services.procs["ollama"]
        )
        say(
            f"  ollama   started with tuned settings ({len(models) or 2} models resident, 8k context)"
        )
    else:
        say(
            "  ollama   already running: reused as is (if debates truncate, restart it via `make ollama`"
            " to get an 8k context window)"
        )
    if not models:
        return
    installed = installed_ollama_models()
    missing = [m for m in models if not model_installed(m, installed)]
    if missing and pull:
        for m in missing:
            say(f"  ollama   pulling {m} (this can take a while)...")
            subprocess.run(["ollama", "pull", m], check=True)
    elif missing:
        raise RuntimeError(
            "missing Ollama models: "
            + ", ".join(missing)
            + "\n  install them with: "
            + "; ".join(f"ollama pull {m}" for m in missing)
            + "\n  (or re-run with --pull)"
        )


def ensure_api(services: Services, port: int) -> str:
    base = f"http://127.0.0.1:{port}"
    if port_open(port):
        if not http_ok(f"{base}/health"):
            raise RuntimeError(f"port {port} is in use by something that is not the Project C API")
        say(
            f"  api      already running at {base} (reused; restart it if you changed the backend code)"
        )
        return base
    proc = services.start(
        "api",
        [
            sys.executable,
            "-m",
            "uvicorn",
            "project_c.api.main:app",
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ],
        cwd=repo_root() / "backend",
    )
    wait_until(lambda: http_ok(f"{base}/health"), 40, "the API", proc)
    say(f"  api      {base}   (docs: {base}/docs)")
    return base


def ensure_web(services: Services, port: int, api_base: str) -> str:
    base = f"http://localhost:{port}"
    if port_open(port):
        say(f"  ui       already running at {base} (reused)")
        return base
    frontend = repo_root() / "frontend"
    npm = shutil.which("npm")
    if npm is None:
        raise RuntimeError("npm not found: install Node.js, or use --no-web for the API only")
    if not (frontend / "node_modules").exists():
        say("  ui       first run: installing frontend dependencies (npm install)...")
        subprocess.run([npm, "install"], cwd=frontend, check=True)
    proc = services.start(
        "web",
        [npm, "run", "dev", "--", "--port", str(port)],
        cwd=frontend,
        env={"NEXT_PUBLIC_API_URL": api_base},
    )
    wait_until(lambda: http_ok(base + "/"), 120, "the UI", proc)
    say(f"  ui       {base}")
    return base


# ---- running an experiment through the API (so it is live in the UI) -------------------------
def submit_and_follow(
    api_base: str, config: ExperimentConfig, on_created: Callable[[str], None] | None = None
) -> tuple[str, str]:
    """POST the config, print progress until the run ends. Returns (run_id, final status)."""
    from project_c.storage.store import RunStore

    r = httpx.post(f"{api_base}/experiments", json=config.model_dump(mode="json"), timeout=60)
    if r.status_code >= 400:
        raise RuntimeError(f"the API rejected the config: {r.text}")
    run_id = r.json()["id"]
    if on_created:
        on_created(run_id)
    store = RunStore(results_dir())
    say(f"\nRun {run_id} started ({config.name}, condition {config.dynamics.condition})")
    offset, last = 0, ""
    while True:
        events, offset = store.read_events(run_id, offset)
        for ev in events:
            if ev["type"] == "call":
                done, total = ev["completed_calls"], ev["total_calls"]
                last = (
                    f"  calls {done}/{total} ({done / max(total, 1):.0%})  {ev['elapsed_s']:.0f}s"
                )
                print("\r" + last.ljust(60), end="", flush=True)
            elif ev["type"] == "warning":
                print(f"\n  warning: {ev['message']}", flush=True)
            elif ev["type"] == "error":
                print(f"\n  error: {ev['message']}", flush=True)
        row = httpx.get(f"{api_base}/experiments/{run_id}", timeout=30).json()
        if not row.get("active") and row["status"] not in ("created", "running"):
            if last:
                print()
            return run_id, row["status"]
        time.sleep(0.7)


def banner(api_base: str, web_base: str | None, results: Path) -> None:
    say("\nProject C is up")
    say(f"  results  {results}")
    if web_base:
        say(f"\n  Open {web_base}")
    say("  Ctrl-C stops everything this command started.\n")


# ---- entry point ---------------------------------------------------------------------------
def cmd_up(args: argparse.Namespace) -> int:
    from project_c.cli import load_config, print_summary
    from project_c.storage.store import RunStore

    if args.run and args.suite:
        raise SystemExit("use either --run or --suite, not both")
    configs: list[ExperimentConfig] = []
    config: ExperimentConfig | None = None
    if args.run:
        config = load_config(Path(args.run))
        configs = [config]
    elif args.suite:
        from project_c.experiments.suite import expand_suite

        _, variants = expand_suite(Path(args.suite))
        configs = [c for _, c in variants]
    models = ollama_models_needed(configs)

    services = Services(log_dir=repo_root() / ".cache" / "logs")
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    exit_code = 0
    try:
        say("Starting services...")
        if not args.no_ollama:
            ensure_ollama(services, models, required=bool(models), pull=args.pull)
        api_base = ensure_api(services, args.api_port)
        web_base = None if args.no_web else ensure_web(services, args.web_port, api_base)
        banner(api_base, web_base, results_dir())

        def open_page(path: str) -> None:
            if web_base and not args.no_open:
                webbrowser.open(web_base + path)

        if config is not None:
            run_id, status = submit_and_follow(
                api_base, config, on_created=lambda rid: open_page(f"/runs/{rid}")
            )
            print_summary(RunStore(results_dir()), run_id)
            say(f"\nRun page: {web_base}/runs/{run_id}" if web_base else "")
            exit_code = 0 if status == "completed" else 1
        elif args.suite:
            from project_c.cli import cmd_suite

            open_page("/history")
            say(f"Running suite {args.suite} (runs appear in History as they finish)\n")
            exit_code = cmd_suite(
                argparse.Namespace(
                    suite=args.suite, only=args.only, dry_run=False, results_dir=None
                )
            )
        else:
            open_page("/")

        if args.exit_when_done and (config is not None or args.suite):
            return exit_code
        if not services.procs:
            say("Everything was already running, so there is nothing for this command to stop.")
            return exit_code
        say("\nServices are running. Ctrl-C to stop.")
        while True:
            dead = [n for n, p in services.procs.items() if p.poll() is not None]
            if dead:
                raise RuntimeError(
                    f"{', '.join(dead)} stopped unexpectedly; see {services.log_dir}/"
                )
            time.sleep(1)
    except KeyboardInterrupt:
        say("\nStopping...")
        return exit_code
    except RuntimeError as e:
        say(f"\nerror: {e}")
        return 1
    finally:
        services.stop_all()


def add_up_parser(sub: Any) -> None:
    p = sub.add_parser(
        "up",
        help="start Ollama + API + UI in one command, optionally running an experiment or suite",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--run", metavar="CONFIG", help="experiment YAML to run (live in the UI)")
    p.add_argument("--suite", metavar="SUITE", help="suite YAML to run (see configs/suites/)")
    p.add_argument("--only", help="with --suite: comma-separated variant names")
    p.add_argument("--no-ollama", action="store_true", help="do not start or check Ollama")
    p.add_argument("--no-web", action="store_true", help="API only, no UI")
    p.add_argument("--no-open", action="store_true", help="do not open a browser tab")
    p.add_argument("--pull", action="store_true", help="download missing Ollama models")
    p.add_argument(
        "--exit-when-done", action="store_true", help="stop services after the run/suite"
    )
    p.add_argument("--api-port", type=int, default=DEFAULT_API_PORT)
    p.add_argument("--web-port", type=int, default=DEFAULT_WEB_PORT)
    p.set_defaults(func=cmd_up)
