"""``project-c up``: configuration logic and a real end-to-end launch (API subprocess, mock run)."""

from __future__ import annotations

import socket
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from conftest import make_config
from project_c.cli import main as cli_main
from project_c.launcher import (
    model_installed,
    ollama_env,
    ollama_models_needed,
    port_open,
)
from project_c.schemas.config import (
    EndpointConfig,
    InferenceConfig,
    ModelSpec,
    PopulationConfig,
)
from project_c.storage import RunStore


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_models_needed_covers_default_and_named_ollama_endpoints_only():
    cfg = make_config(
        inference=InferenceConfig(
            provider="vllm",
            base_url="http://x/v1",
            endpoints={"local": EndpointConfig(provider="ollama", base_url="http://y/v1")},
        ),
        population=PopulationConfig(
            models=[
                ModelSpec(id="Qwen/Qwen2.5-7B-Instruct", count=1),  # vLLM default endpoint
                ModelSpec(id="qwen3:4b", count=1, endpoint="local"),  # Ollama endpoint
                ModelSpec(id="qwen3:4b", count=1, endpoint="local"),
            ]
        ),
    )
    assert ollama_models_needed([cfg]) == ["qwen3:4b"]
    assert ollama_models_needed([make_config()]) == []  # mock needs no Ollama


def test_ollama_settings_scale_with_the_number_of_models():
    assert ollama_env(2)["OLLAMA_MAX_LOADED_MODELS"] == "2"
    assert ollama_env(2)["OLLAMA_NUM_PARALLEL"] == "4"
    assert ollama_env(3)["OLLAMA_MAX_LOADED_MODELS"] == "3"
    assert ollama_env(3)["OLLAMA_NUM_PARALLEL"] == "2"
    assert ollama_env(0)["OLLAMA_CONTEXT_LENGTH"] == "8192"


def test_model_installed_matches_latest_tag():
    assert model_installed("qwen3:4b", ["qwen3:4b"])
    assert model_installed("llama3", ["llama3:latest"])
    assert not model_installed("qwen3:4b", ["qwen3:8b"])


def test_port_open_detects_listeners():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        assert port_open(s.getsockname()[1])
    assert not port_open(free_port())


def test_missing_ollama_model_fails_with_pull_instructions(tmp_path, monkeypatch, capsys):
    """Fake Ollama server that has no models: the launcher stops before starting anything else."""
    from fake_servers import FakeServer, serve

    cfg = make_config(
        inference=InferenceConfig(provider="ollama"),
        population=PopulationConfig(models=[ModelSpec(id="qwen3:4b", count=2)]),
    )
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json", exclude_none=True)))
    srv = FakeServer("o", kind="ollama", models=("gemma3:4b",))
    with serve(srv) as url:
        monkeypatch.setattr("project_c.launcher.OLLAMA_URL", url.removesuffix("/v1"))
        monkeypatch.setenv("PROJECT_C_RESULTS_DIR", str(tmp_path / "res"))
        code = cli_main(["up", "--run", str(path), "--no-web", "--api-port", str(free_port())])
    out = capsys.readouterr().out
    assert code == 1 and "ollama pull qwen3:4b" in out
    assert not (tmp_path / "res" / "runs").exists() or not list(
        (tmp_path / "res" / "runs").iterdir()
    )


def test_up_starts_the_api_runs_an_experiment_through_it_and_shuts_down(
    tmp_path, monkeypatch, capsys
):
    res = tmp_path / "res"
    monkeypatch.setenv("PROJECT_C_RESULTS_DIR", str(res))
    monkeypatch.setattr("project_c.launcher.repo_root", lambda: Path(__file__).resolve().parents[2])
    cfg = make_config(name="launcher_test")
    path = tmp_path / "c.yaml"
    path.write_text(yaml.safe_dump(cfg.model_dump(mode="json", exclude_none=True)))
    port = free_port()
    code = cli_main(
        ["up", "--run", str(path), "--no-ollama", "--no-web", "--no-open", "--exit-when-done",
         "--api-port", str(port)]
    )  # fmt: skip
    out = capsys.readouterr().out
    assert code == 0, out
    assert (
        f"http://127.0.0.1:{port}" in out and "calls " in out and "final collective accuracy" in out
    )
    runs = RunStore(res).list_runs()
    assert [r["name"] for r in runs] == ["launcher_test"] and runs[0]["status"] == "completed"
    # The API subprocess we started has been stopped again.
    assert not port_open(port)


def test_up_runs_a_suite_and_leaves_preexisting_services_alone(tmp_path, monkeypatch, capsys):
    """An API that is already serving is reused, and not stopped when `up` exits."""
    res = tmp_path / "res"
    monkeypatch.setenv("PROJECT_C_RESULTS_DIR", str(res))
    monkeypatch.setattr("project_c.launcher.repo_root", lambda: Path(__file__).resolve().parents[2])
    port = free_port()
    api = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "project_c.api.main:app", "--port", str(port)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    try:
        from project_c.launcher import http_ok, wait_until

        wait_until(lambda: http_ok(f"http://127.0.0.1:{port}/health"), 30, "api", api)
        suite = Path(__file__).resolve().parents[2] / "configs" / "suites" / "mock_conditions.yaml"
        code = cli_main(
            ["up", "--suite", str(suite), "--only", "debate_ring,independent", "--no-ollama",
             "--no-web", "--no-open", "--exit-when-done", "--api-port", str(port)]
        )  # fmt: skip
        out = capsys.readouterr().out
        assert code == 0, out
        assert "reused" in out and "Comparison (reference:" in out
        assert port_open(port)  # still running: we did not start it, so we did not stop it
        assert len(RunStore(res).list_runs()) == 2
    finally:
        api.terminate()
        api.wait(timeout=10)


@pytest.mark.parametrize("flags", [["--run", "a.yaml", "--suite", "b.yaml"]])
def test_run_and_suite_are_mutually_exclusive(flags):
    with pytest.raises(SystemExit):
        cli_main(["up", *flags, "--no-ollama", "--no-web"])
