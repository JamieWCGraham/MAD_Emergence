"""Background execution of experiments inside the API process."""

from __future__ import annotations

import asyncio
import logging
from collections.abc import Callable

from project_c.experiments.runner import ExperimentRunner
from project_c.inference.base import InferenceProvider
from project_c.schemas.config import ExperimentConfig
from project_c.storage.store import RESUMABLE_STATUSES, RunStore

log = logging.getLogger("project_c.manager")

ProviderFactory = Callable[[ExperimentConfig], InferenceProvider | None]


class RunConflict(Exception):
    pass


class RunManager:
    def __init__(self, store: RunStore, provider_factory: ProviderFactory | None = None) -> None:
        self.store = store
        self.provider_factory = provider_factory
        self.tasks: dict[str, asyncio.Task[None]] = {}

    def is_active(self, run_id: str) -> bool:
        task = self.tasks.get(run_id)
        return task is not None and not task.done()

    def start(self, run_id: str, resume: bool = False) -> None:
        if self.is_active(run_id):
            raise RunConflict(f"run {run_id} is already running")
        run = self.store.get_run(run_id)
        if run is None:
            raise KeyError(run_id)
        if resume and run["status"] not in RESUMABLE_STATUSES:
            raise RunConflict(
                f"run {run_id} has status '{run['status']}' and cannot be resumed "
                f"(resumable: {', '.join(RESUMABLE_STATUSES)})"
            )
        if not resume and run["status"] != "created":
            raise RunConflict(f"run {run_id} was already started; use resume")
        self.store.set_status(run_id, "running")
        self.tasks[run_id] = asyncio.create_task(self._execute(run_id))

    async def _execute(self, run_id: str) -> None:
        try:
            config = self.store.read_config(run_id)
            provider = self.provider_factory(config) if self.provider_factory else None
            await ExperimentRunner(self.store, run_id, provider).run()
        except asyncio.CancelledError:
            pass  # status persisted by the runner
        except Exception:  # noqa: BLE001
            log.exception("run %s failed", run_id)

    async def cancel(self, run_id: str, timeout: float = 10.0) -> bool:
        task = self.tasks.get(run_id)
        if task is None or task.done():
            return False
        task.cancel()
        await asyncio.wait({task}, timeout=timeout)
        return True

    async def shutdown(self) -> None:
        """Gracefully stop all runs; they remain resumable ('interrupted')."""
        active = [t for t in self.tasks.values() if not t.done()]
        ids = [rid for rid, t in self.tasks.items() if not t.done()]
        for t in active:
            t.cancel()
        if active:
            await asyncio.wait(active, timeout=10)
        for rid in ids:
            self.store.set_status(rid, "interrupted")
