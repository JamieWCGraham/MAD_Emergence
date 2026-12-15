"""Download pinned Hugging Face dataset files into the git-ignored dataset cache."""

from __future__ import annotations

from pathlib import Path

import httpx

from project_c.paths import data_cache_dir


def cached_dataset_file(dataset: str, revision: str, rel_path: str, cache_name: str) -> Path:
    """Local path of ``rel_path`` at the exact commit ``revision`` of a Hugging Face dataset.

    Downloaded once (atomically, via a ``.part`` file) into ``<cache>/<cache_name>/<revision>/``.
    Pinning the commit makes the benchmark content, and therefore every sampled question,
    independent of later upstream edits.
    """
    path = data_cache_dir() / cache_name / revision / rel_path
    if path.exists():
        return path
    url = f"https://huggingface.co/datasets/{dataset}/resolve/{revision}/{rel_path}"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    try:
        with httpx.stream("GET", url, follow_redirects=True, timeout=120.0) as r:
            r.raise_for_status()
            with tmp.open("wb") as fh:
                for chunk in r.iter_bytes():
                    fh.write(chunk)
    except httpx.HTTPError as exc:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(
            f"could not download {dataset} ({url}): {exc}. Download it manually to {path}."
        ) from exc
    tmp.replace(path)
    return path
