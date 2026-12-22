"""Lightweight access helpers for normalized local datasets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable

from app.config import PROCESSED_DEMO_DIR, PROCESSED_DEV_DIR, PROCESSED_DIR
from app.schemas.data_models import JobDescription, RoleCode


def _iter_jsonl(path: Path) -> Iterable[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8", errors="ignore") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def load_jobs(dataset: str = "full") -> list[JobDescription]:
    if dataset == "light":
        base_dir = PROCESSED_DEV_DIR
    elif dataset == "demo":
        base_dir = PROCESSED_DEMO_DIR
    else:
        base_dir = PROCESSED_DIR
    jobs_path = base_dir / "jobs.jsonl"
    jobs: list[JobDescription] = []
    for record in _iter_jsonl(jobs_path):
        try:
            jobs.append(JobDescription.model_validate(record))
        except Exception:
            continue
    return jobs


def find_job_by_id(job_id: str, dataset: str = "full") -> JobDescription | None:
    for job in load_jobs(dataset=dataset):
        if job.id == job_id:
            return job
    return None


def find_matching_job(role: RoleCode, dataset: str = "full") -> JobDescription | None:
    for job in load_jobs(dataset=dataset):
        if job.role == role:
            return job
    return None
