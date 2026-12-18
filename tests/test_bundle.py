"""Checks that run without Databricks: the job recipe and the notebooks agree."""
import re
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = yaml.safe_load((ROOT / "databricks.yml").read_text())
JOB = BUNDLE["resources"]["jobs"]["nj_absenteeism_pipeline"]
TASKS = {t["task_key"]: t for t in JOB["tasks"]}
NOTEBOOKS = sorted((ROOT / "notebooks").glob("*.py"))


def test_every_task_points_to_a_real_notebook():
    for key, task in TASKS.items():
        path = ROOT / task["notebook_task"]["notebook_path"]
        assert path.exists(), f"{key} points to missing {path}"


def test_every_notebook_is_used_by_the_job():
    used = {Path(t["notebook_task"]["notebook_path"]).name for t in TASKS.values()}
    assert {nb.name for nb in NOTEBOOKS} == used


def test_dependencies_exist_and_have_no_loops():
    done = set()
    remaining = dict(TASKS)
    while remaining:
        ready = [k for k, t in remaining.items()
                 if all(d["task_key"] in done for d in t.get("depends_on", []))]
        assert ready, f"loop or missing dependency in {sorted(remaining)}"
        for k in ready:
            done.add(k)
            del remaining[k]


def test_quality_check_runs_before_publish_and_model():
    for key in ["publish_safe", "train_model"]:
        deps = [d["task_key"] for d in TASKS[key]["depends_on"]]
        assert deps == ["data_quality"]


def test_schedule_is_paused():
    assert JOB["schedule"]["pause_status"] == "PAUSED"


@pytest.mark.parametrize("nb", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_header(nb):
    assert nb.read_text().splitlines()[0] == "# Databricks notebook source"


@pytest.mark.parametrize("nb", NOTEBOOKS, ids=lambda p: p.name)
def test_pip_lines_are_pinned_and_unquoted(nb):
    for line in nb.read_text().splitlines():
        if "%pip install" in line:
            assert '"' not in line and "'" not in line, line
            for pkg in line.split("%pip install", 1)[1].split():
                assert re.fullmatch(r"[A-Za-z0-9_.\-\[\]]+==[0-9][\w.]*", pkg), pkg


@pytest.mark.parametrize("nb", NOTEBOOKS, ids=lambda p: p.name)
def test_notebook_is_valid_python(nb):
    compile(nb.read_text(), str(nb), "exec")


def test_no_secrets_or_hosts_in_repo():
    patterns = [r"dapi[0-9a-f]{20,}", r"cloud\.databricks\.com", r"BEGIN (RSA )?PRIVATE KEY"]
    files = [ROOT / "databricks.yml", *NOTEBOOKS]
    for f in files:
        text = f.read_text()
        for p in patterns:
            assert not re.search(p, text), f"{p} found in {f.name}"
