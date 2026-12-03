"""Offline reducer contracts: blockers, weighted rates, missing values and audit identity."""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/week7_summarize.py"
SPEC = importlib.util.spec_from_file_location("week7_summarize", SCRIPT)
reducer = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(reducer)


def row(**updates):
    return {
        "task_id": "T01",
        "app": "编辑器",
        "difficulty": "easy",
        "width": 1920,
        "height": 1080,
        "status": "success",
        "elapsed_seconds": 1.0,
        "attempted_actions": 2,
        "action_errors": 0,
        "error_category": None,
        **updates,
    }


def write_runs(tmp_path, rows):
    path = tmp_path / "raw.jsonl"
    path.write_text(
        "".join(json.dumps(item, ensure_ascii=False) + "\n" for item in rows), encoding="utf-8"
    )
    return path


def test_blockers_are_in_denominator_and_error_rate_is_action_weighted(tmp_path):
    raw = write_runs(
        tmp_path,
        [
            row(audit_reference="retained only in raw"),
            row(
                task_id="T02",
                app="浏览器",
                difficulty="hard",
                status="failure",
                elapsed_seconds=5,
                action_errors=1,
                error_category="target",
            ),
            row(
                task_id="T03",
                app="浏览器",
                difficulty="hard",
                width=1280,
                height=720,
                status="blocked",
                elapsed_seconds=6,
                attempted_actions=0,
                error_category="precondition",
            ),
        ],
    )
    result = reducer.summarize(raw, tmp_path / "out")
    overall = result["global"]
    assert [
        overall[key] for key in ("attempted_runs", "success_runs", "failure_runs", "blocked_runs")
    ] == [3, 1, 1, 1]
    assert overall["success_rate"] == pytest.approx(1 / 3)
    assert overall["mean_elapsed_seconds"] == 4
    assert overall["success_time_count"] == overall["mean_success_elapsed_seconds"] == 1
    assert overall["attempted_actions"] == 4 and overall["action_errors"] == 1
    assert overall["action_error_rate"] == 0.25
    browser = next(item for item in result["grouped_metrics"] if item.get("app") == "浏览器")
    assert browser["attempted_runs"] == 2 and browser["action_error_rate"] == 0.5
    blocked = next(item for item in result["grouped_metrics"] if item.get("width") == 1280)
    assert blocked["action_error_rate"] is None and blocked["mean_success_elapsed_seconds"] is None
    assert result["raw_input"]["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert raw.read_text("utf-8").count("audit_reference") == 1
    with (tmp_path / "out/runs.csv").open(encoding="utf-8", newline="") as handle:
        exported = list(csv.DictReader(handle))
    assert len(exported) == 3 and exported[-1]["status"] == "blocked"
    assert exported[0]["app"] == "编辑器" and "audit_reference" not in exported[0]
    with (tmp_path / "out/grouped_metrics.csv").open(encoding="utf-8", newline="") as handle:
        groups = list(csv.DictReader(handle))
    assert groups[0]["grouping"] == "global" and groups[0]["blocked_runs"] == "1"
    assert (
        next(item for item in groups if item["group_value"] == "1280x720")["action_error_rate"]
        == ""
    )
    assert not (tmp_path / "out/runs.csv").read_bytes().startswith(b"\xef\xbb\xbf")


def test_no_actions_and_no_successes_are_missing_not_zero_rates(tmp_path):
    result = reducer.summarize(
        write_runs(
            tmp_path, [row(status="blocked", attempted_actions=0, error_category="unavailable")]
        ),
        tmp_path / "out",
    )
    assert result["global"]["action_error_rate"] is None
    assert result["global"]["success_time_count"] == 0
    assert result["global"]["mean_success_elapsed_seconds"] is None
    assert result["global"]["success_rate"] == 0


def test_empty_input_has_no_invented_measurement(tmp_path):
    result = reducer.summarize(write_runs(tmp_path, []), tmp_path / "out")
    assert result["global"]["attempted_runs"] == 0
    assert result["grouped_metrics"] == []
    for field in (
        "success_rate",
        "mean_elapsed_seconds",
        "mean_success_elapsed_seconds",
        "action_error_rate",
    ):
        assert result["global"][field] is None


@pytest.mark.parametrize(
    "update",
    [
        {"attempted_actions": -1},
        {"attempted_actions": True},
        {"action_errors": 3},
        {"action_errors": 1.0},
        {"elapsed_seconds": float("nan")},
        {"elapsed_seconds": -1},
        {"elapsed_seconds": True},
        {"width": 0},
        {"height": "1080"},
        {"status": "unknown"},
        {"app": " "},
        {"error_category": 3},
    ],
)
def test_invalid_runs_fail_before_any_output_is_created(tmp_path, update):
    raw = write_runs(tmp_path, [row(**update)])
    with pytest.raises(ValueError, match="line 1"):
        reducer.summarize(raw, tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_duplicate_task_resolution_is_refused_even_if_app_changes(tmp_path):
    with pytest.raises(ValueError, match="duplicate task_id"):
        reducer.summarize(write_runs(tmp_path, [row(), row(app="other")]), tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_same_task_at_different_resolutions_is_valid(tmp_path):
    result = reducer.summarize(
        write_runs(tmp_path, [row(), row(width=1280, height=720)]), tmp_path / "out"
    )
    assert result["global"]["attempted_runs"] == 2


def test_raw_bom_blank_lines_and_null_category_are_audited(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_bytes(
        b"\xef\xbb\xbf\n"
        + json.dumps(row()).encode()
        + b"\n\n"
        + json.dumps(row(task_id="T02", error_category="null")).encode()
        + b"\n"
    )
    result = reducer.summarize(raw, tmp_path / "out")
    assert result["raw_input"]["sha256"] == hashlib.sha256(raw.read_bytes()).hexdigest()
    assert result["raw_input"]["blank_lines_skipped"] == 2
    assert result["global"]["error_category_counts"] == [
        {"error_category": None, "count": 1},
        {"error_category": "null", "count": 1},
    ]


def test_missing_keys_and_duplicate_json_keys_are_rejected(tmp_path):
    raw = tmp_path / "raw.jsonl"
    raw.write_text('{"task_id":"T01","task_id":"T02"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate JSON key"):
        reducer.load_runs(raw)
    raw.write_text('{"task_id":"T01"}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="missing fields"):
        reducer.load_runs(raw)


def test_existing_output_is_not_overwritten_and_input_bytes_are_unchanged(tmp_path):
    raw = write_runs(tmp_path, [row()])
    before = raw.read_bytes()
    out = tmp_path / "out"
    out.mkdir()
    (out / "marker").write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        reducer.summarize(raw, out)
    assert (out / "marker").read_bytes() == b"keep" and raw.read_bytes() == before


def test_cli_failure_is_nonzero_without_creating_output(tmp_path, capsys):
    raw = write_runs(tmp_path, [row(status="invalid")])
    assert reducer.main(["--input", str(raw), "--output-directory", str(tmp_path / "out")]) == 2
    assert "line 1" in capsys.readouterr().err and not (tmp_path / "out").exists()


def test_standalone_cli_works_without_site_packages(tmp_path):
    raw = write_runs(tmp_path, [row(status="blocked", attempted_actions=0)])
    done = subprocess.run(
        [
            sys.executable,
            "-S",
            str(SCRIPT),
            "--input",
            str(raw),
            "--output-directory",
            str(tmp_path / "out"),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    assert json.loads(done.stdout)["runs"] == 1
    result = json.loads((tmp_path / "out/summary.json").read_text("utf-8"))
    assert result["global"]["blocked_runs"] == 1
    assert result["global"]["action_error_rate"] is None


def test_duration_mean_handles_extreme_finite_values(tmp_path):
    rows = [row(elapsed_seconds=1e308), row(task_id="T02", elapsed_seconds=1e308)]
    result = reducer.summarize(write_runs(tmp_path, rows), tmp_path / "large")
    assert result["global"]["mean_elapsed_seconds"] == 1e308
    result = reducer.summarize(
        write_runs(
            tmp_path, [row(elapsed_seconds=1e-323), row(task_id="T02", elapsed_seconds=1e-323)]
        ),
        tmp_path / "tiny",
    )
    assert result["global"]["mean_elapsed_seconds"] == 1e-323
