"""Run evidence and start controls for the local Week 8 presenter."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest


@pytest.fixture
def presenter_module(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("week8_demo")


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value) + "\n", encoding="utf-8")


def sample(demo, directory):
    case = directory / demo.CASE
    runtime = case / "runtime"
    runtime.mkdir(parents=True)
    before = runtime / "screen_before.png"
    after = runtime / "screen_after.png"
    before.write_bytes(b"before")
    after.write_bytes(b"after")
    row = {
        "status": "success",
        "caller_final_ok": True,
        "oracle_state_ok": True,
        "oracle_event_order_ok": True,
        "accounting_complete": True,
        "unconfirmed_actions": 0,
        "successful_input_actions": 1,
        "model_requests": 1,
        "elapsed_seconds": 27.0,
    }
    evidence = {
        "caller_final_ok": True,
        "state_ok": True,
        "event_order_ok": True,
        "application": {
            "app": "board",
            "state": {"view": "focus"},
            "events": [{"event": "board_view_changed", "value": "focus"}],
        },
        "executor_receipts": [
            {"action": {"action_type": "click"}, "success": True, "dry_run": False}
        ],
        "observations": [
            {"image": f"C:/old-location/{demo.CASE}/runtime/{frame.name}"}
            for frame in (before, after)
        ],
    }
    write(
        case / "initial.json",
        {
            "task": {"task_id": "board-01", "expected_state": {"view": "focus"}},
            "browser": {"headless": False},
            "app_snapshot": {"app": "board", "state": {"view": "board"}, "events": []},
        },
    )
    write(case / "row.json", row)
    write(case / "evidence.json", evidence)
    write(directory / "runs.jsonl", row)
    write(
        directory / "receipt.json",
        {
            "rows": 1,
            "bridge_exit": 0,
            "source_unchanged": True,
            "runs_sha256": demo.digest(directory / "runs.jsonl"),
        },
    )
    return case, evidence


def test_replay_surfaces_relocated_frames_from_the_same_case(presenter_module, tmp_path):
    demo = presenter_module
    case, _ = sample(demo, tmp_path)
    state, frames = demo.Presenter(tmp_path, replay=case).snapshot()
    assert state["mode"] == "replay" and state["phase"] == "succeeded"
    assert state["headed"] is True and state["can_start"] is False
    assert state["checks"] == {"screen": True, "application": True, "event": True}
    assert state["confirmed_actions"] == 1 and state["event"] == "board_view_changed"
    assert state["frames"]["after"].startswith("api/frame/after?v=")
    assert frames["after"] == case / "runtime/screen_after.png"


@pytest.mark.parametrize("fault", ["event", "receipt", "outside_frame"])
def test_independent_proof_and_frame_boundaries(presenter_module, tmp_path, fault):
    demo = presenter_module
    case, evidence = sample(demo, tmp_path)
    if fault == "event":
        evidence["application"]["events"][0]["value"] = "board"
    elif fault == "receipt":
        write(tmp_path / "receipt.json", {})
    else:
        evidence["observations"][-1]["image"] = f"C:/old/{case.name}/runtime/../../other.png"
    write(case / "evidence.json", evidence)
    state, frames = demo.Presenter(tmp_path, replay=case).snapshot()
    assert state["phase"] == "failed" and state["error"]
    if fault == "outside_frame":
        assert state["frames"]["after"] is None and "after" not in frames


def test_child_monitor_reports_planning_without_counting_an_input_budget(
    presenter_module, tmp_path
):
    demo = presenter_module
    case = tmp_path / demo.CASE
    runtime = case / "runtime"
    write(runtime / "run_status.json", {"stage": "executing", "actions_used": 1})
    write(
        runtime / "workflow/001_CALLER_GOAL/run_status.json",
        {"stage": "planning", "actions_used": 1},
    )
    presenter = demo.Presenter(tmp_path)
    presenter.run_dir = tmp_path
    presenter.process = SimpleNamespace(poll=lambda: None)
    state, _ = presenter.snapshot()
    assert state["phase"] == "planning" and state["confirmed_actions"] is None
    assert state["can_start"] is False
    child = runtime / "workflow/001_CALLER_GOAL/run_status.json"
    write(child, {"stage": "observing", "planning_pass": 1, "actions_used": 0})
    assert presenter.snapshot()[0]["phase"] == "executing"
    write(child, {"stage": "observing", "planning_pass": 1, "actions_used": 1})
    assert presenter.snapshot()[0]["phase"] == "verifying"


def test_live_exit_is_required_even_when_a_row_claims_success(presenter_module, tmp_path):
    demo = presenter_module
    sample(demo, tmp_path)
    presenter = demo.Presenter(tmp_path)
    presenter.run_dir = tmp_path
    presenter.process = SimpleNamespace(poll=lambda: None)
    assert presenter.snapshot()[0]["phase"] == "verifying"
    presenter.process = SimpleNamespace(poll=lambda: 1)
    assert presenter.snapshot()[0]["phase"] == "failed"
    assert presenter.snapshot()[0]["can_start"] is True


def test_start_restricts_a_live_run_to_one_case_and_one_process(
    presenter_module, tmp_path, monkeypatch
):
    demo = presenter_module
    launched = []

    def popen(command, **_kwargs):
        launched.append(command)
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(demo.subprocess, "Popen", popen)
    presenter = demo.Presenter(tmp_path, Path("node"), Path("playwright"))
    assert presenter.start(headed=True) is True
    assert presenter.start(headed=False) is False
    assert len(launched) == 1
    assert launched[0][-6:] == [
        "--width",
        "1024",
        "--retest-candidate",
        "--headed",
        "--visible-hold-seconds",
        "8",
    ]
    assert launched[0][launched[0].index("--task-id") + 1] == "board-01"


@pytest.mark.parametrize("task_id", ["catalogue-03", "travel-05"])
def test_new_scenarios_only_launch_bounded_fixture_runner(
    presenter_module, tmp_path, monkeypatch, task_id
):
    demo = presenter_module
    launched = []

    def popen(command, **_kwargs):
        launched.append(command)
        return SimpleNamespace(poll=lambda: None)

    monkeypatch.setattr(demo.subprocess, "Popen", popen)
    presenter = demo.Presenter(tmp_path, Path("node"), Path("playwright"))
    assert presenter.start(False, task_id="inventory-01") is False
    assert presenter.start(False, task_id=task_id) is True
    state, _ = presenter.snapshot()
    assert state["task"]["id"] == task_id and state["phase"] == "starting"
    assert len(launched) == 1 and "--staged-recovery" in launched[0]
    assert launched[0][launched[0].index("--task-id") + 1] == task_id
