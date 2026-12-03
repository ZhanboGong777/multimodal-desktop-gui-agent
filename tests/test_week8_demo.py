"""Run evidence and start controls for the local Week 8 presenter."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
from PIL import Image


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
    Image.new("RGB", demo.DEMO_SIZE, "white").save(before)
    Image.new("RGB", demo.DEMO_SIZE, "black").save(after)
    row = {
        "task_id": "board-01",
        "app": "board",
        "case_directory": case.name,
        "width": demo.DEMO_SIZE[0],
        "height": demo.DEMO_SIZE[1],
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
            "task": {"task_id": "board-01", "app": "board", "expected_state": {"view": "focus"}},
            "browser": {"headless": False, "width": demo.DEMO_SIZE[0], "height": demo.DEMO_SIZE[1]},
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
    assert state["event_timeline"] == [{"event": "board_view_changed", "label": "切换到专注视图"}]
    assert state["frames"]["current"] is None
    assert state["frames"]["after"].startswith("api/frame/after?v=")
    assert frames["after"] == case / "runtime/screen_after.png"


@pytest.mark.parametrize(
    "fault",
    [
        "event",
        "receipt",
        "outside_frame",
        "truncated_png",
        "wrong_dimensions",
        "reused_frame",
        "other_task_row",
    ],
)
def test_independent_proof_and_frame_boundaries(presenter_module, tmp_path, fault):
    demo = presenter_module
    case, evidence = sample(demo, tmp_path)
    if fault == "event":
        evidence["application"]["events"][0]["value"] = "board"
    elif fault == "receipt":
        write(tmp_path / "receipt.json", {})
    elif fault == "outside_frame":
        evidence["observations"][-1]["image"] = f"C:/old/{case.name}/runtime/../../other.png"
    elif fault == "truncated_png":
        frame = case / "runtime/screen_after.png"
        frame.write_bytes(frame.read_bytes()[:-4])
    elif fault == "wrong_dimensions":
        Image.new("RGB", (10, 10)).save(case / "runtime/screen_after.png")
    elif fault == "reused_frame":
        (case / "runtime/screen_after.png").write_bytes(
            (case / "runtime/screen_before.png").read_bytes()
        )
    elif fault == "other_task_row":
        row = demo.read_object(case / "row.json")
        row.update(
            task_id="inventory-01", app="inventory", case_directory="inventory-01_1024x768_a01"
        )
        write(case / "row.json", row)
        write(tmp_path / "runs.jsonl", row)
        receipt = demo.read_object(tmp_path / "receipt.json")
        receipt["runs_sha256"] = demo.digest(tmp_path / "runs.jsonl")
        write(tmp_path / "receipt.json", receipt)
    write(case / "evidence.json", evidence)
    state, frames = demo.Presenter(tmp_path, replay=case).snapshot()
    assert state["phase"] == "failed" and state["error"]
    if fault in {"outside_frame", "truncated_png", "wrong_dimensions"}:
        assert state["frames"]["after"] is None and "after" not in frames
    if fault in {"reused_frame", "other_task_row"}:
        assert state["checks"]["screen"] is False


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


def test_live_preview_uses_the_latest_complete_stage_frame(presenter_module, tmp_path):
    demo = presenter_module
    presenter = demo.Presenter(tmp_path)
    presenter.task_id = "catalogue-03"
    presenter.run_dir = tmp_path
    presenter.process = SimpleNamespace(poll=lambda: None)
    root = tmp_path / (presenter.task_id + demo.CASE_SUFFIX) / "runtime"
    checkpoints = root / "stage_observations"
    child = root / "phase_02_attempt_01"
    checkpoints.mkdir(parents=True)
    child.mkdir()
    first = checkpoints / "week7_frame_0001.png"
    latest = checkpoints / "week7_frame_0005.png"
    partial = child / "week7_frame_0006.png"
    Image.new("RGB", demo.DEMO_SIZE, "white").save(first)
    Image.new("RGB", demo.DEMO_SIZE, "black").save(latest)
    partial.write_bytes(latest.read_bytes()[:-4])
    state, frames = presenter.snapshot()
    assert state["frames"]["current"].startswith("api/frame/current?v=")
    assert state["frames"]["after"] is None
    assert frames == {"before": first, "current": latest}
    Image.new("RGB", demo.DEMO_SIZE, "green").save(partial)
    assert presenter.snapshot()[1]["current"] == partial
