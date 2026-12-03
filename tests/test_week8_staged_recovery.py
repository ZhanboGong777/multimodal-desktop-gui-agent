"""Each stage may retry a plan, and only while its original screen is still visible."""

from __future__ import annotations

import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gui_agent.runtime.schemas import ExecutionOptions


@pytest.fixture
def recovery(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    return importlib.import_module("week8_staged_recovery")


def exercise(recovery, monkeypatch, root, screens, outcomes):
    class Budget:
        request_count = 0

        def __init__(self, *_args, **_kwargs):
            pass

    monkeypatch.setattr(recovery, "BudgetedModelClient", Budget)
    screens = iter(screens)
    outcomes = iter(outcomes)
    calls = []

    def observe():
        text = next(screens)
        calls.append(text)
        return SimpleNamespace(
            observation_id=f"frame_{len(calls)}",
            errors=[],
            foreground_stable=True,
            elements=[SimpleNamespace(text=text)],
            window_title="",
            window_class="fixture",
        )

    def factory(_goal, stage, _directory, budget):
        def run(goal, options, *, confirm):
            kind, label = next(outcomes)
            budget.request_count += 1
            assert options.max_actions == 1 and options.confirm
            steps = [SimpleNamespace(action_type="click", target_text=label)] if label else []
            if kind != "planning_failure":
                allowed = confirm(SimpleNamespace(executable_steps=steps))
                assert allowed is (kind not in {"empty", "scope"})
            has_click = kind == "click"
            return SimpleNamespace(
                planning_calls=1,
                action_count=int(has_click),
                unconfirmed_action_attempts=int(kind == "unknown"),
                status="succeeded"
                if has_click
                else "cancelled"
                if kind in {"empty", "scope"}
                else "blocked",
                stop_reason="planning failed: timeout" if kind == "planning_failure" else "",
                ok=has_click,
                steps=[
                    SimpleNamespace(
                        action_result={
                            "action": {"action_type": "click"},
                            "success": True,
                            "dry_run": False,
                        }
                    )
                ]
                if has_click
                else [],
            )

        return SimpleNamespace(run=run)

    task = {
        "task_id": "catalogue-03",
        "instruction": "Open then shortlist.",
        "expect_text": ["Shortlisted Amber Vase"],
    }
    result = recovery.run_staged(
        task,
        ExecutionOptions(execute=True),
        root,
        factory,
        lambda _: SimpleNamespace(observe=observe, foreground_matches=lambda _: True),
        object(),
        7,
    )
    records = [
        json.loads(line) for line in (root / "staged_attempts.jsonl").read_text().splitlines()
    ]
    return result, records, calls


START = "Catalogue overview Amber Vase"
DETAIL = "Opened Amber Vase Add to shortlist"
DONE = "Shortlisted Amber Vase"


@pytest.mark.parametrize("failure", ["empty", "planning_failure"])
def test_zero_input_retries_from_a_new_unchanged_stage(recovery, monkeypatch, tmp_path, failure):
    result, records, _ = exercise(
        recovery,
        monkeypatch,
        tmp_path / "run",
        [START, START, START, DETAIL, DETAIL, DONE, DONE],
        [(failure, None), ("click", "Amber Vase"), ("click", "Add to shortlist")],
    )
    assert result.status == "succeeded" and result.stages_confirmed == 2 and result.retries == 1
    assert result.model_requests == 3 and result.final_verification.passed
    assert [item["outcome"] for item in records] == [
        "retry_after_fresh_unchanged_stage",
        "stage_confirmed",
        "stage_confirmed",
    ]
    assert records[0]["after_observation_id"] != records[1]["before_observation_id"]


@pytest.mark.parametrize(
    ("outcome", "screens"),
    [
        (("unknown", "Amber Vase"), [START]),
        (("click", "Amber Vase"), [START, START]),
        (("empty", None), [START, DETAIL]),
        (("scope", "Ivory Clock"), [START, START]),
    ],
)
def test_does_not_replay_input_change_scope_or_credit_changed_screen(
    recovery, monkeypatch, tmp_path, outcome, screens
):
    result, records, calls = exercise(recovery, monkeypatch, tmp_path / "run", screens, [outcome])
    assert result.status == "blocked" and result.retries == result.stages_confirmed == 0
    assert result.model_requests == len(records) == 1
    assert result.unconfirmed_action_attempts == int(outcome[0] == "unknown")
    assert records[0]["outcome"] == "stopped" and calls == screens
