"""Screen-gated staged recovery for the isolated catalogue and travel demonstrations."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass

from gui_agent.planning.workflow_decomposer import BudgetedModelClient
from gui_agent.runtime.observation import ObservationError
from gui_agent.runtime.schemas import TaskSpec, VerificationResult
from gui_agent.runtime.verification import Verifier
from gui_agent.schemas import SchemaModel

PROTOCOL = "week8.screen_gated_stages.v1"
MAX_ATTEMPTS = 2
REQUEST_TIMEOUT_SECONDS = 60


@dataclass(frozen=True)
class Stage:
    button: str
    before: str
    after: str


STAGES = {
    "catalogue-03": (
        Stage("Amber Vase", "Catalogue overview", "Opened Amber Vase"),
        Stage("Add to shortlist", "Opened Amber Vase", "Shortlisted Amber Vase"),
    ),
    "travel-05": (
        Stage("Harbor Walk", "Travel overview", "Opened Harbor Walk"),
        Stage("Start itinerary", "Opened Harbor Walk", "Itinerary draft ready"),
        Stage("Add to itinerary", "Itinerary draft ready", "Visit added to draft"),
        Stage("Save itinerary", "Visit added to draft", "Itinerary saved for Harbor Walk"),
    ),
}


class StagedResult(SchemaModel):
    status: str
    error: str = ""
    final_verification: VerificationResult | None = None
    unconfirmed_action_attempts: int = 0
    accounting_complete: bool = True
    planning_calls: int = 0
    model_requests: int = 0
    stages_confirmed: int = 0
    retries: int = 0


def retryable(outcome, decision):
    if outcome.action_count or outcome.unconfirmed_action_attempts:
        return False
    return decision == "empty" or (
        outcome.status == "blocked"
        and outcome.stop_reason.startswith(("planning failed:", "the plan reports errors"))
    )


def run_staged(task, options, directory, factory, observer_factory, client, max_requests):
    directory.mkdir(parents=True, exist_ok=False)
    deadline = time.monotonic() + options.task_timeout_seconds
    budget = BudgetedModelClient(
        client,
        deadline=deadline,
        max_requests=max_requests,
        audit_path=directory / "transport_requests.jsonl",
    )
    task_id = task["task_id"]
    final_task = TaskSpec(
        case_id=task_id, instruction=task["instruction"], expect_text=task["expect_text"]
    )
    result = StagedResult(status="blocked")
    observer = observer_factory(directory / "stage_observations")
    verifier = Verifier()

    def observe():
        if time.monotonic() >= deadline:
            raise TimeoutError("shared stage deadline exhausted")
        snap = observer.observe()
        if time.monotonic() >= deadline:
            raise TimeoutError("shared stage deadline exhausted during capture")
        if not snap.foreground_stable or not observer.foreground_matches(snap):
            raise ObservationError("isolated page identity changed")
        return snap

    def record(item):
        with (directory / "staged_attempts.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(item, ensure_ascii=False) + "\n")

    try:
        for index, stage in enumerate(STAGES[task_id], 1):
            goal = TaskSpec(
                case_id=f"phase_{index:02d}",
                instruction=(
                    f"Click the visible {stage.button!r} button once. "
                    f"Use the observed target and the literal banner "
                    f"{stage.after!r} as the expected result. "
                    "Perform only this one step."
                ),
                expect_text=[stage.after],
            )
            before_check = TaskSpec(
                case_id=f"before_{index:02d}",
                instruction=goal.instruction,
                expect_text=[stage.before, stage.button],
                forbid_text=[stage.after],
            )
            phase_options = options.model_copy(
                update={"max_actions": 1, "max_planning_attempts": 1, "confirm": True}
            )
            for attempt in range(1, MAX_ATTEMPTS + 1):
                before = observe()
                if not verifier.check_task(before_check, before).passed:
                    result.error = (
                        f"stage {index}: current screen does not match the expected stage"
                    )
                    record(
                        {
                            "stage": index,
                            "attempt": attempt,
                            "outcome": "stage_not_visible",
                            "before_observation_id": before.observation_id,
                        }
                    )
                    return result
                if (
                    budget.request_count >= max_requests
                    or result.stages_confirmed >= options.max_actions
                ):
                    result.error = "shared stage budget exhausted before dispatch"
                    return result

                decision = None

                def confirm(plan, expected_button=stage.button):
                    nonlocal decision
                    steps = plan.executable_steps
                    if not steps:
                        decision = "empty"
                    elif (
                        len(steps) == 1
                        and steps[0].action_type == "click"
                        and (steps[0].target_text or "").strip().casefold()
                        == expected_button.casefold()
                    ):
                        decision = "one_expected_click"
                    else:
                        decision = "out_of_scope"
                    return decision == "one_expected_click"

                name = f"phase_{index:02d}_attempt_{attempt:02d}"
                outcome = factory(goal, index, directory / name, budget).run(
                    goal,
                    phase_options,
                    confirm=confirm,
                )
                result.planning_calls += outcome.planning_calls
                result.model_requests = budget.request_count
                result.unconfirmed_action_attempts += outcome.unconfirmed_action_attempts
                item = {
                    "stage": index,
                    "attempt": attempt,
                    "button": stage.button,
                    "before_observation_id": before.observation_id,
                    "plan_gate": decision,
                    "runtime_status": outcome.status,
                    "attempted_actions": outcome.action_count,
                    "unknown_actions": outcome.unconfirmed_action_attempts,
                    "request_count": result.model_requests,
                    "runtime_directory": name,
                }
                # TaskRunner uses cancelled for a declined confirmation too. The internal
                # empty-plan gate is safe to retry, while an actual interruption is terminal.
                interrupted = outcome.status == "cancelled" and decision not in {
                    "empty",
                    "out_of_scope",
                }
                if interrupted or outcome.unconfirmed_action_attempts:
                    result.status = "cancelled" if interrupted else "blocked"
                    result.error = f"stage {index}: cancelled or input outcome unknown"
                    record({**item, "outcome": "stopped"})
                    return result

                after = observe()
                item["after_observation_id"] = after.observation_id
                receipts = [
                    step.action_result for step in outcome.steps if step.action_result is not None
                ]
                confirmed = (
                    len(receipts) == 1
                    and receipts[0].get("success") is True
                    and receipts[0].get("dry_run") is False
                    and receipts[0]["action"]["action_type"] == "click"
                )
                if confirmed and outcome.ok and verifier.check_task(goal, after).passed:
                    result.stages_confirmed += 1
                    record({**item, "outcome": "stage_confirmed"})
                    break
                if (
                    attempt < MAX_ATTEMPTS
                    and budget.request_count < max_requests
                    and retryable(outcome, decision)
                    and verifier.check_task(before_check, after).passed
                ):
                    result.retries += 1
                    record({**item, "outcome": "retry_after_fresh_unchanged_stage"})
                    continue
                result.error = f"stage {index}: result unverified or retry unavailable"
                record({**item, "outcome": "stopped"})
                return result
        result.final_verification = verifier.check_task(final_task, observe())
        if result.final_verification.passed:
            result.status = "succeeded"
        else:
            result.error = "fresh capture did not satisfy the original caller goal"
    except TimeoutError as exc:
        result.status = "timed_out"
        result.error = str(exc)
    except ObservationError as exc:
        result.error = str(exc)
    return result
