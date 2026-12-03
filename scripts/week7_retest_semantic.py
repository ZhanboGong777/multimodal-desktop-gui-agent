"""Experimental semantic generation constraints for the Week 7 retest."""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from copy import deepcopy
from unittest.mock import patch

from gui_agent.planning import semantic_workflow as semantic

_EMPTY_CHECK_ERROR = "each proposed subgoal needs a literal observable text check"
_GOAL_DESCRIPTION = (
    "Every objective requires at least one literal postcondition. Include both lists, "
    "and leave one empty only when the other contains a justified check."
)
_REPAIR = (
    "The objective numbers in the validation error have no literal postcondition. "
    "For every such objective, add text that becomes visible after its operation or "
    "text that was visible before and disappears after it. If an intermediate operation "
    "has no independently justified check, group it with unfinished work whose combined "
    "outcome distinguishes every operation. Preserve all requested operations and the "
    "original final checks. If you cannot justify the required objectives, return "
    "needs_clarification with no subgoals."
)


@contextmanager
def strengthened_semantic_contract() -> Iterator[None]:
    """Apply the experiment to semantic requests in one serial evaluation process."""
    previous_format = semantic._semantic_response_format
    previous_messages = semantic._semantic_attempt_messages

    def response_format(request, max_subgoals):
        envelope = previous_format(request, max_subgoals)
        definitions = envelope["json_schema"]["schema"]["$defs"]
        goal = definitions["SemanticGoal"]
        if goal.get("description") == _GOAL_DESCRIPTION:
            return envelope
        alternatives = []
        for field in ("expect_text", "forbid_text"):
            branch = deepcopy(goal)
            branch["properties"][field]["minItems"] = 1
            alternatives.append(branch)
        # Use full object branches. Schema-to-grammar implementations may ignore
        # sibling properties or required keys when they process an object union.
        definitions["SemanticGoal"] = {"description": _GOAL_DESCRIPTION, "anyOf": alternatives}
        return envelope

    def attempt_messages(
        instruction,
        base_context,
        system,
        *,
        correction_context=None,
        previous_response=None,
        repair_category=None,
    ):
        messages = previous_messages(
            instruction,
            base_context,
            system,
            correction_context=correction_context,
            previous_response=previous_response,
            repair_category=repair_category,
        )
        if (
            repair_category is None
            and correction_context is not None
            and _EMPTY_CHECK_ERROR in correction_context.get("constraint_error", "")
        ):
            repaired = json.loads(messages[-1]["content"])
            if _REPAIR not in repaired["repair_instruction"]:
                repaired["repair_instruction"] += "\n\n" + _REPAIR
                messages[-1] = {**messages[-1], "content": json.dumps(repaired, ensure_ascii=False)}
        return messages

    with (
        patch.object(semantic, "_semantic_response_format", response_format),
        patch.object(semantic, "_semantic_attempt_messages", attempt_messages),
    ):
        yield
