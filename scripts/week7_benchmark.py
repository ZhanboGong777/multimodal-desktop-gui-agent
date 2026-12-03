"""Evaluate the Week 6 agent on isolated, rendered Week 7 applications."""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import time
import urllib.request
from contextlib import ExitStack, contextmanager
from datetime import UTC, datetime
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from typing import ClassVar
from unittest.mock import patch

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gui_agent.config import load_config
from gui_agent.control.executor import ActionExecutor
from gui_agent.models.openai_compatible import OpenAICompatibleClient
from gui_agent.perception.capture import CaptureResult
from gui_agent.planning import TaskPlanner
from gui_agent.planning.workflow_decomposer import (
    AutomaticWorkflowRunner,
    WorkflowRequest,
)
from gui_agent.recording import RunSession
from gui_agent.runtime import observation
from gui_agent.runtime.action_adapter import ActionAdapter
from gui_agent.runtime.recorder import TaskRecorder
from gui_agent.runtime.runner import TaskRunner
from gui_agent.runtime.schemas import ExecutionOptions
from gui_agent.runtime.verification import Verifier
from gui_agent.schemas import ActionResult, BoundingBox, Point, ScreenInfo

MODEL = "qwen3-vl:8b-instruct"
MODEL_DIGEST = "70e58e37beb15464e19aa903dedb2cba828b89c0fb186f75ff2738c7347b96eb"
ENDPOINT = "http://127.0.0.1:11434"
SIZES = ((1024, 768), (1600, 900))
CONFIG = ROOT / "configs/week6_role_models.yaml"
TASKS = ROOT / "Document/Week7/tasks.json"
VALID_ID = re.compile(r"[a-z][a-z0-9_-]{0,39}\Z")
PROTOCOL = {"easy": "rolling_actions", "medium": "rolling_actions", "hard": "semantic_subtasks"}
BUDGETS = {"easy": (4, 4, 110), "medium": (7, 7, 205), "hard": (12, 14, 410)}
BRIDGE_TIMEOUT = 40
MAX_VISIBLE_HOLD_SECONDS = 60


def utc() -> str:
    return datetime.now(UTC).isoformat()


def dump(path: Path, value) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write("\n")


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class BrowserError(RuntimeError):
    pass


class Bridge:
    def __init__(self, node: Path, playwright: Path, stderr, *, headed=False):
        command = [str(node), str(ROOT / "scripts/week7_browser_bridge.cjs")]
        if headed:
            command.append("--headed")
        self.headless = not headed
        self.proc = subprocess.Popen(
            command,
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stdin=subprocess.PIPE,
            stderr=stderr,
            text=True,
            encoding="utf-8",
            env={**os.environ, "WEEK7_PLAYWRIGHT_PATH": str(playwright)},
        )
        self.sequence = 0
        self.responses = Queue()
        assert self.proc.stdout is not None
        self.reader = Thread(target=self.read_responses, daemon=True)
        self.reader.start()

    def read_responses(self):
        for line in self.proc.stdout:
            self.responses.put(line)
        self.responses.put(None)

    def call(self, op, **payload):
        self.sequence += 1
        assert self.proc.stdin is not None
        query = {"id": self.sequence, "op": op, **payload}
        try:
            self.proc.stdin.write(json.dumps(query, ensure_ascii=False) + "\n")
            self.proc.stdin.flush()
            line = self.responses.get(timeout=BRIDGE_TIMEOUT)
            if line is None:
                raise BrowserError(f"bridge closed while handling {op}")
            response = json.loads(line)
        except (Empty, OSError, ValueError) as exc:
            raise BrowserError(f"bridge response unavailable for {op}") from exc
        if response.get("id") != self.sequence or response.get("ok") is not True:
            raise BrowserError(
                f"bridge {op}: {response.get('error', 'response identity mismatch')}"
            )
        return response.get("result")

    def close(self):
        try:
            self.call("quit")
            return self.proc.wait(timeout=10)
        finally:
            if self.proc.poll() is None:
                self.proc.terminate()
                self.proc.wait(timeout=10)
            self.reader.join(timeout=2)


class BrowserBackend:
    """Dispatch only page-scoped benchmark primitives against the active context."""

    KEYS: ClassVar[dict[str, str]] = {
        "enter": "Enter",
        "escape": "Escape",
        "esc": "Escape",
        "tab": "Tab",
        "backspace": "Backspace",
        "delete": "Delete",
        "home": "Home",
        "end": "End",
        "up": "ArrowUp",
        "down": "ArrowDown",
        "left": "ArrowLeft",
        "right": "ArrowRight",
    }

    def __init__(self, bridge, width, height):
        self.bridge = bridge
        self.width, self.height = width, height
        self.pointer = Point(x=0, y=0)

    def screen_size(self):
        return self.width, self.height

    def position(self):
        return self.pointer

    def move_to(self, point, duration=0.0):
        self.bridge.call("move", x=point.x, y=point.y)
        self.pointer = point

    def click(self, point=None, *, clicks=1, button="left", duration=0.0):
        point = point or self.pointer
        self.bridge.call("click", x=point.x, y=point.y, clicks=clicks, button=button)
        self.pointer = point

    def scroll(self, amount, point=None):
        point = point or self.pointer
        pixels = max(-2000, min(2000, -120 * amount))
        self.bridge.call("scroll", x=point.x, y=point.y, amount=pixels)

    def type_text(self, text, *, interval=0.02):
        self.bridge.call("type_text", text=text)

    def press(self, key):
        if key not in self.KEYS:
            raise ValueError("Key outside the isolated page action set")
        self.bridge.call("press", key=self.KEYS[key])

    def key_up(self, key):
        # The adapter never sends down events for modifiers in this environment.
        pass

    def sleep(self, seconds):
        time.sleep(seconds)


class AuditedExecutor(ActionExecutor):
    ALLOWED = frozenset(
        {"click", "double_click", "move", "scroll", "type_text", "key_press", "wait"}
    )

    def __init__(self, config, browser):
        super().__init__(config, backend=browser)
        self.receipts = []

    def execute(self, action, *, dry_run=None, screen=None):
        if action.action_type not in self.ALLOWED:
            now = datetime.now(UTC)
            result = ActionResult(
                success=False,
                dry_run=bool(dry_run),
                action=action,
                started_at=now,
                finished_at=now,
                error="Action outside the isolated browser fixture allowlist",
            )
        else:
            result = super().execute(action, dry_run=dry_run, screen=screen)
        self.receipts.append(result.model_dump(mode="json"))
        return result


class Viewport:
    """Use production OCR and candidate selection with a page-scoped capture source."""

    def __init__(self, bridge, task_id, width, height):
        self.bridge = bridge
        self.width, self.height = width, height
        self.window_id = f"week7-fixture:{task_id}:{width}x{height}"
        self.facts = []
        self.index = 0

    def capture(self, monitor_index, *, output_directory=None, save=True):
        started = time.perf_counter()
        raw = self.bridge.call("capture")
        data = base64.b64decode(raw["png_base64"], validate=True)
        image = Image.open(io.BytesIO(data)).convert("RGB")
        if (raw["width"], raw["height"]) != image.size or image.size != (self.width, self.height):
            raise BrowserError("captured PNG and configured viewport differ")
        self.index += 1
        path = None
        if save:
            output_directory.mkdir(parents=True, exist_ok=True)
            path = (output_directory / f"week7_frame_{self.index:04d}.png").resolve()
            with path.open("xb") as stream:
                stream.write(data)
        w, h = image.size
        return CaptureResult(
            image,
            ScreenInfo(
                screenshot_width=w,
                screenshot_height=h,
                control_width=w,
                control_height=h,
                monitor_index=0,
            ),
            datetime.now(UTC),
            path,
            capture_time_ms=(time.perf_counter() - started) * 1000,
            window_title="Week 7 benchmark application",
            window_class="isolated-playwright-page",
            window_id=self.window_id,
            window_bounds=BoundingBox(left=0, top=0, right=w, bottom=h),
            foreground_stable=True,
        )

    def observer(self, config, directory):
        viewport = self

        class ScopedObserver(observation.ObservationService):
            def observe(self, *, observation_id=None):
                with patch.object(observation, "capture_monitor", viewport.capture):
                    frame = super().observe(observation_id=observation_id)
                viewport.facts.append(
                    {
                        "id": frame.observation_id,
                        "image": frame.image_path,
                        "stage_ms": frame.stage_timings_ms,
                        "ms": frame.processing_time_ms,
                        "ocr_engine": frame.ocr_engine,
                        "errors": frame.errors,
                    }
                )
                return frame

            def foreground_matches(self, snapshot):
                # Playwright binds every event to the single active benchmark page, never an HWND.
                return (
                    viewport.bridge.proc.poll() is None and snapshot.window_id == viewport.window_id
                )

        return ScopedObserver(
            config,
            max_elements=config.execution.max_elements,
            output_directory=directory,
            save_images=True,
        )


def matches_state(state, expected):
    return all(key in state and state[key] == value for key, value in expected.items())


def ordered_events(events, sequence):
    available = iter(event["event"] for event in events)
    return all(required in available for required in sequence)


def measured_case(bridge, task, size, case_dir, *, staged_recovery=False):
    case_dir.mkdir(exist_ok=False)
    width, height = size
    kind = task["difficulty"]
    protocol = PROTOCOL[kind]
    request_timeout = 90
    if staged_recovery:
        from week8_staged_recovery import PROTOCOL as STAGED_PROTOCOL
        from week8_staged_recovery import REQUEST_TIMEOUT_SECONDS, run_staged

        protocol = STAGED_PROTOCOL
        request_timeout = REQUEST_TIMEOUT_SECONDS
    max_actions, max_requests, timeout = BUDGETS[kind]
    init = bridge.call(
        "start", width=width, height=height, app=task["app"], variant=task["initial"]["variant"]
    )
    if (init["width"], init["height"], init["dpr"], init["headless"]) != (
        width,
        height,
        1,
        bridge.headless,
    ):
        raise BrowserError("viewport identity mismatch")
    before = bridge.call("snapshot")
    if (
        before["app"] != task["app"]
        or before["events"]
        or matches_state(before["state"], task["expected_state"])
    ):
        raise ValueError(f"{task['task_id']} does not start in an independent empty-journal state")
    dump(
        case_dir / "initial.json",
        {
            "task": task,
            "browser": init,
            "app_snapshot": before,
            "protocol": protocol,
            "started_utc": utc(),
        },
    )

    config = load_config(CONFIG)
    # Keep the original viewport image and the text candidate list. Auxiliary crops
    # exceeded the local model's context at the smaller viewport in the pilot.
    config.planning.visual_candidate_details = False
    client = OpenAICompatibleClient(
        model_name=MODEL,
        text_model_name=MODEL,
        base_url=ENDPOINT + "/v1",
        api_key="ollama-local",
        timeout_seconds=request_timeout,
        max_retries=0,
        temperature=0,
        max_tokens=4096,
    )
    executor = AuditedExecutor(config.control, BrowserBackend(bridge, width, height))
    viewport = Viewport(bridge, task["task_id"], width, height)
    options = ExecutionOptions(
        execute=True,
        confirm=False,
        max_actions=max_actions,
        max_planning_attempts=max_requests,
        task_timeout_seconds=timeout,
        verification_timeout_seconds=0.8,
        verification_poll_interval_seconds=0.2,
    )
    request = WorkflowRequest(
        workflow_id=task["task_id"],
        instruction=task["instruction"],
        expect_text=task["expect_text"],
    )

    def factory(spec, index, directory, budgeted):
        recorder = TaskRecorder(RunSession(session_id=directory.name, directory=directory))
        recorder.save_config(config.model_dump(mode="json"))
        return TaskRunner(
            observer=viewport.observer(config, directory),
            planner=TaskPlanner(
                budgeted,
                max_steps=4,
                allow_real_execution=True,
                visual_candidate_details=config.planning.visual_candidate_details,
            ),
            adapter=ActionAdapter(max_wait_seconds=config.execution.max_wait_seconds),
            executor=executor,
            absolute_deadline=budgeted.deadline,
            verifier=Verifier(poll_interval_seconds=0.2),
            recorder=recorder,
        )

    tick = time.perf_counter()
    if staged_recovery:
        result = run_staged(
            task,
            options,
            case_dir / "runtime",
            factory,
            lambda directory: viewport.observer(config, directory),
            client,
            max_requests,
        )
    else:
        runner = AutomaticWorkflowRunner(
            case_dir / "runtime",
            client,
            factory,
            max_model_requests=max_requests,
            max_decomposition_rounds=2,
            initial_observer=lambda d: viewport.observer(config, d).observe(),
            protocol_mode=protocol,
        )
        tick = time.perf_counter()
        result = runner.run(request, options)
    elapsed = time.perf_counter() - tick
    if result.status == "cancelled":
        raise KeyboardInterrupt("Benchmark interrupted by operator")
    # The independent event records never enter the observation or action path.
    after = bridge.call("snapshot")
    state_ok = matches_state(after["state"], task["expected_state"])
    events_ok = ordered_events(after["events"], task["expected_events"])
    final = result.final_verification
    caller_ok = bool(final and final.passed)
    independent_ok = state_ok and events_ok and after["app"] == task["app"]
    unknown = result.unconfirmed_action_attempts
    actions = len(executor.receipts)
    action_errors = sum(not a["success"] for a in executor.receipts)
    input_actions = sum(
        a["success"] and not a["dry_run"] and a["action"]["action_type"] != "wait"
        for a in executor.receipts
    )
    success = (
        result.status == "succeeded"
        and caller_ok
        and independent_ok
        and result.accounting_complete
        and not unknown
        and input_actions > 0
    )
    if success:
        category = None
    elif not result.accounting_complete:
        category = "accounting_incomplete"
    elif unknown:
        category = "unconfirmed_input"
    elif result.status == "succeeded" or independent_ok:
        category = "oracle_disagreement"
    elif elapsed >= timeout or "deadline" in result.error.casefold():
        category = "time_budget"
    elif action_errors:
        category = "executor_error"
    elif not actions:
        category = "planning_or_precondition"
    else:
        category = "goal_incomplete"
    dump(case_dir / "runtime_result.json", result.model_dump(mode="json"))
    dump(
        case_dir / "evidence.json",
        {
            "application": after,
            "executor_receipts": executor.receipts,
            "observations": viewport.facts,
            "state_ok": state_ok,
            "event_order_ok": events_ok,
            "caller_final_ok": caller_ok,
        },
    )
    row = {
        "task_id": task["task_id"],
        "app": task["app"],
        "difficulty": kind,
        "width": width,
        "height": height,
        "status": "success"
        if success
        else "blocked"
        if result.status in {"blocked", "needs_clarification", "refused"}
        else "failure",
        "elapsed_seconds": round(elapsed, 6),
        "attempted_actions": actions,
        "action_errors": action_errors,
        "error_category": category,
        "protocol": protocol,
        "runtime_status": result.status,
        "runtime_error": result.error,
        "caller_final_ok": caller_ok,
        "accounting_complete": result.accounting_complete,
        "successful_input_actions": input_actions,
        "oracle_state_ok": state_ok,
        "oracle_event_order_ok": events_ok,
        "unconfirmed_actions": unknown,
        "planning_calls": result.planning_calls,
        "model_requests": result.model_requests,
        "case_directory": case_dir.name,
        "browser_version": init["version"],
        "recorded_utc": utc(),
    }
    dump(case_dir / "row.json", row)
    return row


def load_suite():
    raw = json.loads(TASKS.read_text(encoding="utf-8"))
    tasks = raw["tasks"] if isinstance(raw, dict) else raw
    ids = set()
    for task in tasks:
        task_id = task["task_id"]
        if not VALID_ID.fullmatch(task_id) or task_id in ids or task["difficulty"] not in PROTOCOL:
            raise ValueError(f"invalid task entry: {task_id}")
        if not all(
            task[key]
            for key in ("app", "instruction", "expect_text", "expected_state", "expected_events")
        ):
            raise ValueError(f"missing benchmark contract: {task_id}")
        ids.add(task_id)
    if len(tasks) != 20 or len({t["app"] for t in tasks}) != 4:
        raise ValueError("expected 20 tasks across 4 applications")
    return tasks


def model_identity():
    with urllib.request.urlopen(ENDPOINT + "/api/tags", timeout=5) as response:
        tags = json.load(response)
    model = next(m for m in tags["models"] if m["name"] == MODEL)
    if model["digest"] != MODEL_DIGEST:
        raise ValueError("installed model differs from Week 6 baseline")
    return model


@contextmanager
def campaign_lock(path):
    with path.open("x", encoding="utf-8") as handle:
        handle.write(str(os.getpid()))
    try:
        yield
    finally:
        path.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--node", type=Path, required=True)
    parser.add_argument("--playwright", type=Path, required=True)
    parser.add_argument("--task-id", action="append")
    parser.add_argument("--width", type=int, choices=[size[0] for size in SIZES])
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--headed", action="store_true", help="Show the isolated Edge fixture window"
    )
    parser.add_argument(
        "--visible-hold-seconds",
        type=int,
        default=0,
        help=f"Keep each scored fixture visible for 0 to {MAX_VISIBLE_HOLD_SECONDS} seconds (requires --headed)",
    )
    parser.add_argument(
        "--retest-candidate", action="store_true", help="Apply the opt-in Week 7 retest settings"
    )
    parser.add_argument(
        "--staged-recovery",
        action="store_true",
        help="Use screen-gated recovery for explicit catalogue-03/travel-05 tasks",
    )
    args = parser.parse_args()
    if args.staged_recovery:
        from week8_staged_recovery import MAX_ATTEMPTS, REQUEST_TIMEOUT_SECONDS, STAGES

        if not args.task_id or set(args.task_id) - STAGES.keys():
            parser.error("--staged-recovery requires an explicit supported --task-id")
    if not 0 <= args.visible_hold_seconds <= MAX_VISIBLE_HOLD_SECONDS:
        parser.error(f"--visible-hold-seconds must be between 0 and {MAX_VISIBLE_HOLD_SECONDS}")
    if args.visible_hold_seconds and not args.headed:
        parser.error("--visible-hold-seconds requires --headed")
    tasks = [t for t in load_suite() if not args.task_id or t["task_id"] in args.task_id]
    if not tasks or args.task_id and set(args.task_id) != {t["task_id"] for t in tasks}:
        parser.error("unknown selected task")
    schedule = [
        (task, size)
        for i, task in enumerate(tasks)
        for size in (SIZES if i % 2 == 0 else tuple(reversed(SIZES)))
        if not args.width or args.width == size[0]
    ]
    out = args.out.resolve()
    if not args.resume:
        out.mkdir(parents=True, exist_ok=False)
    source_paths = sorted(
        {
            *ROOT.glob("src/gui_agent/**/*.py"),
            CONFIG,
            TASKS,
            Path(__file__).resolve(),
            ROOT / "scripts/week7_fixtures.html",
            ROOT / "scripts/week7_browser_bridge.cjs",
        }
    )
    if args.retest_candidate:
        from week7_retest_ocr import enhanced_screen_ocr
        from week7_retest_semantic import strengthened_semantic_contract

        source_paths.extend(
            ROOT / "scripts" / f"week7_retest_{name}.py" for name in ("ocr", "semantic")
        )
    if args.staged_recovery:
        source_paths.append(ROOT / "scripts/week8_staged_recovery.py")
    pins = {p.relative_to(ROOT).as_posix(): sha(p) for p in source_paths}
    contract = {
        "model": model_identity(),
        "source_sha256": pins,
        "schedule": [{"task_id": task["task_id"], "size": list(size)} for task, size in schedule],
        "protocol_by_difficulty": PROTOCOL,
        "budgets_by_difficulty": {k: list(v) for k, v in BUDGETS.items()},
        "condition": (
            "isolated Edge headed browser viewport, DPR 1; no operating-system input"
            if args.headed
            else "isolated Edge headless browser viewport, DPR 1; no operating-system input"
        ),
        "visual_candidate_details": False,
        "node": str(args.node.resolve()),
        "playwright": str(args.playwright.resolve()),
    }
    if args.staged_recovery:
        contract["staged_recovery"] = {
            "max_attempts_per_stage": MAX_ATTEMPTS,
            "request_timeout_seconds": REQUEST_TIMEOUT_SECONDS,
            "tasks": sorted(set(args.task_id)),
        }
    if args.retest_candidate:
        contract["retest_strategy"] = "ocr-and-predicate-schema-v1"
    with campaign_lock(out / "active.lock"), ExitStack() as patches:
        ocr_stats = None
        if args.retest_candidate:
            ocr_stats = patches.enter_context(enhanced_screen_ocr())
            patches.enter_context(strengthened_semantic_contract())
        if args.resume:
            if (
                json.loads((out / "campaign.json").read_bytes()) != contract
                or (out / "runs.jsonl").exists()
            ):
                raise ValueError("only an incomplete campaign with unchanged inputs can resume")
        else:
            dump(out / "campaign.json", contract)
        rows = []
        with (out / "browser.stderr.log").open("a", encoding="utf-8") as stderr:
            bridge = Bridge(args.node, args.playwright, stderr, headed=args.headed)
            try:
                for task, size in schedule:
                    stem = f"{task['task_id']}_{size[0]}x{size[1]}"
                    existing = sorted(out.glob(stem + "_a*"))
                    completed = [
                        path / "row.json" for path in existing if (path / "row.json").is_file()
                    ]
                    if len(completed) > 1:
                        raise ValueError(f"duplicate completed cases: {stem}")
                    if completed:
                        rows.append(json.loads(completed[0].read_bytes()))
                        continue
                    print(f"{utc()} START {stem}", flush=True)
                    row = measured_case(
                        bridge,
                        task,
                        size,
                        out / f"{stem}_a{len(existing) + 1:02d}",
                        staged_recovery=args.staged_recovery,
                    )
                    rows.append(row)
                    print(
                        f"{utc()} END {stem} {row['status']} {row['elapsed_seconds']:.2f}s"
                        f" ({row['model_requests']} model requests)",
                        flush=True,
                    )
                    if args.visible_hold_seconds:
                        time.sleep(args.visible_hold_seconds)
            finally:
                bridge_exit = bridge.close()
        if bridge_exit != 0 or any(sha(ROOT / path) != digest for path, digest in pins.items()):
            raise RuntimeError("browser exit or source integrity check failed")
        if ocr_stats is not None:
            dump(out / "retest_ocr.json", {"invocation_only": args.resume, **ocr_stats})
        with (out / "runs.jsonl").open("x", encoding="utf-8", newline="\n") as stream:
            for row in rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        dump(
            out / "receipt.json",
            {
                "completed_utc": utc(),
                "rows": len(rows),
                "bridge_exit": bridge_exit,
                "source_unchanged": True,
                "runs_sha256": sha(out / "runs.jsonl"),
            },
        )


if __name__ == "__main__":
    main()
