"""Run and present the isolated Week 8 board demonstration on a loopback page."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import webbrowser
from datetime import UTC, datetime
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock
from urllib.parse import urlsplit
from uuid import uuid4

from week7_audit import count_receipts, digest, evidence_path, path_in, read_object, state_matches

SCRIPTS = Path(__file__).resolve().parent
ROOT = SCRIPTS.parent
CASE = "board-01_1024x768_a01"
TASK = {"title": "把看板切到专注视图", "instruction": "开启 Focus view，让看板只显示未完成的任务。"}
PHASES = {
    "observing": "observing",
    "preconditions": "observing",
    "planning": "planning",
    "decomposing": "planning",
    "resolving": "executing",
    "confirmation": "executing",
    "executing": "executing",
    "step_verification": "verifying",
    "task_verification": "verifying",
    "subgoal_verification": "verifying",
    "finished": "verifying",
}
FAILURES = {
    "planning_or_precondition": "没有得到可执行的计划。",
    "goal_incomplete": "流程结束时，看板尚未满足目标。",
    "time_budget": "在限定时间内未能确认结果。",
    "executor_error": "项目执行器返回错误。",
    "unconfirmed_input": "有点击缺少回执，结果仍待确认。",
    "oracle_disagreement": "截图校验与应用状态或事件不一致。",
    "accounting_incomplete": "执行记录缺少必要信息。",
}


def object_if_ready(path):
    try:
        return read_object(path)
    except (OSError, ValueError):
        return {}


def recorded_steps(path):
    try:
        with path.open(encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.endswith("\n")]
    except (OSError, ValueError):
        return []


def frame_paths(case, evidence):
    if evidence.get("observations"):
        first, last = evidence["observations"][0], evidence["observations"][-1]
        try:
            paths = {
                "before": evidence_path(case, first["image"]),
                "after": evidence_path(case, last["image"]),
            }
            return {key: path for key, path in paths.items() if path.suffix == ".png"}
        except (KeyError, OSError, TypeError, ValueError):
            return {}
    initial = sorted((case / "runtime/initial_observation").glob("week7_frame_*.png"))
    if initial:
        try:
            return {"before": path_in(case, initial[0])}
        except (OSError, ValueError):
            pass
    return {}


def closeout_matches(directory, row):
    receipt = object_if_ready(directory / "receipt.json")
    try:
        ledger = directory / "runs.jsonl"
        return (
            receipt["rows"] == 1
            and receipt["bridge_exit"] == 0
            and receipt["source_unchanged"] is True
            and receipt["runs_sha256"] == digest(ledger)
            and recorded_steps(ledger) == [row]
        )
    except (KeyError, OSError):
        return False


def outcome_checks(case, row, evidence):
    initial = object_if_ready(case / "initial.json")
    if not row or not evidence or not initial:
        return None, None, None
    try:
        task = initial["task"]
        snapshot = evidence["application"]
        before = initial["app_snapshot"]
        same_app = task["task_id"] == "board-01" and snapshot["app"] == before["app"] == "board"
        screen = row["caller_final_ok"] is evidence["caller_final_ok"] is True
        app = (
            same_app
            and before["state"]["view"] == "board"
            and snapshot["state"]["view"] == "focus"
            and state_matches(snapshot["state"], task["expected_state"])
            and row["oracle_state_ok"] is evidence["state_ok"] is True
        )
        event = (
            same_app
            and before["events"] == []
            and any(
                item["event"] == "board_view_changed" and item["value"] == "focus"
                for item in snapshot["events"]
            )
            and row["oracle_event_order_ok"] is evidence["event_order_ok"] is True
        )
    except (KeyError, TypeError, ValueError):
        return False, False, False
    return screen, app, event


class Presenter:
    def __init__(self, output, node=None, playwright=None, replay=None):
        self.output = output
        self.node = node
        self.playwright = playwright
        self.replay = replay
        self.run_dir = replay.parent if replay else None
        self.process = None
        self.headed = None
        self.lock = Lock()

    def start(self, headed):
        with self.lock:
            if self.replay or (self.process and self.process.poll() is None):
                return False
            self.output.mkdir(parents=True, exist_ok=True)
            run_id = f"board_{datetime.now(UTC):%Y%m%d_%H%M%SZ}_{uuid4().hex[:8]}"
            directory = self.output / run_id
            command = [
                sys.executable,
                "-B",
                "-u",
                str(SCRIPTS / "week7_benchmark.py"),
                "--out",
                str(directory),
                "--node",
                str(self.node),
                "--playwright",
                str(self.playwright),
                "--task-id",
                "board-01",
                "--width",
                "1024",
                "--retest-candidate",
            ]
            if headed:
                command.extend(("--headed", "--visible-hold-seconds", "8"))
            with (self.output / (run_id + ".log")).open("xb") as log:
                process = subprocess.Popen(
                    command,
                    cwd=ROOT,
                    stdin=subprocess.DEVNULL,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            self.run_dir = directory
            self.process = process
            self.headed = headed
            return True

    def snapshot(self):
        with self.lock:
            return self._snapshot()

    def _snapshot(self):
        exit_code = self.process.poll() if self.process else None
        state = {
            "task": TASK,
            "mode": "replay" if self.replay else "live",
            "phase": "ready",
            "elapsed_seconds": None,
            "model_requests": None,
            "confirmed_actions": None,
            "model": None,
            "target": None,
            "event": None,
            "error": None,
            "frames": dict.fromkeys(("before", "after")),
            "checks": dict.fromkeys(("screen", "application", "event")),
            "headed": self.headed,
            "run_id": None,
            "can_start": not self.replay and (self.process is None or exit_code is not None),
        }
        if self.run_dir is None:
            return state, {}

        case = self.replay or (self.run_dir / CASE)
        row = object_if_ready(case / "row.json")
        evidence = object_if_ready(case / "evidence.json")
        initial = object_if_ready(case / "initial.json")
        campaign = object_if_ready(self.run_dir / "campaign.json")
        runtime = case / "runtime"
        child = runtime / "workflow/001_CALLER_GOAL"
        status = object_if_ready(child / "run_status.json")
        ledger = recorded_steps(child / "steps.jsonl")
        requests = recorded_steps(runtime / "transport_requests.jsonl")
        inputs = None
        try:
            receipts = (
                evidence["executor_receipts"]
                if evidence
                else [
                    item["action_result"]
                    for item in ledger
                    if item.get("action_result") is not None
                ]
            )
            if evidence or receipts:
                _, _, inputs = count_receipts(receipts)
        except (KeyError, TypeError, ValueError):
            pass
        stage = status.get("stage")
        phase = PHASES.get(stage, "observing" if initial else "starting")
        if stage == "observing":
            if status.get("actions_used"):
                phase = "verifying"
            elif status.get("planning_pass"):
                phase = "executing"
        screen, app, event_ok = outcome_checks(case, row, evidence)
        paths = frame_paths(case, evidence)
        completed = bool(self.replay or exit_code is not None)
        error = None
        if completed:
            passed = (
                exit_code in (None, 0)
                and row.get("status") == "success"
                and paths.keys() == {"before", "after"}
                and screen
                and app
                and event_ok
                and row.get("accounting_complete") is True
                and row.get("unconfirmed_actions") == 0
                and inputs is not None
                and inputs > 0
                and inputs == row.get("successful_input_actions")
                and closeout_matches(self.run_dir, row)
            )
            phase = "succeeded" if passed else "failed"
            if not passed:
                error = FAILURES.get(
                    row.get("error_category"), "演示未能完成核验。请查看本次运行日志和回执。"
                )
        elif row:
            phase = "verifying"
        frame_urls = dict.fromkeys(("before", "after"))
        for key, path in paths.items():
            frame_urls[key] = f"api/frame/{key}?v={path.stat().st_mtime_ns}"
        elapsed = row.get("elapsed_seconds")
        if elapsed is None:
            started = next(
                (
                    item.get("updated_at_utc")
                    for item in recorded_steps(runtime / "status_events.jsonl")
                    if item.get("event") == "started"
                ),
                None,
            )
            if started:
                elapsed = max(
                    0.0, (datetime.now(UTC) - datetime.fromisoformat(started)).total_seconds()
                )
        target = None
        if ledger:
            target = ((ledger[-1].get("resolved") or {}).get("action") or {}).get(
                "target_description"
            )
        events = (evidence.get("application") or {}).get("events") or []
        event = next(
            (item["event"] for item in events if item.get("event") == "board_view_changed"), None
        )
        state.update(
            phase=phase,
            elapsed_seconds=elapsed,
            run_id=self.run_dir.name,
            model_requests=row.get("model_requests", len(requests) if requests else None),
            model=(campaign.get("model") or {}).get("name"),
            confirmed_actions=inputs,
            target=target,
            event=event,
            error=error,
            frames=frame_urls,
            checks={"screen": screen, "application": app, "event": event_ok},
            headed=not initial["browser"]["headless"] if initial else self.headed,
        )
        return state, paths

    def stop(self):
        with self.lock:
            if self.process and self.process.poll() is None:
                self.process.terminate()
                try:
                    self.process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    self.process.kill()
                    self.process.wait(timeout=5)


class Handler(BaseHTTPRequestHandler):
    def reply(self, status, payload, content_type):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(payload)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; img-src 'self'; "
            "script-src 'self' 'unsafe-inline'; style-src 'self' 'unsafe-inline'; "
            "object-src 'none'; frame-ancestors 'none'; base-uri 'none'",
        )
        self.end_headers()
        self.wfile.write(payload)

    def reply_json(self, status, payload):
        self.reply(
            status,
            json.dumps(payload, ensure_ascii=False).encode(),
            "application/json; charset=utf-8",
        )

    def host_allowed(self):
        return self.headers.get("Host") == urlsplit(self.server.origin).netloc

    def do_GET(self):
        if not self.host_allowed():
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        if self.path == "/":
            self.reply(
                HTTPStatus.OK,
                (SCRIPTS / "week8_demo_dashboard.html").read_bytes(),
                "text/html; charset=utf-8",
            )
        elif self.path == "/api/state":
            state, _ = self.server.presenter.snapshot()
            self.reply_json(HTTPStatus.OK, state)
        elif urlsplit(self.path).path in {"/api/frame/before", "/api/frame/after"}:
            frame = urlsplit(self.path).path.rsplit("/", 1)[-1]
            state, frames = self.server.presenter.snapshot()
            if state["frames"].get(frame) == self.path.removeprefix("/"):
                self.reply(HTTPStatus.OK, frames[frame].read_bytes(), "image/png")
            else:
                self.send_error(HTTPStatus.NOT_FOUND)
        else:
            self.send_error(HTTPStatus.NOT_FOUND)

    def do_POST(self):
        if self.path != "/api/start":
            self.send_error(HTTPStatus.NOT_FOUND)
            return
        if not self.host_allowed() or self.headers.get("Origin") != self.server.origin:
            self.send_error(HTTPStatus.FORBIDDEN)
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if self.headers.get_content_type() != "application/json" or not 2 <= length <= 256:
                raise ValueError
            body = json.loads(self.rfile.read(length))
            if (
                not isinstance(body, dict)
                or set(body) != {"headed"}
                or type(body["headed"]) is not bool
            ):
                raise ValueError
        except (TypeError, ValueError):
            self.reply_json(HTTPStatus.BAD_REQUEST, {"error": "无法读取演示启动参数。"})
            return
        try:
            started = self.server.presenter.start(body["headed"])
        except OSError:
            self.reply_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": "无法启动本地评测进程。"})
            return
        status = HTTPStatus.ACCEPTED if started else HTTPStatus.CONFLICT
        self.reply_json(
            status, {"started": started, "error": None if started else "当前不能启动新演示。"}
        )

    def log_message(self, format, *args):
        return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--node", type=Path)
    parser.add_argument("--playwright", type=Path)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs/week8-demo")
    parser.add_argument("--replay", type=Path, help="existing board-01_1024x768_a01 case directory")
    parser.add_argument(
        "--port", type=int, default=0, help="loopback port, 0 selects an available port"
    )
    parser.add_argument(
        "--no-open", action="store_true", help="print the URL without opening a browser"
    )
    args = parser.parse_args()
    replay = args.replay.resolve() if args.replay else None
    if replay:
        if replay.name != CASE or not (replay / "row.json").is_file():
            parser.error(f"--replay expects a completed {CASE} case directory")
    elif not (args.node and args.node.is_file() and args.playwright and args.playwright.is_dir()):
        parser.error("live mode requires a Node executable and the Playwright module directory")
    presenter = Presenter(
        args.out.resolve(),
        args.node.resolve() if args.node else None,
        args.playwright.resolve() if args.playwright else None,
        replay,
    )
    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        server.presenter = presenter
        server.origin = f"http://127.0.0.1:{server.server_port}"
        print(server.origin + "/", flush=True)
        if not args.no_open:
            webbrowser.open(server.origin + "/")
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            presenter.stop()


if __name__ == "__main__":
    main()
