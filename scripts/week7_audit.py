"""Audit a completed Week 7 campaign from its saved evidence, without executing it."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import struct
import zlib
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
TASKS = ROOT / "Document/Week7/tasks.json"
RESOLUTIONS = ((1024, 768), (1600, 900))
PROTOCOLS = {"easy": "rolling_actions", "medium": "rolling_actions", "hard": "semantic_subtasks"}
BUDGETS = {"easy": [4, 4, 110], "medium": [7, 7, 205], "hard": [12, 14, 410]}
MODEL = "qwen3-vl:8b-instruct"
MODEL_DIGEST = "70e58e37beb15464e19aa903dedb2cba828b89c0fb186f75ff2738c7347b96eb"
BLOCKED_STATUSES = {"blocked", "needs_clarification", "refused"}
INPUT_TYPES = {"click", "double_click", "move", "scroll", "type_text", "key_press"}
SOURCE_FILES = {
    "Document/Week7/tasks.json", "configs/week6_role_models.yaml", "scripts/week7_benchmark.py",
    "scripts/week7_browser_bridge.cjs", "scripts/week7_fixtures.html",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def unique_keys(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key {key!r}")
        result[key] = value
    return result


def reject_constant(value):
    raise ValueError(f"invalid JSON constant {value}")


def decode(raw):
    return json.loads(raw, object_pairs_hook=unique_keys, parse_constant=reject_constant)


def read_object(path):
    value = decode(path.read_bytes())
    require(isinstance(value, dict), f"{path.name} must be a JSON object")
    return value


def same(left, right):
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def count(value, field):
    require(type(value) is int and value >= 0, f"{field} must be a nonnegative integer")
    return value


def measured_time(value, field):
    require(type(value) in (int, float) and math.isfinite(value) and value >= 0,
            f"{field} must be finite and nonnegative")
    return value


def utc_time(value, field):
    parsed = datetime.fromisoformat(value)
    require(parsed.tzinfo is not None and parsed.utcoffset() == UTC.utcoffset(parsed), f"{field} must be UTC")
    return parsed


def digest(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def path_in(directory, path):
    real = path.resolve(strict=True)
    require(real.is_relative_to(directory), f"reference leaves {directory.name}")
    require(real.is_file(), f"not a file: {path.name}")
    return real


def evidence_path(case, reference):
    # Recorded Windows paths are absolute. Rebase only their case-local suffix so
    # the same evidence can be audited if the campaign directory has been moved.
    require(isinstance(reference, str) and bool(reference), "missing evidence path")
    normalized = reference.replace("\\", "/")
    parts = PurePosixPath(normalized).parts
    absolute = normalized.startswith("/") or re.match(r"^[A-Za-z]:/", normalized)
    require(absolute and parts.count(case.name) == 1 and ".." not in parts, "invalid evidence path")
    suffix = parts[parts.index(case.name) + 1:]
    require(len(suffix) >= 2 and suffix[0] == "runtime", "evidence path is outside the case runtime")
    return path_in(case, case.joinpath(*suffix))


def png_size(path):
    with path.open("rb") as handle:
        header = handle.read(33)
    require(len(header) == 33 and header[:16] == b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR",
            f"invalid PNG header: {path.name}")
    require(zlib.crc32(header[12:29]) == int.from_bytes(header[29:33], "big"),
            f"invalid PNG IHDR checksum: {path.name}")
    return struct.unpack(">II", header[16:24])


def check_sources(pins):
    expected_paths = SOURCE_FILES | {p.relative_to(ROOT).as_posix() for p in ROOT.glob("src/gui_agent/**/*.py")}
    require(isinstance(pins, dict) and set(pins) == expected_paths, "source pin set does not match the checkout")
    mismatches = []
    for name, expected in sorted(pins.items()):
        path = path_in(ROOT, ROOT / name)
        if digest(path) != expected:
            mismatches.append(name)
    require(not mismatches, f"source SHA-256 mismatch: {', '.join(mismatches)}")
    return len(pins)


def load_tasks():
    suite = read_object(TASKS)
    require(suite["schema"] == "week7.tasks.v1", "unexpected task schema")
    sizes = tuple((entry["width"], entry["height"]) for entry in suite["resolutions"])
    require(sizes == RESOLUTIONS, "unexpected task resolutions")
    tasks = suite["tasks"]
    require(len(tasks) == 20 and len({task["task_id"] for task in tasks}) == 20, "expected 20 unique tasks")
    require(Counter(task["app"] for task in tasks) == dict.fromkeys(("inventory", "travel", "board", "catalogue"), 5),
            "expected five tasks from each of the four applications")
    return [(task, size) for index, task in enumerate(tasks)
            for size in (sizes if index % 2 == 0 else sizes[::-1])]


def state_matches(state, expected):
    return all(key in state and same(state[key], value) for key, value in expected.items())


def application_snapshot(snapshot, task):
    require(snapshot["app"] == task["app"] and snapshot["variant"] == task["initial"]["variant"],
            "application or variant in snapshot differs from the task")
    state, events = snapshot["state"], snapshot["events"]
    require(isinstance(state, dict) and bool(state) and isinstance(events, list), "invalid application snapshot")
    for index, event in enumerate(events, start=1):
        require(type(event["seq"]) is int and event["seq"] == index and isinstance(event["event"], str)
                and isinstance(event["stage"], str), "invalid application event sequence")
    if events:
        require(events[-1]["stage"] == state["stage"], "application state and last event have different stages")
    return state, events


def count_receipts(receipts):
    require(isinstance(receipts, list), "executor receipts must be an array")
    errors = inputs = 0
    for receipt in receipts:
        successful, dry_run = receipt["success"], receipt["dry_run"]
        require(type(successful) is bool and type(dry_run) is bool, "invalid executor receipt status")
        action = receipt["action"]["action_type"]
        if not successful:
            errors += 1
        elif not dry_run and action != "wait":
            require(action in INPUT_TYPES, f"successful input is outside the browser allowlist: {action}")
            inputs += 1
    return len(receipts), errors, inputs


def verdict(runtime, caller, oracle, actions, errors, inputs, elapsed, timeout):
    status = runtime["status"]
    accounting = runtime["accounting_complete"]
    unknown = count(runtime["unconfirmed_action_attempts"], "unconfirmed_action_attempts")
    require(type(accounting) is bool and isinstance(status, str) and status != "cancelled", "invalid runtime completion")
    if status == "succeeded" and caller and oracle and accounting and unknown == 0 and inputs > 0:
        return "success", None
    outcome = "blocked" if status in BLOCKED_STATUSES else "failure"
    if not accounting:
        return outcome, "accounting_incomplete"
    if unknown:
        return outcome, "unconfirmed_input"
    if status == "succeeded" or oracle:
        return outcome, "oracle_disagreement"
    if elapsed >= timeout or "deadline" in runtime["error"].casefold():
        return outcome, "time_budget"
    if errors:
        return outcome, "executor_error"
    return outcome, "goal_incomplete" if actions else "planning_or_precondition"


def check_captures(case, evidence, size):
    seen = set()
    observations = evidence["observations"]
    require(isinstance(observations, list), "observations must be an array")
    observation_errors = 0
    for observation in observations:
        path = evidence_path(case, observation["image"])
        require(path not in seen, f"repeated screenshot reference: {path.name}")
        require(png_size(path) == size, f"PNG viewport mismatch: {path.name}")
        seen.add(path)
        measured_time(observation["ms"], "observation ms")
        require(isinstance(observation["errors"], list), "observation errors must be an array")
        observation_errors += bool(observation["errors"])
    return seen, observation_errors


def check_final_capture(case, runtime, captures, size, key, expected_text):
    path = evidence_path(case, runtime["final_observation_reference"])
    frame = read_object(path)
    screen = frame["screen_info"]
    require((screen["screenshot_width"], screen["screenshot_height"]) == size
            and (screen["control_width"], screen["control_height"]) == size,
            "successful final observation uses inconsistent dimensions")
    expected_scope = f"week7-fixture:{key}"
    require(frame["window_id"] == expected_scope and frame["foreground_stable"] is True and not frame["errors"],
            "successful final observation is outside the fixture scope or has perception errors")
    require(evidence_path(case, frame["image_path"]) in captures, "successful final screenshot is not in the observation evidence")
    verification = runtime["final_verification"]["evidence"]
    require(verification["observation_id"] == frame["observation_id"]
            and same(verification["expect_text"], expected_text), "final verification does not reference the frozen check and frame")
    observed_text = [element["text"] for element in frame["elements"] if element["text"]]
    observed_text.extend([frame["window_title"], frame["window_class"]])
    haystack = " ".join(part for part in observed_text if part).casefold()
    require(all(needle.casefold() in haystack for needle in expected_text), "final recorded screen text does not support a pass")


def check_case(directory, task, size, row, completion):
    width, height = size
    key = f"{task['task_id']}:{width}x{height}"
    stem = key.replace(":", "_")
    case_name = row["case_directory"]
    require(re.fullmatch(re.escape(stem) + r"_a[0-9]{2,}", case_name) is not None
            and int(case_name.rsplit("_a", 1)[1]) > 0, "invalid case directory name")
    case = (directory / case_name).resolve(strict=True)
    require(case.parent == directory and case.name == case_name, "case directory is outside the campaign")
    require(same(row, read_object(case / "row.json")), "case row differs from runs.jsonl")
    initial = read_object(case / "initial.json")
    evidence = read_object(case / "evidence.json")
    runtime = read_object(case / "runtime_result.json")
    protocol = PROTOCOLS[task["difficulty"]]
    require(same(initial["task"], task), "initial case task differs from the frozen suite")
    require(initial["protocol"] == protocol and runtime["decomposition_protocol_mode"] == protocol
            and runtime["workflow_id"] == task["task_id"], "runtime task or protocol mismatch")
    browser = initial["browser"]
    require(same([browser["width"], browser["height"], browser["dpr"], browser["headless"]],
                 [width, height, 1, True]) and isinstance(browser["version"], str) and browser["version"],
            "browser dimensions, DPR, headless mode or version missing or incorrect")
    require(utc_time(initial["started_utc"], "case start") <= utc_time(row["recorded_utc"], "case recorded") <= completion,
            "case timestamps are outside the recorded run order")

    before, before_events = application_snapshot(initial["app_snapshot"], task)
    after, events = application_snapshot(evidence["application"], task)
    require(not before_events and before["stage"] == task["initial"]["variant"]
            and not state_matches(before, task["expected_state"]), "task did not start in a clean, unsatisfied state")
    if not events:
        require(same(before, after), "application state changed without an event")
    state_ok = state_matches(after, task["expected_state"])
    actual_events = iter(event["event"] for event in events)
    events_ok = all(any(actual == expected for actual in actual_events) for expected in task["expected_events"])
    final = runtime["final_verification"]
    caller = final is not None and final["outcome"] == "passed"
    for field, value in {"state_ok": state_ok, "event_order_ok": events_ok, "caller_final_ok": caller}.items():
        require(evidence[field] is value, f"{field} differs from the recomputed verdict")

    actions, errors, inputs = count_receipts(evidence["executor_receipts"])
    elapsed = measured_time(row["elapsed_seconds"], "case elapsed_seconds")
    measured_time(runtime["elapsed_ms"], "runtime elapsed_ms")
    max_actions, max_requests, timeout = BUDGETS[task["difficulty"]]
    planning = count(runtime["planning_calls"], "planning_calls")
    requests = count(runtime["model_requests"], "model_requests")
    require(planning <= max_requests and requests <= max_requests, "runtime calls exceed their configured budget")
    outcomes = {verdict(runtime, caller, state_ok and events_ok, actions, errors, inputs, elapsed + offset, timeout)
                for offset in (-0.0000005, 0.0000005)}
    require((row["status"], row["error_category"]) in outcomes, "row status or failure category does not match evidence")
    derived = {"task_id": task["task_id"], "app": task["app"], "difficulty": task["difficulty"],
               "width": width, "height": height, "protocol": protocol, "runtime_status": runtime["status"],
               "runtime_error": runtime["error"], "caller_final_ok": caller, "oracle_state_ok": state_ok,
               "oracle_event_order_ok": events_ok, "accounting_complete": runtime["accounting_complete"],
               "unconfirmed_actions": runtime["unconfirmed_action_attempts"], "planning_calls": planning,
               "model_requests": requests, "attempted_actions": actions, "action_errors": errors,
               "successful_input_actions": inputs, "browser_version": browser["version"]}
    for field, value in derived.items():
        require(same(row[field], value), f"row {field} differs from case evidence")
    captures, observation_errors = check_captures(case, evidence, size)
    if row["status"] == "success":
        require(actions <= max_actions, "successful case exceeds its action budget")
        check_final_capture(case, runtime, captures, size, key, task["expect_text"])
    return {"key": key, "case_directory": case_name, "status": row["status"],
            "elapsed_seconds": elapsed, "error_category": row["error_category"], "observations_with_errors": observation_errors,
            "png_headers_checked": len(captures), **derived}


def audit(directory):
    report = {"schema_version": "week7.campaign.audit.v1", "campaign": str(directory),
              "audited_utc": datetime.now(UTC).isoformat(), "valid": False, "scheduled_cases": 40,
              "run_rows": 0, "validated_cases": 0, "source_files_verified": 0, "audit_failures": [], "cases": []}
    failures = report["audit_failures"]
    exceptions = (KeyError, TypeError, ValueError, OSError, AttributeError, OverflowError)
    try:
        schedule = load_tasks()
        require(not (directory / "active.lock").exists(), "campaign still has an active lock")
        contract = read_object(directory / "campaign.json")
        receipt = read_object(directory / "receipt.json")
        completion = utc_time(receipt["completed_utc"], "campaign completion")
        expected_schedule = [{"task_id": task["task_id"], "size": list(size)} for task, size in schedule]
        require(same(contract["schedule"], expected_schedule), "campaign schedule is not the complete frozen 20-by-2 sequence")
        require(same(contract["protocol_by_difficulty"], PROTOCOLS) and same(contract["budgets_by_difficulty"], BUDGETS),
                "unexpected protocol or budget mapping")
        require(contract["model"]["name"] == MODEL and contract["model"]["digest"] == MODEL_DIGEST,
                "recorded model does not match the pinned baseline")
        require(contract["condition"] == "isolated Edge headless browser viewport, DPR 1; no operating-system input"
                and contract["visual_candidate_details"] is False, "unexpected measurement condition")
        require(count(receipt["bridge_exit"], "bridge_exit") == 0 and receipt["source_unchanged"] is True,
                "campaign receipt does not establish normal exit and unchanged sources")
        raw = (directory / "runs.jsonl").read_bytes()
        report["runs_sha256"] = hashlib.sha256(raw).hexdigest()
        require(report["runs_sha256"] == receipt["runs_sha256"], "runs.jsonl hash differs from the receipt")
        report["source_files_verified"] = check_sources(contract["source_sha256"])
        rows = [decode(line) for line in raw.splitlines()]
        report["run_rows"] = len(rows)
        require(len(rows) == len(schedule) == count(receipt["rows"], "receipt rows"), "run or receipt count differs from schedule")
        require(all(isinstance(row, dict) for row in rows), "runs.jsonl contains a non-object row")
        require([{"task_id": row["task_id"], "size": [row["width"], row["height"]]} for row in rows] == expected_schedule,
                "run rows do not cover the expected schedule in order")
        on_disk = {path.parent.name for path in directory.glob("*_a*/row.json")}
        require(on_disk == {row["case_directory"] for row in rows}, "completed case directories do not match the campaign rows")
    except exceptions as error:
        failures.append({"key": "campaign", "error": str(error)})
        return report

    for (task, size), row in zip(schedule, rows, strict=True):
        try:
            report["cases"].append(check_case(directory, task, size, row, completion))
        except exceptions as error:
            failures.append({"key": f"{task['task_id']}:{size[0]}x{size[1]}", "error": str(error)})
    cases = report["cases"]
    report["validated_cases"] = len(cases)
    report["browser_versions"] = sorted({case["browser_version"] for case in cases})
    if len(report["browser_versions"]) > 1:
        failures.append({"key": "campaign", "error": "browser version changed across cases"})
    statuses = Counter(case["status"] for case in cases)
    report["case_status_counts"] = {status: statuses[status] for status in ("success", "failure", "blocked")}
    report["failed_case_keys"] = [case["key"] for case in cases if case["status"] != "success"]
    for field in ("attempted_actions", "action_errors", "successful_input_actions", "unconfirmed_actions",
                  "png_headers_checked", "observations_with_errors"):
        report[field] = sum(case[field] for case in cases)
    report["valid"] = not failures
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    with args.out.open("x", encoding="utf-8", newline="\n") as output:
        result = audit(args.campaign.resolve())
        json.dump(result, output, ensure_ascii=False, indent=2, allow_nan=False)
        output.write("\n")
    print(f"Audited {result.get('validated_cases', 0)}/{result['scheduled_cases']} cases, "
          f"{len(result['audit_failures'])} evidence failures")
    return 0 if result["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
