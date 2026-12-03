"""Recompute the paired Week 7 retest results from four completed campaigns."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import fmean, median

import week7_audit as baseline

ROOT = Path(__file__).resolve().parents[1]
TASK_IDS = ("inventory-01", "travel-05", "board-01", "catalogue-03")
SIZE = (1600, 900)
CAMPAIGNS = {
    "baseline": ("baseline_001", "baseline_002"),
    "candidate": ("candidate_001", "candidate_002"),
}
BENCHMARK = "scripts/week7_benchmark.py"
CANDIDATE_SOURCES = {"scripts/week7_retest_ocr.py", "scripts/week7_retest_semantic.py"}
STRATEGY = "ocr-and-predicate-schema-v1"
CONDITION = "isolated Edge headless browser viewport, DPR 1; no operating-system input"
SCHEDULE = [{"task_id": task_id, "size": list(SIZE)} for task_id in TASK_IDS]
HELD_KEYS = {
    "model",
    "schedule",
    "protocol_by_difficulty",
    "budgets_by_difficulty",
    "condition",
    "visual_candidate_details",
    "node",
    "playwright",
}
ERRORS = (OSError, ValueError, KeyError, TypeError, AttributeError, OverflowError)


def check_pins(root, pins, arm):
    expected = baseline.SOURCE_FILES | {
        path.relative_to(root).as_posix() for path in root.glob("src/gui_agent/**/*.py")
    }
    if arm == "candidate":
        expected |= CANDIDATE_SOURCES
    baseline.require(
        isinstance(pins, dict) and set(pins) == expected,
        f"source pin set differs from {arm} checkout",
    )
    mismatches = [
        name
        for name, pin in sorted(pins.items())
        if baseline.digest(baseline.path_in(root, root / name)) != pin
    ]
    baseline.require(not mismatches, "source SHA-256 mismatch: " + ", ".join(mismatches))


def check_contract(contract, arm):
    expected = HELD_KEYS | {"source_sha256"}
    if arm == "candidate":
        expected.add("retest_strategy")
        baseline.require(
            contract.get("retest_strategy") == STRATEGY, "unexpected candidate strategy"
        )
    baseline.require(set(contract) == expected, f"unexpected {arm} campaign fields")
    baseline.require(
        baseline.same(contract["schedule"], SCHEDULE),
        "campaign does not use the four frozen cases in order",
    )
    baseline.require(
        baseline.same(contract["protocol_by_difficulty"], baseline.PROTOCOLS)
        and baseline.same(contract["budgets_by_difficulty"], baseline.BUDGETS),
        "protocol or budget differs from baseline",
    )
    model = contract["model"]
    baseline.require(
        model["name"] == baseline.MODEL and model["digest"] == baseline.MODEL_DIGEST,
        "model differs from the pinned Week 7 baseline",
    )
    baseline.require(
        contract["condition"] == CONDITION and contract["visual_candidate_details"] is False,
        "measurement condition differs from baseline",
    )
    for field in ("node", "playwright"):
        baseline.require(
            isinstance(contract[field], str) and bool(contract[field]),
            f"missing pinned {field} path",
        )


def verify_campaign(directory, checkout, arm, tasks):
    baseline.require(not (directory / "active.lock").exists(), "campaign still has an active lock")
    contract_path = directory / "campaign.json"
    receipt_path = directory / "receipt.json"
    contract = baseline.read_object(contract_path)
    receipt = baseline.read_object(receipt_path)
    check_contract(contract, arm)
    check_pins(checkout, contract["source_sha256"], arm)
    completed = baseline.utc_time(receipt["completed_utc"], "campaign completion")
    baseline.require(
        baseline.count(receipt["bridge_exit"], "bridge_exit") == 0
        and receipt["source_unchanged"] is True,
        "receipt does not establish normal bridge exit and unchanged sources",
    )
    raw = (directory / "runs.jsonl").read_bytes()
    ledger_sha = hashlib.sha256(raw).hexdigest()
    baseline.require(
        ledger_sha == receipt["runs_sha256"], "run ledger SHA-256 differs from receipt"
    )
    rows = [baseline.decode(line) for line in raw.splitlines()]
    baseline.require(
        len(rows) == baseline.count(receipt["rows"], "receipt rows") == len(TASK_IDS),
        "campaign must contain exactly four completed cases",
    )
    baseline.require(
        all(isinstance(row, dict) for row in rows), "run ledger contains a non-object row"
    )
    actual = [{"task_id": row["task_id"], "size": [row["width"], row["height"]]} for row in rows]
    baseline.require(
        baseline.same(actual, SCHEDULE), "run ledger order differs from campaign schedule"
    )
    folders = {
        path.name
        for path in directory.iterdir()
        if path.is_dir() and re.fullmatch(r".+_\d+x\d+_a\d+", path.name)
    }
    ledger_folders = {row["case_directory"] for row in rows}
    baseline.require(
        len(ledger_folders) == len(TASK_IDS) and folders == ledger_folders,
        "case directories differ from the four ledger entries",
    )

    cases = []
    previous = None
    for row in rows:
        case = baseline.check_case(directory, tasks[row["task_id"]], SIZE, row, completed)
        folder = directory / row["case_directory"]
        initial = baseline.read_object(folder / "initial.json")
        start = baseline.utc_time(initial["started_utc"], "case start")
        baseline.require(
            previous is None or previous <= start, "cases overlap or are out of time order"
        )
        previous = baseline.utc_time(row["recorded_utc"], "case recorded")
        evidence = baseline.read_object(folder / "evidence.json")
        case.update(
            {
                "started_utc": initial["started_utc"],
                "recorded_utc": row["recorded_utc"],
                "final_state": evidence["application"]["state"],
                "events": evidence["application"]["events"],
            }
        )
        cases.append(case)

    return {
        "arm": arm,
        "repeat": int(directory.name.rsplit("_", 1)[1]),
        "directory": str(directory),
        "checkout": str(checkout),
        "campaign_sha256": baseline.digest(contract_path),
        "receipt_sha256": baseline.digest(receipt_path),
        "runs_sha256": ledger_sha,
        "completed_utc": receipt["completed_utc"],
        "bridge_exit": receipt["bridge_exit"],
        "source_unchanged": receipt["source_unchanged"],
        "source_files_verified": len(contract["source_sha256"]),
        "strategy": contract.get("retest_strategy"),
        "cases": cases,
    }, contract


def check_comparability(campaigns, contracts, baseline_root):
    reference = contracts["baseline_001"]
    baseline_pins = reference["source_sha256"]
    candidate_pins = contracts["candidate_001"]["source_sha256"]
    fixed_pins = set(baseline_pins) - {BENCHMARK}
    for name, contract in contracts.items():
        baseline.require(
            all(baseline.same(reference[key], contract[key]) for key in HELD_KEYS),
            f"{name} differs on a held-fixed campaign field",
        )
        expected = baseline_pins if name.startswith("baseline_") else candidate_pins
        baseline.require(
            baseline.same(expected, contract["source_sha256"]),
            f"source pins changed between repeats of {name.split('_')[0]}",
        )
    baseline.require(
        all(candidate_pins.get(path) == baseline_pins[path] for path in fixed_pins),
        "a production, configuration, task or fixture source differs between arms",
    )
    baseline.require(
        candidate_pins[BENCHMARK] != baseline_pins[BENCHMARK],
        "candidate benchmark SHA-256 matches the baseline",
    )
    core_audit = "scripts/week7_audit.py"
    audit_pin = baseline.digest(baseline.path_in(ROOT, ROOT / core_audit))
    baseline.require(
        baseline.digest(baseline.path_in(baseline_root, baseline_root / core_audit)) == audit_pin,
        "the reused Week 7 case audit differs from the baseline checkout",
    )
    versions = {case["browser_version"] for group in campaigns.values() for case in group["cases"]}
    baseline.require(len(versions) == 1, "browser version changed across campaigns")
    return {
        **{key: reference[key] for key in sorted(HELD_KEYS)},
        "browser_version": next(iter(versions)),
        "reused_case_audit_sha256": audit_pin,
        "identical_pinned_sources": len(fixed_pins),
        "baseline_benchmark_sha256": baseline_pins[BENCHMARK],
        "candidate_benchmark_sha256": candidate_pins[BENCHMARK],
        "candidate_module_sha256": {
            path: candidate_pins[path] for path in sorted(CANDIDATE_SOURCES)
        },
    }


def summarize(cases):
    statuses = Counter(case["status"] for case in cases)
    elapsed = [case["elapsed_seconds"] for case in cases]
    return {
        "cases": len(cases),
        "status_counts": {status: statuses[status] for status in ("success", "failure", "blocked")},
        "success_rate": statuses["success"] / len(cases),
        "mean_elapsed_seconds": fmean(elapsed),
        "median_elapsed_seconds": median(elapsed),
        "total_model_requests": sum(case["model_requests"] for case in cases),
        "mean_model_requests": fmean(case["model_requests"] for case in cases),
        "attempted_actions": sum(case["attempted_actions"] for case in cases),
        "action_errors": sum(case["action_errors"] for case in cases),
    }


def comparison(campaigns):
    by_arm = {
        arm: [case for name in names for case in campaigns[name]["cases"]]
        for arm, names in CAMPAIGNS.items()
    }
    pairs = []
    for task_id in TASK_IDS:
        for first, second in zip(CAMPAIGNS["baseline"], CAMPAIGNS["candidate"], strict=True):
            old, new = (
                next(case for case in campaigns[name]["cases"] if case["task_id"] == task_id)
                for name in (first, second)
            )
            pairs.append(
                {
                    "task_id": task_id,
                    "baseline_campaign": first,
                    "candidate_campaign": second,
                    "baseline_status": old["status"],
                    "candidate_status": new["status"],
                    "baseline_elapsed_seconds": old["elapsed_seconds"],
                    "candidate_elapsed_seconds": new["elapsed_seconds"],
                    "baseline_model_requests": old["model_requests"],
                    "candidate_model_requests": new["model_requests"],
                    "success_delta": int(new["status"] == "success")
                    - int(old["status"] == "success"),
                    "elapsed_seconds_delta": round(
                        new["elapsed_seconds"] - old["elapsed_seconds"], 6
                    ),
                    "model_requests_delta": new["model_requests"] - old["model_requests"],
                }
            )
    return {
        "arm_metrics": {arm: summarize(cases) for arm, cases in by_arm.items()},
        "task_metrics": {
            task_id: {
                arm: summarize([case for case in cases if case["task_id"] == task_id])
                for arm, cases in by_arm.items()
            }
            for task_id in TASK_IDS
        },
        "pairs": pairs,
        "metric_scope": "Descriptive retest of four selected tasks at one viewport. "
        "Timing includes all outcomes. Paired deltas are candidate minus baseline.",
    }


def audit(baseline_root, runs_root):
    report = {
        "schema_version": "week7.retest.audit.v1",
        "audited_utc": datetime.now(UTC).isoformat(),
        "valid": False,
        "expected_cases": len(TASK_IDS) * sum(map(len, CAMPAIGNS.values())),
        "validated_cases": 0,
        "audit_failures": [],
        "campaigns": {},
    }
    errors = report["audit_failures"]
    campaigns = report["campaigns"]
    contracts = {}
    try:
        baseline.require(
            baseline_root.is_dir() and baseline_root != ROOT,
            "a distinct baseline checkout is required",
        )
        tasks = {task["task_id"]: task for task, size in baseline.load_tasks() if size == SIZE}
    except ERRORS as error:
        errors.append({"scope": "inputs", "error": str(error)})
        return report
    for arm, names in CAMPAIGNS.items():
        checkout = baseline_root if arm == "baseline" else ROOT
        for name in names:
            try:
                directory = (runs_root / name).resolve(strict=True)
                baseline.require(
                    directory.parent == runs_root and directory.name == name,
                    "campaign directory is outside the runs root",
                )
                campaigns[name], contracts[name] = verify_campaign(directory, checkout, arm, tasks)
            except ERRORS as error:
                errors.append({"scope": name, "error": str(error)})
    report["validated_cases"] = sum(len(campaign["cases"]) for campaign in campaigns.values())
    if errors:
        return report
    try:
        report["held_fixed"] = check_comparability(campaigns, contracts, baseline_root)
        report.update(comparison(campaigns))
    except ERRORS as error:
        errors.append({"scope": "paired comparison", "error": str(error)})
        return report
    report["valid"] = True
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--runs-root", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    runs_root = args.runs_root.resolve()
    output = args.out.resolve()
    if any(
        output.is_relative_to((runs_root / name).resolve())
        for names in CAMPAIGNS.values()
        for name in names
    ):
        parser.error("audit output must be outside the four campaign directories")
    report = audit(args.baseline_root.resolve(), runs_root)
    try:
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(report, stream, ensure_ascii=False, allow_nan=False, indent=2)
            stream.write("\n")
    except OSError as error:
        parser.exit(1, f"{error}\n")
    print(f"{report['validated_cases']}/{report['expected_cases']} validated cases")
    for failure in report["audit_failures"]:
        print(f"{failure['scope']}: {failure['error']}")
    return 0 if report["valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
