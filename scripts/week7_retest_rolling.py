"""Run one exploratory hard-task repeat with the existing rolling protocol."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import week7_audit as audit
import week7_benchmark as benchmark


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--node", type=Path, required=True)
    parser.add_argument("--playwright", type=Path, required=True)
    args = parser.parse_args()
    out = args.out.resolve()
    size = (1600, 900)
    task = next(
        task
        for task, viewport in audit.load_tasks()
        if task["task_id"] == "travel-05" and viewport == size
    )
    own_file = Path(__file__).resolve()
    launcher_sha = benchmark.sha(own_file)
    argv = [
        str(own_file),
        "--retest-candidate",
        "--out",
        str(out),
        "--node",
        str(args.node),
        "--playwright",
        str(args.playwright),
        "--task-id",
        task["task_id"],
        "--width",
        str(size[0]),
    ]
    with patch.object(sys, "argv", argv), patch.dict(benchmark.PROTOCOL, hard="rolling_actions"):
        benchmark.main()

    receipt = audit.read_object(out / "receipt.json")
    contract = audit.read_object(out / "campaign.json")
    raw_runs = (out / "runs.jsonl").read_bytes()
    rows = [audit.decode(line) for line in raw_runs.splitlines()]
    audit.require(
        receipt["bridge_exit"] == 0
        and receipt["source_unchanged"] is True
        and len(rows) == receipt["rows"] == 1
        and benchmark.sha(out / "runs.jsonl") == receipt["runs_sha256"]
        and benchmark.sha(own_file) == launcher_sha,
        "exploratory receipt mismatch",
    )
    audit.require(
        contract["budgets_by_difficulty"] == audit.BUDGETS
        and contract["model"]["digest"] == audit.MODEL_DIGEST
        and contract["schedule"] == [{"task_id": task["task_id"], "size": list(size)}],
        "exploratory schedule or fixed setting mismatch",
    )
    with patch.dict(audit.PROTOCOLS, hard="rolling_actions"):
        facts = audit.check_case(
            out,
            task,
            size,
            rows[0],
            audit.utc_time(receipt["completed_utc"], "campaign completion"),
        )
    benchmark.dump(
        out / "rolling_audit.json",
        {
            "launcher_sha256": launcher_sha,
            "runs_sha256": receipt["runs_sha256"],
            "case": facts,
            "comparison": "bounded ROI OCR with existing rolling_actions; hard semantic path unused",
        },
    )


if __name__ == "__main__":
    main()
