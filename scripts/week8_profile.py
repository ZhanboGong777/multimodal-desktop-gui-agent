"""Repeat one local demo task and save its runtime and model request times."""

import argparse
import json
import subprocess
import sys
import urllib.request
from pathlib import Path

from week7_benchmark import ENDPOINT, MODEL_DIGEST, ROOT, dump
from week8_preflight import preflight


def model_loaded():
    """Observe Ollama before each run without loading or unloading any model."""
    try:
        with urllib.request.urlopen(f"{ENDPOINT}/api/ps", timeout=5) as response:
            models = json.load(response)["models"]
        return any(model.get("digest") == MODEL_DIGEST for model in models)
    except (OSError, ValueError, KeyError, TypeError):
        return None


def collect_run(out, directory, entry):
    results = directory / "runs.jsonl"
    if not results.is_file():
        return
    (row,) = [json.loads(line) for line in results.read_text(encoding="utf-8").splitlines()]
    records = directory / row["case_directory"] / "runtime" / "transport_requests.jsonl"
    requests = (
        [json.loads(line) for line in records.read_text(encoding="utf-8").splitlines()]
        if records.is_file()
        else []
    )
    timed = [record["elapsed_ms"] for record in requests if "elapsed_ms" in record]
    entry.update(
        status=row["status"],
        seconds=row["elapsed_seconds"],
        model_requests=row["model_requests"],
        actions=row["attempted_actions"],
        measured_request_records=len(timed),
        model_http_seconds=round(sum(timed) / 1000, 3) if timed else None,
        caller_final_ok=row["caller_final_ok"],
        oracle_state_ok=row["oracle_state_ok"],
        oracle_event_order_ok=row["oracle_event_order_ok"],
        row=(directory / "runs.jsonl").relative_to(out).as_posix(),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="New evidence directory")
    parser.add_argument("--node", type=Path)
    parser.add_argument("--playwright", type=Path)
    parser.add_argument("--width", type=int, default=1024, choices=(1024, 1600))
    args = parser.parse_args()
    checked = preflight(args.node, args.playwright)
    if not checked["ok"]:
        print(json.dumps(checked, ensure_ascii=False))
        return 2
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    results = {"task": "board-01", "width": args.width, "runs": []}
    for i in range(1, 3):
        stem = f"run_{i:02d}"
        directory = out / stem
        entry = {"ollama_resident_before": model_loaded(), "log": f"{stem}.log"}
        command = [
            sys.executable, "-X", "utf8", "-u", str(ROOT / "scripts/week7_benchmark.py"),
            "--task-id", "board-01", "--width", str(args.width), "--retest-candidate",
            "--node", checked["node"], "--playwright", checked["playwright"],
            "--out", str(directory),
        ]
        with (out / entry["log"]).open("wb") as stream:
            entry["exit_code"] = subprocess.run(
                command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT, check=False,
            ).returncode
        collect_run(out, directory, entry)
        results["runs"].append(entry)
    dump(out / "timing.json", results)
    print(json.dumps(results, ensure_ascii=False))
    return int(any(r.get("status") != "success" or r["exit_code"] for r in results["runs"]))


if __name__ == "__main__":
    raise SystemExit(main())
