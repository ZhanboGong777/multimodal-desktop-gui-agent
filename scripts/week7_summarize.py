"""Reduce audited Week 7 JSONL runs without GUI, model, or runtime dependencies.

Blocked rows remain in run counts and all-attempt timing. Action error rate is
sum(action_errors) / sum(attempted_actions), or null when no action was attempted.
CSV uses UTF-8 without BOM; null scalars are empty fields. JSON retains nulls.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

RUN_FIELDS = (
    "task_id",
    "app",
    "difficulty",
    "width",
    "height",
    "status",
    "elapsed_seconds",
    "attempted_actions",
    "action_errors",
    "error_category",
)
METRIC_FIELDS = (
    "attempted_runs",
    "success_runs",
    "failure_runs",
    "blocked_runs",
    "success_rate",
    "mean_elapsed_seconds",
    "success_time_count",
    "mean_success_elapsed_seconds",
    "attempted_actions",
    "action_errors",
    "action_error_rate",
    "error_category_counts",
)
GROUP_FIELDS = ("grouping", "group_value", "app", "width", "height", "difficulty")


def _unique_object(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError(f"duplicate JSON key: {key}")
        result[key] = value
    return result


def _invalid_constant(value):
    raise ValueError(f"invalid JSON constant: {value}")


def _validate_row(value):
    if not isinstance(value, dict):
        raise TypeError("a run must be a JSON object")
    missing = set(RUN_FIELDS) - value.keys()
    if missing:
        raise ValueError(f"missing fields: {', '.join(sorted(missing))}")
    row = {field: value[field] for field in RUN_FIELDS}
    for field in ("task_id", "app", "difficulty"):
        if not isinstance(row[field], str) or not row[field].strip():
            raise ValueError(f"{field} must be a nonblank string")
    for field in ("width", "height", "attempted_actions", "action_errors"):
        if type(row[field]) is not int or row[field] < (1 if field in {"width", "height"} else 0):
            raise ValueError(f"{field} must be an integer in its valid nonnegative/positive range")
    if row["action_errors"] > row["attempted_actions"]:
        raise ValueError("action_errors cannot exceed attempted_actions")
    if row["status"] not in {"success", "failure", "blocked"}:
        raise ValueError("status must be success, failure, or blocked")
    elapsed = row["elapsed_seconds"]
    if type(elapsed) not in {int, float} or not math.isfinite(elapsed) or elapsed < 0:
        raise ValueError("elapsed_seconds must be finite and nonnegative")
    if row["error_category"] is not None and not isinstance(row["error_category"], str):
        raise ValueError("error_category must be a string or null")
    return row


def load_runs(path):
    """Validate the entire input before creating output; preserve original bytes."""
    raw = Path(path).read_bytes()
    runs, seen, blank_lines = [], set(), 0
    for number, line in enumerate(raw.decode("utf-8-sig").splitlines(), 1):
        if not line.strip():
            blank_lines += 1
            continue
        try:
            row = _validate_row(
                json.loads(line, object_pairs_hook=_unique_object, parse_constant=_invalid_constant)
            )
            identity = (row["task_id"], row["width"], row["height"])
            if identity in seen:
                raise ValueError("duplicate task_id + width + height")
            seen.add(identity)
        except (ValueError, TypeError, OverflowError) as exc:
            raise ValueError(f"line {number}: {exc}") from exc
        runs.append(row)
    return raw, runs, blank_lines


def _mean(values):
    if not values:
        return None
    # Normalize nonnegative durations first, avoiding overflow of their sum
    # and premature underflow from dividing tiny durations by the row count.
    scale = max(values)
    return scale * (math.fsum(value / scale for value in values) / len(values)) if scale else 0.0


def metrics(runs):
    counts = Counter(row["status"] for row in runs)
    successes = [row["elapsed_seconds"] for row in runs if row["status"] == "success"]
    actions = sum(row["attempted_actions"] for row in runs)
    errors = sum(row["action_errors"] for row in runs)
    categories = Counter(row["error_category"] for row in runs)
    return {
        "attempted_runs": len(runs),
        "success_runs": counts["success"],
        "failure_runs": counts["failure"],
        "blocked_runs": counts["blocked"],
        "success_rate": counts["success"] / len(runs) if runs else None,
        "mean_elapsed_seconds": _mean([row["elapsed_seconds"] for row in runs]),
        "success_time_count": len(successes),
        "mean_success_elapsed_seconds": _mean(successes),
        "attempted_actions": actions,
        "action_errors": errors,
        "action_error_rate": errors / actions if actions else None,
        # A list distinguishes JSON null from the literal category string "null".
        "error_category_counts": [
            {"error_category": category, "count": categories[category]}
            for category in sorted(categories, key=lambda item: (item is not None, item or ""))
        ],
    }


def summarize(input_path, output_directory):
    input_path, output_directory = Path(input_path), Path(output_directory)
    raw, runs, blank_lines = load_runs(input_path)
    grouped = []
    for dimension, key in (
        ("app", lambda row: row["app"]),
        ("resolution", lambda row: (row["width"], row["height"])),
        ("difficulty", lambda row: row["difficulty"]),
    ):
        buckets = {}
        for row in runs:
            buckets.setdefault(key(row), []).append(row)
        for value in sorted(buckets):
            identity = {"grouping": dimension, "group_value": value}
            if dimension == "resolution":
                identity.update(
                    group_value=f"{value[0]}x{value[1]}", width=value[0], height=value[1]
                )
            else:
                identity[dimension] = value
            grouped.append({**identity, **metrics(buckets[value])})
    global_metrics = metrics(runs)
    result = {
        "schema_version": "week7.evaluation.summary.v1",
        "raw_input": {
            "path": str(input_path.resolve()),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "bytes": len(raw),
            "valid_runs": len(runs),
            "blank_lines_skipped": blank_lines,
        },
        "definitions": {
            "run_denominator": "All input rows, including success, failure and blocked; no row is excluded.",
            "success_rate": "success_runs / attempted_runs; null for no runs",
            "mean_elapsed_seconds": "Arithmetic mean over all rows, including failure and blocked; null for no runs",
            "success_time_count": "Number of success rows with validated elapsed_seconds",
            "mean_success_elapsed_seconds": "Arithmetic mean over success rows only; null for no successes",
            "action_error_rate": "sum(action_errors) / sum(attempted_actions); null for zero attempted actions",
            "error_category_counts": "Counts of every supplied category over all rows, including null; not inferred from action_errors",
            "unique_run_key": ["task_id", "width", "height"],
            "additional_input_fields": "Ignored by metrics; remain in the SHA256-addressed original JSONL",
            "csv_encoding": "UTF-8 without BOM",
            "csv_null": "Empty scalar field; summary.json preserves JSON null. A literal empty category is distinguishable in JSON and raw JSONL.",
        },
        "global": global_metrics,
        "grouped_metrics": grouped,
    }
    output_directory.mkdir(parents=True, exist_ok=False)
    with (output_directory / "runs.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RUN_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(runs)
    with (output_directory / "grouped_metrics.csv").open(
        "w", encoding="utf-8", newline=""
    ) as handle:
        writer = csv.DictWriter(
            handle, fieldnames=(*GROUP_FIELDS, *METRIC_FIELDS), lineterminator="\n"
        )
        writer.writeheader()
        for row in [{"grouping": "global", "group_value": "all", **global_metrics}, *grouped]:
            writer.writerow(
                {
                    **row,
                    "error_category_counts": json.dumps(
                        row["error_category_counts"], ensure_ascii=False, separators=(",", ":")
                    ),
                }
            )
    (output_directory / "summary.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="audited flat run JSONL")
    parser.add_argument("--output-directory", required=True, type=Path, help="new output directory")
    args = parser.parse_args(argv)
    try:
        result = summarize(args.input, args.output_directory)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"Evaluation summary failed: {exc}", file=sys.stderr)
        return 2
    print(
        json.dumps(
            {
                "runs": result["global"]["attempted_runs"],
                "summary": str((args.output_directory / "summary.json").resolve()),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
