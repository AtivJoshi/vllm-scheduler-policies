#!/usr/bin/env python3
"""Summarize measured scheduler calls without changing serving behavior."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    return sorted(values)[max(0, math.ceil(percentile * len(values)) - 1)]


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    calls = [record for record in records if record.get("event") == "scheduler_call"]
    wall_times = [float(record["scheduler_wall_time_ms"]) for record in calls]
    waiting_calls = [record for record in calls if int(record.get("waiting_before") or 0) > 0]
    guided_solver_times = [
        float(record["lp_guided_highs_solve_wall_time_ms"])
        for record in calls
        if record.get("lp_guided_highs_solve_wall_time_ms") is not None
    ]
    guided_plan_times = [
        float(record["lp_guided_plan_wall_time_ms"])
        for record in calls
        if record.get("lp_guided_plan_wall_time_ms") is not None
    ]
    return {
        "change_marker": "LP-GUIDED",
        "scheduler_calls": len(calls),
        "mean_scheduler_wall_time_ms": mean(wall_times) if wall_times else None,
        "p95_scheduler_wall_time_ms": _percentile(wall_times, 0.95),
        "max_scheduler_wall_time_ms": max(wall_times) if wall_times else None,
        "calls_with_waiting": len(waiting_calls),
        "fraction_calls_with_waiting": len(waiting_calls) / len(calls) if calls else None,
        "priced_continuous_batch_calls": sum(
            record.get("prototype_fast_path_reason") == "priced_continuous_batch"
            for record in calls
        ),
        "priced_no_waiting_native_calls": sum(
            record.get("prototype_fast_path_reason")
            == "priced_continuous_batch_no_waiting"
            for record in calls
        ),
        "lazy_full_running_set_calls": sum(
            record.get("prototype_fast_path_reason") == "lazy_full_running_set"
            for record in calls
        ),
        "decode_no_contention_calls": sum(
            record.get("prototype_fast_path_reason") == "decode_only_no_contention"
            for record in calls
        ),
        "lp_solve_skipped_calls": sum(bool(record.get("lp_solve_skipped")) for record in calls),
        # LP-GUIDED: Separate sparse slow-path replans from native fast-path calls.
        "lp_guided_replan_calls": sum(
            bool(record.get("lp_guided_replanned")) for record in calls
        ),
        "lp_guided_applied_calls": sum(
            bool(record.get("lp_guided_applied")) for record in calls
        ),
        "lp_guided_solver_skipped_calls": sum(
            bool(record.get("lp_guided_solver_skipped")) for record in calls
        ),
        "lp_guided_fallback_calls": sum(
            record.get("lp_guided_fallback_reason") is not None for record in calls
        ),
        "lp_guided_mean_highs_solve_ms": (
            mean(guided_solver_times) if guided_solver_times else None
        ),
        "lp_guided_p95_highs_solve_ms": _percentile(guided_solver_times, 0.95),
        "lp_guided_mean_plan_ms": (
            mean(guided_plan_times) if guided_plan_times else None
        ),
        "prototype_fallback_calls": sum(
            record.get("prototype_fallback_reason") is not None for record in calls
        ),
        "error_calls": sum(not record.get("ok", False) for record in calls),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = []
    if args.input.exists():
        records = [
            json.loads(line)
            for line in args.input.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    result = summarize(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
