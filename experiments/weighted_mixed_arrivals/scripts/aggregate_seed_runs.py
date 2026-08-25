#!/usr/bin/env python3
"""Aggregate independent counterbalanced run roots with paired confidence intervals."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, stdev
from typing import Any


# BENCHMARK-V2: The formal claim is based on independent trace seeds, not the
# two launch-order repeats inside one run root.
VARIANTS = ("fcfs", "strict_priority", "lp_guided")
METRICS = (
    "output_token_throughput_per_s",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "p95_tbt_ms",
    "p99_tbt_ms",
    "request_slo_attainment",
    "priority_weighted_request_slo_attainment",
    "normalized_weighted_token_deadline_gain",
    "weighted_slo_goodput_per_s",
    "minimum_tier_slo_attainment",
    "standard_starvation_rate",
    "premium_starvation_rate",
)
PHASES = ("light", "overload", "recovery")
GROUP_METRICS = (
    "p95_ttft_ms",
    "p99_ttft_ms",
    "request_slo_attainment",
    "priority_weighted_request_slo_attainment",
    "normalized_weighted_token_deadline_gain",
    "weighted_slo_goodput_per_s",
    "starvation_rate",
)
# BENCHMARK-V2: Carry the protocol's tier and prompt-length diagnostics across
# independent seeds instead of leaving them only inside each run root.
GROUPS = (
    "tier=standard",
    "tier=premium",
    "prompt_len=short_1_512",
    "prompt_len=medium_513_2048",
    "prompt_len=long_2049_plus",
)
T_975 = {
    2: 12.706,
    3: 4.303,
    4: 3.182,
    5: 2.776,
    6: 2.571,
    7: 2.447,
    8: 2.365,
    9: 2.306,
    10: 2.262,
}


def _stats(values: list[float]) -> dict[str, Any]:
    sample_std = stdev(values) if len(values) > 1 else None
    half_width = None
    if sample_std is not None:
        critical = T_975.get(len(values), 1.96)
        half_width = critical * sample_std / math.sqrt(len(values))
    center = mean(values)
    return {
        "values": values,
        "mean": center,
        "sample_std": sample_std,
        "ci95": (
            [center - half_width, center + half_width]
            if half_width is not None
            else None
        ),
    }


def aggregate_seed_runs(run_roots: list[Path]) -> dict[str, Any]:
    runs = [
        json.loads((run_root / "aggregate.json").read_text(encoding="utf-8"))
        for run_root in run_roots
    ]
    variants: dict[str, Any] = {}
    for variant in VARIANTS:
        metrics = {}
        for metric in METRICS:
            values = [
                float(run["variants"][variant]["metrics"][metric]["mean"])
                for run in runs
                if metric in run["variants"][variant]["metrics"]
            ]
            if values:
                metrics[metric] = _stats(values)

        phases = {}
        for phase in PHASES:
            group_name = f"arrival_phase={phase}"
            phase_metrics = {}
            for metric in GROUP_METRICS:
                values = [
                    float(
                        run["variants"][variant]["groups"][group_name][metric][
                            "mean"
                        ]
                    )
                    for run in runs
                    if group_name in run["variants"][variant].get("groups", {})
                    and metric
                    in run["variants"][variant]["groups"][group_name]
                ]
                if values:
                    phase_metrics[metric] = _stats(values)
            if phase_metrics:
                phases[phase] = phase_metrics

        groups = {}
        for group_name in GROUPS:
            group_metrics = {}
            for metric in GROUP_METRICS:
                values = [
                    float(
                        run["variants"][variant]["groups"][group_name][metric][
                            "mean"
                        ]
                    )
                    for run in runs
                    if group_name in run["variants"][variant].get("groups", {})
                    and metric
                    in run["variants"][variant]["groups"][group_name]
                ]
                if values:
                    group_metrics[metric] = _stats(values)
            if group_metrics:
                groups[group_name] = group_metrics
        variants[variant] = {
            "metrics": metrics,
            "phases": phases,
            "groups": groups,
        }

    paired_relative = {}
    for baseline in ("fcfs", "strict_priority"):
        comparisons = {}
        for metric in METRICS:
            values = []
            for run in runs:
                guided = run["variants"]["lp_guided"]["metrics"].get(metric)
                control = run["variants"][baseline]["metrics"].get(metric)
                if guided is None or control is None or not control["mean"]:
                    continue
                values.append(100.0 * (guided["mean"] / control["mean"] - 1.0))
            if values:
                comparisons[metric + "_relative_percent"] = _stats(values)
        paired_relative[f"lp_guided_vs_{baseline}"] = comparisons

    return {
        "change_marker": "BENCHMARK-V2",
        "run_roots": [str(path) for path in run_roots],
        "independent_seed_runs": len(runs),
        "confidence_interval": "two-sided 95% t interval across trace seeds",
        "variants": variants,
        "paired_relative": paired_relative,
    }


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-roots", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = aggregate_seed_runs(args.run_roots)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
