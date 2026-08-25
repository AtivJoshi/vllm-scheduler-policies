#!/usr/bin/env python3
"""Aggregate counterbalanced continuous-batching benchmark repeats."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, stdev
from typing import Any


VARIANTS = ("fcfs", "strict_priority", "lp_guided")
METRICS = (
    "request_throughput_per_s",
    "input_token_throughput_per_s",
    "output_token_throughput_per_s",
    "total_token_throughput_per_s",
    "average_decode_concurrency",
    "drain_after_last_first_token_ms",
    "mean_ttft_ms",
    "p95_ttft_ms",
    "p99_ttft_ms",
    "mean_tbt_ms",
    "p95_tbt_ms",
    "p99_tbt_ms",
    "request_slo_attainment",
    "priority_weighted_request_slo_attainment",
    "normalized_weighted_token_deadline_gain",
    "normalized_weighted_first_token_deadline_gain",
    "normalized_weighted_decode_token_deadline_gain",
    "value_goodput_per_s",
    "weighted_slo_goodput_per_s",
    "minimum_tier_slo_attainment",
    "standard_over_premium_normalized_ttft_ratio",
    "premium_minus_standard_slo_attainment",
    "standard_starvation_rate",
    "premium_starvation_rate",
)

# BENCHMARK-V2: Preserve the load-regime result instead of hiding a dynamic
# trace inside one whole-run average. These same fields also apply to tier and
# prompt-length groups already emitted by analyze_trace.py.
GROUP_METRICS = (
    "p95_ttft_ms",
    "p99_ttft_ms",
    "p95_tbt_ms",
    "p99_tbt_ms",
    "request_slo_attainment",
    "priority_weighted_request_slo_attainment",
    "normalized_weighted_token_deadline_gain",
    "weighted_slo_goodput_per_s",
    "starvation_rate",
)


def _stats(values: list[float]) -> dict[str, Any]:
    return {
        "values": values,
        "mean": mean(values),
        "sample_std": stdev(values) if len(values) > 1 else None,
        "min": min(values),
        "max": max(values),
    }


def aggregate(run_root: Path) -> dict[str, Any]:
    per_variant: dict[str, dict[str, Any]] = {}
    for variant in VARIANTS:
        summaries = []
        scheduler_summaries = []
        for repeat in ("repeat_1", "repeat_2"):
            summaries.append(
                json.loads((run_root / repeat / variant / "summary.json").read_text(encoding="utf-8"))
            )
            scheduler_path = run_root / repeat / variant / "scheduler_summary.json"
            if scheduler_path.exists():
                scheduler_summaries.append(json.loads(scheduler_path.read_text(encoding="utf-8")))
        metric_stats = {}
        for metric in METRICS:
            values = [
                float(summary["overall"][metric])
                for summary in summaries
                if summary["overall"].get(metric) is not None
            ]
            if values:
                metric_stats[metric] = _stats(values)
        group_stats = {}
        group_names = sorted(
            {
                group_name
                for summary in summaries
                for group_name in summary.get("groups", {})
            }
        )
        for group_name in group_names:
            metrics = {}
            for metric in GROUP_METRICS:
                values = [
                    float(summary["groups"][group_name][metric])
                    for summary in summaries
                    if group_name in summary.get("groups", {})
                    and summary["groups"][group_name].get(metric) is not None
                ]
                if values:
                    metrics[metric] = _stats(values)
            if metrics:
                group_stats[group_name] = metrics
        per_variant[variant] = {
            "metrics": metric_stats,
            "groups": group_stats,
            "scheduler": scheduler_summaries,
        }

    relative = {}
    for baseline in ("fcfs", "strict_priority"):
        comparisons = {}
        for metric in (
            "request_throughput_per_s",
            "output_token_throughput_per_s",
            "total_token_throughput_per_s",
            "normalized_weighted_token_deadline_gain",
            "value_goodput_per_s",
            "weighted_slo_goodput_per_s",
            "priority_weighted_request_slo_attainment",
            "minimum_tier_slo_attainment",
        ):
            guided_value = per_variant["lp_guided"]["metrics"][metric]["mean"]
            baseline_value = per_variant[baseline]["metrics"][metric]["mean"]
            comparisons[metric + "_relative_percent"] = (
                100.0 * (guided_value / baseline_value - 1.0)
                if baseline_value
                else None
            )
        relative[f"lp_guided_vs_{baseline}"] = comparisons

    return {
        "change_marker": "LP-GUIDED",
        "protocol": {
            "repeat_1_order": list(VARIANTS),
            "repeat_2_order": ["lp_guided", "strict_priority", "fcfs"],
            "interpretation": "throughput is a guardrail; positive deltas are not claimed as engine optimization",
        },
        "variants": per_variant,
        "relative": relative,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    result = aggregate(args.run_root)
    rendered = json.dumps(result, indent=2, sort_keys=True)
    args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
