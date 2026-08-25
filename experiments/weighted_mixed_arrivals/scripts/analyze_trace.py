#!/usr/bin/env python3
"""Summarize a weighted mixed-arrival trace result.

PROTOTYPE-PRICING: Metrics are computed from saved client observations so the
same raw run can be reanalyzed without spending more GPU quota.
"""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import mean
from typing import Any, Iterable


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _request_deadline_gain(record: dict[str, Any]) -> tuple[float, float]:
    first_gain, first_possible, decode_gain, decode_possible = (
        _request_deadline_gain_components(record)
    )
    return first_gain + decode_gain, first_possible + decode_possible


def _request_deadline_gain_components(
    record: dict[str, Any],
) -> tuple[float, float, float, float]:
    """BENCHMARK-V2: Separate responsiveness gain from decode-fluidity gain."""
    price = float(record["price_weight"])
    observed = [float(value) for value in record["token_timestamps_ms"]]
    # PROTOTYPE-PRICING: A failed or truncated request still contributes its
    # requested tokens to the denominator; failures cannot improve the score.
    output_tokens = int(record.get("output_tokens") or len(observed))
    first_possible = price if output_tokens > 0 else 0.0
    decode_possible = price * max(0, output_tokens - 1)
    first_gain = 0.0
    decode_gain = 0.0
    for index, timestamp_ms in enumerate(observed[:output_tokens]):
        deadline_ms = float(record["ttft_slo_ms"]) + index * float(
            record["tbt_slo_ms"]
        )
        if timestamp_ms <= deadline_ms:
            if index == 0:
                first_gain += price
            else:
                decode_gain += price
    return first_gain, first_possible, decode_gain, decode_possible


def _request_tbt_ms(record: dict[str, Any]) -> float | None:
    """Return mean time per output token after the first token."""
    # PROTOTYPE-PRICING: This matches the usual vLLM TPOT convention and
    # avoids treating multiple tokens in one SSE chunk as separate 0-ms gaps.
    timestamps = [float(value) for value in record["token_timestamps_ms"]]
    if len(timestamps) <= 1:
        return None
    return (timestamps[-1] - timestamps[0]) / (len(timestamps) - 1)


def _prompt_length_band(record: dict[str, Any]) -> str:
    """PAPER-ALIGNED-WORKLOAD: Fixed raw prompt-length evaluation bands."""
    prompt_tokens = int(record["prompt_tokens"])
    if prompt_tokens <= 512:
        return "short_1_512"
    if prompt_tokens <= 2048:
        return "medium_513_2048"
    return "long_2049_plus"


def _group_summary(records: Iterable[dict[str, Any]]) -> dict[str, Any]:
    records = list(records)
    successful = [record for record in records if record.get("ok")]
    ttfts = [
        float(record["first_token_ms"])
        for record in successful
        if record.get("first_token_ms") is not None
    ]
    e2es = [float(record["end_to_end_ms"]) for record in successful]
    request_tbts: list[float] = []
    normalized_ttfts: list[float] = []
    slo_requests = 0
    starved_requests = 0
    gain = 0.0
    possible_gain = 0.0
    first_token_gain = 0.0
    possible_first_token_gain = 0.0
    decode_token_gain = 0.0
    possible_decode_token_gain = 0.0
    weighted_slo_requests = 0.0
    possible_weighted_slo_requests = 0.0
    for record in records:
        first_token_ms = record.get("first_token_ms")
        if first_token_ms is not None:
            normalized_ttfts.append(
                float(first_token_ms) / float(record["ttft_slo_ms"])
            )
        starved_requests += int(
            first_token_ms is None
            or float(first_token_ms) > 2.0 * float(record["ttft_slo_ms"])
        )
        tbt_ms = _request_tbt_ms(record)
        if tbt_ms is not None:
            request_tbts.append(tbt_ms)
        ttft_ok = (
            record.get("ok")
            and first_token_ms is not None
            and float(first_token_ms) <= float(record["ttft_slo_ms"])
        )
        tbt_ok = tbt_ms is not None and tbt_ms <= float(record["tbt_slo_ms"])
        slo_requests += int(ttft_ok and tbt_ok)
        price = float(record["price_weight"])
        possible_weighted_slo_requests += price
        if ttft_ok and tbt_ok:
            weighted_slo_requests += price
        request_gain, request_possible = _request_deadline_gain(record)
        gain += request_gain
        possible_gain += request_possible
        (
            request_first_gain,
            request_first_possible,
            request_decode_gain,
            request_decode_possible,
        ) = _request_deadline_gain_components(record)
        first_token_gain += request_first_gain
        possible_first_token_gain += request_first_possible
        decode_token_gain += request_decode_gain
        possible_decode_token_gain += request_decode_possible
    # BENCHMARK-V2: A phased benchmark needs the complete primary metric set
    # within each phase. Use that group's observed send-to-finish window rather
    # than dividing every phase by the whole-trace makespan.
    if successful:
        group_start_ms = min(
            float(record["actual_send_at_ms"]) for record in successful
        )
        group_end_ms = max(
            float(record["actual_send_at_ms"])
            + float(record["end_to_end_ms"])
            for record in successful
        )
        group_makespan_s = max(
            (group_end_ms - group_start_ms) / 1000.0,
            1.0e-9,
        )
    else:
        group_makespan_s = None
    return {
        "requests": len(records),
        "successful": len(successful),
        "failed": len(records) - len(successful),
        "mean_ttft_ms": mean(ttfts) if ttfts else None,
        "p95_ttft_ms": _percentile(ttfts, 0.95),
        "p99_ttft_ms": _percentile(ttfts, 0.99),
        "max_ttft_ms": max(ttfts) if ttfts else None,
        "mean_normalized_ttft": (
            mean(normalized_ttfts) if normalized_ttfts else None
        ),
        "max_normalized_ttft": (
            max(normalized_ttfts) if normalized_ttfts else None
        ),
        "mean_tbt_ms": mean(request_tbts) if request_tbts else None,
        "p95_tbt_ms": _percentile(request_tbts, 0.95),
        "p99_tbt_ms": _percentile(request_tbts, 0.99),
        "mean_e2e_ms": mean(e2es) if e2es else None,
        "request_slo_attainment": (
            slo_requests / len(records) if records else None
        ),
        "priority_weighted_request_slo_attainment": (
            weighted_slo_requests / possible_weighted_slo_requests
            if possible_weighted_slo_requests
            else None
        ),
        "starvation_rate": (
            starved_requests / len(records) if records else None
        ),
        "weighted_token_deadline_gain": gain,
        "normalized_weighted_token_deadline_gain": (
            gain / possible_gain if possible_gain else None
        ),
        "weighted_first_token_deadline_gain": first_token_gain,
        "normalized_weighted_first_token_deadline_gain": (
            first_token_gain / possible_first_token_gain
            if possible_first_token_gain
            else None
        ),
        "weighted_decode_token_deadline_gain": decode_token_gain,
        "normalized_weighted_decode_token_deadline_gain": (
            decode_token_gain / possible_decode_token_gain
            if possible_decode_token_gain
            else None
        ),
        "weighted_slo_attained_value": weighted_slo_requests,
        "makespan_s": group_makespan_s,
        "weighted_slo_goodput_per_s": (
            weighted_slo_requests / group_makespan_s
            if group_makespan_s is not None
            else None
        ),
    }


def summarize(records: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        length_band = _prompt_length_band(record)
        arrival_phase = str(record.get("arrival_phase", "steady"))
        grouped[f"tier={record['tier']}"].append(record)
        grouped[f"size={record['size_class']}"].append(record)
        grouped[f"prompt_len={length_band}"].append(record)
        grouped[f"arrival_phase={arrival_phase}"].append(record)
        grouped[f"tier={record['tier']},arrival_phase={arrival_phase}"].append(
            record
        )
        grouped[
            f"tier={record['tier']},size={record['size_class']}"
        ].append(record)
        grouped[
            f"tier={record['tier']},prompt_len={length_band}"
        ].append(record)

    overall = _group_summary(records)
    group_summaries = {
        key: _group_summary(value) for key, value in sorted(grouped.items())
    }
    successful = [record for record in records if record.get("ok")]
    if successful:
        start_ms = min(float(record["actual_send_at_ms"]) for record in successful)
        end_ms = max(
            float(record["actual_send_at_ms"])
            + float(record["end_to_end_ms"])
            for record in successful
        )
        duration_s = max((end_ms - start_ms) / 1000.0, 1.0e-9)
        prompt_tokens = sum(
            int(record.get("actual_prompt_tokens") or 0)
            for record in successful
        )
        output_tokens = sum(
            int(record.get("actual_output_tokens") or 0)
            for record in successful
        )
        overall["makespan_s"] = duration_s
        overall["actual_prompt_tokens"] = prompt_tokens
        overall["actual_output_tokens"] = output_tokens
        overall["request_throughput_per_s"] = len(successful) / duration_s
        overall["input_token_throughput_per_s"] = prompt_tokens / duration_s
        overall["output_token_throughput_per_s"] = output_tokens / duration_s
        overall["total_token_throughput_per_s"] = (
            prompt_tokens + output_tokens
        ) / duration_s
        # PROTOTYPE-PRICING: Integrating each request's observed decode window
        # gives a client-side estimate of continuous-batch decode occupancy.
        decode_active_ms = sum(
            timestamps[-1] - timestamps[0]
            for record in successful
            if len(
                timestamps := [
                    float(value) for value in record["token_timestamps_ms"]
                ]
            )
            > 1
        )
        last_first_token_ms = max(
            float(record["actual_send_at_ms"])
            + float(record["first_token_ms"])
            for record in successful
            if record.get("first_token_ms") is not None
        )
        overall["average_decode_concurrency"] = (
            decode_active_ms / (duration_s * 1000.0)
        )
        overall["drain_after_last_first_token_ms"] = end_ms - last_first_token_ms
        overall["value_goodput_per_s"] = (
            float(overall["weighted_token_deadline_gain"]) / duration_s
        )
        # BENCHMARK-V2: Request-level weighted SLO goodput is reported beside
        # token TDG so a scheduler cannot look better merely by favoring
        # requests with many output tokens.
        overall["weighted_slo_goodput_per_s"] = (
            float(overall["weighted_slo_attained_value"]) / duration_s
        )
    else:
        overall["makespan_s"] = None
        overall["actual_prompt_tokens"] = 0
        overall["actual_output_tokens"] = 0
        overall["request_throughput_per_s"] = None
        overall["input_token_throughput_per_s"] = None
        overall["output_token_throughput_per_s"] = None
        overall["total_token_throughput_per_s"] = None
        overall["average_decode_concurrency"] = None
        overall["drain_after_last_first_token_ms"] = None
        overall["value_goodput_per_s"] = None
        overall["weighted_slo_goodput_per_s"] = None

    standard = group_summaries.get("tier=standard")
    premium = group_summaries.get("tier=premium")
    if standard and premium:
        premium_normalized_ttft = premium["mean_normalized_ttft"]
        overall["standard_over_premium_normalized_ttft_ratio"] = (
            standard["mean_normalized_ttft"] / premium_normalized_ttft
            if premium_normalized_ttft
            else None
        )
        overall["premium_minus_standard_slo_attainment"] = (
            premium["request_slo_attainment"]
            - standard["request_slo_attainment"]
        )
        overall["standard_starvation_rate"] = standard["starvation_rate"]
        overall["premium_starvation_rate"] = premium["starvation_rate"]
        overall["minimum_tier_slo_attainment"] = min(
            standard["request_slo_attainment"],
            premium["request_slo_attainment"],
        )
    return {
        "change_marker": "PROTOTYPE-PRICING",
        "prompt_length_bands": {
            "short_1_512": [1, 512],
            "medium_513_2048": [513, 2048],
            "long_2049_plus": [2049, None],
        },
        "overall": overall,
        "groups": group_summaries,
    }


def load_results(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    summary = summarize(load_results(args.input))
    rendered = json.dumps(summary, indent=2, sort_keys=True)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
