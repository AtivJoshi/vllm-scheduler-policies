#!/usr/bin/env python3
"""Derive price-independent request-class SLOs from isolated measurements."""

from __future__ import annotations

import argparse
import json
import math
from collections import defaultdict
from pathlib import Path
from typing import Any


def _percentile(values: list[float], percentile: float) -> float:
    if not values:
        raise ValueError("cannot compute a percentile of no values")
    return sorted(values)[max(0, math.ceil(percentile * len(values)) - 1)]


def request_tbt_ms(record: dict[str, Any]) -> float | None:
    """Return per-request mean time per output token after the first."""
    timestamps = [float(value) for value in record["token_timestamps_ms"]]
    if len(timestamps) <= 1:
        return None
    return (timestamps[-1] - timestamps[0]) / (len(timestamps) - 1)


def calibrate(
    records: list[dict[str, Any]],
    *,
    ttft_multiplier: float = 4.0,
    tbt_multiplier: float = 2.0,
    ttft_floor_ms: float = 100.0,
    tbt_floor_ms: float = 10.0,
) -> dict[str, Any]:
    """Build SLOs from isolated p95 latency, independently of price tier."""
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        if record.get("ok"):
            grouped[str(record["size_class"])].append(record)

    classes = {}
    for size_class, class_records in sorted(grouped.items()):
        ttfts = [
            float(record["first_token_ms"])
            for record in class_records
            if record.get("first_token_ms") is not None
        ]
        tbts = [
            value
            for record in class_records
            if (value := request_tbt_ms(record)) is not None
        ]
        if not ttfts or not tbts:
            raise ValueError(f"incomplete calibration for {size_class}")
        isolated_p95_ttft_ms = _percentile(ttfts, 0.95)
        isolated_p95_tbt_ms = _percentile(tbts, 0.95)
        classes[size_class] = {
            "samples": len(class_records),
            "isolated_p95_ttft_ms": isolated_p95_ttft_ms,
            "isolated_p95_tbt_ms": isolated_p95_tbt_ms,
            "ttft_slo_ms": max(ttft_floor_ms, ttft_multiplier * isolated_p95_ttft_ms),
            "tbt_slo_ms": max(tbt_floor_ms, tbt_multiplier * isolated_p95_tbt_ms),
        }

    return {
        "change_marker": "PROTOTYPE-PRICING",
        "method": "price-independent class SLO: 4x isolated p95 TTFT, 2x isolated p95 TBT",
        "ttft_multiplier": ttft_multiplier,
        "tbt_multiplier": tbt_multiplier,
        "classes": classes,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records = [
        json.loads(line)
        for line in args.input.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    result = calibrate(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
