#!/usr/bin/env python3
"""Build explicit per-request SLO metadata for the LP-guided scheduler."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def build_metadata(trace_rows: list[dict], slo_config: dict) -> dict:
    """LP-GUIDED: Join trace identities with price-independent calibration."""
    classes = slo_config.get("classes")
    if not isinstance(classes, dict):
        raise ValueError("SLO config must contain a classes object")

    requests = {}
    for row in trace_rows:
        size_class = str(row["size_class"])
        class_slo = classes.get(size_class)
        if not isinstance(class_slo, dict):
            raise ValueError(f"missing SLO calibration for {size_class}")
        estimated_batch_ms = max(
            float(class_slo["isolated_p95_tbt_ms"]),
            0.001,
        )
        requests[str(row["request_id"])] = {
            "ttft_slo_ms": float(class_slo["ttft_slo_ms"]),
            "tbt_slo_ms": float(class_slo["tbt_slo_ms"]),
            "estimated_batch_ms": estimated_batch_ms,
            "size_class": size_class,
        }
    return {
        "change_marker": "LP-GUIDED",
        "requests": requests,
    }


def _read_jsonl(path: Path) -> list[dict]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--slo-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    metadata = build_metadata(
        _read_jsonl(args.trace),
        json.loads(args.slo_config.read_text(encoding="utf-8")),
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(metadata, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {"requests": len(metadata["requests"]), "output": str(args.output)}
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
