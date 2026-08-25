#!/usr/bin/env python3
"""Save multiple dense, reproducible weighted-arrival trace samples."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

try:
    from experiments.weighted_mixed_arrivals.scripts.make_trace import (
        DEFAULT_PHASE_MULTIPLIERS,
        LENGTH_POOL_PATHS,
        SIZE_PROFILE,
        make_mixed_trace,
    )
except ModuleNotFoundError:
    # REALISTIC-WORKLOAD-DENSE: Support the documented direct-script command
    # as well as package imports used by tests.
    from make_trace import (
        DEFAULT_PHASE_MULTIPLIERS,
        LENGTH_POOL_PATHS,
        SIZE_PROFILE,
        make_mixed_trace,
    )


# REALISTIC-WORKLOAD-DENSE: Multiple fixed seeds expose sampling variance while
# keeping every policy comparison on exactly the same saved arrival sequence.
DEFAULT_SEEDS = (20260721, 20260722, 20260723, 20260724, 20260725)


def _percentile(values: list[int], fraction: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * fraction
    left = int(position)
    right = min(left + 1, len(ordered) - 1)
    return ordered[left] + (ordered[right] - ordered[left]) * (position - left)


def summarize_trace(
    rows: list[dict[str, Any]], *, tier_mode: str = "paired"
) -> dict[str, Any]:
    """PAPER-ALIGNED-WORKLOAD: Persist every length and its distribution."""
    prompts = [int(row["prompt_tokens"]) for row in rows]
    outputs = [int(row["output_tokens"]) for row in rows]
    totals = [prompt + output for prompt, output in zip(prompts, outputs)]
    first_arrival_ms = float(rows[0]["send_at_ms"])
    duration_s = (float(rows[-1]["send_at_ms"]) - first_arrival_ms) / 1000.0
    interval_rows = [
        row for row in rows if float(row["send_at_ms"]) > first_arrival_ms
    ]
    realized_request_rate = (
        len(interval_rows) / duration_s if duration_s > 0 else 0.0
    )
    realized_total_token_rate = (
        sum(
            int(row["prompt_tokens"]) + int(row["output_tokens"])
            for row in interval_rows
        )
        / duration_s
        if duration_s > 0
        else 0.0
    )

    def length_stats(values: list[int]) -> dict[str, float]:
        # PAPER-ALIGNED-WORKLOAD: Quantiles describe shape without replacing
        # the population by an average; the exact observations are saved below.
        return {
            "min": min(values),
            "p25": _percentile(values, 0.25),
            "p50": _percentile(values, 0.50),
            "p75": _percentile(values, 0.75),
            "p90": _percentile(values, 0.90),
            "p95": _percentile(values, 0.95),
            "p99": _percentile(values, 0.99),
            "max": max(values),
        }

    def frequency(values: list[int]) -> list[dict[str, int]]:
        return [
            {"tokens": tokens, "count": count}
            for tokens, count in sorted(Counter(values).items())
        ]

    request_lengths = [
        {
            "trace_index": index,
            "request_id": str(row["request_id"]),
            "prompt_tokens": prompt,
            "output_tokens": output,
            "total_tokens": prompt + output,
            # PAPER-ALIGNED-WORKLOAD: Source lengths are the original dataset
            # row; prompt/output above are the exact runtime request lengths.
            "source_row_index": row.get("source_row_index"),
            "source_prompt_tokens": row.get("source_prompt_tokens", prompt),
            "source_decode_tokens": row.get("source_decode_tokens", output),
            "tier": str(row["tier"]),
            "arrival_phase": str(row.get("arrival_phase", "steady")),
            "arrival_rate_multiplier": float(
                row.get("arrival_rate_multiplier", 1.0)
            ),
        }
        for index, (row, prompt, output) in enumerate(
            zip(rows, prompts, outputs)
        )
    ]
    pair_frequency = [
        {
            "prompt_tokens": prompt,
            "output_tokens": output,
            "count": count,
        }
        for (prompt, output), count in sorted(
            Counter(zip(prompts, outputs)).items()
        )
    ]

    return {
        "requests": len(rows),
        "tier_mode": tier_mode,
        "arrival_events": len({row["send_at_ms"] for row in rows}),
        "unique_length_pairs": len(set(zip(prompts, outputs))),
        "duration_s": duration_s,
        "realized_request_rate": realized_request_rate,
        # PAPER-ALIGNED-WORKLOAD: This interval load is computed from the exact
        # post-initial-arrival rows, never from a representative length.
        "realized_total_token_rate": realized_total_token_rate,
        "offered_token_totals": {
            "prompt": sum(prompts),
            "output": sum(outputs),
            "prompt_plus_output": sum(totals),
        },
        "prompt_tokens": length_stats(prompts),
        "output_tokens": length_stats(outputs),
        "total_tokens": length_stats(totals),
        "prompt_token_frequency": frequency(prompts),
        "output_token_frequency": frequency(outputs),
        "length_pair_frequency": pair_frequency,
        "request_lengths": request_lengths,
        "tier_requests": dict(
            sorted(Counter(str(row["tier"]) for row in rows).items())
        ),
        "size_class_requests": dict(
            sorted(Counter(str(row["size_class"]) for row in rows).items())
        ),
        # BENCHMARK-V2: Dynamic traces retain exact membership of each offered
        # load regime rather than only reporting a whole-trace rate.
        "arrival_phase_requests": dict(
            sorted(
                Counter(str(row.get("arrival_phase", "steady")) for row in rows).items()
            )
        ),
        "arrival_phase_multipliers": {
            str(row.get("arrival_phase", "steady")): float(
                row.get("arrival_rate_multiplier", 1.0)
            )
            for row in rows
        },
    }


def generate_trace_set(
    *,
    output_dir: Path,
    seeds: tuple[int, ...],
    num_requests: int,
    arrival_rate: float,
    burstiness: float,
    size_profile: str,
    tier_mode: str = "paired",
    arrival_process: str = "normalized_gamma",
    premium_probability: float = 0.5,
    phase_multipliers: tuple[float, float, float] = DEFAULT_PHASE_MULTIPLIERS,
) -> dict[str, Any]:
    """Generate trace files plus one manifest containing exact statistics."""
    output_dir.mkdir(parents=True, exist_ok=True)
    samples = []
    for seed in seeds:
        rows = make_mixed_trace(
            seed=seed,
            arrival_rate=arrival_rate,
            num_requests=num_requests,
            size_profile=size_profile,
            burstiness=burstiness,
            tier_mode=tier_mode,
            arrival_process=arrival_process,
            premium_probability=premium_probability,
            phase_multipliers=phase_multipliers,
        )
        path = output_dir / f"dense_n{num_requests}_seed{seed}.jsonl"
        with path.open("w", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row, sort_keys=True) + "\n")
        samples.append(
            {
                "seed": seed,
                "path": path.name,
                **summarize_trace(rows, tier_mode=tier_mode),
            }
        )

    # MULTI-SOURCE-WORKLOAD: Copy source provenance into every trace-set
    # manifest so a result directory remains interpretable by itself.
    pool_path = LENGTH_POOL_PATHS.get(size_profile)
    pool_metadata = None
    if pool_path is not None:
        raw_pool = json.loads(pool_path.read_text(encoding="utf-8"))
        pool_metadata = {
            key: raw_pool[key]
            for key in (
                "source",
                "source_url",
                "source_rows",
                "retained_pairs",
                "unique_pairs",
                "source_file",
                "transform",
                "filters",
            )
            if key in raw_pool
        }
    manifest = {
        "change_marker": (
            "PAPER-ALIGNED-WORKLOAD"
            if tier_mode == "random"
            else "MULTI-SOURCE-WORKLOAD"
        ),
        "size_profile": size_profile,
        "length_pool": pool_metadata,
        "num_requests_per_trace": num_requests,
        "arrival_rate": arrival_rate,
        "burstiness": burstiness,
        "tier_mode": tier_mode,
        "arrival_process": arrival_process,
        # BENCHMARK-V2: Persist the requested dynamic-load schedule even when
        # a future trace happens to contain no request in a tiny phase.
        "phase_multipliers": list(phase_multipliers),
        "premium_probability": premium_probability,
        "decode_length_control": "max_tokens_with_ignore_eos",
        "seeds": list(seeds),
        "samples": samples,
    }
    manifest_path = output_dir / "dense_trace_set_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--num-requests", type=int, default=512)
    parser.add_argument("--arrival-rate", type=float, default=7.0)
    parser.add_argument("--burstiness", type=float, default=1.0)
    parser.add_argument("--size-profile", default=SIZE_PROFILE)
    # PAPER-ALIGNED-WORKLOAD: Match published random-tier and arrival methods.
    # PAPER-ALIGNED-WORKLOAD: New saved sets use independent priority labels;
    # paired twins remain an explicit causal-control option.
    parser.add_argument("--tier-mode", choices=("paired", "random"), default="random")
    parser.add_argument(
        "--arrival-process",
        choices=(
            "normalized_gamma",
            "poisson",
            "slai_poisson",
            "phased_poisson",
        ),
        default="poisson",
    )
    parser.add_argument(
        "--phase-multipliers",
        default=",".join(str(value) for value in DEFAULT_PHASE_MULTIPLIERS),
        help="three comma-separated base-rate multipliers for phased_poisson",
    )
    parser.add_argument("--premium-probability", type=float, default=0.5)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        phase_multipliers = tuple(
            float(value) for value in args.phase_multipliers.split(",")
        )
    except ValueError as exc:
        raise ValueError("phase multipliers must be numeric") from exc
    if len(phase_multipliers) != 3:
        raise ValueError("phase multipliers must contain exactly three values")
    manifest = generate_trace_set(
        output_dir=args.output_dir,
        seeds=tuple(args.seeds),
        num_requests=args.num_requests,
        arrival_rate=args.arrival_rate,
        burstiness=args.burstiness,
        size_profile=args.size_profile,
        tier_mode=args.tier_mode,
        arrival_process=args.arrival_process,
        premium_probability=args.premium_probability,
        phase_multipliers=phase_multipliers,
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
