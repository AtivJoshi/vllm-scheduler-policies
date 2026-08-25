#!/usr/bin/env python3
"""Generate reproducible continuous-batching benchmark traces."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any


# REALISTIC-WORKLOAD: Preserve the earlier paper-scaled profile as a controlled
# heavy-workload ablation instead of silently replacing its scientific meaning.
PAPER_SCALED_SIZE_CLASSES = {
    "tiny": (32, 16),
    "code_like": (192, 96),
    "chat_like": (512, 192),
    "prefill_heavy": (768, 64),
    "decode_heavy": (64, 512),
    "long_mixed": (512, 384),
}

# PAPER-ALIGNED-WORKLOAD: These are six actual rows from the SLAI-processed
# OpenChat/ShareGPT4 pool after applying this prototype's 896-token cap. They
# are calibration probes only; measured requests retain their exact pool rows.
SLAI_OPENCHAT_CALIBRATION_CLASSES = {
    "tiny": (8, 9),
    "short_answer": (101, 20),
    "decode_heavy": (20, 90),
    "chat_like": (201, 50),
    "prefill_heavy": (611, 20),
    "long_mixed": (699, 99),
}

# PAPER-ALIGNED-WORKLOAD: Actual unscaled rows used only for six affordable
# isolated calibration probes; workload requests still use all raw data rows.
SLAI_OPENCHAT_RAW_CALIBRATION_CLASSES = {
    "tiny": (32, 17),
    "short_answer": (889, 185),
    "decode_heavy": (176, 843),
    "chat_like": (1788, 451),
    "prefill_heavy": (5617, 179),
    "long_mixed": (6403, 899),
}

# REALISTIC-WORKLOAD: Six log-length centroids fitted to the first 1,000
# public BurstGPT rows after selecting valid Conversation-log requests with
# prompt+response <= 896 tokens (523 rows). Counts retain the fitted mixture
# weights; lengths are rounded to nearby multiples of eight for reproducible
# serving. This is a sample-calibrated profile, not a full-trace replay.
BURSTGPT_CONVERSATION_SIZE_CLASSES = {
    "tiny_chat": (24, 24),
    "short_answer": (104, 24),
    "decode_heavy": (24, 336),
    "balanced_chat": (104, 296),
    "prefill_heavy": (352, 40),
    "long_chat": (384, 232),
}
BURSTGPT_CONVERSATION_CLASS_COUNTS = {
    "tiny_chat": 57,
    "short_answer": 72,
    "decode_heavy": 106,
    "balanced_chat": 84,
    "prefill_heavy": 68,
    "long_chat": 136,
}

# REALISTIC-WORKLOAD: The runner defaults to the empirical mixture. The old
# equal-weight profile remains selectable for mechanism and tail-stress tests.
SIZE_PROFILES = {
    "burstgpt_conversation_896_sample_v1": (
        BURSTGPT_CONVERSATION_SIZE_CLASSES,
        BURSTGPT_CONVERSATION_CLASS_COUNTS,
    ),
    "paper_scaled_1024_v1": (
        PAPER_SCALED_SIZE_CLASSES,
        {name: 1 for name in PAPER_SCALED_SIZE_CLASSES},
    ),
    # PAPER-ALIGNED-WORKLOAD: Workload lengths are sampled row-by-row from the
    # corresponding pool; equal weights here apply only to calibration probes.
    "slai_openchat_sharegpt4_scaled_896_v1": (
        SLAI_OPENCHAT_CALIBRATION_CLASSES,
        {name: 1 for name in SLAI_OPENCHAT_CALIBRATION_CLASSES},
    ),
    "slai_openchat_sharegpt4_raw_8192_v1": (
        SLAI_OPENCHAT_RAW_CALIBRATION_CLASSES,
        {name: 1 for name in SLAI_OPENCHAT_RAW_CALIBRATION_CLASSES},
    ),
}
# MULTI-SOURCE-WORKLOAD: Reuse the same six calibration buckets for additional
# empirical pools. Executed lengths still come from each pool exactly; sharing
# buckets keeps the SLO-calibration cost and interpretation fixed.
for _empirical_profile in (
    "burstgpt_stratified_mixed_896_sample_v1",
    "azure_splitwise_conversation_896_v1",
    "azure_splitwise_code_896_v1",
):
    SIZE_PROFILES[_empirical_profile] = (
        BURSTGPT_CONVERSATION_SIZE_CLASSES,
        BURSTGPT_CONVERSATION_CLASS_COUNTS,
    )
SIZE_PROFILE = "burstgpt_conversation_896_sample_v1"
SIZE_CLASSES = SIZE_PROFILES[SIZE_PROFILE][0]
SIZE_CLASS_WEIGHTS = SIZE_PROFILES[SIZE_PROFILE][1]
PRICE_TIERS = {"standard": 1, "premium": 2}
# BENCHMARK-V2: A low-load -> overload -> recovery trace exposes the regime in
# which FCFS ignores value and strict priority over-protects premium requests.
# Multipliers apply to the base request rate; exact sampled arrivals are saved.
DEFAULT_PHASE_MULTIPLIERS = (0.6, 1.5, 0.8)
ARRIVAL_PHASE_NAMES = ("light", "overload", "recovery")
# REALISTIC-WORKLOAD-DENSE: Keep the exact observed length pairs separate from
# the six calibration centroids. Requests draw from this pool without
# replacement within each cycle, producing hundreds of distinct shapes.
LENGTH_POOL_PATHS = {
    "burstgpt_conversation_896_sample_v1": (
        Path(__file__).resolve().parent.parent
        / "profiles"
        / "burstgpt_conversation_896_sample_v1.json"
    ),
    # MULTI-SOURCE-WORKLOAD: These pools preserve source-specific empirical
    # frequencies while retaining the standard/premium price-twin protocol.
    "burstgpt_stratified_mixed_896_sample_v1": (
        Path(__file__).resolve().parent.parent
        / "profiles"
        / "burstgpt_stratified_mixed_896_sample_v1.json"
    ),
    "azure_splitwise_conversation_896_v1": (
        Path(__file__).resolve().parent.parent
        / "profiles"
        / "azure_splitwise_conversation_896_v1.json"
    ),
    "azure_splitwise_code_896_v1": (
        Path(__file__).resolve().parent.parent
        / "profiles"
        / "azure_splitwise_code_896_v1.json"
    ),
    # PAPER-ALIGNED-WORKLOAD: This pool preserves all 30,731 public rows from
    # SLAI's processed OpenChat/ShareGPT4 trace, including repeated pairs.
    "slai_openchat_sharegpt4_scaled_896_v1": (
        Path(__file__).resolve().parent.parent
        / "profiles"
        / "slai_openchat_sharegpt4_scaled_896_v1.json"
    ),
    "slai_openchat_sharegpt4_raw_8192_v1": (
        Path(__file__).resolve().parent.parent
        / "profiles"
        / "slai_openchat_sharegpt4_raw_8192_v1.json"
    ),
}


def get_size_profile(
    name: str,
) -> tuple[dict[str, tuple[int, int]], dict[str, int]]:
    """REALISTIC-WORKLOAD: Return one declared length profile and weights."""
    try:
        return SIZE_PROFILES[name]
    except KeyError as exc:
        available = ", ".join(sorted(SIZE_PROFILES))
        raise ValueError(f"unknown size profile {name!r}; choose from {available}") from exc


def recommended_max_model_len(size_profile: str) -> int:
    """Return the smallest power-of-two context covering the selected profile."""
    path = LENGTH_POOL_PATHS.get(size_profile)
    if path is not None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        max_total = int(raw["filters"]["max_total_tokens"])
    else:
        classes, _ = get_size_profile(size_profile)
        max_total = max(prompt + output for prompt, output in classes.values())
    return 1 << (max_total - 1).bit_length()


def class_epoch_counts(*, size_profile: str, total_epochs: int) -> dict[str, int]:
    """Allocate an exact epoch count using largest-remainder weighting."""
    if total_epochs <= 0:
        raise ValueError("total_epochs must be positive")
    classes, weights = get_size_profile(size_profile)
    total_weight = sum(weights.values())
    quotas = {
        name: total_epochs * weights[name] / total_weight for name in classes
    }
    counts = {name: int(quota) for name, quota in quotas.items()}
    remaining = total_epochs - sum(counts.values())
    order = {name: index for index, name in enumerate(classes)}
    ranked = sorted(
        classes,
        key=lambda name: (-(quotas[name] - counts[name]), order[name]),
    )
    for name in ranked[:remaining]:
        counts[name] += 1
    return counts


def load_length_records(
    size_profile: str,
) -> list[tuple[int, int, int, int, int]] | None:
    """Load source and execution lengths for every empirical dataset row."""
    path = LENGTH_POOL_PATHS.get(size_profile)
    if path is None:
        return None
    raw = json.loads(path.read_text(encoding="utf-8"))
    pairs = [tuple(int(value) for value in pair) for pair in raw["pairs"]]
    if int(raw["retained_pairs"]) != len(pairs):
        raise ValueError(f"length-pool count mismatch in {path}")
    # PAPER-ALIGNED-WORKLOAD: Validate against the profile's declared filter.
    # SLAI explicitly clips both stages to at least one token; older pools use
    # four, so a hard-coded lower bound would corrupt the imported population.
    filters = raw["filters"]
    min_prompt = int(filters["min_prompt_tokens"])
    min_output = int(filters["min_output_tokens"])
    max_total = int(filters["max_total_tokens"])
    if not pairs or any(
        prompt < min_prompt
        or output < min_output
        or prompt + output > max_total
        for prompt, output in pairs
    ):
        raise ValueError(f"invalid length pair in {path}")

    source_rows = raw.get("source_length_rows")
    if source_rows is None:
        # PAPER-ALIGNED-WORKLOAD: Older pools already store executable source
        # lengths directly, so retain their pool position as provenance.
        return [
            (index, prompt, output, prompt, output)
            for index, (prompt, output) in enumerate(pairs)
        ]
    expected_schema = [
        "source_row_index",
        "source_prompt_tokens",
        "source_decode_tokens",
        "execution_prompt_tokens",
        "execution_decode_tokens",
    ]
    if raw.get("source_length_row_schema") != expected_schema:
        raise ValueError(f"unknown source-length schema in {path}")
    records = [tuple(int(value) for value in row) for row in source_rows]
    if len(records) != len(pairs) or any(
        source_index != index
        or source_prompt <= 0
        or source_decode <= 0
        or (execution_prompt, execution_decode) != pairs[index]
        for index, (
            source_index,
            source_prompt,
            source_decode,
            execution_prompt,
            execution_decode,
        ) in enumerate(records)
    ):
        raise ValueError(f"invalid source-length mapping in {path}")
    return records


def load_length_pool(size_profile: str) -> list[tuple[int, int]] | None:
    """REALISTIC-WORKLOAD-DENSE: Load exact executable prompt/decode pairs."""
    records = load_length_records(size_profile)
    if records is None:
        return None
    return [
        (execution_prompt, execution_decode)
        for _, _, _, execution_prompt, execution_decode in records
    ]


def _nearest_size_class(
    *, prompt_tokens: int, output_tokens: int, size_profile: str
) -> str:
    """Assign dense samples to a centroid only for calibrated SLO lookup."""
    classes, _ = get_size_profile(size_profile)
    prompt_log = math.log(prompt_tokens)
    output_log = math.log(output_tokens)
    return min(
        classes,
        key=lambda name: (
            (prompt_log - math.log(classes[name][0])) ** 2
            + (output_log - math.log(classes[name][1])) ** 2
        ),
    )


def _length_definitions(
    *, rng: random.Random, size_profile: str, total_epochs: int
) -> list[tuple[str, int, int, int, int | None, int, int]]:
    """Sample exact pairs when available, otherwise use weighted centroids."""
    size_classes, _ = get_size_profile(size_profile)
    length_records = load_length_records(size_profile)
    if length_records is None:
        epoch_counts = class_epoch_counts(
            size_profile=size_profile,
            total_epochs=total_epochs,
        )
        definitions = [
            (
                size_class,
                prompt_tokens,
                output_tokens,
                replica,
                None,
                prompt_tokens,
                output_tokens,
            )
            for size_class, (prompt_tokens, output_tokens) in size_classes.items()
            for replica in range(epoch_counts[size_class])
        ]
        rng.shuffle(definitions)
        return definitions

    # PAPER-ALIGNED-WORKLOAD: Shuffle complete pool cycles before reusing a row.
    # A 512-request paired control draws 256 rows; random-tier mode draws 512.
    # Either mode exhausts a pool cycle before starting another one.
    selected_records: list[tuple[int, int, int, int, int]] = []
    while len(selected_records) < total_epochs:
        cycle = list(length_records)
        rng.shuffle(cycle)
        selected_records.extend(cycle[: total_epochs - len(selected_records)])
    return [
        (
            _nearest_size_class(
                prompt_tokens=prompt_tokens,
                output_tokens=output_tokens,
                size_profile=size_profile,
            ),
            prompt_tokens,
            output_tokens,
            replica,
            source_row_index,
            source_prompt_tokens,
            source_decode_tokens,
        )
        for replica, (
            source_row_index,
            source_prompt_tokens,
            source_decode_tokens,
            prompt_tokens,
            output_tokens,
        ) in enumerate(selected_records)
    ]


def _arrival_epochs_ms(
    *,
    rng: random.Random,
    count: int,
    arrival_rate: float,
    burstiness: float,
    requests_per_epoch: int,
    arrival_process: str,
    phase_multipliers: tuple[float, float, float],
) -> list[float]:
    """Generate selectable control or paper-aligned arrival epochs."""
    if burstiness <= 0:
        raise ValueError("burstiness must be positive")
    if count == 1:
        return [0.0]

    epoch_rate = arrival_rate / requests_per_epoch
    if arrival_process in {"poisson", "slai_poisson", "phased_poisson"}:
        # PAPER-ALIGNED-WORKLOAD: Preserve unnormalized exponential gaps as in
        # vLLM/Sarathi. SLAI's released generator additionally caps each gap at
        # three times the nominal inter-arrival interval.
        if arrival_process == "phased_poisson":
            if len(phase_multipliers) != len(ARRIVAL_PHASE_NAMES) or any(
                multiplier <= 0.0 for multiplier in phase_multipliers
            ):
                raise ValueError("phase_multipliers must contain three positive values")
            # BENCHMARK-V2: Use the destination request's phase so the first
            # request of a new phase sees the new offered rate immediately.
            gaps = []
            for request_index in range(1, count):
                phase_index = min(
                    len(phase_multipliers) - 1,
                    request_index * len(phase_multipliers) // count,
                )
                phase_rate = epoch_rate * phase_multipliers[phase_index]
                gaps.append(-math.log(1.0 - rng.random()) / phase_rate)
        else:
            gaps = [
                -math.log(1.0 - rng.random()) / epoch_rate
                for _ in range(count - 1)
            ]
        if arrival_process == "slai_poisson":
            gaps = [min(gap, 3.0 / epoch_rate) for gap in gaps]
        send_at_ms = [0.0]
        elapsed_s = 0.0
        for gap in gaps:
            elapsed_s += gap
            send_at_ms.append(round(elapsed_s * 1000.0, 3))
        return send_at_ms
    if arrival_process != "normalized_gamma":
        raise ValueError(f"unknown arrival process: {arrival_process}")

    # REALISTIC-WORKLOAD: The original controlled mode normalizes duration so
    # fixed-QPS variants differ only in the within-trace gamma burst pattern.
    scale = 1.0 / (epoch_rate * burstiness)
    gaps = [rng.gammavariate(burstiness, scale) for _ in range(count - 1)]
    target_duration_s = (count - 1) / epoch_rate
    normalization = target_duration_s / sum(gaps)

    send_at_ms = [0.0]
    elapsed_s = 0.0
    for gap in gaps:
        elapsed_s += gap * normalization
        send_at_ms.append(round(elapsed_s * 1000.0, 3))
    return send_at_ms


def make_mixed_trace(
    *,
    seed: int,
    arrival_rate: float,
    per_stratum: int = 8,
    num_requests: int | None = None,
    size_profile: str = SIZE_PROFILE,
    burstiness: float = 1.0,
    tier_mode: str = "paired",
    arrival_process: str = "normalized_gamma",
    premium_probability: float = 0.5,
    phase_multipliers: tuple[float, float, float] = DEFAULT_PHASE_MULTIPLIERS,
) -> list[dict[str, Any]]:
    """Build controlled twins or paper-aligned independently labeled requests."""
    if arrival_rate <= 0 or per_stratum <= 0:
        raise ValueError("arrival_rate and per_stratum must be positive")
    if tier_mode not in {"paired", "random"}:
        raise ValueError("tier_mode must be 'paired' or 'random'")
    if not 0.0 <= premium_probability <= 1.0:
        raise ValueError("premium_probability must be in [0, 1]")
    if num_requests is not None and num_requests < 1:
        raise ValueError("num_requests must be positive")
    if tier_mode == "paired" and num_requests is not None and (
        num_requests < 2 or num_requests % 2
    ):
        raise ValueError("num_requests must be an even integer of at least 2")
    rng = random.Random(seed)
    size_classes, _ = get_size_profile(size_profile)
    requests_per_epoch = 2 if tier_mode == "paired" else 1
    total_epochs = (
        num_requests // requests_per_epoch
        if num_requests is not None
        else len(size_classes) * per_stratum
    )
    definitions = _length_definitions(
        rng=rng,
        size_profile=size_profile,
        total_epochs=total_epochs,
    )
    arrival_epochs_ms = _arrival_epochs_ms(
        rng=rng,
        count=len(definitions),
        arrival_rate=arrival_rate,
        burstiness=burstiness,
        requests_per_epoch=requests_per_epoch,
        arrival_process=arrival_process,
        phase_multipliers=phase_multipliers,
    )

    rows = []
    for index, definition in enumerate(definitions):
        send_at_ms = arrival_epochs_ms[index]
        if arrival_process == "phased_poisson":
            phase_index = min(
                len(ARRIVAL_PHASE_NAMES) - 1,
                index * len(ARRIVAL_PHASE_NAMES) // len(definitions),
            )
            arrival_phase = ARRIVAL_PHASE_NAMES[phase_index]
            arrival_rate_multiplier = phase_multipliers[phase_index]
        else:
            arrival_phase = "steady"
            arrival_rate_multiplier = 1.0
        (
            size_class,
            prompt_tokens,
            output_tokens,
            replica,
            source_row_index,
            source_prompt_tokens,
            source_decode_tokens,
        ) = definition
        # PROTOTYPE-PRICING: Standard/premium twins have identical shape and
        # scheduled arrival. Alternating row order within every size class
        # removes FCFS bias from client task-creation order as well.
        if tier_mode == "paired":
            tiers = (
                ("standard", "premium")
                if replica % 2 == 0
                else ("premium", "standard")
            )
        else:
            # PAPER-ALIGNED-WORKLOAD: SLAI and ProServe label each request
            # independently rather than manufacturing same-arrival twins.
            tier = (
                "premium"
                if rng.random() < premium_probability
                else "standard"
            )
            tiers = (tier,)
        for tier in tiers:
            rows.append(
                {
                    # REALISTIC-WORKLOAD: Preserve profile provenance so old
                    # and sample-calibrated results cannot be mixed silently.
                    "change_marker": (
                        f"PAPER-ALIGNED-WORKLOAD:{size_profile}"
                        if tier_mode == "random"
                        else f"REALISTIC-WORKLOAD:{size_profile}"
                    ),
                    "request_id": f"{tier}-{size_class}-{replica}",
                    "send_at_ms": round(send_at_ms, 3),
                    # BENCHMARK-V2: Persist the load regime per request so
                    # latency/gain can be analyzed during overload and recovery
                    # instead of being hidden inside one whole-trace average.
                    "arrival_phase": arrival_phase,
                    "arrival_rate_multiplier": arrival_rate_multiplier,
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    # PAPER-ALIGNED-WORKLOAD: Preserve the dataset's original
                    # row lengths separately from lengths requested at runtime.
                    "source_row_index": source_row_index,
                    "source_prompt_tokens": source_prompt_tokens,
                    "source_decode_tokens": source_decode_tokens,
                    "price_weight": PRICE_TIERS[tier],
                    "tier": tier,
                    "size_class": size_class,
                    # PROTOTYPE-PRICING: These placeholders are replaced by
                    # same-machine class calibration before measurement.
                    "ttft_slo_ms": 1000.0,
                    "tbt_slo_ms": 100.0,
                }
            )
    return rows


def make_calibration_trace(
    *, repetitions: int, size_profile: str = SIZE_PROFILE
) -> list[dict[str, Any]]:
    """Build isolated class calibration requests for closed-loop execution."""
    if repetitions <= 0:
        raise ValueError("repetitions must be positive")
    size_classes, _ = get_size_profile(size_profile)
    rows = []
    for size_class, (prompt_tokens, output_tokens) in size_classes.items():
        for replica in range(repetitions):
            rows.append(
                {
                    # REALISTIC-WORKLOAD: Match calibration to the measured
                    # profile rather than reusing SLOs from different lengths.
                    "change_marker": f"REALISTIC-WORKLOAD:{size_profile}",
                    "request_id": f"calibration-{size_class}-{replica}",
                    "send_at_ms": 0.0,
                    "prompt_tokens": prompt_tokens,
                    "output_tokens": output_tokens,
                    "price_weight": 1,
                    "tier": "calibration",
                    "size_class": size_class,
                    "ttft_slo_ms": 1000.0,
                    "tbt_slo_ms": 100.0,
                }
            )
    return rows


def make_warmup_trace(*, size_profile: str = SIZE_PROFILE) -> list[dict[str, Any]]:
    """Exercise an eight-sequence batch before measured requests."""
    size_classes, _ = get_size_profile(size_profile)
    rows = []
    for index in range(8):
        size_class = tuple(size_classes)[index % len(size_classes)]
        prompt_tokens, _ = size_classes[size_class]
        rows.append(
            {
                # REALISTIC-WORKLOAD: Warm the same shapes used by measurement.
                "change_marker": f"REALISTIC-WORKLOAD:{size_profile}",
                "request_id": f"warmup-{index}",
                "send_at_ms": 0.0,
                "prompt_tokens": prompt_tokens,
                "output_tokens": 8,
                "price_weight": 1,
                "tier": "warmup",
                "size_class": size_class,
                "ttft_slo_ms": 1000.0,
                "tbt_slo_ms": 100.0,
            }
        )
    return rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--kind", choices=("mixed", "calibration", "warmup"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260720)
    parser.add_argument("--arrival-rate", type=float, default=12.0)
    # REALISTIC-WORKLOAD: Match vLLM bench's gamma-arrival convention.
    parser.add_argument("--burstiness", type=float, default=1.0)
    # PAPER-ALIGNED-WORKLOAD: CLI-generated performance traces default to
    # independent priority labels and Poisson gaps. Function defaults above
    # retain paired controls for explicit compatibility-sensitive callers.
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
    parser.add_argument(
        "--size-profile", choices=tuple(SIZE_PROFILES), default=SIZE_PROFILE
    )
    parser.add_argument("--per-stratum", type=int, default=8)
    # REALISTIC-WORKLOAD-DENSE: Explicit request count supersedes the legacy
    # per-stratum cardinality while preserving it for old command lines.
    parser.add_argument("--num-requests", type=int)
    parser.add_argument("--calibration-repetitions", type=int, default=3)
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
    if args.kind == "mixed":
        rows = make_mixed_trace(
            seed=args.seed,
            arrival_rate=args.arrival_rate,
            per_stratum=args.per_stratum,
            num_requests=args.num_requests,
            size_profile=args.size_profile,
            burstiness=args.burstiness,
            tier_mode=args.tier_mode,
            arrival_process=args.arrival_process,
            premium_probability=args.premium_probability,
            phase_multipliers=phase_multipliers,
        )
    elif args.kind == "calibration":
        rows = make_calibration_trace(
            repetitions=args.calibration_repetitions,
            size_profile=args.size_profile,
        )
    else:
        rows = make_warmup_trace(size_profile=args.size_profile)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
    print(
        json.dumps(
            {
                "kind": args.kind,
                "requests": len(rows),
                "size_profile": args.size_profile,
                "burstiness": args.burstiness,
                "tier_mode": args.tier_mode,
                "arrival_process": args.arrival_process,
                "premium_probability": args.premium_probability,
                "phase_multipliers": phase_multipliers,
                "output": str(args.output),
            }
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
