#!/usr/bin/env python3
"""Build reviewable empirical length pools from downloaded public traces."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any, Iterable


# MULTI-SOURCE-WORKLOAD: Keep the same 896-token execution envelope across
# sources so distribution changes do not also change the server context limit.
MIN_TOKENS = 4
MAX_TOTAL_TOKENS = 896
# PAPER-ALIGNED-WORKLOAD: The released SLAI file is filtered for an 8K model.
# Use its supported length-scaling mechanism before applying the local cap so
# long rows do not collapse into an artificial spike at 896 tokens.
SLAI_SOURCE_MAX_TOTAL_TOKENS = 8192


def _retained_pairs(rows: Iterable[tuple[int, int]]) -> list[list[int]]:
    return [
        [prompt, output]
        for prompt, output in rows
        if prompt >= MIN_TOKENS
        and output >= MIN_TOKENS
        and prompt + output <= MAX_TOTAL_TOKENS
    ]


def _write_pool(
    *,
    output: Path,
    metadata: dict[str, Any],
    pairs: list[list[int]],
    min_tokens: int = MIN_TOKENS,
    max_total_tokens: int = MAX_TOTAL_TOKENS,
    source_length_rows: list[list[int]] | None = None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "change_marker": "MULTI-SOURCE-WORKLOAD",
        **metadata,
        "filters": {
            "min_prompt_tokens": min_tokens,
            "min_output_tokens": min_tokens,
            "max_total_tokens": max_total_tokens,
        },
        "retained_pairs": len(pairs),
        "unique_pairs": len({tuple(pair) for pair in pairs}),
        "pairs": pairs,
    }
    if source_length_rows is not None:
        # PAPER-ALIGNED-WORKLOAD: Keep the unmodified dataset lengths beside
        # the execution lengths so every transformation is reversible/auditable.
        payload["source_length_row_schema"] = [
            "source_row_index",
            "source_prompt_tokens",
            "source_decode_tokens",
            "execution_prompt_tokens",
            "execution_decode_tokens",
        ]
        payload["source_length_rows"] = source_length_rows
    output.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def build_burstgpt_pool(paths: list[Path], output: Path) -> None:
    """MULTI-SOURCE-WORKLOAD: Sample separated BurstGPT time windows."""
    rows_by_index: dict[int, dict[str, Any]] = {}
    for path in paths:
        payload = json.loads(path.read_text(encoding="utf-8"))
        for wrapped in payload["rows"]:
            rows_by_index[int(wrapped["row_idx"])] = wrapped["row"]

    ordered = sorted(rows_by_index.items())
    log_types = Counter(str(row["Log Type"]) for _, row in ordered)
    pairs = _retained_pairs(
        (
            int(row["Request tokens"]),
            int(row["Response tokens"]),
        )
        for _, row in ordered
    )
    _write_pool(
        output=output,
        metadata={
            "source": "lzzmm/BurstGPT train; 10 separated 100-row windows",
            "source_url": "https://huggingface.co/datasets/lzzmm/BurstGPT",
            "source_rows": len(ordered),
            "source_row_offsets": [index for index, _ in ordered[::100]],
            "source_log_type_counts": dict(sorted(log_types.items())),
        },
        pairs=pairs,
    )


def build_azure_pool(path: Path, output: Path, *, workload: str) -> None:
    """MULTI-SOURCE-WORKLOAD: Import one official Azure/Splitwise subtype."""
    with path.open(newline="", encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    pairs = _retained_pairs(
        (int(row["ContextTokens"]), int(row["GeneratedTokens"])) for row in rows
    )
    _write_pool(
        output=output,
        metadata={
            "source": f"Azure LLM inference trace 2023 ({workload})",
            "source_url": (
                "https://github.com/Azure/AzurePublicDataset/blob/master/"
                f"data/AzureLLMInferenceTrace_{workload}.csv"
            ),
            "source_rows": len(rows),
            "timestamp_start": rows[0]["TIMESTAMP"],
            "timestamp_end": rows[-1]["TIMESTAMP"],
        },
        pairs=pairs,
    )


def build_slai_openchat_pool(path: Path, output: Path) -> None:
    """PAPER-ALIGNED-WORKLOAD: Preserve SLAI's row-wise length protocol."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    # PAPER-ALIGNED-WORKLOAD: SLAI exposes separate prefill/decode scale factors
    # and proportionally reduces both stages after scaling when needed. Scale
    # the 8K population into this prototype's 896-token execution envelope.
    pairs = []
    source_length_rows = []
    for source_row_index, row in enumerate(rows):
        source_prompt = int(row["num_prefill_tokens"])
        source_decode = int(row["num_decode_tokens"])
        prompt = max(
            1,
            source_prompt * MAX_TOTAL_TOKENS
            // SLAI_SOURCE_MAX_TOTAL_TOKENS,
        )
        output_tokens = max(
            1,
            source_decode * MAX_TOTAL_TOKENS
            // SLAI_SOURCE_MAX_TOTAL_TOKENS,
        )
        total = prompt + output_tokens
        excess = max(0, total - MAX_TOTAL_TOKENS)
        prompt = max(1, prompt - math.ceil(excess * prompt / total))
        output_tokens = max(
            1,
            output_tokens - math.ceil(excess * output_tokens / total),
        )
        if prompt + output_tokens > MAX_TOTAL_TOKENS:
            raise ValueError("proportional SLAI length cap exceeded")
        pairs.append([prompt, output_tokens])
        source_length_rows.append(
            [
                source_row_index,
                source_prompt,
                source_decode,
                prompt,
                output_tokens,
            ]
        )

    _write_pool(
        output=output,
        metadata={
            "change_marker": "PAPER-ALIGNED-WORKLOAD",
            "source": "SLAI processed openchat_shareGPT4 request lengths",
            "source_url": "https://github.com/agrimUT/SLAI",
            "source_file": path.name,
            "source_rows": len(rows),
            "transform": (
                "SLAI prompt/decode scale factor 896/8192, then proportional "
                "cap with max_total_tokens=896 and a one-token lower bound"
            ),
        },
        pairs=pairs,
        min_tokens=1,
        source_length_rows=source_length_rows,
    )


def build_slai_openchat_raw_pool(path: Path, output: Path) -> None:
    """PAPER-ALIGNED-WORKLOAD: Preserve every SLAI length without scaling."""
    with path.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))

    pairs = []
    source_length_rows = []
    for source_row_index, row in enumerate(rows):
        prompt = int(row["num_prefill_tokens"])
        decode = int(row["num_decode_tokens"])
        if prompt <= 0 or decode <= 0 or prompt + decode > SLAI_SOURCE_MAX_TOTAL_TOKENS:
            raise ValueError("invalid raw SLAI length row")
        pairs.append([prompt, decode])
        source_length_rows.append(
            [source_row_index, prompt, decode, prompt, decode]
        )

    _write_pool(
        output=output,
        metadata={
            "change_marker": "PAPER-ALIGNED-WORKLOAD",
            "source": "SLAI processed openchat_shareGPT4 request lengths",
            "source_url": "https://github.com/agrimUT/SLAI",
            "source_file": path.name,
            "source_rows": len(rows),
            "transform": "none; source and execution lengths are identical",
        },
        pairs=pairs,
        min_tokens=1,
        max_total_tokens=SLAI_SOURCE_MAX_TOTAL_TOKENS,
        source_length_rows=source_length_rows,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--burstgpt-json", type=Path, nargs="+", required=True)
    parser.add_argument("--azure-conversation-csv", type=Path, required=True)
    parser.add_argument("--azure-code-csv", type=Path, required=True)
    # PAPER-ALIGNED-WORKLOAD: Optional because the older three-source rebuild
    # command remains valid when the SLAI repository is not checked out.
    parser.add_argument("--slai-openchat-csv", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    build_burstgpt_pool(
        args.burstgpt_json,
        args.output_dir / "burstgpt_stratified_mixed_896_sample_v1.json",
    )
    build_azure_pool(
        args.azure_conversation_csv,
        args.output_dir / "azure_splitwise_conversation_896_v1.json",
        workload="conv",
    )
    build_azure_pool(
        args.azure_code_csv,
        args.output_dir / "azure_splitwise_code_896_v1.json",
        workload="code",
    )
    if args.slai_openchat_csv is not None:
        build_slai_openchat_pool(
            args.slai_openchat_csv,
            args.output_dir / "slai_openchat_sharegpt4_scaled_896_v1.json",
        )
        build_slai_openchat_raw_pool(
            args.slai_openchat_csv,
            args.output_dir / "slai_openchat_sharegpt4_raw_8192_v1.json",
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
