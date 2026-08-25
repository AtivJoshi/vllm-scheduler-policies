#!/usr/bin/env python3
"""Open-loop streaming client for priced mixed-arrival traces.

PROTOTYPE-PRICING: This client deliberately uses only the Python standard
library so the Unity project environment needs no new benchmark dependency.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class TraceRequest:
    request_id: str
    send_at_ms: float
    prompt_tokens: int
    output_tokens: int
    price_weight: float
    tier: str
    size_class: str
    ttft_slo_ms: float
    tbt_slo_ms: float
    # BENCHMARK-V2: Optional load-regime labels support dynamic-load analysis
    # while remaining backward compatible with the existing saved traces.
    arrival_phase: str = "steady"
    arrival_rate_multiplier: float = 1.0
    # PAPER-ALIGNED-WORKLOAD: Optional provenance fields distinguish the
    # dataset row from the shorter lengths executed by this 1K-context setup.
    source_row_index: int | None = None
    source_prompt_tokens: int | None = None
    source_decode_tokens: int | None = None


def load_trace(path: Path) -> list[TraceRequest]:
    requests: list[TraceRequest] = []
    seen_ids: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            raw = json.loads(line)
            raw.pop("change_marker", None)
            request = TraceRequest(**raw)
            if request.request_id in seen_ids:
                raise ValueError(f"duplicate request_id on line {line_number}")
            if request.send_at_ms < 0:
                raise ValueError("send_at_ms must be non-negative")
            if request.prompt_tokens <= 0 or request.output_tokens <= 0:
                raise ValueError("prompt_tokens and output_tokens must be positive")
            if request.price_weight < 1 or not float(
                request.price_weight
            ).is_integer():
                raise ValueError("pilot price_weight must be a positive integer")
            seen_ids.add(request.request_id)
            requests.append(request)
    return requests


def apply_slo_config(
    requests: list[TraceRequest], path: Path
) -> list[TraceRequest]:
    """Apply price-independent, size-class SLOs from calibration output."""
    # PROTOTYPE-PRICING: The same class-specific SLO is applied to standard
    # and premium requests, so pricing cannot silently make the metric easier.
    raw = json.loads(path.read_text(encoding="utf-8"))
    classes = raw.get("classes")
    if not isinstance(classes, dict):
        raise ValueError("SLO config must contain a classes object")

    calibrated: list[TraceRequest] = []
    for request in requests:
        class_slo = classes.get(request.size_class)
        if not isinstance(class_slo, dict):
            raise ValueError(
                f"missing SLO calibration for size class {request.size_class}"
            )
        calibrated.append(
            replace(
                request,
                ttft_slo_ms=float(class_slo["ttft_slo_ms"]),
                tbt_slo_ms=float(class_slo["tbt_slo_ms"]),
            )
        )
    return calibrated


def priority_from_price(price_weight: float) -> int:
    """PROTOTYPE-PRICING: Invert the scheduler-side ``1 - priority`` map."""
    if price_weight < 1 or not float(price_weight).is_integer():
        raise ValueError("price_weight must be a positive integer")
    return 1 - int(price_weight)


def make_prompt(target_tokens: int) -> str:
    """Build a deterministic, approximately one-token-per-unit prompt."""
    if target_tokens <= 0:
        raise ValueError("target_tokens must be positive")
    # PROTOTYPE-PRICING: add_special_tokens=false and repeated ASCII units make
    # lengths reproducible; the response usage field records the actual count.
    return "x" + " x" * (target_tokens - 1)


def make_payload(
    request: TraceRequest,
    *,
    model: str,
    send_priority: bool,
) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "model": model,
        "request_id": request.request_id,
        # PROTOTYPE-PRICING: Isolate synthetic requests in vLLM's prefix cache.
        # Otherwise identical length-control prompts change the native token
        # count after the LP snapshot and create a false translation mismatch.
        "cache_salt": request.request_id,
        "prompt": make_prompt(request.prompt_tokens),
        # PAPER-ALIGNED-WORKLOAD: output_tokens is a per-row decode demand, not
        # a population statistic. max_tokens plus ignore_eos forces that amount
        # of decode work unless the request fails or hits another hard limit.
        "max_tokens": request.output_tokens,
        "temperature": 0,
        "ignore_eos": True,
        "add_special_tokens": False,
        "stream": True,
        "stream_options": {"include_usage": True},
        # PROTOTYPE-PRICING: logprobs expose token counts for each SSE chunk,
        # making token deadline gain more precise than text-chunk counting.
        "logprobs": 1,
        "return_tokens_as_token_ids": True,
    }
    if send_priority:
        payload["priority"] = priority_from_price(request.price_weight)
    return payload


def _post_streaming_request(
    request: TraceRequest,
    *,
    endpoint: str,
    model: str,
    send_priority: bool,
    timeout_s: float,
    experiment_start: float,
    trace_index: int,
) -> dict[str, Any]:
    start = time.perf_counter()
    result: dict[str, Any] = {
        "change_marker": "PROTOTYPE-PRICING",
        "trace_index": trace_index,
        **asdict(request),
        "priority_sent": (
            priority_from_price(request.price_weight) if send_priority else 0
        ),
        "actual_send_at_ms": (start - experiment_start) * 1000.0,
        "ok": False,
        "status_code": None,
        "first_token_ms": None,
        "end_to_end_ms": None,
        "token_timestamps_ms": [],
        "observed_stream_chunks": 0,
        "actual_prompt_tokens": None,
        "actual_output_tokens": None,
        "prompt_length_match": None,
        "decode_length_match": None,
        "decode_length_control": "max_tokens_with_ignore_eos",
        "error": None,
    }
    body = json.dumps(
        make_payload(request, model=model, send_priority=send_priority)
    ).encode("utf-8")
    http_request = urllib.request.Request(
        endpoint,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    try:
        with urllib.request.urlopen(http_request, timeout=timeout_s) as response:
            result["status_code"] = response.status
            for raw_line in response:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    continue
                chunk = json.loads(data)
                usage = chunk.get("usage")
                if usage:
                    result["actual_prompt_tokens"] = usage.get("prompt_tokens")
                    result["actual_output_tokens"] = usage.get(
                        "completion_tokens"
                    )
                choices = chunk.get("choices") or []
                if not choices:
                    continue
                choice = choices[0]
                logprobs = choice.get("logprobs") or {}
                token_count = len(logprobs.get("tokens") or [])
                if token_count == 0 and choice.get("text"):
                    token_count = 1
                if token_count:
                    token_time_ms = (time.perf_counter() - start) * 1000.0
                    if result["first_token_ms"] is None:
                        result["first_token_ms"] = token_time_ms
                    result["token_timestamps_ms"].extend(
                        [token_time_ms] * token_count
                    )
                    result["observed_stream_chunks"] += 1

        # PAPER-ALIGNED-WORKLOAD: Keep a per-request check; do not infer actual
        # work from the requested maximum when the server reports usage.
        if result["actual_prompt_tokens"] is not None:
            result["prompt_length_match"] = (
                int(result["actual_prompt_tokens"]) == request.prompt_tokens
            )
        if result["actual_output_tokens"] is not None:
            result["decode_length_match"] = (
                int(result["actual_output_tokens"]) == request.output_tokens
            )
        result["ok"] = True
    except urllib.error.HTTPError as exc:
        result["status_code"] = exc.code
        result["error"] = exc.read().decode("utf-8", errors="replace")
    except Exception as exc:  # noqa: BLE001 - each request must be recorded
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        result["end_to_end_ms"] = (time.perf_counter() - start) * 1000.0
    return result


async def _run_one(
    request: TraceRequest,
    *,
    trace_index: int,
    experiment_start: float,
    endpoint: str,
    model: str,
    send_priority: bool,
    timeout_s: float,
) -> dict[str, Any]:
    delay_s = request.send_at_ms / 1000.0 - (
        time.perf_counter() - experiment_start
    )
    if delay_s > 0:
        await asyncio.sleep(delay_s)
    return await asyncio.to_thread(
        _post_streaming_request,
        request,
        endpoint=endpoint,
        model=model,
        send_priority=send_priority,
        timeout_s=timeout_s,
        experiment_start=experiment_start,
        trace_index=trace_index,
    )


async def run_trace(
    requests: list[TraceRequest],
    *,
    endpoint: str,
    model: str,
    send_priority: bool,
    timeout_s: float,
    closed_loop: bool = False,
) -> list[dict[str, Any]]:
    experiment_start = time.perf_counter()
    if closed_loop:
        # PROTOTYPE-PRICING: Calibration is deliberately closed-loop so each
        # size-class latency is measured without queueing behind another job.
        results = []
        for index, request in enumerate(requests):
            results.append(
                await asyncio.to_thread(
                    _post_streaming_request,
                    request,
                    endpoint=endpoint,
                    model=model,
                    send_priority=send_priority,
                    timeout_s=timeout_s,
                    experiment_start=experiment_start,
                    trace_index=index,
                )
            )
        return results

    tasks = [
        asyncio.create_task(
            _run_one(
                request,
                trace_index=index,
                experiment_start=experiment_start,
                endpoint=endpoint,
                model=model,
                send_priority=send_priority,
                timeout_s=timeout_s,
            )
        )
        for index, request in enumerate(requests)
    ]
    results = await asyncio.gather(*tasks)
    return sorted(results, key=lambda item: item["trace_index"])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trace", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-url", default="http://127.0.0.1:8000")
    parser.add_argument("--model", default="qwen3-0.6b")
    parser.add_argument("--send-priority", action="store_true")
    parser.add_argument("--slo-config", type=Path)
    parser.add_argument("--closed-loop", action="store_true")
    parser.add_argument("--timeout-s", type=float, default=180.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    requests = load_trace(args.trace)
    if args.slo_config:
        requests = apply_slo_config(requests, args.slo_config)
    endpoint = args.base_url.rstrip("/") + "/v1/completions"
    results = asyncio.run(
        run_trace(
            requests,
            endpoint=endpoint,
            model=args.model,
            send_priority=args.send_priority,
            timeout_s=args.timeout_s,
            closed_loop=args.closed_loop,
        )
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8") as handle:
        for result in results:
            handle.write(json.dumps(result, sort_keys=True) + "\n")

    print(
        json.dumps(
            {
                "requests": len(results),
                "successful": sum(bool(item["ok"]) for item in results),
                "failed": sum(not item["ok"] for item in results),
                "output": str(args.output),
            },
            sort_keys=True,
        )
    )
    return 0 if all(item["ok"] for item in results) else 1


if __name__ == "__main__":
    raise SystemExit(main())
