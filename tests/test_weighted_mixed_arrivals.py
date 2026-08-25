"""PROTOTYPE-PRICING: Pure tests for the priced trace benchmark."""

from collections import Counter
import json
from pathlib import Path

from experiments.weighted_mixed_arrivals.scripts.analyze_trace import summarize
from experiments.weighted_mixed_arrivals.scripts.aggregate_seed_runs import (
    aggregate_seed_runs,
)
from experiments.weighted_mixed_arrivals.scripts.build_scheduler_metadata import (
    build_metadata,
)
from experiments.weighted_mixed_arrivals.scripts.calibrate_slos import calibrate
from experiments.weighted_mixed_arrivals.scripts.make_trace import (
    BURSTGPT_CONVERSATION_CLASS_COUNTS,
    PAPER_SCALED_SIZE_CLASSES,
    SLAI_OPENCHAT_CALIBRATION_CLASSES,
    SLAI_OPENCHAT_RAW_CALIBRATION_CLASSES,
    SIZE_CLASSES,
    SIZE_PROFILE,
    SIZE_PROFILES,
    load_length_records,
    load_length_pool,
    make_calibration_trace,
    make_mixed_trace,
    make_warmup_trace,
    recommended_max_model_len,
)
from experiments.weighted_mixed_arrivals.scripts.make_trace_set import (
    generate_trace_set,
)
from experiments.weighted_mixed_arrivals.scripts.run_trace import (
    TraceRequest,
    apply_slo_config,
    load_trace,
    make_payload,
    priority_from_price,
)


def _trace_request(**overrides):
    values = {
        "request_id": "r0",
        "send_at_ms": 0,
        "prompt_tokens": 8,
        "output_tokens": 4,
        "price_weight": 2.0,
        "tier": "premium",
        "size_class": "fast",
        "ttft_slo_ms": 100.0,
        "tbt_slo_ms": 20.0,
    }
    values.update(overrides)
    return TraceRequest(**values)


def test_priority_and_payload_use_explicit_price_protocol():
    request = _trace_request()

    assert priority_from_price(1.0) == 0
    assert priority_from_price(2.0) == -1
    weighted = make_payload(request, model="model", send_priority=True)
    control = make_payload(request, model="model", send_priority=False)
    assert weighted["priority"] == -1
    assert "priority" not in control
    assert weighted["request_id"] == "r0"
    assert weighted["cache_salt"] == "r0"
    assert weighted["max_tokens"] == 4
    # PAPER-ALIGNED-WORKLOAD: The requested decode length becomes exact service
    # demand only because EOS stopping is disabled for the throughput replay.
    assert weighted["ignore_eos"] is True


def test_load_trace_ignores_marker_and_rejects_duplicate_ids(tmp_path):
    trace = tmp_path / "trace.jsonl"
    row = {
        "change_marker": "PROTOTYPE-PRICING",
        **_trace_request().__dict__,
    }
    trace.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert load_trace(trace) == [_trace_request()]

    trace.write_text(json.dumps(row) + "\n" + json.dumps(row) + "\n")
    try:
        load_trace(trace)
    except ValueError as exc:
        assert "duplicate request_id" in str(exc)
    else:
        raise AssertionError("duplicate request ids must fail")


def test_summary_reports_weighted_deadline_gain_and_groups():
    record = {
        **_trace_request().__dict__,
        "ok": True,
        "actual_send_at_ms": 0.0,
        "first_token_ms": 50.0,
        "end_to_end_ms": 200.0,
        "token_timestamps_ms": [50.0, 60.0, 70.0, 200.0],
        "actual_output_tokens": 4,
    }

    summary = summarize([record])

    assert summary["overall"]["weighted_token_deadline_gain"] == 6.0
    assert summary["overall"]["normalized_weighted_token_deadline_gain"] == 0.75
    assert summary["overall"]["weighted_first_token_deadline_gain"] == 2.0
    assert summary["overall"]["weighted_decode_token_deadline_gain"] == 4.0
    assert summary["overall"]["p99_ttft_ms"] == 50.0
    assert summary["groups"]["tier=premium"]["successful"] == 1
    assert summary["groups"]["arrival_phase=steady"]["successful"] == 1
    assert summary["groups"]["arrival_phase=steady"]["makespan_s"] == 0.2
    assert (
        summary["groups"]["arrival_phase=steady"][
            "weighted_slo_goodput_per_s"
        ]
        == 0.0
    )
    assert summary["groups"]["size=fast"]["requests"] == 1
    assert summary["groups"]["prompt_len=short_1_512"]["requests"] == 1
    assert summary["prompt_length_bands"]["long_2049_plus"] == [2049, None]
    assert summary["overall"]["actual_output_tokens"] == 4
    assert summary["overall"]["output_token_throughput_per_s"] == 20.0
    assert summary["overall"]["average_decode_concurrency"] == 0.75


def test_mixed_trace_is_balanced_reproducible_and_continuous_batch_sized():
    first = make_mixed_trace(seed=7, arrival_rate=12.0, per_stratum=8)
    second = make_mixed_trace(seed=7, arrival_rate=12.0, per_stratum=8)

    assert first == second
    assert {row["change_marker"] for row in first} == {
        f"REALISTIC-WORKLOAD:{SIZE_PROFILE}"
    }
    # LP-GUIDED-SIZES: Keep cardinality assertions tied to the declared
    # profile so adding a class cannot silently desynchronize the runner.
    assert len(first) == 2 * len(SIZE_CLASSES) * 8
    assert first[0]["send_at_ms"] == 0.0
    assert all(
        left["send_at_ms"] <= right["send_at_ms"]
        for left, right in zip(first, first[1:])
    )
    pairs = list(zip(first[::2], first[1::2]))
    assert all(
        left["send_at_ms"] == right["send_at_ms"]
        and left["size_class"] == right["size_class"]
        and {left["tier"], right["tier"]} == {"standard", "premium"}
        for left, right in pairs
    )
    # REALISTIC-WORKLOAD-DENSE: Every price tier sees the same exact empirical
    # draws, while lengths are no longer restricted to six centroids.
    strata = Counter((row["tier"], row["size_class"]) for row in first)
    assert all(
        strata[("standard", size_class)] == strata[("premium", size_class)]
        for size_class in SIZE_CLASSES
    )
    assert len({(row["prompt_tokens"], row["output_tokens"]) for row in first}) > 40
    # REALISTIC-WORKLOAD: Rate normalization removes seed-to-seed offered-load
    # drift while retaining gamma-distributed gaps within the trace.
    assert abs(first[-1]["send_at_ms"] - 7833.333) < 0.001
    assert len(make_calibration_trace(repetitions=3)) == 3 * len(SIZE_CLASSES)
    assert len(make_warmup_trace()) == 8


def test_realistic_default_and_paper_scaled_ablation_fit_context_limit():
    # REALISTIC-WORKLOAD: Pin the sampled profile so benchmark provenance and
    # output-demand assumptions remain reviewable.
    assert SIZE_CLASSES == {
        "tiny_chat": (24, 24),
        "short_answer": (104, 24),
        "decode_heavy": (24, 336),
        "balanced_chat": (104, 296),
        "prefill_heavy": (352, 40),
        "long_chat": (384, 232),
    }
    assert sum(BURSTGPT_CONVERSATION_CLASS_COUNTS.values()) == 523
    assert all(prompt + output <= 896 for prompt, output in SIZE_CLASSES.values())
    assert all(
        prompt + output <= 896
        for prompt, output in PAPER_SCALED_SIZE_CLASSES.values()
    )


def test_dense_empirical_pool_and_large_trace_preserve_many_lengths():
    # REALISTIC-WORKLOAD-DENSE: A main trace samples rows, not six centroids.
    pool = load_length_pool(SIZE_PROFILE)
    assert pool is not None
    assert len(pool) == 523

    trace = make_mixed_trace(
        seed=20260721,
        arrival_rate=7.0,
        num_requests=512,
    )
    epochs = trace[::2]
    assert len(trace) == 512
    assert len({(row["prompt_tokens"], row["output_tokens"]) for row in epochs}) > 240
    assert all(
        left["prompt_tokens"] == right["prompt_tokens"]
        and left["output_tokens"] == right["output_tokens"]
        for left, right in zip(trace[::2], trace[1::2])
    )


def test_multi_source_empirical_pools_are_saved_and_selectable():
    # MULTI-SOURCE-WORKLOAD: Pin the public samples and prevent a profile name
    # from silently falling back to six synthetic centroids.
    expected_pool_sizes = {
        "burstgpt_stratified_mixed_896_sample_v1": 887,
        "azure_splitwise_conversation_896_v1": 7846,
        "azure_splitwise_code_896_v1": 2878,
        # PAPER-ALIGNED-WORKLOAD: Pin every row released with SLAI's processed
        # OpenChat/ShareGPT4 trace rather than a fitted length representative.
        "slai_openchat_sharegpt4_scaled_896_v1": 30731,
        "slai_openchat_sharegpt4_raw_8192_v1": 30731,
    }
    assert expected_pool_sizes.keys() <= SIZE_PROFILES.keys()
    for profile, expected_size in expected_pool_sizes.items():
        pool = load_length_pool(profile)
        assert pool is not None
        assert len(pool) == expected_size
        trace = make_mixed_trace(
            seed=20260721,
            arrival_rate=7.0,
            num_requests=32,
            size_profile=profile,
        )
        assert len(trace) == 32
        assert all(
            left["prompt_tokens"] == right["prompt_tokens"]
            and left["output_tokens"] == right["output_tokens"]
            for left, right in zip(trace[::2], trace[1::2])
        )


def test_paper_aligned_random_tiers_and_slai_poisson_are_reproducible():
    # PAPER-ALIGNED-WORKLOAD: Published protocols label individual requests;
    # they do not duplicate every sampled length into a same-arrival price twin.
    kwargs = {
        "seed": 20260721,
        "arrival_rate": 1.6,
        "num_requests": 257,
        "size_profile": "slai_openchat_sharegpt4_scaled_896_v1",
        "tier_mode": "random",
        "arrival_process": "slai_poisson",
        "premium_probability": 0.05,
    }
    first = make_mixed_trace(**kwargs)
    second = make_mixed_trace(**kwargs)

    assert first == second
    assert len(first) == 257
    assert len({row["request_id"] for row in first}) == 257
    assert {row["change_marker"] for row in first} == {
        "PAPER-ALIGNED-WORKLOAD:slai_openchat_sharegpt4_scaled_896_v1"
    }
    assert {row["tier"] for row in first} == {"standard", "premium"}
    gaps_ms = [
        right["send_at_ms"] - left["send_at_ms"]
        for left, right in zip(first, first[1:])
    ]
    assert max(gaps_ms) <= 3.0 / 1.6 * 1000.0 + 0.001
    assert first[-1]["send_at_ms"] != (len(first) - 1) / 1.6 * 1000.0
    assert all(
        row["prompt_tokens"] + row["output_tokens"] <= 896 for row in first
    )
    assert all(row["source_row_index"] is not None for row in first)
    assert all(row["source_prompt_tokens"] > 0 for row in first)
    assert all(row["source_decode_tokens"] > 0 for row in first)
    assert tuple(SLAI_OPENCHAT_CALIBRATION_CLASSES.values())[0] == (8, 9)


def test_phased_poisson_persists_light_overload_and_recovery_regimes():
    # BENCHMARK-V2: One saved trace must expose dynamic-load behavior without
    # changing request lengths or priorities between scheduler variants.
    ninety_requests = 90
    rows = make_mixed_trace(
        seed=20260721,
        arrival_rate=7.0,
        num_requests=ninety_requests,
        size_profile="burstgpt_conversation_896_sample_v1",
        tier_mode="random",
        arrival_process="phased_poisson",
        premium_probability=0.5,
        phase_multipliers=(0.6, 1.5, 0.8),
    )

    assert len(rows) == ninety_requests
    assert Counter(row["arrival_phase"] for row in rows) == {
        "light": 30,
        "overload": 30,
        "recovery": 30,
    }
    # BENCHMARK-V2: The main mechanism source must expose every calibrated
    # prefill/decode shape; a natural but one-shape-dominated source is a
    # robustness workload, not the primary policy test.
    assert set(Counter(row["size_class"] for row in rows)) == set(SIZE_CLASSES)
    assert {
        row["arrival_phase"]: row["arrival_rate_multiplier"] for row in rows
    } == {"light": 0.6, "overload": 1.5, "recovery": 0.8}
    phase_gaps = {}
    for phase in ("light", "overload", "recovery"):
        phase_rows = [row for row in rows if row["arrival_phase"] == phase]
        phase_gaps[phase] = [
            right["send_at_ms"] - left["send_at_ms"]
            for left, right in zip(phase_rows, phase_rows[1:])
        ]
    assert sum(phase_gaps["overload"]) / len(phase_gaps["overload"]) < sum(
        phase_gaps["light"]
    ) / len(phase_gaps["light"])


def test_seed_array_isolates_parallel_result_roots():
    # BENCHMARK-V2: Parallel array tasks must never share the timestamp-only
    # lower-level default, or their policy repeats and SLO files overwrite.
    script = Path(
        "experiments/weighted_mixed_arrivals/scripts/"
        "unity_priority_slo_benchmark.sbatch"
    ).read_text(encoding="utf-8")

    assert "SLURM_ARRAY_JOB_ID" in script
    assert "SLURM_ARRAY_TASK_ID" in script
    assert 'seed_${TRACE_SEED}' in script
    assert 'run_unity_priority_slo_benchmark.sh "${RUN_ROOT}"' in script

    # BENCHMARK-V2: Pin the measured-capacity mechanism workload separately
    # from naturally skewed source-robustness profiles.
    runner = Path(
        "experiments/weighted_mixed_arrivals/scripts/"
        "run_unity_priority_slo_benchmark.sh"
    ).read_text(encoding="utf-8")
    assert "burstgpt_conversation_896_sample_v1" in runner
    assert 'ARRIVAL_RATE="${ARRIVAL_RATE:-3.0}"' in runner
    assert 'PHASE_MULTIPLIERS="${PHASE_MULTIPLIERS:-0.6,1.5,0.5}"' in runner


def test_slai_pool_preserves_raw_and_executed_lengths_row_by_row():
    # PAPER-ALIGNED-WORKLOAD: The first public SLAI row is 74/918 tokens; the
    # execution pair is separately scaled for the local 1K-context server.
    records = load_length_records("slai_openchat_sharegpt4_scaled_896_v1")
    assert records is not None
    assert len(records) == 30731
    assert records[0] == (0, 74, 918, 8, 100)
    assert any(
        source_prompt != execution_prompt or source_decode != execution_decode
        for _, source_prompt, source_decode, execution_prompt, execution_decode
        in records
    )

    raw_records = load_length_records(
        "slai_openchat_sharegpt4_raw_8192_v1"
    )
    assert raw_records is not None
    assert raw_records[0] == (0, 74, 918, 74, 918)
    assert all(
        source_prompt == execution_prompt and source_decode == execution_decode
        for _, source_prompt, source_decode, execution_prompt, execution_decode
        in raw_records
    )
    assert recommended_max_model_len(
        "slai_openchat_sharegpt4_raw_8192_v1"
    ) == 8192
    assert recommended_max_model_len(
        "slai_openchat_sharegpt4_scaled_896_v1"
    ) == 1024
    assert tuple(SLAI_OPENCHAT_RAW_CALIBRATION_CLASSES.values())[0] == (32, 17)


def test_trace_set_saves_multiple_samples_and_manifest(tmp_path):
    # REALISTIC-WORKLOAD-DENSE: Saved seeds are first-class benchmark inputs.
    manifest = generate_trace_set(
        output_dir=tmp_path,
        seeds=(101, 102, 103),
        num_requests=32,
        arrival_rate=7.0,
        burstiness=1.0,
        size_profile=SIZE_PROFILE,
        arrival_process="phased_poisson",
        phase_multipliers=(0.6, 1.5, 0.5),
    )

    assert manifest["seeds"] == [101, 102, 103]
    assert len(manifest["samples"]) == 3
    assert all(sample["requests"] == 32 for sample in manifest["samples"])
    assert all(sample["unique_length_pairs"] >= 15 for sample in manifest["samples"])
    assert all(sample["realized_total_token_rate"] > 0 for sample in manifest["samples"])
    assert manifest["length_pool"]["retained_pairs"] == 523
    assert manifest["phase_multipliers"] == [0.6, 1.5, 0.5]
    assert (tmp_path / "dense_trace_set_manifest.json").is_file()
    assert len(list(tmp_path.glob("dense_n32_seed*.jsonl"))) == 3


def test_manifest_records_every_request_length_without_length_means(tmp_path):
    # PAPER-ALIGNED-WORKLOAD: Exact observations and full frequency tables are
    # the auditable source of truth; quantiles are supplementary summaries.
    manifest = generate_trace_set(
        output_dir=tmp_path,
        seeds=(101,),
        num_requests=33,
        arrival_rate=7.0,
        burstiness=1.0,
        size_profile="slai_openchat_sharegpt4_scaled_896_v1",
        tier_mode="random",
        arrival_process="poisson",
        premium_probability=0.5,
    )

    sample = manifest["samples"][0]
    assert len(sample["request_lengths"]) == 33
    assert sum(item["count"] for item in sample["length_pair_frequency"]) == 33
    assert sum(item["count"] for item in sample["prompt_token_frequency"]) == 33
    assert sum(sample["tier_requests"].values()) == 33
    assert sample["offered_token_totals"]["prompt_plus_output"] == sum(
        item["total_tokens"] for item in sample["request_lengths"]
    )
    assert all(
        item["source_prompt_tokens"] > 0 for item in sample["request_lengths"]
    )
    assert all(
        item["source_decode_tokens"] > 0 for item in sample["request_lengths"]
    )
    assert '"mean"' not in json.dumps(manifest)
    assert manifest["change_marker"] == "PAPER-ALIGNED-WORKLOAD"
    assert manifest["decode_length_control"] == "max_tokens_with_ignore_eos"


def test_arrival_burstiness_is_reproducible_and_changes_gap_dispersion():
    # REALISTIC-WORKLOAD: Lower vLLM-style gamma shape means burstier traffic.
    bursty = make_mixed_trace(
        seed=11, arrival_rate=12.0, per_stratum=8, burstiness=0.5
    )[::2]
    smooth = make_mixed_trace(
        seed=11, arrival_rate=12.0, per_stratum=8, burstiness=2.0
    )[::2]

    def gap_range(rows):
        gaps = [
            right["send_at_ms"] - left["send_at_ms"]
            for left, right in zip(rows, rows[1:])
        ]
        return max(gaps) - min(gaps)

    assert bursty[-1]["send_at_ms"] == smooth[-1]["send_at_ms"]
    assert gap_range(bursty) > gap_range(smooth)


def test_calibration_and_slo_application_are_class_specific_not_price_specific(
    tmp_path,
):
    records = []
    for size_class, ttft, tbt in (("fast", 20.0, 2.0), ("slow", 50.0, 5.0)):
        for replica in range(3):
            records.append(
                {
                    "ok": True,
                    "size_class": size_class,
                    "first_token_ms": ttft + replica,
                    "token_timestamps_ms": [0.0, tbt, 2 * tbt],
                }
            )
    slos = calibrate(records)
    config = tmp_path / "slos.json"
    config.write_text(json.dumps(slos), encoding="utf-8")
    calibrated = apply_slo_config(
        [
            _trace_request(request_id="standard", tier="standard"),
            _trace_request(request_id="premium", tier="premium"),
        ],
        config,
    )

    assert calibrated[0].ttft_slo_ms == calibrated[1].ttft_slo_ms
    assert calibrated[0].tbt_slo_ms == calibrated[1].tbt_slo_ms
    assert calibrated[0].ttft_slo_ms == 100.0
    assert calibrated[0].tbt_slo_ms == 10.0


def test_scheduler_metadata_joins_calibrated_slo_by_request_id():
    trace = make_mixed_trace(seed=7, arrival_rate=12.0, per_stratum=1)
    classes = {
        size_class: {
            "isolated_p95_tbt_ms": 5.0,
            "ttft_slo_ms": 100.0,
            "tbt_slo_ms": 10.0,
        }
        for size_class in {row["size_class"] for row in trace}
    }

    metadata = build_metadata(trace, {"classes": classes})

    assert len(metadata["requests"]) == len(trace)
    first = metadata["requests"][trace[0]["request_id"]]
    assert first["ttft_slo_ms"] == 100.0
    assert first["estimated_batch_ms"] == 5.0


def test_seed_aggregator_uses_independent_runs_and_phase_groups(tmp_path):
    # BENCHMARK-V2: The uncertainty unit is the trace seed, not launch-order
    # repeats within one server job.
    run_roots = []
    for seed_index, guided_tdg in enumerate((0.70, 0.72, 0.74)):
        run_root = tmp_path / f"seed-{seed_index}"
        run_root.mkdir()
        variants = {}
        for variant, tdg in (
            ("fcfs", 0.60),
            ("strict_priority", 0.68),
            ("lp_guided", guided_tdg),
        ):
            variants[variant] = {
                "metrics": {
                    "normalized_weighted_token_deadline_gain": {"mean": tdg},
                    "output_token_throughput_per_s": {"mean": 100.0},
                },
                "groups": {
                    "arrival_phase=overload": {
                        "normalized_weighted_token_deadline_gain": {
                            "mean": tdg - 0.10
                        },
                        "weighted_slo_goodput_per_s": {"mean": 10.0 * tdg},
                    },
                    "prompt_len=short_1_512": {
                        "normalized_weighted_token_deadline_gain": {
                            "mean": tdg
                        }
                    },
                },
            }
        (run_root / "aggregate.json").write_text(
            json.dumps({"variants": variants}),
            encoding="utf-8",
        )
        run_roots.append(run_root)

    result = aggregate_seed_runs(run_roots)

    assert result["independent_seed_runs"] == 3
    guided = result["variants"]["lp_guided"]
    assert round(
        guided["metrics"]["normalized_weighted_token_deadline_gain"]["mean"],
        2,
    ) == 0.72
    assert round(
        guided["phases"]["overload"][
            "normalized_weighted_token_deadline_gain"
        ]["mean"],
        2,
    ) == 0.62
    assert round(
        guided["phases"]["overload"]["weighted_slo_goodput_per_s"]["mean"],
        2,
    ) == 7.2
    assert round(
        guided["groups"]["prompt_len=short_1_512"][
            "normalized_weighted_token_deadline_gain"
        ]["mean"],
        2,
    ) == 0.72
    relative = result["paired_relative"]["lp_guided_vs_strict_priority"]
    assert relative[
        "normalized_weighted_token_deadline_gain_relative_percent"
    ]["ci95"] is not None
