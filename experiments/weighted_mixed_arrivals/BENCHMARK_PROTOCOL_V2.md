# Priority-and-SLO Benchmark Protocol V2

<!-- BENCHMARK-V2: Pre-register the meaningful scenario and claim boundary. -->

## Research question

Can a value- and deadline-aware admission planner improve the amount of
priority-weighted service delivered before latency deadlines, relative to
native vLLM FCFS and native strict priority, while preserving native
continuous-batching throughput and a minimum level of service for standard
users?

This is the project's meaningful scenario. It is **not** a claim that an LP
improves vLLM kernels or raw model throughput. FCFS ignores business value;
strict priority can starve low-priority users; a useful middle policy should
change admission only when value, deadline slack, and request work disagree.

The scenario follows the public multi-priority setup in
[ProServe](https://arxiv.org/html/2512.12928v2): co-located high/low-priority
requests, independently sampled priority labels, weights 2/1, per-request
latency targets, and service gain rather than throughput as the primary goal.
The load/length methodology also follows the conventions used by
[vLLM](https://www.cs.princeton.edu/~ravian/COS597_F24/papers/vllm.pdf),
[Sarathi-Serve](https://www.usenix.org/system/files/osdi24-agrawal.pdf), and
[SLAI](https://arxiv.org/abs/2508.01002).

## Fixed execution boundary

All policies use the same:

- vLLM 0.20.2 engine and native asynchronous continuous batching;
- Qwen3-0.6B model and one NVIDIA A16;
- model length, KV-cache fraction, `max_num_seqs=8`, and
  `max_num_batched_tokens=512`;
- saved request IDs, exact prompt/output lengths, arrival timestamps, priority
  labels, cache salts, and forced decode demand;
- closed-loop price-independent SLO calibration;
- warm-up and counterbalanced policy order.

The client uses `max_tokens=N` with `ignore_eos=true`, so every policy receives
the same controlled decode work. A separate EOS-enabled semantic workload may
be added later, but it must not be pooled with these throughput/SLO results.

## Workloads

### A. Dynamic mechanism benchmark

- Lengths: exact rows from `burstgpt_conversation_896_sample_v1`. Its 523
  retained requests cover all six calibrated execution shapes (58--125 source
  rows per shape); the separated-window BurstGPT pool is retained as a
  naturally skewed source-robustness workload rather than the mechanism gate.
- Priorities: independent Bernoulli assignment, 50% premium, weights 2/1.
- Arrivals: `phased_poisson` with base rate 3 requests/s and multipliers
  `0.6,1.5,0.5`, producing 1.8 req/s light, 4.5 req/s overload, and 1.5
  req/s recovery thirds. A discarded FCFS capacity probe of this exact mix
  drained at 2.97--3.07 req/s on A16; therefore light and recovery are below
  capacity while overload is above it.
- Requests: 256 per policy replay.
- Seeds: 20260721, 20260722, and 20260723 for the development gate; five seeds
  for a paper table.
- Saved replay inputs and their exact per-request length manifest:
  `traces/priority_slo_v2_n256/`.

This trace is a mechanism test: it asks whether a policy adapts when the best
ordering changes with load. It is not a source-timestamp replay.

### B. Raw-length robustness benchmark

- Lengths: unscaled `slai_openchat_sharegpt4_raw_8192_v1` rows.
- Priorities: 50% premium for the ProServe-style value setting; 5% premium as
  the SLAI-style rare-paying-user sensitivity test.
- Arrivals: Poisson, with identical saved traces for every policy.
- Load points: low, near-capacity, and overload. Report both requests/s and the
  exact offered prompt-plus-output tokens/s from the saved trace.

Absolute request rates are hardware-specific. Before a formal sweep, measure
the FCFS saturation knee on the same model/GPU and select rates around it. Do
not copy another paper's requests/s directly onto Qwen3-0.6B/A16. The 3 req/s
base above is specific to the Qwen3-0.6B/A16 conversation mix.

### C. Source robustness

Repeat the development gate on Azure conversation, Azure code, and BurstGPT
profiles. Compare sources at matched normalized offered-token load as a
separate table; do not pool fixed-request-rate results whose token loads differ.

## Policies

1. `fcfs`: native vLLM with no priority sent.
2. `strict_priority`: native vLLM priority policy with the same 2/1 labels.
3. `lp_guided`: event-driven LP admission with native running decode and KV
   allocation.

The historical linear remaining-work score is the V1 ablation
(`remaining_work_exponent=1.0`). V2 uses exponent 0.5. Preemption remains off;
therefore results support an admission-order claim, not a full implementation
of the paper's joint prefill/decode/preemption ILP.
The 0.5 exponent is an explicit benchmark-motivated heuristic, not a parameter
reported by ProServe, SLAI, Sarathi-Serve, or the attached LP formulation.

## Metrics

Primary:

- normalized priority-weighted token deadline gain;
- priority-weighted request SLO attainment;
- weighted request-SLO goodput per second.

Fairness guardrails:

- minimum standard/premium SLO attainment;
- standard and premium starvation rates;
- standard/premium normalized-TTFT ratio;
- per-tier and per-prompt-length results.

Systems guardrails:

- output and total token throughput;
- TTFT and TBT P50/P95/P99;
- scheduler overhead and LP replan count in a separately logged diagnostic;
- preemption/recomputation count, which should remain zero for the current
  admission-only phase.

For phased traces, report every primary and fairness metric separately for
light, overload, and recovery. A whole-trace average alone is insufficient.

## Pre-registered interpretation rule

Call V2 an improvement over strict priority only if the multi-seed paired
comparison shows:

1. positive weighted TDG and weighted-SLO-goodput deltas;
2. no more than 2% output-throughput loss;
3. no worse standard-user starvation;
4. the effect appears in at least two independent length sources or is clearly
   labeled a mechanism-only result.

If only premium metrics improve while the standard fairness floor worsens, the
result is priority reallocation, not a balanced scheduler win. If throughput
improves by a small amount, describe it as run-order/makespan noise unless a
separate engine-throughput experiment proves otherwise.

## Commands

One development run:

```bash
bash experiments/weighted_mixed_arrivals/scripts/run_unity_priority_slo_benchmark.sh
```

Three independent Unity jobs:

```bash
sbatch experiments/weighted_mixed_arrivals/scripts/unity_priority_slo_benchmark.sbatch
```

After the three jobs finish, aggregate their run roots with paired 95%
confidence intervals across trace seeds:

```bash
python experiments/weighted_mixed_arrivals/scripts/aggregate_seed_runs.py \
  --run-roots RUN_ROOT_SEED_1 RUN_ROOT_SEED_2 RUN_ROOT_SEED_3 \
  --output priority_slo_v2_three_seed_summary.json
```

The existing `run_unity_continuous_batch.sh` remains the lower-level runner
for static Poisson and raw 8K robustness sweeps.
