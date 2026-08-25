# Project Status

This document is the concise current-state reference for the Unity vLLM
scheduler research project. Facts below are limited to repository contents and
the read-only Unity-local artifact audit.

## Repository State

### Unity-local Audited Runtime Baseline

- vLLM repo:
  - branch: `unity-phase4-v0.20.2-cu130`
  - commit: `bc150f50299199599673614f80d12a196f377655`
  - status: clean at audit time
- scheduler package:
  - branch: `master`
  - commit observed during read-only Unity-local audit:
    `169a86289b26d1dc508a88ab74a1616fd0716f15`
  - status: clean at audit time
  - latest scheduler commits observed during audit:
    - `169a862 documentation updates`
    - `405c574 Clarify scheduler delegation guidance`
    - `d4a0796 Add primal LP dry-run scheduler bridge`

### Current Documentation Cleanup State

Documentation cleanup baseline observed from GitHub before this status update:

- `b884102a88e0a9f9001b9a7c773fa20de2ff21c3`
- message: `Archive superseded documentation`

Documentation cleanup commits verified locally in `git log --oneline -10`:

- `d04ba5a Add project status documentation`
- `07456af Add scheduler experiment reference`
- `55b0bbd Clarify scheduler experiment reference aliases`
- `2f91931 phase_12_report updated`
- `4ac5d8f phase_12_report updated`
- `8c8cb80 Update agent documentation guidance`
- `b884102 Archive superseded documentation`

Superseded phase-specific docs have been moved to `docs/archive/` and are
historical. Canonical docs remain in `docs/project_status.md`,
`docs/scheduler_experiment_reference.md`, `docs/phase_12_report.md`, and
`docs/primal_lp_relaxation_scheduler.md`.

## Environment Baseline

Phase 3/4 setup facts:

- vLLM target: `v0.20.2`
- vLLM commit short: `bc150f5`
- CUDA backend: `cu130`
- Unity CUDA module: `cuda/13.1`
- Python: `/home/atjoshi_umass_edu/vllm-sched/.venv/bin/python`
- Python version: `3.12.13`
- vLLM version: `0.20.2+precompiled`
- torch version: `2.11.0+cu130`
- `torch.version.cuda == 13.0`
- GPU: `NVIDIA A16`
- FlashInfer import succeeded.
- FlashInfer was not disabled.

## Implemented Scheduler Classes

- `BaselinePassthroughScheduler`: behavior-preserving subclass of native vLLM
  `Scheduler`; it overrides no methods.
- `SimplePolicy1Scheduler`: behavior-preserving instrumented scheduler.
- `PrimalLPDryRunScheduler`: dry-run diagnostic LP bridge that logs LP
  diagnostics and delegates to native scheduling unchanged.
<!-- LP-GUIDED: Current practical method, distinct from the historical prototype. -->
- `PrimalLPGuidedAsyncScheduler`: event-driven relaxed action-LP admission with
  integer residual recovery and native asynchronous continuous-batch execution.

## Instrumentation

`InstrumentedSchedulerMixin.schedule()` is the outer scheduler wrapper for
timing and JSONL logging.

`SCHEDULER_POLICIES_ITER_LOG` is the correct scheduler JSONL environment
variable.

`VLLM_SCHEDULER_ITER_LOG` is forbidden except in explicit warnings or historical
failure notes. A stale Phase 9 run using `VLLM_SCHEDULER_ITER_LOG` produced an
"Unknown vLLM environment variable" warning and should not be used as canonical
evidence.

## Critical Delegation Invariant

Future instrumented policies override `_schedule_impl()`, not `schedule()`.

Subclass `_schedule_impl()` implementations must not call `super().schedule()`.
They should delegate to native/default scheduling with `Scheduler.schedule(self)`
or a helper that does exactly that.

Calling `super().schedule()` from a subclass `_schedule_impl()` recursively
re-enters `InstrumentedSchedulerMixin.schedule()`, which calls
`self._schedule_impl()` again.

## Validated Experiment Milestones

### Phase 5 Standard vLLM Demo

- `Qwen/Qwen3-0.6B` served as `qwen3-0.6b`.
- Benchmark completed `8` successful requests and `0` failed requests.
- Request throughput: `0.9816 req/s`.
- Mean TTFT: `19.54 ms`.
- Mean TPOT: `8.46 ms`.
- GPU returned to `0 MiB` after corrected cleanup.

### Phase 7 External Scheduler Passthrough

- `BaselinePassthroughScheduler` loaded via `--scheduler-cls`.
- Default and passthrough servers each answered one chat request.
- Strict failure scans were clean.
- GPU returned to `0 MiB`.

### Phase 8 Launcher

- `default` omits `--scheduler-cls`.
- `passthrough` maps to
  `vllm_scheduler_policies.baseline.BaselinePassthroughScheduler`.
- Default and passthrough tiny smoke benchmarks each had `4` successful
  requests and `0` failed requests.

### Phase 9 JSONL Instrumentation

- Final Phase 9 scheduler commit:
  `bcef5ae0801d8af3c67c7a63739a4c0e8c463fb4`.
- `SCHEDULER_POLICIES_ITER_LOG` was used.
- Tiny benchmark had `4` successful requests and `0` failed requests.
- JSONL contained `101` records, all `ok: True`.
- Total scheduled tokens: `252`.
- Mean scheduler wall time: `0.033352091807023726 ms`.
- Max scheduler wall time: `0.19292300567030907 ms`.
- No preemptions.

### Phase 10.5 Template Method

- Template-method instrumentation was validated.
- `InstrumentedSchedulerMixin.schedule()` calls `_schedule_impl()`.
- `SimplePolicy1Scheduler` remains behavior-preserving.
- `compileall`, MRO check, `git diff --check`, one chat request, and tiny
  benchmark passed.
- JSONL contained `101` records and `0` errors.
- Total scheduled tokens: `250`.
- Max scheduler wall time: `0.2827920252457261 ms`.

## Primal LP Status

The pure-Python LP helper layer exists under
`vllm_scheduler_policies/primal_lp/`.

`LPActionPlan` is internal and is not a valid vLLM `SchedulerOutput`.

`PrimalLPDryRunScheduler` snapshots state, runs/logs the LP planner, and returns
native scheduler output unchanged.

The dry-run bridge must not call `allocate_slots()`, call `_preempt_request()`,
mutate queues/request/KV state, or construct `SchedulerOutput`.

<!-- LP-GUIDED: Record the reviewed oracle/practical separation. -->
The paper's per-step `x/y/z/I^P` LP relaxation remains in `primal_lp/solver.py`
as the oracle-like mathematical path. The practical scheduler instead solves a
bounded action LP over prefill chunks on state-change events. Its candidate set
is capped at `4 * max_num_seqs` and mixes queue head, deadline urgency, oldest
requests, and value density. The extracted admission set constrains one native
`AsyncScheduler` call; it is not returned as a `SchedulerOutput`.

Calibrated request SLOs now reach the scheduler through an explicit benchmark
sidecar keyed by request id. The objective combines price weight, piecewise
TTFT urgency, and bounded aging. Phase 1 leaves preemption disabled
(`P_max = 0`) and uses native running-first execution as the critical-decode
guard. Dynamic KV reserve and measured recomputation cost are not implemented
yet and must not be claimed.

<!-- PROTOTYPE-ALIGNMENT: Distinguish the full scheduler from the narrow bridge below. -->
Full real-action translation remains future work and is high-risk.

<!-- PROTOTYPE-ALIGNMENT: Record the deliberately limited executable bridge. -->
### Opt-in executable prototype

`PrimalLPPrototypeScheduler` now translates the supported subset of an
`LPActionPlan` through native vLLM scheduling. It may execute decode actions,
one prefill action, and explicit recomputation preemptions for simple FCFS or
priority-queue generative requests. Native `Scheduler.schedule()` remains
authoritative for KV allocation and output construction.

This does not make the full LP scheduler complete. Unsupported/ambiguous plans
fall back to native scheduling and record `prototype_fallback_reason`; the
prototype also records whether native scheduled tokens exactly matched the
paper plan.

<!-- PROTOTYPE-ALIGNMENT: Record live Unity evidence for the executable bridge. -->
### Prototype validation evidence

On Unity `gpu048` with vLLM 0.20.2, the four targeted LP test files completed
with `37 passed`. A Qwen3-0.6B service smoke completed one chat request and a
four-request tiny benchmark with zero failures. Of 100 scheduler calls, 80
applied the prototype and all 80 matched the planned tokens and preemptions;
the other 20 were correctly classified as `no_actions`. Slurm jobs `61981459`
and `61981473` preserve the final test and service evidence
under `~/vllm-sched/results/20260719T1784510745878_primal_lp_prototype_validation/`.

<!-- PROTOTYPE-ALIGNMENT: Record the first controlled default-versus-prototype A/B. -->
### Preliminary native-baseline comparison

A small Unity A16 comparison used two repeats per scheduler, 16 requests per
repeat, 64 input tokens, 32 forced output tokens, concurrency 4, and identical
seeds. Relative to native `default`, the prototype reduced request and output
token throughput by about 36%, increased mean TTFT by 18%, and increased mean
TPOT by 66%. All 415 applied prototype plans matched exactly, so the regression
was not an action-translation mismatch.

The synchronous HiGHS solve averaged 1.019 ms per scheduling call; total
prototype scheduler time averaged 1.257 ms versus 0.042 ms inside the delegated
native scheduler call. This workload triggered no preemptions, so it measured
prototype overhead rather than the paper policy's behavior under contention.
These two-repeat numbers are directional evidence, not a publication-quality
performance result. Slurm job `61981517` and the raw logs are under
`~/vllm-sched/results/20260720T1784511864889_baseline_vs_primal_lp_prototype/`.

<!-- PROTOTYPE-ACCELERATION: Mark the first measured-overhead optimization. -->
The prototype now has a narrowly guarded decode-only fast path. It skips HiGHS
only when there are no queued requests, every active request is decode-eligible,
and token, sequence, and LP memory capacities can serve all active requests.
This is intended to be decision-equivalent to selecting every decode request;
Unity A/B results must be recorded before claiming a throughput improvement.

<!-- PROTOTYPE-ACCELERATION: Record measured fast-path evidence and limits. -->
Unity job `61989492` reran the same two-seed 64/32-token A/B. The fast path
skipped 131 of 542 scheduler calls (24.2%); those calls averaged 0.132 ms, while
407 remaining HiGHS solves averaged 1.039 ms. Relative to the same-run native
default, prototype throughput was still 31% lower and mean TPOT was 54% higher,
so this is only a partial overhead reduction. A broader zero-action skip was
tested in job `61989623`, changed asynchronous batch formation, and regressed
throughput by 42%; that follow-up was reverted. The retained implementation is
only the decode-only, no-queue fast path described above.

<!-- PROTOTYPE-PRICING: Record the first price/size-aware benchmark and its limits. -->
### Weighted mixed-arrival pilot

The prototype now reads vLLM request `priority` using the experiment convention
`price_weight = 1 - priority`, snapshots remaining output length, and computes
price- and size-aware LP weights. Prefill utility is aged request value divided
by remaining prompt work. Decode retains a large multiplier, and a full native
running set is preserved until a sequence slot is free; this is an explicit
lazy/non-disruptive admission boundary, not eager preemption.

`experiments/weighted_mixed_arrivals/` contains the open-loop streaming client,
eight-request pilot trace, per-tier/per-size analyzer, and Unity runner. The
final controlled run used one A16, Qwen3-0.6B, eager execution, one sequence,
32-token prefill chunks, seed 0, per-request cache salts, and identical warm-up
for native FCFS, native strict priority, and priced LP. All 24 measured requests
succeeded. Results from Slurm job `62000020` are under
`~/vllm-sched/results/20260720T195046Z_weighted_mixed_arrivals_pilot/`.

| policy | mean TTFT (ms) | premium-fast TTFT (ms) | req/s | mean TBT (ms) | normalized weighted TDG | value goodput/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native FCFS | 9571.9 | 11313.3 | 0.671 | 16.23 | 0.152 | 6.12 |
| native strict priority | 8067.2 | 8345.3 | 0.751 | 16.24 | 0.463 | 20.84 |
| priced LP | 6991.7 | 5979.4 | 0.720 | 18.13 | 0.221 | 9.54 |

Relative to FCFS, priced LP reduced mean TTFT by 27.0%, reduced premium-fast
TTFT by 47.2%, increased request throughput by 7.4%, and increased value
goodput by 55.9%, while mean TBT increased by 11.7%. Relative to strict
priority, priced LP reduced mean TTFT by 13.3% and premium-fast TTFT by 28.4%,
but request throughput was 4.1% lower and value goodput was 54.2% lower. The
admission order changed as intended: priced LP served both premium-fast and
standard-fast requests before queued premium-slow requests, whereas strict
priority served premium-slow first.

All 16 applied priced-LP plans matched native scheduled tokens and preemptions.
Of 686 scheduler calls, 526 used the lazy full-running-set path, 70 used the
decode-only path, 74 were idle `no_actions`, and 88 invoked HiGHS. Mean total
scheduler time was 0.283 ms; HiGHS averaged 1.149 ms on solve calls.

This is directional one-seed evidence. The provisional SLOs favor strict
priority's premium-slow requests, so priced LP did not win the primary weighted
deadline metric. Paper-quality evaluation still requires low-load calibrated
size-specific SLOs, multiple seeds/load levels, and a real arrival trace.

<!-- PROTOTYPE-PRICING: Supersede one-sequence throughput with real batching. -->
### Fair continuous-batching benchmark

The pilot's apparent `+7.4%` throughput delta is not performance evidence. A
replacement benchmark used vLLM 0.20.2's default compile/CUDA graphs,
asynchronous scheduling, chunked prefill, `max_num_seqs=8`, and a 512-token
batch budget. Each repeat contained 64 requests: paired standard/premium
arrivals across fast, prefill-heavy, decode-heavy, and slow shapes. SLOs were
calibrated by shape under closed-loop native FCFS. Two repeats reversed policy
order, and per-tick JSONL was disabled equally for performance measurements.

<!-- PROTOTYPE-ACCELERATION: Supersede the sync/async-confounded run. -->
Slurm job `62002229` completed all 384 measured requests after the prototype
launcher was changed to retain native `AsyncScheduler` placeholder/update
hooks. Raw results are under
`~/vllm-sched/results/20260720T214937Z_weighted_continuous_batch/`; the curated
protocol and evidence are in
`experiments/weighted_mixed_arrivals/summaries/20260720_continuous_batch.md`.

| policy | req/s | output tok/s | mean TTFT (ms) | mean TBT (ms) | normalized weighted TDG | value goodput/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native FCFS | 7.071 | 509.13 | 1127.6 | 12.93 | 0.2433 | 185.84 |
| native strict priority | 7.267 | 523.24 | 1106.9 | 13.02 | 0.4713 | 369.89 |
| priced prototype | 7.083 | 509.98 | 1092.1 | 12.91 | 0.4884 | 373.58 |

Priced matched FCFS output throughput within +0.17% and improved normalized
weighted deadline gain by 100.68%. Relative to strict priority it was 2.53%
lower in output throughput, 3.62% higher in TDG, and had a less extreme
standard/premium normalized-TTFT ratio (2.608 versus 5.533). Strict priority
still had higher binary request-SLO attainment and lower premium starvation.

The old job `62001400` is superseded: it compared native `AsyncScheduler`
against a custom class derived from synchronous `Scheduler`, so its 37.92%
priced regression measured missing async decode overlap. The corrected adapter
passed 54 Unity tests and restored TBT from 21.95 to 12.91 ms. The remaining
research limitation is utility design: continuous mode still uses waiting
admission density rather than the full LP, predicted output work, or the
paper's dual-adjusted step cost.

<!-- LP-GUIDED: Record the new practical LP implementation and validation. -->
### Event-driven action-LP validation

The current `PrimalLPGuidedAsyncScheduler` replaces the historical admission
heuristic in the benchmark treatment. It solves a bounded relaxed action LP on
admission-state events, performs deterministic integer residual recovery, and
constrains one native async scheduling call. A request-id sidecar supplies
price-independent calibrated TTFT/TBT metadata to the server. Phase 1 keeps
`P_max=0`; native running decode is the critical-service guard.

Unity job `62005299` passed all 63 targeted tests. A separately logged smoke in
job `62006243` observed 4 and 5 real replans across two repeats, zero fallback
or scheduler errors, approximately 1.39-1.52 ms mean HiGHS time on solve calls,
and approximately 0.115-0.122 ms mean scheduler time across all calls because
the LP was skipped on 297 of 306 ticks.

Two fair one-A16 performance points each completed 384/384 requests with
per-tick logging disabled for every policy:

| offered load | policy | req/s | weighted TDG | value goodput/s | request SLO |
| ---: | --- | ---: | ---: | ---: | ---: |
| 6.5 req/s | native FCFS | 5.164 | 0.8651 | 482.51 | 0.7188 |
| 6.5 req/s | native strict priority | 5.146 | 0.8680 | 482.41 | 0.7344 |
| 6.5 req/s | LP-guided | 5.146 | 0.8673 | 481.98 | 0.7344 |
| 12 req/s | native FCFS | 7.147 | 0.2637 | 203.58 | 0.2188 |
| 12 req/s | native strict priority | 7.327 | 0.4960 | 392.50 | 0.3438 |
| 12 req/s | LP-guided | 7.307 | 0.5095 | 402.10 | 0.3516 |

At 6.5 req/s, LP-guided and strict priority were effectively tied. At 12
req/s, LP-guided was 0.27% lower in throughput than strict priority but 2.73%
higher in weighted TDG and 2.45% higher in value goodput. This is a weighted
SLO gain under overload, not a vLLM engine-throughput gain.

Fairness remains unresolved: under overload, standard starvation stayed at
78.1%, while the standard/premium normalized-TTFT ratio was 5.800 for
LP-guided versus 5.586 for strict priority. The current objective therefore
needs an explicit minimum-service/fairness term before claiming that it balances
standard and premium users. Full evidence and raw paths are recorded in
`experiments/weighted_mixed_arrivals/summaries/20260721_lp_guided.md`.

<!-- REALISTIC-WORKLOAD: Separate historical results from both new workloads. -->
The table above is historical evidence from the old four-class, 64-request
profile. New runs default to `burstgpt_conversation_896_sample_v1`: 512
requests drawn from a saved pool of 523 exact empirical length pairs, 7.0
req/s, and Poisson arrivals. Five seeds are saved for repeated trials; six
centroids remain only for affordable SLO calibration. The equal-weight
`paper_scaled_1024_v1` profile is retained as a stress ablation. Results from
any of these profiles must not be compared as if only the scheduler changed.

<!-- MULTI-SOURCE-WORKLOAD: Preserve the expanded input matrix and its limit. -->
Three more empirical pools and 15 more 512-request traces are now versioned:
stratified BurstGPT mixed logs, Azure/Splitwise Conversation, and
Azure/Splitwise Code. Together with the original five seeds this gives 20
saved traces (10,240 priced requests). This is benchmark-input evidence only;
no new GPU policy-result claim is implied until all policies are run on the
same saved traces.

<!-- BENCHMARK-V2: Record the dynamic multi-priority evaluation and negative
claim boundary. -->
### Priority/SLO Benchmark V2

The current meaningful scenario is value-weighted admission under
heterogeneous exact request lengths and a light-to-overload-to-recovery load
transition. It is not a raw-throughput claim. The pre-registered protocol,
saved inputs, discarded-probe audit, and full result are in
`experiments/weighted_mixed_arrivals/BENCHMARK_PROTOCOL_V2.md` and
`experiments/weighted_mixed_arrivals/summaries/20260721_priority_slo_v2.md`.

The main three-seed Unity run replayed 4,608 successful policy requests on
Qwen3-0.6B/A16. LP-guided V2 matched strict-priority output throughput
(-0.00027%) but changed weighted TDG by -0.376%, weighted-SLO goodput by
-2.622%, minimum-tier SLO by -2.452%, and P99 TTFT by +87.300%. Confidence
intervals for the service metrics include zero, while the P99 regression does
not. A second naturally skewed BurstGPT workload also produced no LP win.

The benchmark is now useful, but V2 does not pass its improvement rule. The
next algorithmic step is objective alignment—request-completion probability,
predicted decode work, and an explicit standard-user floor—not LP solver
acceleration, preemption, or a claim that LP increases vLLM throughput.

## Phase 12 Validation Evidence Status

Repo docs report that Phase 12.3/12.4b targeted tests passed.

The read-only Unity-local audit found no independent `logs`, `results`, or
`tmp` artifacts corroborating Phase 12.3/12.4b validation outside the repo docs.

External evidence for Phase 12.3/12.4b validation is therefore unknown.

## Phase 13 Direction: Experiment Management Workflow

Phase 13 is a workflow and reproducibility phase.

The immediate goal is to stop relying on copy-pasted mega-scripts and to move
future experiment protocol, helper scripts, configs, and curated summaries into
tracked repository paths under `experiments/`.

Phase 13 should keep raw run artifacts inside the repository tree for easy local
navigation, but raw artifacts should be ignored by Git by default. Examples
include server logs, benchmark logs, scheduler JSONL files, pid files, transient
health-check output, and per-run scratch files.

The initial experiment-management design is documented in
`experiments/README.md`.

Phase 13 should not change scheduler behavior, implement real LP action
translation, or broaden benchmark coverage beyond small harness-validation runs
unless a later phase explicitly chooses to do so.

For `PrimalLPDryRunScheduler` overhead measurements, summaries must distinguish
between total dry-run scheduler overhead and isolated LP solver time. Unless a
dedicated LP-specific timing field exists, the measured timing field is
`scheduler_wall_time_ms`.
