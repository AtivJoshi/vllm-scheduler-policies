# Weighted Continuous-Batching Benchmark — 2026-07-20

<!-- PROTOTYPE-PRICING: Curated evidence for the fair continuous-batch run. -->

## Authoritative performance run

- Slurm job: `62002229`
- GPU/model: one NVIDIA A16, `Qwen/Qwen3-0.6B`, vLLM 0.20.2
- Native batching: `max_num_seqs=8`, `max_num_batched_tokens=512`,
  `max_model_len=1024`, chunked prefill, async scheduling, default compile and
  CUDA graphs; no `--enforce-eager`
- Workload: 64 requests per policy repeat, aggregate 12 requests/s, 32 paired
  arrival epochs, two price tiers, and four prompt/output shapes
- Repeats: FCFS -> strict priority -> priced, then the reverse order
- Measured requests: 384/384 successful
- Token accounting per variant repeat: 9,216 actual prompt tokens and 4,608
  actual output tokens from server usage
- Performance instrumentation: per-tick scheduler JSONL disabled for every
  policy; each server received the same eight-request batch warm-up
- Prototype integration: `PrimalLPAsyncPrototypeScheduler` retains native
  vLLM `AsyncScheduler` output-placeholder and two-batch pipeline hooks
- Raw results:
  `~/vllm-sched/results/20260720T214937Z_weighted_continuous_batch/`

Every arrival epoch contains one standard and one premium request with the
same shape and scheduled timestamp. Client task-creation order alternates
equally between tiers. Native FCFS therefore provides a useful bias check: its
mean standard/premium normalized-TTFT ratio was 1.000 and its tier SLO gap was
-0.016.

The four shapes are 32/16 tokens (fast), 256/16 (prefill-heavy), 32/128
(decode-heavy), and 256/128 (slow). A 12-request closed-loop native-FCFS
calibration set the same SLO for both price tiers within each shape: TTFT was
four times isolated p95 with a 100 ms floor, and TBT was twice isolated p95
with a 10 ms floor.

## Two-repeat means

| policy | req/s | output tok/s | total tok/s | mean TTFT ms | p95 TTFT ms | mean TBT ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native FCFS | 7.071 | 509.13 | 1527.39 | 1127.6 | 2360.4 | 12.93 |
| native strict priority | 7.267 | 523.24 | 1569.71 | 1106.9 | 3275.2 | 13.02 |
| priced prototype | 7.083 | 509.98 | 1529.94 | 1092.1 | 3630.9 | 12.91 |

| policy | request SLO | normalized weighted TDG | value goodput/s | std/premium normalized TTFT | std starvation | premium starvation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| native FCFS | 0.211 | 0.2433 | 185.84 | 1.000 | 0.781 | 0.781 |
| native strict priority | 0.336 | 0.4713 | 369.89 | 5.533 | 0.781 | 0.469 |
| priced prototype | 0.266 | 0.4884 | 373.58 | 2.608 | 0.719 | 0.625 |

The priced prototype matched FCFS throughput within +0.17% while improving
normalized weighted token deadline gain by 100.68%. Relative to strict
priority, priced was 2.53% lower in output throughput but 3.62% higher in TDG
and 1.00% higher in value goodput/s. These are scheduler-order effects under
one paired synthetic trace, not engine-throughput improvements.

Strict priority still had the highest binary request-SLO attainment and the
lowest premium starvation. The priced policy instead traded some premium
advantage for standard service: its normalized premium TDG was 0.5556 versus
strict priority's approximately 0.5855, while standard TDG was approximately
0.3539 versus 0.2428. Its standard/premium normalized-TTFT ratio was 2.608,
compared with strict priority's 5.533.

## Async integration fix

<!-- PROTOTYPE-ACCELERATION: Explain the corrected baseline boundary. -->

The superseded job `62001400` ran vLLM with asynchronous scheduling enabled but
loaded `PrimalLPPrototypeScheduler`, which derives from the synchronous
`Scheduler`. Native variants with no custom class were automatically given
`AsyncScheduler`. The prototype therefore missed native output-placeholder
updates needed to keep the two-batch decode pipeline full; its old 317.32
output tok/s and 21.95 ms TBT measured that integration mismatch, not the
priced admission rule.

The launcher now selects a thin async-compatible prototype class. Its MRO keeps
`AsyncScheduler` before `Scheduler`, so the existing explicit
`Scheduler.schedule(self)` delegation uses native async placeholder and output
update hooks. Async placeholders are accepted only by the multi-sequence
priced-admission path; they remain unsupported by the narrow LP translator.
Unity targeted validation passed 54 tests before measurement. After this fix,
priced TBT was 12.91 ms versus FCFS's 12.93 ms, and output throughput recovered
from 317.32 to 509.98 tok/s.

## Remaining interpretation boundary

<!-- PROTOTYPE-PRICING: Keep algorithm claims narrower than implementation. -->

The continuous path remains an admission heuristic rather than a full LP
execution: it ranks waiting requests by aged price divided by remaining prompt
work and delegates batching/KV/execution to vLLM. It still ignores predicted
output work, deadline slack, and the paper's dual-adjusted step cost. The next
evaluation should sweep low/near/overload arrival rates and add a real trace
before treating the measured TDG advantage as a general result.

## Historical boundaries

The earlier eight-request, `max_num_seqs=1`, eager pilot remains useful only
for checking admission order. Job `62001400` remains useful as evidence of the
sync/async integration failure. Neither is a valid current performance result;
both are superseded by job `62002229`.
