# Priority/SLO Benchmark V2 — 2026-07-21

<!-- BENCHMARK-V2: Record the pre-registered dynamic-load result, including
discarded capacity probes and negative findings. -->

## Research question

The meaningful use case is a co-located LLM service with heterogeneous exact
prompt/decode lengths, independently assigned premium and standard users, and
a load transition from light to overload to recovery. The scheduler should
increase priority-weighted on-time service without changing vLLM kernels,
reducing native continuous-batching throughput, or worsening the standard-user
service floor.

This is an admission-order experiment. Native vLLM 0.20.2 remains responsible
for asynchronous continuous batching, running decode, KV allocation, chunked
prefill, and output construction. The LP has `P_max=0`, so this result does not
test preemption, recomputation, or KV swapping.

## Formal protocol

- Model/hardware: Qwen3-0.6B, one NVIDIA A16 per seed.
- Engine: vLLM 0.20.2, `max_num_seqs=8`, 512 batched tokens, 1,024 context.
- Input: 256 exact rows per seed from
  `burstgpt_conversation_896_sample_v1`; 255, 255, and 256 distinct runtime
  prompt/output pairs for seeds 20260721--20260723.
- Observed runtime lengths: prompt 8--849 tokens and output 4--722 tokens.
- Shape coverage per seed: 27--32 tiny-chat, 39 short-answer, 51--54
  decode-heavy, 35--40 balanced-chat, 36--45 prefill-heavy, and 55--59
  long-chat requests.
- Value: independent Bernoulli premium labels with probability 0.5; weights
  premium/standard = 2/1.
- Arrivals: phased Poisson at 1.8, 4.5, and 1.5 requests/s for light,
  overload, and recovery; 86/85/85 requests per phase.
- Decode work: `max_tokens=N` plus `ignore_eos=true`, so all policies execute
  the same saved output demand.
- SLOs: price-independent, six-shape closed-loop FCFS calibration on the same
  GPU before the policy runs.
- Policies: native FCFS, native strict priority, and LP-guided V2.
- Repeats: two counterbalanced orders per seed; uncertainty is computed across
  three independent trace seeds, not across the two launch-order repeats.

Every one of the 4,608 formal main-workload requests succeeded. Within each
seed, all six policy/repeat runs reported exactly the same prompt and output
token totals. The saved local inputs under `traces/priority_slo_v2_n256/` have
the same SHA-256 hashes as the Unity replay inputs.

Unity evidence:

- seed 20260721: job `62047631_0`, `COMPLETED`, `00:18:38`;
- seed 20260722: job `62047882_1`, `COMPLETED`, `00:16:59`;
- seed 20260723: job `62047882_2`, `COMPLETED`, `00:17:16`;
- raw roots:
  `~/vllm-sched/results/priority_slo_v2_62047631_0_seed_20260721/`,
  `priority_slo_v2_62047882_1_seed_20260722/`, and
  `priority_slo_v2_62047882_2_seed_20260723/`;
- cross-seed JSON:
  `~/vllm-sched/results/priority_slo_v2_main_three_seed.json`.

## Main result

Values are means of the three independent-seed means. Throughput is a
guardrail, not an engine-optimization claim.

| policy | weighted TDG | weighted request SLO | weighted SLO goodput/s | min-tier SLO | standard starvation | output tok/s | P99 TTFT |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| FCFS | 0.57820 | 0.55336 | 1.67588 | 0.52199 | 42.57% | 376.724 | 9.436 s |
| LP-guided V2 | 0.70029 | 0.57508 | 1.74359 | 0.53505 | 42.82% | 376.715 | 28.351 s |
| strict priority | **0.70307** | **0.59082** | **1.79119** | **0.54915** | **42.70%** | 376.716 | **15.137 s** |

Paired LP-guided V2 changes relative to strict priority, with two-sided 95%
t intervals across the three trace seeds:

| metric | mean relative change | 95% CI |
| --- | ---: | ---: |
| weighted TDG | -0.376% | [-4.409%, +3.656%] |
| weighted request SLO | -2.622% | [-6.281%, +1.038%] |
| weighted SLO goodput/s | -2.622% | [-6.278%, +1.034%] |
| minimum-tier SLO | -2.452% | [-6.566%, +1.661%] |
| standard starvation | +0.412% | [-3.133%, +3.957%] |
| output throughput | -0.00027% | [-0.00467%, +0.00412%] |
| P99 TTFT | +87.300% | [+75.837%, +98.762%] |

V2 therefore fails the pre-registered improvement rule. Its output throughput
is indistinguishable from strict priority, but neither priority-weighted
service metric improves, the fairness floor is lower, and the TTFT tail is
substantially worse.

## Dynamic-load result

| phase | metric | FCFS | LP-guided V2 | strict priority |
| --- | --- | ---: | ---: | ---: |
| light | weighted TDG | 0.9918 | 0.9923 | **0.9927** |
| light | weighted request SLO | 0.9698 | 0.9698 | **0.9723** |
| light | starvation | **2.33%** | **2.33%** | 2.52% |
| overload | weighted TDG | 0.1584 | 0.3754 | **0.4024** |
| overload | weighted request SLO | 0.0676 | 0.1278 | **0.1438** |
| overload | starvation | 91.37% | 81.76% | **79.22%** |
| recovery | weighted TDG | 0.6439 | **0.7788** | 0.7579 |
| recovery | weighted request SLO | 0.6237 | 0.6288 | **0.6588** |
| recovery | starvation | 35.69% | 30.78% | **30.39%** |

The partial V2 benefit is narrow: it moves more weighted tokens before their
deadlines during recovery. It does not turn that gain into more fully compliant
requests, and it is worse than strict priority during overload.

## Naturally skewed source robustness

A separate three-seed run used exact rows from the ten-window
`burstgpt_stratified_mixed_896_sample_v1` pool at 7 requests/s and phase
multipliers 0.6/1.5/0.8. This source is naturally dominated by short-answer
requests (208 of 256 in one seed), so it is retained as source robustness, not
as the main mechanism benchmark.

Jobs `62046903_0`--`_2` completed all 4,608 policy requests. Relative to strict
priority, LP-guided changed weighted TDG by -0.063% (95% CI
[-0.579%, +0.453%]), weighted SLO goodput by -0.987%
([-3.871%, +1.897%]), and output throughput by -0.005%. This second workload
also does not support an LP win.

## Discarded probes and benchmark fixes

- Job `62046867` was cancelled after discovering that parallel Slurm array
  tasks shared a timestamp-only result root. The array runner now includes
  array job ID, task ID, and seed; a regression test pins the isolation.
- Job `62047338` was cancelled after its first FCFS replay showed that the old
  7 requests/s setting saturated even the supposed light phase. The measured
  FCFS drain rate was 2.97--3.07 requests/s, which motivated the final 3
  requests/s base rate. Discarded probe outputs are not pooled with results.

## Diagnosis and next iteration

LP solving is not the measured bottleneck here: LP and strict priority have
the same output throughput to four decimal places. The remaining problem is
objective alignment:

1. V2 rewards price, deadline urgency, and square-root prefill progress. This
   is a token/progress surrogate, not the probability that a request satisfies
   both TTFT and TBT SLOs.
2. Price multiplies urgency, so equally overdue premium work remains close to
   strict priority. The bounded additive aging term is too weak to provide a
   standard-user service floor.
3. Relaxing the historical `1 / remaining_prompt` bias helps some recovery
   tokens, but can trade away request completions and create extreme TTFT tails.
4. Admission-only `P_max=0` cannot revise already running decode choices. This
   is intentional for safety, but bounds the attainable policy effect.

The next code iteration should be a separately named V3 ablation, not a silent
retune of V2: add an explicit request-completion/SLO surrogate, predicted
decode work, and a minimum-service constraint for standard users. Compare
V1/V2/V3 on the saved traces before adding preemption or KV swapping.
