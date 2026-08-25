# Raw OpenChat/ShareGPT4 Length-Band Benchmark — 2026-07-21

<!-- PAPER-ALIGNED-WORKLOAD: Record the unscaled length-band GPU result. -->

## Protocol

Unity Slurm job `62029905` completed on one NVIDIA A16 in `00:30:26` with
exit code 0. It ran Qwen3-0.6B with vLLM 0.20.2, async continuous batching,
chunked prefill, `max_num_seqs=8`, `max_num_batched_tokens=512`, and an
8,192-token context limit.

The single saved trace contains 64 rows sampled from SLAI's processed
OpenChat/ShareGPT4 length table. Source and execution lengths are identical;
there is no scaling. Premium labels are sampled independently with probability
0.5 (27 premium requests at weight 2 and 37 standard requests at weight 1),
and arrivals are Poisson at 0.5 requests/s. The arrival window is 113.774 s.
The client uses `max_tokens` with `ignore_eos=true`, so the source-row decode
length is controlled service demand rather than a natural EOS stopping point.

FCFS, native strict priority, and LP-guided admission replayed the exact same
trace in two counterbalanced orders. All 384 requests succeeded. For every
variant/repeat, the server reported exactly 147,201 prompt tokens and 27,071
output tokens; every per-request prompt/decode length match check passed.

The complete per-request lengths remain in
`runs/20260721T171301Z_weighted_continuous_batch/mixed_slai_openchat_sharegpt4_raw_8192_v1_64_seed_20260721.jsonl`.
No representative or mean length replaces those rows.

## Overall results

Each cell reports the range of the two counterbalanced repeats, not a pooled
run. Higher weighted TDG, value goodput, and SLO attainment are better; lower
latency and starvation are better. Throughput is a fairness guardrail rather
than an LP engine-optimization claim.

| policy | output tok/s | p95 TTFT (s) | p95 TBT (ms) | request SLO | normalized weighted TDG | value goodput/s | starvation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| native FCFS | 190.23–191.05 | 21.50–21.91 | 40.90–41.25 | 15.63% | 0.23298–0.23300 | 65.04–65.32 | 59.38–60.94% |
| native strict priority | 190.51–190.68 | 24.03–24.13 | 40.80–40.87 | 17.19% | 0.25490–0.25533 | 71.33–71.38 | 54.69% |
| LP-guided | 188.79–189.43 | 21.63–21.74 | 39.76–39.78 | 17.19% | 0.25372–0.25450 | 70.51–70.53 | 50.00–51.56% |

Across the repeat means, LP-guided versus FCFS changes output throughput by
`-0.803%`, normalized weighted TDG by `+9.065%`, and value goodput by
`+8.189%`. Against strict priority it changes those metrics by `-0.780%`,
`-0.395%`, and `-1.171%`, respectively. The result therefore does not show an
LP throughput improvement or a weighted-value win over strict priority.

## Results by observed prompt length

The bands are fixed before analysis: short 1–512, medium 513–2,048, and long
2,049+ prompt tokens. The observed ranges below are the actual selected rows.

| band | requests | observed prompt/output tokens | FCFS p95 TTFT | strict p95 TTFT | LP p95 TTFT | normalized weighted TDG: FCFS / strict / LP |
| --- | ---: | --- | ---: | ---: | ---: | --- |
| short | 14 | prompt 8–508; output 60–1,021 | 20.82–21.29 s | 22.88–22.97 s | **4.768–4.770 s** | 0.2339–0.2343 / 0.2294–0.2304 / **0.2416–0.2428** |
| medium | 21 | prompt 542–1,781; output 14–944 | 21.50–21.91 s | 24.09–24.14 s | **5.397–5.419 s** | 0.2057–0.2064 / 0.2116–0.2124 / 0.2076–0.2134 |
| long | 29 | prompt 2,090–7,140; output 33–998 | **23.07–23.51 s** | 23.86–23.94 s | 31.94–34.57 s | 0.2509–0.2512 / **0.2975–0.2984** / 0.2890–0.2919 |

Binary request-SLO attainment is coarse at this sample size: all policies are
21.43% for short and 17.24% for long; medium is 9.52% for FCFS and 14.29% for
strict/LP-guided. The continuous weighted-TDG and latency distributions are
more informative for this smoke benchmark.

## Interpretation

LP-guided is strongly length-aware: its action reward multiplies request value
by `chunk_tokens / remaining_prefill_tokens`. This makes a chunk that completes
a short prompt more attractive than the same-size chunk applied to a long
prompt. The experiment exposes the resulting trade-off rather than a universal
win: short and medium TTFT improve sharply, overall starvation improves, but
long prompts wait much longer. Strict priority obtains the best weighted TDG
by serving price first, while LP-guided is a slightly lower-value compromise.

The next algorithmic adjustment should weaken the implicit shortest-prompt
bias—for example, use a sublinear remaining-work penalty or add a minimum
long-request service/aging constraint—then repeat multiple seeds and load
points. Faster LP solving is not the first bottleneck revealed by this run.

Per-tick scheduler JSONL was intentionally disabled for the fair throughput
comparison. The vLLM server log confirms that
`PrimalLPGuidedAsyncScheduler` was loaded, but this run does not report LP solve
counts or solve time. Use a separate logged diagnostic for those measurements;
do not compare its throughput with these unlogged runs.
