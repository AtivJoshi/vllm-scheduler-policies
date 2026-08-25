# Weighted Mixed-Arrival Benchmarks

<!-- LP-GUIDED: This directory contains weighted and deadline-aware benchmarks. -->

These controlled benchmarks test whether the prototype can distinguish request
value from request size when standard and premium users submit both fast and
slow requests. They combine saved empirical request lengths with explicit
synthetic or replay-style arrival assumptions; they are not production traffic.

<!-- BENCHMARK-V2: Make the primary claim and protocol discoverable. -->
The pre-registered multi-priority scenario, dynamic-load development gate,
metrics, fairness guardrails, and formal robustness matrix are defined in
`BENCHMARK_PROTOCOL_V2.md`.
The completed three-seed result, including the negative V2 claim and discarded
capacity probes, is in `summaries/20260721_priority_slo_v2.md`.

<!-- PAPER-ALIGNED-WORKLOAD: Keep the literature mapping beside the protocol. -->
The exact workload choices used by vLLM, Sarathi-Serve, SLAI, ProServe, and
Splitwise are compared in `PAPER_WORKLOAD_REFERENCE.md`.

<!-- PROTOTYPE-PRICING: Keep the curated evidence next to the protocol. -->
The historical ordering pilot is in `summaries/20260720_pilot.md`, and the
historical priced-heuristic result is in
`summaries/20260720_continuous_batch.md`.
<!-- LP-GUIDED: Point to the current real action-LP validation. -->
The current event-driven LP implementation, invocation evidence, and two-load
comparison are in `summaries/20260721_lp_guided.md`.
<!-- PAPER-ALIGNED-WORKLOAD: Link the unscaled prompt-length evaluation. -->
The unscaled OpenChat/ShareGPT4 short/medium/long comparison is in
`summaries/20260721_raw_length_bands.md`.

<!-- PROTOTYPE-PRICING: The real performance protocol supersedes pilot throughput. -->
## Continuous-batching protocol

<!-- PAPER-ALIGNED-WORKLOAD: Main runs use independent random user tiers. -->
`scripts/run_unity_continuous_batch.sh` generates a 512-request trace in which
each request independently becomes premium with probability 0.5, calibrates
price-independent size-class SLOs, and runs two counterbalanced repeats of
native FCFS, native strict priority, and `primal_lp_guided`. It
uses vLLM's optimized async/chunked continuous batching with eight sequence
slots and a 512-token batch budget. Per-tick JSONL is off by default so only
the custom policy's serving overhead—not diagnostic NFS I/O—is charged to its
performance.

<!-- REALISTIC-WORKLOAD: Preserve offered token load when changing profiles. -->
The default is the `burstgpt_conversation_896_sample_v1` profile at 7.0
requests/s with raw Poisson inter-arrival gaps. Use `ARRIVAL_RATE` for a load
sweep. Set `ARRIVAL_PROCESS=normalized_gamma` only for the older fixed-duration
control; in that mode `BURSTINESS=1.0` is Poisson-shaped, values below one are
burstier, and values above one are more uniform.

<!-- LP-GUIDED: Keep the native async comparison boundary clear. -->
The `primal_lp_guided` alias loads the async-compatible slow-LP/native-fast-path
adapter. Using a synchronous scheduler while the engine's two-batch queue is
enabled is not a valid comparison with native vLLM defaults.

<!-- REALISTIC-WORKLOAD: Document the exact sample-calibrated default. -->
## Saved empirical request-size samples

The default profile was extracted from the first 1,000 public BurstGPT rows. After
keeping valid `Conversation log` requests with positive lengths and total
length at most 896, 523 pairs remained. All 523 exact `(prompt, output)` pairs
are saved in `profiles/burstgpt_conversation_896_sample_v1.json`. A default
512-request trace draws 512 empirical rows and labels each independently. The
older paired control draws 256 rows and creates one standard/premium twin for
each. Thus the main request lengths occupy hundreds of points rather than only
the six centroids below.

<!-- REALISTIC-WORKLOAD-DENSE: Centroids are labels for affordable SLO calibration. -->
The six centroids are now used only to map dense requests onto six isolated SLO
calibration classes. They are not the executed lengths in the default trace:

| Size class | Prompt | Output | Purpose |
| --- | ---: | ---: | --- |
| `tiny_chat` | 24 | 24 | Tiny prompt and response |
| `short_answer` | 104 | 24 | Ordinary prompt with a short answer |
| `decode_heavy` | 24 | 336 | Short prompt with long generation |
| `balanced_chat` | 104 | 296 | Moderate two-stage request |
| `prefill_heavy` | 352 | 40 | Long prompt with a short answer |
| `long_chat` | 384 | 232 | Both stages consume substantial service |

The source is the public
[BurstGPT workload dataset](https://huggingface.co/datasets/lzzmm/BurstGPT).
This small sample removes the equal-class synthetic bias, but it is not a full
production-trace claim. A publication run should fit or replay a larger
stratified sample and report the exact source rows and filters.

<!-- MULTI-SOURCE-WORKLOAD: Separate source robustness from seed robustness. -->
Additional empirical pools are saved rather than treating one BurstGPT window
as representative of all serving traffic:

| Profile | Source rows | Retained / unique pairs | Per-request treatment |
| --- | ---: | ---: | --- |
| `burstgpt_conversation_896_sample_v1` | 1,000 | 523 / 521 | Exact valid Conversation-log rows from the head window |
| `burstgpt_stratified_mixed_896_sample_v1` | 1,000 | 887 / 451 | Exact valid rows from ten separated BurstGPT windows |
| `azure_splitwise_conversation_896_v1` | 19,366 | 7,846 / 4,535 | Exact valid Azure conversation rows |
| `azure_splitwise_code_896_v1` | 8,819 | 2,878 / 2,607 | Exact valid Azure code rows |
| `slai_openchat_sharegpt4_scaled_896_v1` | 30,731 | 30,731 / 18,898 | Every SLAI-processed row, scaled by 896/8192 and capped |
| `slai_openchat_sharegpt4_raw_8192_v1` | 30,731 | 30,731 / 24,483 | Every SLAI-processed row with no length transformation |

The first four pools apply the same minimum four-token input/output and
896-token total filter. Both SLAI pools follow its released lower bound of one
token; the raw profile keeps source lengths unchanged and the scaled profile is
only a small-context ablation. Repeated pairs are deliberately retained
because they encode empirical frequency. The Azure data is the official trace accompanying Splitwise, with
separate [Conversation](https://github.com/Azure/AzurePublicDataset/blob/master/data/AzureLLMInferenceTrace_conv.csv)
and [Code](https://github.com/Azure/AzurePublicDataset/blob/master/data/AzureLLMInferenceTrace_code.csv)
subtypes.

<!-- REALISTIC-WORKLOAD-DENSE: Preserve multiple concrete benchmark samples. -->
The original five 512-request traces remain under
`traces/dense_n512_seed*.jsonl`. Three source-specific directories add five
paired traces each:

- `traces/burstgpt_stratified_mixed/`
- `traces/azure_splitwise_conversation/`
- `traces/azure_splitwise_code/`

<!-- PAPER-ALIGNED-WORKLOAD: Save paper-style random-tier inputs separately. -->
Four more directories contain five 512-request OpenChat/ShareGPT4 traces each:

- `traces/openchat_random_p05_slai_poisson/`
- `traces/openchat_random_p50_poisson/`
- `traces/openchat_raw_random_p05_slai_poisson/`
- `traces/openchat_raw_random_p50_poisson/`

There are therefore **40 saved traces / 20,480 requests total**. The first 20
are paired controls; the added 20 assign one tier independently per request.

Every directory uses seeds `20260721` through `20260725` and includes a
`dense_trace_set_manifest.json` with every request's prompt/output/total length,
complete marginal and two-dimensional frequency tables, quantiles, duration,
request rate, exact token totals, and source provenance. Regenerate one
set with:

```bash
python experiments/weighted_mixed_arrivals/scripts/make_trace_set.py \
  --output-dir experiments/weighted_mixed_arrivals/traces/azure_splitwise_code \
  --size-profile azure_splitwise_code_896_v1
```

The saved sets all use 7 requests/s to expose source sensitivity at fixed
request load. Their token loads therefore differ by design. For a
token-load-matched comparison, compute the rate from each saved trace's exact
token total and duration, record that rate as a separate experiment, and never
mix those results with the fixed-request-rate set.

Generate the paper-style 50% weighted-user input with:

```bash
python experiments/weighted_mixed_arrivals/scripts/make_trace_set.py \
  --output-dir experiments/weighted_mixed_arrivals/traces/openchat_raw_random_p50_poisson \
  --size-profile slai_openchat_sharegpt4_raw_8192_v1 \
  --tier-mode random --arrival-process poisson --premium-probability 0.5
```

The runner selects `--max-model-len 8192` for the raw profile and `1024` for
the scaled profile. `MAX_MODEL_LEN` remains an explicit override and is saved
with every run.

<!-- REALISTIC-WORKLOAD: Keep the earlier design available as an ablation. -->
The earlier equal-weight `paper_scaled_1024_v1` profile remains available with
`SIZE_PROFILE=paper_scaled_1024_v1`. Its points are `32/16`, `192/96`,
`512/192`, `768/64`, `64/512`, and `512/384`. It intentionally over-samples
heavy corners and should be labeled a stress/mechanism test, not real traffic.

<!-- REALISTIC-WORKLOAD: Make output-demand semantics explicit. -->
`source_decode_tokens` is the tokenized reference answer length from the source
row. In the raw profile, `output_tokens` is identical; in the scaled profile it
is the smaller execution-scale decode demand. Neither value is a
population statistic or a prediction made after the request finishes. The
client sends `output_tokens` as `max_tokens` with `ignore_eos=true`, so every
scheduler receives the same forced decode work. The response records
`actual_prompt_tokens` and `actual_output_tokens` from server usage separately.
A semantic-realism check may use real prompts with EOS enabled, but then
`max_tokens` is only a ceiling and requested decode length may differ from
executed decode length.

Run it only through `scripts/unity_continuous_batch.sbatch` on a Unity compute
node. Set `ENABLE_LP_GUIDED_LOG=1` only for a separate correctness/overhead
diagnostic; do not compare that run's throughput against unlogged baselines.

<!-- LP-GUIDED: Make the server-side deadline protocol explicit. -->
After native FCFS calibration, `build_scheduler_metadata.py` joins the mixed
trace with the price-independent class SLOs. The scheduler reads that sidecar
using `SCHEDULER_POLICIES_REQUEST_METADATA`, so deadline urgency affects
admission rather than appearing only in post-hoc metrics.

## Request encoding

The trace records the business value as `price_weight`. The client optionally
maps that value onto vLLM's existing OpenAI `priority` field:

```text
priority = 1 - price_weight
```

Thus standard requests use priority `0` (1x value), and premium requests use
priority `-1` (2x value). Resource shadow prices are not encoded in this field;
they remain conceptually separate from user value.

## Pilot workload

`traces/pilot_burst.jsonl` contains eight open-loop requests:

- two standard slow requests arrive first;
- two premium slow requests follow;
- after 250 ms, two premium fast and two standard fast requests arrive
  together.

The historical pilot uses `--max-num-seqs 1` and a common 32-token prefill
chunk. That makes the admission order and value density observable without
requiring eager preemption. The priced LP keeps the full running set
non-disruptive, then ranks waiting prefill work by aged value divided by
remaining prompt tokens once a sequence slot is free. This is the current
prototype's lazy-preemption boundary. Each measured trace is preceded by the
same eight-token warm-up request.

The historical pilot server uses eager execution so one-time graph compilation
does not contaminate the first scheduler variant. This lowers absolute
throughput; comparisons are only meaningful among variants from the same pilot.

## Run

Run only inside a Unity GPU allocation. Start a server with the existing
launcher, then run:

```bash
python experiments/weighted_mixed_arrivals/scripts/run_trace.py \
  --trace experiments/weighted_mixed_arrivals/traces/pilot_burst.jsonl \
  --output experiments/weighted_mixed_arrivals/runs/pilot.jsonl \
  --model qwen3-0.6b \
  --send-priority

python experiments/weighted_mixed_arrivals/scripts/analyze_trace.py \
  --input experiments/weighted_mixed_arrivals/runs/pilot.jsonl
```

For a native FCFS control, omit `--send-priority` and start the native default
scheduler. For native strict priority and LP-guided, start with
`--scheduling-policy priority` and keep `--send-priority`.

## Metrics and limitations

The client records TTFT, per-streamed-token timestamps, inter-token gaps,
end-to-end latency, actual token counts, and errors. The analyzer reports
per-tier/per-size latency, request SLO attainment, weighted token deadline gain,
and value goodput.

Each synthetic request also sends `cache_salt=request_id`. This prevents the
repeated length-control prompt from creating cross-request prefix-cache hits
that would change the native scheduled-token count after the LP snapshot.

The pilot SLOs are provisional and the pilot is not throughput evidence. The
continuous runner replaces them with same-machine low-load calibration and
uses paired price tiers plus the sample-calibrated mixture. Prices remain
synthetic because public workload traces do not contain tenant value. The
additional pools test length-distribution robustness, but a full
source-timestamp replay and a ShareGPT text/EOS check remain later validation
stages; the default arrival process is controlled gamma/Poisson traffic.
