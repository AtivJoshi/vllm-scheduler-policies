# Paper-Aligned Workload Reference

<!-- PAPER-ALIGNED-WORKLOAD: Record the primary-source basis for each option. -->

This note separates three choices that are often conflated: request lengths,
arrival times, and user tiers. No representative length is used to generate a
request. Every generated request records its own prompt and output length, and
every trace-set manifest stores the complete request list plus prompt, output,
and two-dimensional length-pair frequency tables.

## What the main papers do

| Work | Length source and per-request treatment | Arrivals | Priority or SLO assignment |
| --- | --- | --- | --- |
| [vLLM / PagedAttention](https://www.cs.princeton.edu/~ravian/COS597_F24/papers/vllm.pdf) | Tokenizes ShareGPT and Alpaca examples, then uses each example's input and output lengths to synthesize one request. | Poisson because those datasets do not provide arrival timestamps. | No paid/free tier in this throughput experiment. |
| [Sarathi-Serve](https://www.usenix.org/system/files/osdi24-agrawal.pdf) | Uses `openchat_sharegpt4` and `arxiv_summarization`; a round of a multi-round conversation becomes one request, and requests beyond the configured sequence limit are filtered. | Poisson. | Its main comparison is scheduler performance, not a priced-user trace. |
| [SLAI](https://users.ece.utexas.edu/~gustavo/papers/BHD25j.pdf) | Uses an OpenChat/ShareGPT4-derived row table. The [released generator](https://github.com/agrimUT/SLAI) shuffles rows with a fixed seed and consumes each row's prefill/decode lengths directly. If a row exceeds the context budget, both stages are reduced proportionally and clipped to at least one token. | Poisson. The released code caps each sampled gap at `3 / QPS`. | Paying users are sampled independently. The main setting uses 5%; the appendix also evaluates 50%. Their strict/relaxed TBT targets are 0.1 s and 0.5 s. |
| [ProServe](https://arxiv.org/html/2512.12928v2) | Uses ShareGPT, Azure, BurstGPT, QwenTrace, and an industrial trace. | Replays scaled source timestamps for Azure, BurstGPT, and QwenTrace; uses Poisson for ShareGPT, which has no timestamps. | Assigns each request high/low priority independently with equal probability and weights 2/1. |
| [Azure LLM inference trace / Splitwise](https://github.com/Azure/AzurePublicDataset/blob/master/AzureLLMInferenceDataset2023.md) | Publishes each request's timestamp, context-token count, and generated-token count. Replay uses those request-level fields rather than a fitted length. | Source timestamps are available for replay. | No public monetary user value; pricing labels must be an explicit synthetic layer. |

## Mapping into this prototype

The `slai_openchat_sharegpt4_raw_8192_v1` profile is the paper-aligned default:
it contains all 30,731 rows from SLAI's processed length file with 24,483
distinct pairs and no length transformation. Its largest row totals 8,149
tokens, so the runner uses an 8,192-token model limit.

The earlier `slai_openchat_sharegpt4_scaled_896_v1` profile remains as a
small-context ablation. It contains the same rows but scales both stages by
`896/8192`, then applies SLAI's proportional cap at 896. It must not be called
an exact length replay.

<!-- PAPER-ALIGNED-WORKLOAD: Separate observed, requested, and measured decode. -->
Each profile row now retains five fields: source row index, original source
prompt tokens, original source decode tokens, execution prompt tokens, and
execution decode tokens. In the SLAI file, `num_decode_tokens` is the length of
the dataset's reference completion after tokenization. It is not inferred from
an aggregate and it is not the length Qwen would naturally choose.

For controlled serving, the execution decode length is sent as `max_tokens`
with `ignore_eos=true`. That combination turns the row's decode length into
forced service demand. The server response separately records
`usage.prompt_tokens` and `usage.completion_tokens` as the actually executed
lengths, plus per-request `prompt_length_match` and `decode_length_match`
checks. If `ignore_eos=false`, `max_tokens` is only a ceiling and generation
may stop earlier at EOS; that is a semantic-quality workload, not an
exact-work replay.

Two generation dimensions are now explicit:

- `--tier-mode paired` retains the old same-length, same-arrival price twins.
  It is a low-variance causal control, not the default method in the papers.
- `--tier-mode random` assigns one tier independently to each request, matching
  the SLAI/ProServe experimental style.
- `--arrival-process normalized_gamma` retains the old fixed-duration control.
- `--arrival-process poisson` uses raw exponential gaps as in vLLM, Sarathi,
  and ProServe's ShareGPT runs.
- `--arrival-process slai_poisson` additionally applies SLAI's released
  `3 / QPS` gap cap.

The saved `openchat_raw_random_p05_slai_poisson` input set uses unscaled rows,
random 5% premium labels, and SLAI-style capped Poisson timing. The saved
`openchat_raw_random_p50_poisson` input set uses unscaled rows, random 50%
premium labels, and raw Poisson timing. Both contain five fixed seeds and 512
requests per seed. Matching scaled sets remain available only for the 1K
ablation.

<!-- PAPER-ALIGNED-WORKLOAD: Record the paper's rate sweep separately from the
hardware-specific sweep used by this prototype. -->
SLAI evaluates Poisson rates
`lambda in {0.2, 0.4, ..., 1.6}` requests/s for 35 minutes per experiment on
Mistral-7B and one RTX 6000 Ada. These absolute rates are not portable across
models, GPUs, or length distributions. For the current raw-length Qwen3-0.6B
one-A16 setup, the 0.5 requests/s smoke run already drained below its offered
rate, so the initial load sweep should be `{0.2, 0.4, 0.5, 0.6}` requests/s and
should also report normalized load relative to measured FCFS capacity.

These are workload inputs, not claims of full paper reproduction. In
particular, the current runner calibrates the same size-conditioned SLO for
both price tiers. Reproducing SLAI's TBT experiment additionally requires
0.1-second versus 0.5-second tier SLOs in scheduler metadata. The 50% set is the
direct match for this project's 2/1 price-value experiment.

## Recommended experiment roles

1. Use paired traces to isolate whether price alone changes scheduling.
2. Use the raw 8K random 50% trace as the main weighted-user benchmark.
3. Use the raw 8K random 5% trace as a rare-premium sensitivity test.
4. Use the scaled 896 traces only for low-cost ablation or debugging.
5. Use Azure/BurstGPT source-timestamp replay in a separate experiment. The
   currently saved Azure/BurstGPT pools retain exact lengths but not the joint
   timestamp-length sequence, so they must not be described as trace replay.
6. For every policy comparison, reuse the identical saved JSONL file. Match
   load from that file's exact token total and duration rather than from a
   representative request length.
