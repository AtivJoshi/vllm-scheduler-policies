# vLLM Scheduler Policies

External scheduler policies for vLLM scheduler research.

This package is intentionally separate from the native vLLM source tree.
The first scheduler, `BaselinePassthroughScheduler`, subclasses the vLLM v1
default scheduler and makes no behavior changes.

<!-- PROTOTYPE-ALIGNMENT: Document the new opt-in implementation and boundary. -->
## Paper-aligned LP prototype

`PrimalLPPrototypeScheduler` is an opt-in prototype for the LP relaxation and
fractional extraction algorithm. It executes supported paper action plans by
temporarily constraining the native vLLM v0.20.2 scheduler, so native vLLM
still owns KV allocation and `SchedulerOutput` construction.

<!-- PROTOTYPE-ACCELERATION: Document the async-compatible launch target. -->
The `primal_lp_prototype` launcher uses the thin
`PrimalLPAsyncPrototypeScheduler` adapter so vLLM's default asynchronous
output-placeholder and two-batch pipeline semantics remain active. The
original `PrimalLPPrototypeScheduler` class remains available for explicit
synchronous diagnostics.

The prototype intentionally falls back to native scheduling for advanced
request states, queue policies other than FCFS/priority, solver/feasibility
failures, and plans with more than one prefill action. Use
`PrimalLPDryRunScheduler` when no scheduling behavior change is desired.

```bash
scripts/serve.sh --scheduler primal_lp_prototype
```

<!-- LP-GUIDED: Document the practical implementation requested by the review. -->
## Event-driven LP-guided scheduler

`primal_lp_guided` is the practical slow-LP/native-fast-path implementation.
It solves a relaxed action LP over `Prefill-{64,128,256,512}` only when waiting,
sequence, or KV state changes (or after an eight-step cadence), performs integer
residual recovery, and exposes only the selected waiting requests to one native
vLLM scheduling call. Native `AsyncScheduler` still owns running decodes,
chunked batching, KV allocation, and output construction.

The weighted benchmark writes calibrated TTFT/TBT metadata to an explicit
request-id sidecar and passes its path through
`SCHEDULER_POLICIES_REQUEST_METADATA`. This makes the LP objective genuinely
deadline-aware instead of evaluating deadlines only after serving. Phase 1
sets bounded preemption to `P_max=0`; preemption cost and dynamic KV reserve
remain later measured extensions.

```bash
scripts/serve.sh --scheduler primal_lp_guided -- \
  --scheduling-policy priority
```

<!-- PROTOTYPE-PRICING: Point users to the priced mixed-arrival benchmark. -->
The price- and size-aware benchmark is under
`experiments/weighted_mixed_arrivals/`. It uses vLLM's existing `priority`
request field as an explicit price carrier, keeps resource shadow prices
separate, and includes a paired-arrival, calibrated-SLO continuous-batching
comparison. After async integration was corrected, the historical priced
heuristic matched
FCFS throughput and improved weighted TDG on the paired synthetic trace. See
`summaries/20260720_continuous_batch.md` in that directory for the exact
boundary and remaining limitations.
