"""Opt-in paper-aligned primal LP scheduler prototype.

PROTOTYPE-ALIGNMENT: This whole module is an explicitly marked prototype. It
executes only the subset of the paper action plan that can be translated by
temporarily constraining the native vLLM v0.20.2 scheduler. Native vLLM still
owns KV allocation, request-data construction, and SchedulerOutput creation.
"""

from __future__ import annotations

import time
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.request import RequestStatus

from vllm_scheduler_policies.primal_lp.types import LPActionPlan
from vllm_scheduler_policies.primal_lp.weights import compute_priced_weights
from vllm_scheduler_policies.primal_lp_dry_run import (
    LPStateSnapshot,
    PrimalLPDryRunScheduler,
    _summarize_lp_plan,
)


_FEASIBILITY_TOL = 1.0e-6


def _can_use_decode_only_fast_path(
    snapshot: LPStateSnapshot,
    *,
    has_queued_requests: bool,
) -> bool:
    """Return whether native decode is equivalent to the LP decision.

    PROTOTYPE-ACCELERATION: Skip a synchronous HiGHS solve only when there are
    no queued requests, every active request needs exactly one decode token,
    and all three LP capacities can serve every request. In that state the LP
    objective selects every decode and no preemption, so native scheduling is
    an equivalent fast path rather than a policy approximation.
    """
    if has_queued_requests or not snapshot.requests:
        return False
    if any(
        request.prefill_eligible or not request.decode_eligible
        for request in snapshot.requests
    ):
        return False

    num_requests = len(snapshot.requests)
    capacities = snapshot.capacities
    if capacities.token_budget < num_requests:
        return False
    if capacities.sequence_budget < num_requests:
        return False

    required_memory_blocks = sum(
        request.decode_memory_blocks for request in snapshot.requests
    )
    return (
        required_memory_blocks
        <= capacities.usable_memory_blocks + _FEASIBILITY_TOL
    )


def _planned_tokens(plan: LPActionPlan) -> dict[str, int]:
    """Return the paper plan's positive per-request token assignments."""
    request_ids = set(plan.prefill_tokens) | set(plan.decode)
    return {
        request_id: plan.prefill_tokens.get(request_id, 0)
        + plan.decode.get(request_id, 0)
        for request_id in request_ids
        if plan.prefill_tokens.get(request_id, 0)
        + plan.decode.get(request_id, 0)
        > 0
    }


def _prototype_plan_fallback_reason(plan: LPActionPlan) -> str | None:
    """Return why this plan is outside the deliberately small prototype."""
    if not plan.solver_success:
        return "solver_failure"
    if plan.fractional_rule_violation:
        return "fractional_rule_violation"

    # PROTOTYPE-ALIGNMENT: An idle solver result has no residual capacities by
    # construction; report the semantic reason instead of a malformed plan.
    scheduled_ids = set(_planned_tokens(plan))
    preempted_ids = {
        request_id
        for request_id, should_preempt in plan.preempt.items()
        if should_preempt
    }
    if not scheduled_ids and not preempted_ids:
        return "no_actions"

    residual = plan.residual_capacities
    if residual is None:
        return "missing_residual_capacities"
    if residual.token_budget < 0 or residual.sequence_budget < 0:
        return "negative_discrete_residual"
    if residual.memory_blocks < -_FEASIBILITY_TOL:
        return "negative_memory_residual"

    prefill_ids = {
        request_id
        for request_id, num_tokens in plan.prefill_tokens.items()
        if num_tokens > 0
    }
    if len(prefill_ids) > 1:
        # Native vLLM exposes only a global token budget. With two prefills it
        # cannot enforce both paper x_i values without copying Scheduler.schedule().
        return "multiple_prefill_actions"

    if scheduled_ids & preempted_ids:
        return "nonexclusive_actions"
    return None


class PrimalLPPrototypeScheduler(PrimalLPDryRunScheduler):
    """Execute a safe, explicitly limited subset of the paper LP plan."""

    def _can_use_priced_continuous_batch(self) -> bool:
        """Return whether only native waiting admission may be reordered."""
        # PROTOTYPE-ACCELERATION: Keep this boundary available to the async
        # adapter so in-flight output placeholders are accepted only where the
        # prototype never translates an LP action plan itself.
        return (
            self.policy == SchedulingPolicy.PRIORITY
            and self.max_num_running_reqs > 1
            and not self.skipped_waiting
            and getattr(self, "connector", None) is None
            and getattr(self, "ec_connector", None) is None
            and not getattr(self, "need_mamba_block_aligned_split", False)
        )

    def _schedule_impl(self):  # noqa: ANN201 - keep vLLM scheduler return type
        # PROTOTYPE-ALIGNMENT: Planning is isolated from execution so planning
        # failures can fall back without swallowing native scheduler failures.
        planning_start = time.perf_counter()
        timings: dict[str, float] = {}
        try:
            snapshot_start = time.perf_counter()
            try:
                snapshot, unsupported_reason, lp_num_requests = (
                    self._collect_lp_state_snapshot()
                )
            finally:
                timings["lp_snapshot_wall_time_ms"] = (
                    time.perf_counter() - snapshot_start
                ) * 1000.0

            if unsupported_reason is not None:
                self._write_prototype_fallback(
                    timings=timings,
                    planning_start=planning_start,
                    lp_num_requests=lp_num_requests,
                    reason=unsupported_reason,
                )
                return self._delegate_default_schedule()

            assert snapshot is not None

            # PROTOTYPE-PRICING: Lazy/non-disruptive admission boundary. The
            # current translator cannot context-switch an active sequence just
            # to admit queued work. When every native sequence slot is occupied,
            # preserve the running set and defer priced admission until a slot
            # is genuinely free. This also prevents a solved-but-unexecutable
            # waiting-prefill plan from reporting a false plan match.
            preserve_full_running_set = bool(
                self.waiting or self.skipped_waiting
            ) and len(self.running) >= self.max_num_running_reqs
            if preserve_full_running_set:
                self._write_lp_dry_run_record(
                    timings=timings,
                    dry_run_start=planning_start,
                    lp_num_requests=len(snapshot.requests),
                    lp_fallback=False,
                    lp_unsupported_reason=None,
                    prototype_candidate=False,
                    prototype_fast_path=True,
                    prototype_fast_path_reason="lazy_full_running_set",
                    lp_solve_skipped=True,
                )
                self._instrumentation_add_scheduler_call_fields(
                    prototype_applied=False,
                    prototype_fast_path=True,
                    prototype_fast_path_reason="lazy_full_running_set",
                    lp_solve_skipped=True,
                )
                return self._delegate_default_schedule()

            # PROTOTYPE-PRICING: Under real continuous batching, use the
            # paper-style O(N log N) fast path instead of asking the narrow LP
            # translator to enforce several per-request prefill chunks. Only
            # waiting admission order changes; native vLLM remains responsible
            # for batch formation, chunking, KV allocation, and execution.
            can_use_priced_continuous_batch = (
                self._can_use_priced_continuous_batch()
            )
            if can_use_priced_continuous_batch:
                fast_path_reason = (
                    "priced_continuous_batch"
                    if self.waiting
                    else "priced_continuous_batch_no_waiting"
                )
                self._write_lp_dry_run_record(
                    timings=timings,
                    dry_run_start=planning_start,
                    lp_num_requests=len(snapshot.requests),
                    lp_fallback=False,
                    lp_unsupported_reason=None,
                    prototype_candidate=False,
                    prototype_fast_path=True,
                    prototype_fast_path_reason=fast_path_reason,
                    lp_solve_skipped=True,
                )
                self._instrumentation_add_scheduler_call_fields(
                    prototype_applied=False,
                    prototype_fast_path=True,
                    prototype_fast_path_reason=fast_path_reason,
                    priced_fast_path_applied=True,
                    lp_solve_skipped=True,
                )
                if self.waiting:
                    return self._delegate_with_priced_waiting_order(snapshot)
                # PROTOTYPE-PRICING: Once every request is admitted there is
                # no policy-level admission decision left. Let native vLLM
                # fill the continuous batch instead of constraining each tick
                # to the narrow LP translator's small action subset.
                return self._delegate_default_schedule()

            # PROTOTYPE-ACCELERATION: Preserve exact LP behavior while avoiding
            # a cold synchronous HiGHS solve on uncongested decode-only ticks.
            can_use_fast_path = (
                # PROTOTYPE-PRICING: The same exact no-contention shortcut is
                # valid for FCFS and priority queues because every request fits.
                self.policy in (SchedulingPolicy.FCFS, SchedulingPolicy.PRIORITY)
                and getattr(self, "connector", None) is None
                and getattr(self, "ec_connector", None) is None
                and not getattr(self, "need_mamba_block_aligned_split", False)
                and _can_use_decode_only_fast_path(
                    snapshot,
                    has_queued_requests=bool(
                        self.waiting or self.skipped_waiting
                    ),
                )
            )
            if can_use_fast_path:
                self._write_lp_dry_run_record(
                    timings=timings,
                    dry_run_start=planning_start,
                    lp_num_requests=len(snapshot.requests),
                    lp_fallback=False,
                    lp_unsupported_reason=None,
                    prototype_candidate=False,
                    prototype_fast_path=True,
                    prototype_fast_path_reason="decode_only_no_contention",
                    lp_solve_skipped=True,
                )
                self._instrumentation_add_scheduler_call_fields(
                    prototype_applied=False,
                    prototype_fast_path=True,
                    prototype_fast_path_reason="decode_only_no_contention",
                    lp_solve_skipped=True,
                )
                return self._delegate_default_schedule()

            plan = self._run_lp_dry_run(snapshot, timings)
        except Exception as exc:
            self._write_lp_dry_run_record(
                timings=timings,
                dry_run_start=planning_start,
                lp_fallback=True,
                lp_unsupported_reason=None,
                prototype_applied=False,
                prototype_fallback_reason="planning_exception",
                lp_dry_run_error_type=type(exc).__name__,
                lp_dry_run_error_message=str(exc),
            )
            self._instrumentation_add_scheduler_call_fields(
                prototype_applied=False,
                prototype_fallback_reason="planning_exception",
            )
            return self._delegate_default_schedule()

        fallback_reason = _prototype_plan_fallback_reason(plan)
        if snapshot.kv_block_read_error:
            fallback_reason = fallback_reason or "kv_block_read_error"
        if getattr(self, "connector", None) is not None or getattr(
            self, "ec_connector", None
        ) is not None:
            fallback_reason = fallback_reason or "connector_enabled"
        if getattr(self, "need_mamba_block_aligned_split", False):
            fallback_reason = fallback_reason or "mamba_alignment_required"
        # PROTOTYPE-PRICING: Priority queues carry the benchmark price signal.
        # Other native policies remain outside this narrow translator.
        if self.policy not in (SchedulingPolicy.FCFS, SchedulingPolicy.PRIORITY):
            fallback_reason = fallback_reason or "unsupported_policy"
        if fallback_reason is not None:
            self._write_prototype_fallback(
                timings=timings,
                planning_start=planning_start,
                lp_num_requests=len(snapshot.requests),
                reason=fallback_reason,
                plan=plan,
            )
            return self._delegate_default_schedule()

        self._write_lp_dry_run_record(
            timings=timings,
            dry_run_start=planning_start,
            lp_num_requests=len(snapshot.requests),
            lp_fallback=False,
            lp_unsupported_reason=None,
            kv_block_read_error=snapshot.kv_block_read_error,
            prototype_candidate=True,
            **_summarize_lp_plan(plan),
        )

        output = self._execute_paper_plan(plan)
        expected_tokens = _planned_tokens(plan)
        actual_tokens = dict(getattr(output, "num_scheduled_tokens", {}))
        expected_preemptions = {
            request_id
            for request_id, should_preempt in plan.preempt.items()
            if should_preempt
        }
        actual_preemptions = set(getattr(output, "preempted_req_ids", set()))
        self._instrumentation_add_scheduler_call_fields(
            prototype_applied=True,
            # PROTOTYPE-ACCELERATION: Make solved and skipped calls separable
            # in benchmark summaries.
            prototype_fast_path=False,
            lp_solve_skipped=False,
            prototype_plan_match=(
                actual_tokens == expected_tokens
                and actual_preemptions == expected_preemptions
            ),
            prototype_expected_total_tokens=sum(expected_tokens.values()),
            prototype_actual_total_tokens=sum(actual_tokens.values()),
            prototype_planned_preemptions=len(expected_preemptions),
            prototype_actual_preemptions=len(actual_preemptions),
        )
        return output

    def _delegate_with_priced_waiting_order(
        self, snapshot: LPStateSnapshot
    ):  # noqa: ANN201 - vLLM return type
        """Temporarily rank waiting requests by priced prefill density."""
        # PROTOTYPE-PRICING: Rebuild the native priority heap for exactly one
        # scheduling call, then restore the API-visible priorities. This keeps
        # native continuous batching intact and avoids copying Scheduler.schedule().
        original_waiting = list(self.waiting)
        original_priorities = {
            request.request_id: request.priority for request in original_waiting
        }
        weights = compute_priced_weights(
            snapshot.requests,
            current_time=time.time(),
        )
        ranked_waiting = sorted(
            original_waiting,
            key=lambda request: (
                -weights.for_request(request.request_id).beta,
                request.arrival_time,
                request.request_id,
            ),
        )

        self.waiting.remove_requests(original_waiting)
        for rank, request in enumerate(ranked_waiting):
            request.priority = rank
            self.waiting.add_request(request)

        try:
            return self._delegate_default_schedule()
        finally:
            current_waiting = list(self.waiting)
            self.waiting.remove_requests(current_waiting)
            for request in original_waiting:
                request.priority = original_priorities[request.request_id]
            for request in current_waiting:
                self.waiting.add_request(request)

    def _write_prototype_fallback(
        self,
        *,
        timings: dict[str, float],
        planning_start: float,
        lp_num_requests: int,
        reason: str,
        plan: LPActionPlan | None = None,
    ) -> None:
        fields: dict[str, Any] = {}
        if plan is not None:
            fields.update(_summarize_lp_plan(plan))
        self._write_lp_dry_run_record(
            timings=timings,
            dry_run_start=planning_start,
            lp_num_requests=lp_num_requests,
            lp_fallback=True,
            lp_unsupported_reason=None,
            prototype_applied=False,
            prototype_fallback_reason=reason,
            **fields,
        )
        self._instrumentation_add_scheduler_call_fields(
            prototype_applied=False,
            prototype_fallback_reason=reason,
        )

    def _execute_paper_plan(self, plan: LPActionPlan):  # noqa: ANN201
        """Translate one supported plan through the native scheduler."""
        planned_tokens = _planned_tokens(plan)
        scheduled_ids = set(planned_tokens)
        preempted_ids = {
            request_id
            for request_id, should_preempt in plan.preempt.items()
            if should_preempt
        }

        original_running = list(self.running)
        original_max_tokens = self.max_num_scheduled_tokens
        original_max_running = self.max_num_running_reqs

        request_ids = {
            request.request_id
            for request in (
                list(self.waiting) + list(self.skipped_waiting) + original_running
            )
        }
        if not (scheduled_ids | preempted_ids) <= request_ids:
            raise RuntimeError("LP plan refers to a request outside scheduler state")

        preempt_requests = [
            request
            for request in original_running
            if request.request_id in preempted_ids
        ]
        if len(preempt_requests) != len(preempted_ids):
            raise RuntimeError("LP preemption target is not currently running")

        held_running = [
            request
            for request in original_running
            if request.request_id not in scheduled_ids | preempted_ids
        ]
        held_waiting = [
            request
            for request in self.waiting
            if request.request_id not in scheduled_ids
        ]
        held_skipped = [
            request
            for request in self.skipped_waiting
            if request.request_id not in scheduled_ids
        ]

        try:
            # PROTOTYPE-ALIGNMENT: Hide unselected requests for exactly one
            # native scheduling call. This realizes the paper admission set
            # while retaining vLLM allocation and output construction.
            self.running = [
                request
                for request in original_running
                if request.request_id in scheduled_ids
            ]
            self.waiting.remove_requests(held_waiting)
            self.skipped_waiting.remove_requests(held_skipped)

            scheduled_timestamp = time.monotonic()
            for request in preempt_requests:
                self._preempt_request(request, scheduled_timestamp)
            if preempt_requests:
                self.waiting.remove_requests(preempt_requests)

            self.max_num_scheduled_tokens = sum(planned_tokens.values())
            self.max_num_running_reqs = max(
                len(self.running),
                original_max_running - len(held_running),
            )

            output = self._delegate_default_schedule()
            output.preempted_req_ids.update(preempted_ids)
            return output
        finally:
            # PROTOTYPE-ALIGNMENT: Restore all temporarily hidden scheduler
            # state even when native scheduling raises.
            self.max_num_scheduled_tokens = original_max_tokens
            self.max_num_running_reqs = original_max_running

            restored_running = list(self.running)
            restored_running_ids = {
                request.request_id for request in restored_running
            }
            restored_running.extend(
                request
                for request in held_running
                if request.status == RequestStatus.RUNNING
                and request.request_id not in restored_running_ids
            )
            self.running = restored_running

            waiting_ids = {request.request_id for request in self.waiting}
            for request in held_waiting:
                if request.request_id not in waiting_ids:
                    self.waiting.add_request(request)
                    waiting_ids.add(request.request_id)

            # PROTOTYPE-ALIGNMENT: Mirror native _preempt_request() queue
            # semantics: recomputation requests return at the FCFS front.
            for request in preempt_requests:
                if request.request_id not in waiting_ids:
                    # PROTOTYPE-PRICING: PriorityQueue intentionally has no
                    # front; add_request restores its (priority, arrival) order.
                    if self.policy == SchedulingPolicy.PRIORITY:
                        self.waiting.add_request(request)
                    else:
                        self.waiting.prepend_request(request)
                    waiting_ids.add(request.request_id)

            skipped_ids = {
                request.request_id for request in self.skipped_waiting
            }
            for request in held_skipped:
                if request.request_id not in skipped_ids:
                    self.skipped_waiting.add_request(request)
                    skipped_ids.add(request.request_id)


class PrimalLPAsyncPrototypeScheduler(
    PrimalLPPrototypeScheduler,
    AsyncScheduler,
):
    """Priced prototype retaining native vLLM async scheduling semantics."""

    # PROTOTYPE-ACCELERATION: This thin adapter places AsyncScheduler before
    # Scheduler in the MRO. Native Scheduler.schedule(self) therefore retains
    # AsyncScheduler's output-placeholder and output-update hooks instead of
    # silently turning the default two-batch pipeline into a synchronous path.
    def _collect_lp_state_snapshot(
        self,
    ) -> tuple[LPStateSnapshot | None, str | None, int]:
        return super()._collect_lp_state_snapshot(
            allow_async_output_placeholders=(
                self._can_use_priced_continuous_batch()
            )
        )
