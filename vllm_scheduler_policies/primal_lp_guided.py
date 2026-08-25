"""Practical event-driven LP-guided admission over native vLLM batching.

LP-GUIDED: The slow path solves a relaxed action LP only when admission state
changes. The fast path constrains the waiting candidates for one native vLLM
``Scheduler.schedule`` call. Running requests, KV allocation, async output
updates, and ``SchedulerOutput`` construction remain native and authoritative.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy

from vllm_scheduler_policies.primal_lp.guided import (
    LPGuidedAdmissionPlan,
    deadline_urgency,
    request_admission_density,
    solve_guided_admission_lp_timed,
)
from vllm_scheduler_policies.primal_lp.types import (
    LPCapacities,
    LPRequestSnapshot,
)
from vllm_scheduler_policies.primal_lp_dry_run import (
    PrimalLPDryRunScheduler,
    _SchedulerPlanningView,
    _max_prefill_chunk_tokens,
    _request_to_lp_snapshot,
    _unsupported_reason_for_request,
)


_REQUEST_METADATA_ENV = "SCHEDULER_POLICIES_REQUEST_METADATA"
_REPLAN_STEPS = 8
_CANDIDATE_MULTIPLIER = 4


@dataclass(frozen=True)
class _PlanCache:
    plan: LPGuidedAdmissionPlan
    waiting_signature: tuple[tuple[str, int], ...]
    free_slots: int
    free_memory_blocks: float
    steps_since_plan: int = 0


def _candidate_window(
    snapshots: list[LPRequestSnapshot],
    *,
    waiting_order: list[str],
    max_candidates: int,
    current_time: float,
) -> list[LPRequestSnapshot]:
    """Build the bounded, diverse candidate set recommended in the notes."""
    if len(snapshots) <= max_candidates:
        return snapshots

    by_id = {request.request_id: request for request in snapshots}
    queue_ranked = [by_id[request_id] for request_id in waiting_order]
    urgent_ranked = sorted(
        snapshots,
        key=lambda request: (
            -deadline_urgency(request, current_time=current_time),
            request.arrival_time,
            request.request_id,
        ),
    )
    oldest_ranked = sorted(
        snapshots,
        key=lambda request: (request.arrival_time, request.request_id),
    )
    value_ranked = sorted(
        snapshots,
        key=lambda request: (
            # LP-GUIDED-V2: Match candidate coverage to the same sublinear
            # remaining-work discount used by the action objective. Otherwise
            # long requests can be removed before the LP has a chance to age
            # or deadline-rescue them.
            -request_admission_density(
                request,
                current_time=current_time,
            ),
            request.arrival_time,
            request.request_id,
        ),
    )

    rankings = (urgent_ranked, queue_ranked, oldest_ranked, value_ranked)
    quota = max(1, max_candidates // len(rankings))
    selected: list[LPRequestSnapshot] = []
    selected_ids: set[str] = set()
    for ranking in rankings:
        for request in ranking[:quota]:
            if request.request_id not in selected_ids:
                selected.append(request)
                selected_ids.add(request.request_id)
    for offset in range(len(snapshots)):
        for ranking in rankings:
            if offset >= len(ranking):
                continue
            request = ranking[offset]
            if request.request_id not in selected_ids:
                selected.append(request)
                selected_ids.add(request.request_id)
            if len(selected) >= max_candidates:
                return selected
    return selected[:max_candidates]


def _replan_reason(
    cache: _PlanCache | None,
    *,
    waiting_signature: tuple[tuple[str, int], ...],
    free_slots: int,
    free_memory_blocks: float,
) -> str | None:
    """Return an event-driven replan reason, or None to reuse the plan."""
    if cache is None:
        return "initial_plan"
    if waiting_signature != cache.waiting_signature:
        previous = dict(cache.waiting_signature)
        for request_id, priority in waiting_signature:
            if request_id not in previous and priority < 0:
                return "high_priority_arrival"
        return "waiting_changed"
    if free_slots != cache.free_slots:
        return "sequence_capacity_changed"
    kv_threshold = max(1.0, abs(cache.free_memory_blocks) * 0.05)
    if abs(free_memory_blocks - cache.free_memory_blocks) >= kv_threshold:
        return "kv_capacity_changed"
    if cache.steps_since_plan >= _REPLAN_STEPS:
        return "cadence"
    return None


class PrimalLPGuidedScheduler(PrimalLPDryRunScheduler):
    """Slow action-LP planner with a native vLLM continuous-batch executor."""

    def _schedule_impl(self):  # noqa: ANN201 - preserve vLLM return type
        planning_start = time.perf_counter()
        waiting = list(self.waiting)
        if not waiting:
            self._record_guided_fast_path("no_waiting")
            return self._delegate_default_schedule()

        unsupported_reason = self._guided_unsupported_reason(waiting)
        if unsupported_reason is not None:
            self._record_guided_fallback(unsupported_reason)
            return self._delegate_default_schedule()

        # LP-GUIDED: Phase 1 has bounded preemption P_max=0. A full running set
        # therefore remains untouched; native running-first scheduling protects
        # all active decode requests while the planner waits for a real slot.
        free_slots = max(0, self.max_num_running_reqs - len(self.running))
        if free_slots == 0:
            self._record_guided_fast_path("full_running_set")
            return self._delegate_default_schedule()

        try:
            free_memory_blocks = self._get_num_free_kv_blocks()
            waiting_signature = tuple(
                (request.request_id, int(request.priority)) for request in waiting
            )
            cache = getattr(self, "_lp_guided_cache", None)
            reason = _replan_reason(
                cache,
                waiting_signature=waiting_signature,
                free_slots=free_slots,
                free_memory_blocks=free_memory_blocks,
            )
            timings: dict[str, float] = {}
            if reason is not None:
                snapshot_start = time.perf_counter()
                snapshots, capacities, metadata_count = (
                    self._collect_guided_admission_state(
                        waiting,
                        free_slots=free_slots,
                        free_memory_blocks=free_memory_blocks,
                    )
                )
                timings["lp_guided_snapshot_wall_time_ms"] = (
                    time.perf_counter() - snapshot_start
                ) * 1000.0
                current_time = time.time()
                candidates = _candidate_window(
                    snapshots,
                    waiting_order=[request.request_id for request in waiting],
                    max_candidates=max(
                        1, _CANDIDATE_MULTIPLIER * self.max_num_running_reqs
                    ),
                    current_time=current_time,
                )
                plan, solve_timings = solve_guided_admission_lp_timed(
                    candidates,
                    capacities,
                    current_time=current_time,
                )
                timings.update(solve_timings)
                cache = _PlanCache(
                    plan=plan,
                    waiting_signature=waiting_signature,
                    free_slots=free_slots,
                    free_memory_blocks=free_memory_blocks,
                )
                self._lp_guided_cache = cache
                self._record_guided_plan(
                    plan,
                    replanned=True,
                    replan_reason=reason,
                    candidate_count=len(candidates),
                    metadata_count=metadata_count,
                    timings=timings,
                    planning_start=planning_start,
                )
            else:
                assert cache is not None
                cache = replace(
                    cache,
                    steps_since_plan=cache.steps_since_plan + 1,
                )
                self._lp_guided_cache = cache
                plan = cache.plan
                self._record_guided_plan(
                    plan,
                    replanned=False,
                    replan_reason="cached",
                    candidate_count=None,
                    metadata_count=None,
                    timings=timings,
                    planning_start=planning_start,
                )
        except Exception as exc:
            self._record_guided_fallback(
                "planning_exception",
                error_type=type(exc).__name__,
                error_message=str(exc),
            )
            return self._delegate_default_schedule()

        if not plan.solver_success:
            self._record_guided_fallback("solver_failure")
            return self._delegate_default_schedule()
        if not plan.ranked_request_ids:
            # LP-GUIDED: Remain work-conserving when the approximate capacity
            # model says no action. Native vLLM is the feasibility authority.
            self._record_guided_fallback("empty_plan_native_fallback")
            return self._delegate_default_schedule()

        output = self._delegate_with_lp_admission(plan)
        actual_waiting_ids = set(getattr(output, "num_scheduled_tokens", {})) & {
            request.request_id for request in waiting
        }
        selected_ids = set(plan.ranked_request_ids)
        self._instrumentation_add_scheduler_call_fields(
            lp_guided_applied=True,
            lp_guided_selected_requests=len(selected_ids),
            lp_guided_actual_admissions=len(actual_waiting_ids),
            lp_guided_admission_subset_match=(actual_waiting_ids <= selected_ids),
            lp_guided_preemption_limit=0,
            lp_guided_critical_decode_guard="native_running_first",
        )
        return output

    def _guided_unsupported_reason(self, waiting: list[Any]) -> str | None:
        if self.policy != SchedulingPolicy.PRIORITY:
            return "requires_priority_policy"
        if self.max_num_running_reqs <= 1:
            return "requires_multi_sequence_batch"
        if self.skipped_waiting:
            return "skipped_waiting_nonempty"
        if getattr(self, "connector", None) is not None:
            return "connector_enabled"
        if getattr(self, "ec_connector", None) is not None:
            return "encoder_connector_enabled"
        if getattr(self, "need_mamba_block_aligned_split", False):
            return "mamba_alignment_required"
        for request in waiting:
            reason = _unsupported_reason_for_request(
                request,
                allow_async_output_placeholders=True,
            )
            if reason is not None:
                return reason
        return None

    def _collect_guided_admission_state(
        self,
        waiting: list[Any],
        *,
        free_slots: int,
        free_memory_blocks: float,
    ) -> tuple[list[LPRequestSnapshot], LPCapacities, int]:
        view = _SchedulerPlanningView(
            max_num_scheduled_tokens=self.max_num_scheduled_tokens,
            max_num_running_reqs=self.max_num_running_reqs,
            block_size=self.block_size,
            long_prefill_token_threshold=(
                self.scheduler_config.long_prefill_token_threshold
            ),
            free_memory_blocks=free_memory_blocks,
            lp_memory_reserve_blocks=0.0,
        )
        metadata = self._load_request_metadata()
        snapshots: list[LPRequestSnapshot] = []
        metadata_count = 0
        for request in waiting:
            snapshot = _request_to_lp_snapshot(
                request,
                view,
                preempt_recoverable_blocks=0.0,
            )
            request_metadata = metadata.get(request.request_id)
            if request_metadata is not None:
                snapshot = replace(
                    snapshot,
                    ttft_slo_ms=float(request_metadata["ttft_slo_ms"]),
                    tbt_slo_ms=float(request_metadata["tbt_slo_ms"]),
                    estimated_batch_ms=float(
                        request_metadata["estimated_batch_ms"]
                    ),
                )
                metadata_count += 1
            snapshots.append(snapshot)

        running_token_reserve = self._running_token_reserve(view)
        residual_tokens = max(
            0, self.max_num_scheduled_tokens - running_token_reserve
        )
        # LP-GUIDED: Free KV blocks already exclude resident request blocks. A
        # small next-token reserve prevents admission from assuming every free
        # block belongs to prefill, while native allocation remains authoritative.
        running_memory_reserve = len(self.running) / max(self.block_size, 1)
        residual_memory = max(0.0, free_memory_blocks - running_memory_reserve)
        capacities = LPCapacities(
            token_budget=residual_tokens,
            sequence_budget=free_slots,
            free_memory_blocks=residual_memory,
        )
        return snapshots, capacities, metadata_count

    def _running_token_reserve(self, view: _SchedulerPlanningView) -> int:
        remaining_budget = view.max_num_scheduled_tokens
        reserved = 0
        max_prefill = _max_prefill_chunk_tokens(view)
        for request in self.running:
            computed = int(getattr(request, "num_computed_tokens", 0))
            prompt_tokens = int(getattr(request, "num_prompt_tokens", 0))
            if computed < prompt_tokens:
                demand = max(
                    int(getattr(request, "num_tokens", prompt_tokens)) - computed,
                    prompt_tokens - computed,
                )
                demand = min(demand, max_prefill)
            else:
                demand = max(
                    1,
                    int(getattr(request, "num_tokens_with_spec", computed + 1))
                    + int(getattr(request, "num_output_placeholders", 0))
                    - computed,
                )
            demand = min(max(0, demand), remaining_budget)
            reserved += demand
            remaining_budget -= demand
            if remaining_budget == 0:
                break
        return reserved

    def _load_request_metadata(self) -> dict[str, dict[str, float]]:
        path_text = os.environ.get(_REQUEST_METADATA_ENV)
        if not path_text:
            return {}
        path = Path(path_text)
        if not path.exists():
            return {}
        modified_ns = path.stat().st_mtime_ns
        cache_key = (str(path), modified_ns)
        if getattr(self, "_lp_guided_metadata_cache_key", None) == cache_key:
            return self._lp_guided_metadata

        raw = json.loads(path.read_text(encoding="utf-8"))
        requests = raw.get("requests")
        if not isinstance(requests, dict):
            raise ValueError("LP-guided metadata must contain a requests object")
        parsed: dict[str, dict[str, float]] = {}
        for request_id, values in requests.items():
            if not isinstance(values, dict):
                raise ValueError(f"invalid metadata for request {request_id!r}")
            parsed[str(request_id)] = {
                "ttft_slo_ms": float(values["ttft_slo_ms"]),
                "tbt_slo_ms": float(values["tbt_slo_ms"]),
                "estimated_batch_ms": float(values["estimated_batch_ms"]),
            }
        self._lp_guided_metadata_cache_key = cache_key
        self._lp_guided_metadata = parsed
        return parsed

    def _delegate_with_lp_admission(
        self,
        plan: LPGuidedAdmissionPlan,
    ):  # noqa: ANN201 - preserve vLLM return type
        original_waiting = list(self.waiting)
        original_priorities = {
            request.request_id: request.priority for request in original_waiting
        }
        by_id = {request.request_id: request for request in original_waiting}
        selected = [
            by_id[request_id]
            for request_id in plan.ranked_request_ids
            if request_id in by_id
        ]
        selected_ids = {request.request_id for request in selected}
        held = [
            request
            for request in original_waiting
            if request.request_id not in selected_ids
        ]

        self.waiting.remove_requests(original_waiting)
        for rank, request in enumerate(selected):
            request.priority = rank
            self.waiting.add_request(request)
        try:
            return self._delegate_default_schedule()
        finally:
            current_waiting = list(self.waiting)
            self.waiting.remove_requests(current_waiting)
            for request in original_waiting:
                request.priority = original_priorities[request.request_id]
            for request in current_waiting + held:
                self.waiting.add_request(request)

    def _record_guided_plan(
        self,
        plan: LPGuidedAdmissionPlan,
        *,
        replanned: bool,
        replan_reason: str,
        candidate_count: int | None,
        metadata_count: int | None,
        timings: dict[str, float],
        planning_start: float,
    ) -> None:
        self._instrumentation_add_scheduler_call_fields(
            lp_guided_replanned=replanned,
            lp_guided_replan_reason=replan_reason,
            lp_guided_candidate_count=candidate_count,
            lp_guided_deadline_metadata_count=metadata_count,
            lp_guided_solver_success=plan.solver_success,
            lp_guided_solver_status=plan.solver_status,
            lp_guided_relaxed_objective=plan.relaxed_objective_value,
            lp_guided_extracted_objective=plan.extracted_objective_value,
            lp_guided_fractional_actions=plan.fractional_action_count,
            lp_guided_planned_requests=len(plan.ranked_request_ids),
            lp_guided_planned_prefill_tokens=sum(
                plan.selected_prefill_tokens.values()
            ),
            lp_guided_planning_wall_time_ms=(
                time.perf_counter() - planning_start
            )
            * 1000.0,
            **timings,
        )

    def _record_guided_fast_path(self, reason: str) -> None:
        cache = getattr(self, "_lp_guided_cache", None)
        if cache is not None:
            self._lp_guided_cache = replace(
                cache,
                steps_since_plan=cache.steps_since_plan + 1,
            )
        self._instrumentation_add_scheduler_call_fields(
            lp_guided_applied=False,
            lp_guided_fast_path=True,
            lp_guided_fast_path_reason=reason,
            lp_guided_solver_skipped=True,
            lp_guided_preemption_limit=0,
            lp_guided_critical_decode_guard="native_running_first",
        )

    def _record_guided_fallback(
        self,
        reason: str,
        *,
        error_type: str | None = None,
        error_message: str | None = None,
    ) -> None:
        self._instrumentation_add_scheduler_call_fields(
            lp_guided_applied=False,
            lp_guided_fallback_reason=reason,
            lp_guided_error_type=error_type,
            lp_guided_error_message=error_message,
            lp_guided_preemption_limit=0,
            lp_guided_critical_decode_guard="native_running_first",
        )


class PrimalLPGuidedAsyncScheduler(
    PrimalLPGuidedScheduler,
    AsyncScheduler,
):
    """LP-guided scheduler retaining vLLM's native async scheduling hooks."""
