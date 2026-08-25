"""LP-GUIDED: Targeted tests for slow planning and native fast execution."""

from __future__ import annotations

import json
import time
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_scheduler_policies.primal_lp.guided import (
    LPGuidedAdmissionPlan,
    deadline_urgency,
    prefill_progress_credit,
    solve_guided_admission_lp_timed,
)
from vllm_scheduler_policies.primal_lp.types import (
    LPCapacities,
    LPRequestSnapshot,
)
from vllm_scheduler_policies.primal_lp_guided import (
    PrimalLPGuidedAsyncScheduler,
    PrimalLPGuidedScheduler,
    _PlanCache,
    _candidate_window,
    _replan_reason,
)


class _FakeQueue(list):
    def remove_requests(self, requests):
        request_ids = {request.request_id for request in requests}
        self[:] = [
            request for request in self if request.request_id not in request_ids
        ]

    def add_request(self, request):
        self.append(request)


def _snapshot(request_id: str, **overrides) -> LPRequestSnapshot:
    values = {
        "request_id": request_id,
        "remaining_prefill_tokens": 64,
        "max_prefill_chunk_tokens": 64,
        "prefill_eligible": True,
        "prefill_memory_blocks_per_token": 1.0 / 16.0,
        "price_weight": 1.0,
        "arrival_time": time.time(),
    }
    values.update(overrides)
    return LPRequestSnapshot(**values)


def _empty_plan(*request_ids: str) -> LPGuidedAdmissionPlan:
    selected = {request_id: 64 for request_id in request_ids}
    return LPGuidedAdmissionPlan(
        selected_prefill_tokens=selected,
        ranked_request_ids=request_ids,
        solver_success=True,
        solver_status=0,
        solver_message="ok",
        relaxed_objective_value=1.0,
        extracted_objective_value=1.0,
        fractional_action_count=0,
        residual_token_budget=0,
        residual_sequence_budget=0,
        residual_memory_blocks=0.0,
    )


def test_async_guided_scheduler_retains_native_async_hooks():
    mro = PrimalLPGuidedAsyncScheduler.__mro__

    assert issubclass(PrimalLPGuidedAsyncScheduler, AsyncScheduler)
    assert mro.index(AsyncScheduler) < mro.index(Scheduler)
    assert (
        PrimalLPGuidedAsyncScheduler._update_after_schedule
        is AsyncScheduler._update_after_schedule
    )


def test_deadline_urgency_is_piecewise_and_overdue_grows():
    now = time.time()
    far = _snapshot(
        "far",
        arrival_time=now,
        ttft_slo_ms=100.0,
        estimated_batch_ms=10.0,
    )
    near = _snapshot(
        "near",
        arrival_time=now - 0.085,
        ttft_slo_ms=100.0,
        estimated_batch_ms=10.0,
    )
    overdue = _snapshot(
        "overdue",
        arrival_time=now - 0.120,
        ttft_slo_ms=100.0,
        estimated_batch_ms=10.0,
    )

    assert deadline_urgency(far, current_time=now) == 0.0
    assert deadline_urgency(near, current_time=now) == pytest.approx(
        0.25, abs=1.0e-4
    )
    assert deadline_urgency(overdue, current_time=now) == pytest.approx(
        3.0, abs=1.0e-4
    )


def test_action_lp_selects_better_multi_request_combination():
    now = time.time()
    requests = [
        _snapshot(
            "premium-long",
            remaining_prefill_tokens=256,
            max_prefill_chunk_tokens=256,
            price_weight=2.0,
            arrival_time=now,
        ),
        _snapshot("standard-short-a", arrival_time=now),
        _snapshot("standard-short-b", arrival_time=now),
    ]
    capacities = LPCapacities(
        token_budget=128,
        sequence_budget=2,
        free_memory_blocks=8.0,
    )

    plan, timings = solve_guided_admission_lp_timed(
        requests,
        capacities,
        current_time=now,
    )

    assert plan.solver_success
    assert set(plan.ranked_request_ids) == {
        "standard-short-a",
        "standard-short-b",
    }
    assert sum(plan.selected_prefill_tokens.values()) == 128
    assert plan.residual_token_budget == 0
    assert timings["lp_guided_highs_solve_wall_time_ms"] >= 0


def test_action_lp_uses_deadline_metadata_not_only_price():
    now = time.time()
    requests = [
        _snapshot(
            "premium-slack",
            price_weight=2.0,
            arrival_time=now,
            ttft_slo_ms=100.0,
            estimated_batch_ms=10.0,
        ),
        _snapshot(
            "standard-overdue",
            price_weight=1.0,
            arrival_time=now - 0.120,
            ttft_slo_ms=100.0,
            estimated_batch_ms=10.0,
        ),
    ]

    plan, _ = solve_guided_admission_lp_timed(
        requests,
        LPCapacities(
            token_budget=64,
            sequence_budget=1,
            free_memory_blocks=4.0,
        ),
        current_time=now,
    )

    assert plan.ranked_request_ids == ("standard-overdue",)


def test_sublinear_progress_can_rescue_deadline_urgent_long_prompt():
    """LP-GUIDED-V2: Prevent regression to strict shortest-prompt-first."""
    now = time.time()
    requests = [
        _snapshot(
            "premium-long-at-deadline",
            remaining_prefill_tokens=7140,
            max_prefill_chunk_tokens=512,
            price_weight=2.0,
            arrival_time=now - 0.100,
            ttft_slo_ms=100.0,
            estimated_batch_ms=10.0,
        ),
        _snapshot("standard-short-slack", arrival_time=now),
    ]
    capacities = LPCapacities(
        token_budget=512,
        sequence_budget=1,
        free_memory_blocks=32.0,
    )

    historical, _ = solve_guided_admission_lp_timed(
        requests,
        capacities,
        current_time=now,
        remaining_work_exponent=1.0,
    )
    revised, _ = solve_guided_admission_lp_timed(
        requests,
        capacities,
        current_time=now,
    )

    assert historical.ranked_request_ids == ("standard-short-slack",)
    assert revised.ranked_request_ids == ("premium-long-at-deadline",)
    assert prefill_progress_credit(512, 7140) > prefill_progress_credit(
        512,
        7140,
        remaining_work_exponent=1.0,
    )


def test_progress_exponent_validation_is_explicit():
    with pytest.raises(ValueError, match="remaining_work_exponent"):
        prefill_progress_credit(64, 128, remaining_work_exponent=0.0)


def test_candidate_window_is_bounded_and_keeps_diverse_heads():
    now = time.time()
    snapshots = [
        _snapshot(
            f"request-{index}",
            arrival_time=now - index,
            price_weight=2.0 if index == 9 else 1.0,
            ttft_slo_ms=100.0 if index == 8 else None,
            estimated_batch_ms=10.0 if index == 8 else None,
        )
        for index in range(10)
    ]
    window = _candidate_window(
        snapshots,
        waiting_order=[request.request_id for request in snapshots],
        max_candidates=4,
        current_time=now,
    )
    ids = {request.request_id for request in window}

    assert len(window) == 4
    assert "request-0" in ids  # queue head
    assert "request-9" in ids  # oldest and highest price
    assert "request-8" in ids  # overdue deadline


def test_replan_events_and_cached_cadence_are_explicit():
    plan = _empty_plan("a")
    cache = _PlanCache(
        plan=plan,
        waiting_signature=(("a", 0),),
        free_slots=1,
        free_memory_blocks=100.0,
    )

    assert (
        _replan_reason(
            cache,
            waiting_signature=(("a", 0), ("premium", -1)),
            free_slots=1,
            free_memory_blocks=100.0,
        )
        == "high_priority_arrival"
    )
    assert (
        _replan_reason(
            cache,
            waiting_signature=(("a", 0),),
            free_slots=2,
            free_memory_blocks=100.0,
        )
        == "sequence_capacity_changed"
    )
    cadence_cache = _PlanCache(
        plan=plan,
        waiting_signature=(("a", 0),),
        free_slots=1,
        free_memory_blocks=100.0,
        steps_since_plan=8,
    )
    assert (
        _replan_reason(
            cadence_cache,
            waiting_signature=cadence_cache.waiting_signature,
            free_slots=1,
            free_memory_blocks=100.0,
        )
        == "cadence"
    )


def test_native_admission_hides_unselected_then_restores_queue():
    scheduler = object.__new__(PrimalLPGuidedScheduler)
    selected = SimpleNamespace(request_id="selected", priority=-1)
    held = SimpleNamespace(request_id="held", priority=0)
    scheduler.waiting = _FakeQueue([held, selected])

    def fake_native_schedule():
        assert [request.request_id for request in scheduler.waiting] == [
            "selected"
        ]
        scheduler.waiting.remove_requests([selected])
        return SimpleNamespace(num_scheduled_tokens={"selected": 64})

    scheduler._delegate_default_schedule = fake_native_schedule
    output = scheduler._delegate_with_lp_admission(_empty_plan("selected"))

    assert output.num_scheduled_tokens == {"selected": 64}
    assert selected.priority == -1
    assert held.priority == 0
    assert [request.request_id for request in scheduler.waiting] == ["held"]


def test_request_metadata_sidecar_is_loaded_and_cached(tmp_path, monkeypatch):
    path = tmp_path / "metadata.json"
    path.write_text(
        json.dumps(
            {
                "requests": {
                    "r0": {
                        "ttft_slo_ms": 100.0,
                        "tbt_slo_ms": 20.0,
                        "estimated_batch_ms": 10.0,
                    }
                }
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv("SCHEDULER_POLICIES_REQUEST_METADATA", str(path))
    scheduler = object.__new__(PrimalLPGuidedScheduler)

    first = scheduler._load_request_metadata()
    second = scheduler._load_request_metadata()

    assert first == second
    assert first["r0"]["ttft_slo_ms"] == 100.0
