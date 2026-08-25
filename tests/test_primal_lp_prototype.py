"""PROTOTYPE-ALIGNMENT: Targeted tests for the opt-in paper prototype."""

import time
from types import SimpleNamespace

import pytest
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.core.sched.request_queue import SchedulingPolicy
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.request import RequestStatus

from vllm_scheduler_policies.primal_lp.types import (
    LPActionPlan,
    LPCapacities,
    LPRequestSnapshot,
    LPResidualCapacities,
)
from vllm_scheduler_policies.primal_lp_dry_run import LPStateSnapshot
from vllm_scheduler_policies.primal_lp_prototype import (
    PrimalLPAsyncPrototypeScheduler,
    PrimalLPPrototypeScheduler,
    _can_use_decode_only_fast_path,
    _planned_tokens,
    _prototype_plan_fallback_reason,
)


def test_async_prototype_retains_native_async_scheduler_hooks():
    """PROTOTYPE-ACCELERATION: Guard the native two-batch pipeline."""
    mro = PrimalLPAsyncPrototypeScheduler.__mro__

    assert issubclass(PrimalLPAsyncPrototypeScheduler, AsyncScheduler)
    assert mro.index(AsyncScheduler) < mro.index(Scheduler)
    assert (
        PrimalLPAsyncPrototypeScheduler._update_after_schedule
        is AsyncScheduler._update_after_schedule
    )
    assert (
        PrimalLPAsyncPrototypeScheduler._update_request_with_output
        is AsyncScheduler._update_request_with_output
    )


class _FakeQueue(list):
    def remove_request(self, request):
        self.remove(request)

    def remove_requests(self, requests):
        request_ids = {request.request_id for request in requests}
        self[:] = [
            request for request in self if request.request_id not in request_ids
        ]

    def add_request(self, request):
        self.append(request)

    def prepend_request(self, request):
        self.insert(0, request)


def _request(request_id, status):
    return SimpleNamespace(request_id=request_id, status=status)


def _plan(
    *,
    prefill=None,
    decode=None,
    preempt=None,
    memory_blocks=1.0,
    fractional_rule_violation=False,
):
    request_ids = set(prefill or {}) | set(decode or {}) | set(preempt or {})
    return LPActionPlan(
        prefill_tokens={request_id: 0 for request_id in request_ids}
        | (prefill or {}),
        decode={request_id: 0 for request_id in request_ids} | (decode or {}),
        preempt={request_id: 0 for request_id in request_ids} | (preempt or {}),
        prefill_admission={request_id: 0 for request_id in request_ids},
        solver_success=True,
        solver_status=0,
        solver_message="ok",
        fractional_rule_violation=fractional_rule_violation,
        residual_capacities=LPResidualCapacities(
            token_budget=1,
            sequence_budget=1,
            memory_blocks=memory_blocks,
        ),
    )


def test_planned_tokens_combines_prefill_and_decode_assignments():
    plan = _plan(prefill={"prefill": 3}, decode={"decode": 1})

    assert _planned_tokens(plan) == {"prefill": 3, "decode": 1}


def _decode_only_snapshot(
    *,
    token_budget=2,
    sequence_budget=2,
    free_memory_blocks=2.0,
):
    return LPStateSnapshot(
        requests=[
            LPRequestSnapshot(
                request_id=request_id,
                decode_eligible=True,
                # PROTOTYPE-ACCELERATION: Match a real decode snapshot rather
                # than the synthetic type's prefill-oriented default.
                prefill_eligible=False,
                preemptible=True,
                decode_memory_blocks=0.25,
            )
            for request_id in ("a", "b")
        ],
        capacities=LPCapacities(
            token_budget=token_budget,
            sequence_budget=sequence_budget,
            free_memory_blocks=free_memory_blocks,
        ),
    )


def test_decode_only_fast_path_requires_no_contention_and_full_capacity():
    """PROTOTYPE-ACCELERATION: Guard the exact fast-path boundary."""
    snapshot = _decode_only_snapshot()

    assert _can_use_decode_only_fast_path(
        snapshot, has_queued_requests=False
    )
    assert not _can_use_decode_only_fast_path(
        snapshot, has_queued_requests=True
    )
    assert not _can_use_decode_only_fast_path(
        _decode_only_snapshot(token_budget=1), has_queued_requests=False
    )
    assert not _can_use_decode_only_fast_path(
        _decode_only_snapshot(sequence_budget=1), has_queued_requests=False
    )
    assert not _can_use_decode_only_fast_path(
        _decode_only_snapshot(free_memory_blocks=0.25),
        has_queued_requests=False,
    )


def test_decode_only_fast_path_skips_solver_and_delegates_native():
    """PROTOTYPE-ACCELERATION: Verify the solver is not called."""
    scheduler = object.__new__(PrimalLPPrototypeScheduler)
    scheduler.waiting = _FakeQueue()
    scheduler.skipped_waiting = _FakeQueue()
    scheduler.policy = SchedulingPolicy.FCFS
    scheduler.connector = None
    scheduler.ec_connector = None
    scheduler.need_mamba_block_aligned_split = False
    scheduler._collect_lp_state_snapshot = lambda: (
        _decode_only_snapshot(),
        None,
        2,
    )
    scheduler._run_lp_dry_run = lambda *_args: pytest.fail(
        "fast path must not invoke HiGHS"
    )
    records = []
    scheduler._write_lp_dry_run_record = lambda **fields: records.append(
        fields
    )
    scheduler._instrumentation_add_scheduler_call_fields = lambda **_fields: None
    native_output = object()
    scheduler._delegate_default_schedule = lambda: native_output

    assert scheduler._schedule_impl() is native_output
    assert records[0]["prototype_fast_path"] is True
    assert records[0]["lp_solve_skipped"] is True


def test_decode_only_fast_path_accepts_priority_queue():
    """PROTOTYPE-PRICING: Exact all-fit decode is policy-order independent."""
    scheduler = object.__new__(PrimalLPPrototypeScheduler)
    scheduler.waiting = _FakeQueue()
    scheduler.skipped_waiting = _FakeQueue()
    scheduler.policy = SchedulingPolicy.PRIORITY
    scheduler.connector = None
    scheduler.ec_connector = None
    scheduler.need_mamba_block_aligned_split = False
    scheduler._collect_lp_state_snapshot = lambda: (
        _decode_only_snapshot(),
        None,
        2,
    )
    scheduler._run_lp_dry_run = lambda *_args: pytest.fail(
        "fast path must not invoke HiGHS"
    )
    scheduler._write_lp_dry_run_record = lambda **_fields: None
    scheduler._instrumentation_add_scheduler_call_fields = lambda **_fields: None
    scheduler._delegate_default_schedule = lambda: "native-output"

    assert scheduler._schedule_impl() == "native-output"


def test_full_running_set_defers_priced_admission_without_solver():
    """PROTOTYPE-PRICING: Lazy admission waits for a real sequence slot."""
    scheduler = object.__new__(PrimalLPPrototypeScheduler)
    scheduler.waiting = _FakeQueue(
        [_request("premium-fast", RequestStatus.WAITING)]
    )
    scheduler.skipped_waiting = _FakeQueue()
    scheduler.running = [_request("active", RequestStatus.RUNNING)]
    scheduler.max_num_running_reqs = 1
    scheduler.policy = SchedulingPolicy.PRIORITY
    scheduler.connector = None
    scheduler.ec_connector = None
    scheduler.need_mamba_block_aligned_split = False
    scheduler._collect_lp_state_snapshot = lambda: (
        _decode_only_snapshot(),
        None,
        2,
    )
    scheduler._run_lp_dry_run = lambda *_args: pytest.fail(
        "full running set must defer the LP solve"
    )
    records = []
    scheduler._write_lp_dry_run_record = lambda **fields: records.append(fields)
    scheduler._instrumentation_add_scheduler_call_fields = lambda **_fields: None
    scheduler._delegate_default_schedule = lambda: "native-output"

    assert scheduler._schedule_impl() == "native-output"
    assert records[0]["prototype_fast_path_reason"] == "lazy_full_running_set"
    assert records[0]["lp_solve_skipped"] is True


def test_priced_continuous_batch_ranks_waiting_then_restores_priorities():
    """PROTOTYPE-PRICING: Change admission order, not native batching."""
    scheduler = object.__new__(PrimalLPPrototypeScheduler)
    now = time.time()
    premium_fast = SimpleNamespace(
        request_id="premium-fast", priority=-1, arrival_time=now - 0.1
    )
    standard_fast = SimpleNamespace(
        request_id="standard-fast", priority=0, arrival_time=now - 0.3
    )
    premium_slow = SimpleNamespace(
        request_id="premium-slow", priority=-1, arrival_time=now - 0.2
    )
    scheduler.waiting = _FakeQueue(
        [standard_fast, premium_slow, premium_fast]
    )
    snapshot = LPStateSnapshot(
        requests=[
            LPRequestSnapshot(
                request_id="standard-fast",
                remaining_prefill_tokens=32,
                price_weight=1,
                arrival_time=standard_fast.arrival_time,
            ),
            LPRequestSnapshot(
                request_id="premium-slow",
                remaining_prefill_tokens=256,
                price_weight=2,
                arrival_time=premium_slow.arrival_time,
            ),
            LPRequestSnapshot(
                request_id="premium-fast",
                remaining_prefill_tokens=32,
                price_weight=2,
                arrival_time=premium_fast.arrival_time,
            ),
        ],
        capacities=LPCapacities(
            token_budget=512,
            sequence_budget=8,
            free_memory_blocks=100,
        ),
    )

    def fake_native_schedule():
        assert [request.request_id for request in scheduler.waiting] == [
            "premium-fast",
            "standard-fast",
            "premium-slow",
        ]
        scheduler.waiting.remove_requests([premium_fast, standard_fast])
        return "native-output"

    scheduler._delegate_default_schedule = fake_native_schedule

    assert scheduler._delegate_with_priced_waiting_order(snapshot) == "native-output"
    assert premium_fast.priority == -1
    assert standard_fast.priority == 0
    assert premium_slow.priority == -1
    assert [request.request_id for request in scheduler.waiting] == [
        "premium-slow"
    ]


def test_priced_continuous_batch_without_waiting_delegates_native_batch():
    """PROTOTYPE-PRICING: Do not shrink an already-admitted native batch."""
    scheduler = object.__new__(PrimalLPPrototypeScheduler)
    scheduler.waiting = _FakeQueue()
    scheduler.skipped_waiting = _FakeQueue()
    scheduler.running = [_request("prefill", RequestStatus.RUNNING)]
    scheduler.max_num_running_reqs = 8
    scheduler.policy = SchedulingPolicy.PRIORITY
    scheduler.connector = None
    scheduler.ec_connector = None
    scheduler.need_mamba_block_aligned_split = False
    snapshot = LPStateSnapshot(
        requests=[
            LPRequestSnapshot(
                request_id="prefill",
                remaining_prefill_tokens=64,
                prefill_eligible=True,
            )
        ],
        capacities=LPCapacities(
            token_budget=512,
            sequence_budget=7,
            free_memory_blocks=100,
        ),
    )
    scheduler._collect_lp_state_snapshot = lambda: (snapshot, None, 1)
    scheduler._run_lp_dry_run = lambda *_args: pytest.fail(
        "no-waiting continuous batch must not invoke HiGHS"
    )
    records = []
    scheduler._write_lp_dry_run_record = lambda **fields: records.append(fields)
    scheduler._instrumentation_add_scheduler_call_fields = lambda **_fields: None
    scheduler._delegate_default_schedule = lambda: "native-output"

    assert scheduler._schedule_impl() == "native-output"
    assert records[0]["prototype_fast_path_reason"] == (
        "priced_continuous_batch_no_waiting"
    )
    assert records[0]["lp_solve_skipped"] is True


def test_prototype_rejects_plan_outside_exact_translation_subset():
    idle_plan = LPActionPlan.empty_for(
        [], solver_success=True, solver_status=0, solver_message="no_requests"
    )
    assert _prototype_plan_fallback_reason(idle_plan) == "no_actions"
    assert (
        _prototype_plan_fallback_reason(
            _plan(prefill={"a": 1, "b": 1})
        )
        == "multiple_prefill_actions"
    )
    assert (
        _prototype_plan_fallback_reason(
            _plan(decode={"a": 1}, memory_blocks=-0.5)
        )
        == "negative_memory_residual"
    )
    assert (
        _prototype_plan_fallback_reason(
            _plan(decode={"a": 1}, fractional_rule_violation=True)
        )
        == "fractional_rule_violation"
    )


def test_execute_paper_plan_restores_hidden_state_and_reports_preemption():
    scheduler = object.__new__(PrimalLPPrototypeScheduler)
    # PROTOTYPE-PRICING: Exercise the original FCFS restoration branch.
    scheduler.policy = SchedulingPolicy.FCFS
    decode = _request("decode", RequestStatus.RUNNING)
    held_running = _request("held-running", RequestStatus.RUNNING)
    preempt = _request("preempt", RequestStatus.RUNNING)
    prefill = _request("prefill", RequestStatus.WAITING)
    held_waiting = _request("held-waiting", RequestStatus.WAITING)
    held_skipped = _request("held-skipped", RequestStatus.WAITING)

    scheduler.running = [decode, held_running, preempt]
    scheduler.waiting = _FakeQueue([prefill, held_waiting])
    scheduler.skipped_waiting = _FakeQueue([held_skipped])
    scheduler.max_num_scheduled_tokens = 16
    scheduler.max_num_running_reqs = 4

    def fake_preempt(request, timestamp):
        assert timestamp > 0
        request.status = RequestStatus.PREEMPTED
        scheduler.waiting.add_request(request)

    def fake_native_schedule():
        assert [request.request_id for request in scheduler.running] == ["decode"]
        assert [request.request_id for request in scheduler.waiting] == ["prefill"]
        assert list(scheduler.skipped_waiting) == []
        assert scheduler.max_num_scheduled_tokens == 4
        assert scheduler.max_num_running_reqs == 3

        scheduler.waiting.remove_request(prefill)
        prefill.status = RequestStatus.RUNNING
        scheduler.running.append(prefill)
        return SimpleNamespace(
            num_scheduled_tokens={"decode": 1, "prefill": 3},
            preempted_req_ids=set(),
        )

    scheduler._preempt_request = fake_preempt
    scheduler._delegate_default_schedule = fake_native_schedule

    output = scheduler._execute_paper_plan(
        _plan(
            prefill={"prefill": 3},
            decode={"decode": 1},
            preempt={"preempt": 1},
        )
    )

    assert output.preempted_req_ids == {"preempt"}
    assert {request.request_id for request in scheduler.running} == {
        "decode",
        "prefill",
        "held-running",
    }
    assert [request.request_id for request in scheduler.waiting] == [
        "preempt",
        "held-waiting",
    ]
    assert [request.request_id for request in scheduler.skipped_waiting] == [
        "held-skipped"
    ]
    assert scheduler.max_num_scheduled_tokens == 16
    assert scheduler.max_num_running_reqs == 4


def test_execute_paper_plan_restores_preemption_into_priority_queue():
    """PROTOTYPE-PRICING: Priority restoration must not prepend a heap."""
    scheduler = object.__new__(PrimalLPPrototypeScheduler)
    preempt = _request("preempt", RequestStatus.RUNNING)
    scheduler.policy = SchedulingPolicy.PRIORITY
    scheduler.running = [preempt]
    scheduler.waiting = _FakeQueue()
    scheduler.skipped_waiting = _FakeQueue()
    scheduler.max_num_scheduled_tokens = 4
    scheduler.max_num_running_reqs = 1

    def fake_preempt(request, _timestamp):
        request.status = RequestStatus.PREEMPTED
        scheduler.waiting.add_request(request)

    scheduler._preempt_request = fake_preempt
    scheduler._delegate_default_schedule = lambda: SimpleNamespace(
        num_scheduled_tokens={}, preempted_req_ids=set()
    )

    output = scheduler._execute_paper_plan(_plan(preempt={"preempt": 1}))

    assert output.preempted_req_ids == {"preempt"}
    assert [request.request_id for request in scheduler.waiting] == ["preempt"]


def test_execute_paper_plan_restores_state_when_native_scheduler_raises():
    scheduler = object.__new__(PrimalLPPrototypeScheduler)
    selected = _request("selected", RequestStatus.RUNNING)
    held = _request("held", RequestStatus.RUNNING)
    scheduler.running = [selected, held]
    scheduler.waiting = _FakeQueue()
    scheduler.skipped_waiting = _FakeQueue()
    scheduler.max_num_scheduled_tokens = 16
    scheduler.max_num_running_reqs = 4
    scheduler._delegate_default_schedule = lambda: (_ for _ in ()).throw(
        RuntimeError("native failed")
    )

    with pytest.raises(RuntimeError, match="native failed"):
        scheduler._execute_paper_plan(_plan(decode={"selected": 1}))

    assert [request.request_id for request in scheduler.running] == [
        "selected",
        "held",
    ]
    assert scheduler.max_num_scheduled_tokens == 16
    assert scheduler.max_num_running_reqs == 4
