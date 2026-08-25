"""Event-driven action-LP helpers for the practical vLLM scheduler.

LP-GUIDED: This module is deliberately separate from ``solver.py``. The latter
implements the paper's per-step x/y/z LP relaxation and remains the oracle-like
model. This practical planner chooses from vLLM-aligned prefill chunk actions;
native vLLM still constructs and executes the actual continuous batch.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from math import isfinite

import numpy as np
from scipy.optimize import linprog

from vllm_scheduler_policies.primal_lp.types import (
    LPCapacities,
    LPRequestSnapshot,
)


DEFAULT_PREFILL_ACTION_TOKENS = (64, 128, 256, 512)
# LP-GUIDED-V2: The original exponent 1.0 made admission density inversely
# proportional to the full remaining prompt and severely delayed long prompts.
# A square-root discount keeps useful size awareness without turning the policy
# into strict shortest-prompt-first. Keep this explicit for an exponent=1
# ablation against the historical policy.
DEFAULT_REMAINING_WORK_EXPONENT = 0.5


@dataclass(frozen=True)
class LPGuidedAdmissionPlan:
    """Integer admission plan recovered from one relaxed action LP."""

    selected_prefill_tokens: dict[str, int]
    ranked_request_ids: tuple[str, ...]
    solver_success: bool
    solver_status: int
    solver_message: str
    relaxed_objective_value: float | None
    extracted_objective_value: float
    fractional_action_count: int
    residual_token_budget: int
    residual_sequence_budget: int
    residual_memory_blocks: float

    @classmethod
    def empty(
        cls,
        *,
        solver_success: bool,
        solver_status: int,
        solver_message: str,
        capacities: LPCapacities,
    ) -> "LPGuidedAdmissionPlan":
        return cls(
            selected_prefill_tokens={},
            ranked_request_ids=(),
            solver_success=solver_success,
            solver_status=solver_status,
            solver_message=solver_message,
            relaxed_objective_value=0.0 if solver_success else None,
            extracted_objective_value=0.0,
            fractional_action_count=0,
            residual_token_budget=capacities.token_budget,
            residual_sequence_budget=capacities.sequence_budget,
            residual_memory_blocks=capacities.usable_memory_blocks,
        )


@dataclass(frozen=True)
class _PrefillAction:
    request_id: str
    chunk_tokens: int
    memory_blocks: float
    utility: float


def deadline_urgency(
    request: LPRequestSnapshot,
    *,
    current_time: float,
    overdue_slope: float = 1.0,
) -> float:
    """Return the attachment's piecewise-linear TTFT urgency."""
    if request.ttft_slo_ms is None or request.estimated_batch_ms is None:
        return 0.0

    age_ms = max(0.0, (current_time - request.arrival_time) * 1000.0)
    slack_ms = request.ttft_slo_ms - age_ms
    two_batches_ms = 2.0 * request.estimated_batch_ms
    if slack_ms >= two_batches_ms:
        return 0.0
    if slack_ms > 0.0:
        return 1.0 - slack_ms / two_batches_ms
    return 1.0 + overdue_slope * (-slack_ms / request.estimated_batch_ms)


def request_admission_value(
    request: LPRequestSnapshot,
    *,
    current_time: float,
    aging_coefficient: float = 0.25,
    max_aging: float = 2.0,
) -> float:
    """Combine business value, deadline urgency, and bounded anti-starvation."""
    age_ms = max(0.0, (current_time - request.arrival_time) * 1000.0)
    aging_horizon_ms = request.ttft_slo_ms or 1000.0
    aging = min(age_ms / aging_horizon_ms, max_aging)
    urgency = deadline_urgency(request, current_time=current_time)
    return request.price_weight * (1.0 + urgency) + aging_coefficient * aging


def prefill_progress_credit(
    chunk_tokens: int,
    remaining_prefill_tokens: int,
    *,
    remaining_work_exponent: float = DEFAULT_REMAINING_WORK_EXPONENT,
) -> float:
    """Return concave credit for progress toward first-token service.

    ``remaining_work_exponent=1`` reproduces the historical linear progress
    score. ``0.5`` is the benchmark-motivated compromise used by the practical
    scheduler: short requests remain efficient, while deadline urgency can
    rescue long prompts before their score becomes hundreds of times smaller.
    It is an explicit heuristic ablation, not a coefficient copied from a paper.
    """
    if not 0.0 < remaining_work_exponent <= 1.0:
        raise ValueError("remaining_work_exponent must be in (0, 1]")
    remaining = max(remaining_prefill_tokens, 1)
    progress = min(1.0, max(0.0, chunk_tokens / remaining))
    return progress**remaining_work_exponent


def request_admission_density(
    request: LPRequestSnapshot,
    *,
    current_time: float,
    remaining_work_exponent: float = DEFAULT_REMAINING_WORK_EXPONENT,
) -> float:
    """Return the request-level density used for candidate-window coverage."""
    if not 0.0 < remaining_work_exponent <= 1.0:
        raise ValueError("remaining_work_exponent must be in (0, 1]")
    return request_admission_value(
        request,
        current_time=current_time,
    ) / max(request.remaining_prefill_tokens, 1) ** remaining_work_exponent


def _chunk_options(
    request: LPRequestSnapshot,
    *,
    token_budget: int,
    action_tokens: tuple[int, ...],
) -> tuple[int, ...]:
    maximum = min(
        request.max_prefill_tokens_this_step,
        request.remaining_prefill_tokens,
        token_budget,
    )
    if maximum <= 0:
        return ()
    chunks = {min(chunk, maximum) for chunk in action_tokens if chunk > 0}
    chunks.add(maximum)
    return tuple(sorted(chunk for chunk in chunks if chunk > 0))


def _build_actions(
    requests: list[LPRequestSnapshot],
    capacities: LPCapacities,
    *,
    current_time: float,
    action_tokens: tuple[int, ...],
    remaining_work_exponent: float,
) -> list[_PrefillAction]:
    actions: list[_PrefillAction] = []
    for request in requests:
        if not request.prefill_eligible:
            continue
        request_value = request_admission_value(
            request,
            current_time=current_time,
        )
        for chunk_tokens in _chunk_options(
            request,
            token_budget=capacities.token_budget,
            action_tokens=action_tokens,
        ):
            # LP-GUIDED-V2: Concave progress weakens the historical linear
            # shortest-prompt bias. Deadline urgency and aging can now rescue a
            # long prompt without removing size efficiency from the objective.
            progress = prefill_progress_credit(
                chunk_tokens,
                request.remaining_prefill_tokens,
                remaining_work_exponent=remaining_work_exponent,
            )
            actions.append(
                _PrefillAction(
                    request_id=request.request_id,
                    chunk_tokens=chunk_tokens,
                    memory_blocks=(
                        request.prefill_memory_blocks_per_token * chunk_tokens
                    ),
                    utility=request_value * progress,
                )
            )
    return actions


def solve_guided_admission_lp_timed(
    requests: list[LPRequestSnapshot],
    capacities: LPCapacities,
    *,
    current_time: float,
    action_tokens: tuple[int, ...] = DEFAULT_PREFILL_ACTION_TOKENS,
    remaining_work_exponent: float = DEFAULT_REMAINING_WORK_EXPONENT,
    solver_time_limit_s: float = 0.02,
    tol: float = 1.0e-6,
) -> tuple[LPGuidedAdmissionPlan, dict[str, float]]:
    """Solve the relaxed action LP and greedily recover an integer admission."""
    plan_start = time.perf_counter()
    if (
        not requests
        or capacities.token_budget <= 0
        or capacities.sequence_budget <= 0
        or capacities.usable_memory_blocks <= 0
    ):
        return (
            LPGuidedAdmissionPlan.empty(
                solver_success=True,
                solver_status=0,
                solver_message="no_admission_capacity",
                capacities=capacities,
            ),
            {"lp_guided_plan_wall_time_ms": 0.0},
        )

    build_start = time.perf_counter()
    actions = _build_actions(
        requests,
        capacities,
        current_time=current_time,
        action_tokens=action_tokens,
        remaining_work_exponent=remaining_work_exponent,
    )
    if not actions:
        return (
            LPGuidedAdmissionPlan.empty(
                solver_success=True,
                solver_status=0,
                solver_message="no_prefill_actions",
                capacities=capacities,
            ),
            {"lp_guided_plan_wall_time_ms": 0.0},
        )

    num_actions = len(actions)
    c = -np.array([action.utility for action in actions], dtype=float)
    token_row = [float(action.chunk_tokens) for action in actions]
    sequence_row = [1.0] * num_actions
    memory_row = [action.memory_blocks for action in actions]
    a_ub: list[list[float]] = [token_row, sequence_row, memory_row]
    b_ub = [
        float(capacities.token_budget),
        float(capacities.sequence_budget),
        float(capacities.usable_memory_blocks),
    ]

    for request in requests:
        request_row = [
            1.0 if action.request_id == request.request_id else 0.0
            for action in actions
        ]
        if any(request_row):
            a_ub.append(request_row)
            b_ub.append(1.0)

    build_wall_time_ms = (time.perf_counter() - build_start) * 1000.0
    solve_start = time.perf_counter()
    result = linprog(
        c,
        A_ub=np.asarray(a_ub, dtype=float),
        b_ub=np.asarray(b_ub, dtype=float),
        bounds=[(0.0, 1.0)] * num_actions,
        method="highs",
        options={"time_limit": solver_time_limit_s},
    )
    solve_wall_time_ms = (time.perf_counter() - solve_start) * 1000.0

    timings = {
        "lp_guided_build_wall_time_ms": build_wall_time_ms,
        "lp_guided_highs_solve_wall_time_ms": solve_wall_time_ms,
    }
    if not result.success:
        timings["lp_guided_plan_wall_time_ms"] = (
            time.perf_counter() - plan_start
        ) * 1000.0
        return (
            LPGuidedAdmissionPlan.empty(
                solver_success=False,
                solver_status=int(result.status),
                solver_message=str(result.message),
                capacities=capacities,
            ),
            timings,
        )

    extract_start = time.perf_counter()
    relaxed = np.asarray(result.x, dtype=float)
    fractional_action_count = int(
        sum(tol < value < 1.0 - tol for value in relaxed)
    )
    token_rem = capacities.token_budget
    sequence_rem = capacities.sequence_budget
    memory_rem = capacities.usable_memory_blocks
    selected: dict[str, int] = {}
    selected_utility: dict[str, float] = {}

    def action_order(index: int) -> tuple[float, float, float, str, int]:
        action = actions[index]
        density = action.utility / max(action.chunk_tokens, 1)
        return (
            -relaxed[index],
            -density,
            -action.utility,
            action.request_id,
            -action.chunk_tokens,
        )

    # LP-GUIDED: First honor the relaxed solution, then perform residual fill so
    # rounding never leaves an avoidable idle slot or token tail.
    primary = sorted(
        (index for index, value in enumerate(relaxed) if value > tol),
        key=action_order,
    )
    residual = sorted(range(num_actions), key=action_order)
    for index in primary + residual:
        action = actions[index]
        if action.request_id in selected:
            continue
        if sequence_rem < 1 or token_rem < action.chunk_tokens:
            continue
        if memory_rem + tol < action.memory_blocks:
            continue
        selected[action.request_id] = action.chunk_tokens
        selected_utility[action.request_id] = action.utility
        token_rem -= action.chunk_tokens
        sequence_rem -= 1
        memory_rem -= action.memory_blocks

    ranked_request_ids = tuple(
        sorted(
            selected,
            key=lambda request_id: (
                -(selected_utility[request_id] / selected[request_id]),
                -selected_utility[request_id],
                request_id,
            ),
        )
    )
    extracted_objective = sum(selected_utility.values())
    if not isfinite(extracted_objective):
        raise RuntimeError("non-finite LP-guided extracted objective")

    timings["lp_guided_extract_wall_time_ms"] = (
        time.perf_counter() - extract_start
    ) * 1000.0
    timings["lp_guided_plan_wall_time_ms"] = (
        time.perf_counter() - plan_start
    ) * 1000.0
    return (
        LPGuidedAdmissionPlan(
            selected_prefill_tokens=selected,
            ranked_request_ids=ranked_request_ids,
            solver_success=True,
            solver_status=int(result.status),
            solver_message=str(result.message),
            relaxed_objective_value=float(-result.fun),
            extracted_objective_value=extracted_objective,
            fractional_action_count=fractional_action_count,
            residual_token_budget=token_rem,
            residual_sequence_budget=sequence_rem,
            residual_memory_blocks=memory_rem,
        ),
        timings,
    )
