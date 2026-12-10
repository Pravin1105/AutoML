import json
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, TypedDict

from langgraph.graph import END, StateGraph

from app.agent.provider import (
    AgentAction,
    LLMProvider,
    LLMProviderError,
    build_sanitized_context,
)
from app.agent.tools import (
    EvaluatePipelineInput,
    ToolRegistry,
    ToolValidationError,
    TrainCandidateInput,
    TuneCandidateInput,
    summarize_probe_verdict,
)
from app.core.logging import sanitize_text
from app.ml.capability_registry import default_capability_registry
from app.ml.diagnostics import (
    compute_baseline_improvement,
    diagnose_experiment_state,
    prioritize_data_issues,
)
from app.ml.engine import (
    CPUBudgetExhaustedError,
    RunCancelledError,
    WallClockTimeoutError,
    compute_candidate_fingerprint,
    select_best_pipeline_candidate,
)
from app.ml.metrics import get_metric_direction
from app.ml.pipeline_builder import compute_pipeline_complexity
from app.ml.preprocessing import PreprocessingLimitError
from app.ml.profiler import DatasetValidationError
from app.schemas.agent import ExecutionPlanItem, TransformationHistoryEntry
from app.schemas.ml import CandidateResult, PreprocessingConfig, raw_representation_config
from app.schemas.preprocessing import PreprocessingPipelineSpec
from app.schemas.run import ConsumedBudget, RunBudget

def _pipeline_signature(
    action_type: str,
    model_family: str,
    preprocessing: PreprocessingConfig,
    hyperparameters: Optional[Dict[str, Any]] = None,
    tune_preprocessing: bool = False,
    pipeline_spec: Optional[PreprocessingPipelineSpec] = None,
) -> str:
    return compute_candidate_fingerprint(
        model_family=model_family,
        preprocessing=preprocessing,
        pipeline_spec=pipeline_spec,
        hyperparameters=hyperparameters,
        tune_preprocessing=tune_preprocessing,
        n_trials=2 if action_type == "tune_candidate" else 1,
    )


def _existing_signatures(candidates: List[Dict[str, Any]]) -> set:
    sigs = set()
    for c in candidates:
        if c.get("pipeline_fingerprint"):
            sigs.add(str(c["pipeline_fingerprint"]))
        prep = PreprocessingConfig.model_validate(c["preprocessing"])
        spec_obj = PreprocessingPipelineSpec.model_validate(c["pipeline_spec"]) if c.get("pipeline_spec") else None
        cid = str(c.get("candidate_id", ""))
        is_joint = cid.endswith("_joint_tuned")
        is_tune = is_joint or int(c.get("n_trials", 1)) > 1 or cid.endswith("_tuned")
        sigs.add(
            compute_candidate_fingerprint(
                model_family=str(c["model_family"]),
                preprocessing=prep,
                pipeline_spec=spec_obj,
                hyperparameters={} if is_tune else (c.get("hyperparameters") or {}),
                tune_preprocessing=is_joint,
                n_trials=2 if is_tune else 1,
            )
        )
    return sigs
MAX_CONSECUTIVE_FAILURES = 3
TERMINAL_GRAPH_STATUSES = {"cancelled", "budget_exhausted", "failed", "completed"}


class AgentGraphState(TypedDict, total=False):
    run_id: str
    objective: str
    modality: str
    modality_config: Optional[Dict[str, Any]]
    task_type: str
    primary_metric: str
    metric_direction: str
    num_rows: int
    num_features: int
    numeric_feature_count: int
    categorical_feature_count: int
    missingness_summary: Optional[Dict[str, Any]]
    cardinality_summary: Optional[Dict[str, Any]]
    class_balance: Optional[Dict[str, Any]]
    signal_diagnostics: Optional[Dict[str, Any]]
    diagnosis_payload: Optional[Dict[str, Any]]
    model_diagnostics: Optional[Dict[str, Any]]
    prioritized_issues: List[Dict[str, Any]]
    available_capabilities: List[Dict[str, Any]]
    current_hypothesis: Optional[Dict[str, Any]]
    execution_plan: List[Dict[str, Any]]
    transformation_history: List[Dict[str, Any]]
    accepted_operations: List[Dict[str, Any]]
    rejected_operations: List[Dict[str, Any]]
    resolved_issues: List[str]
    unresolved_issues: List[str]
    termination_category: Optional[str]
    last_corrective_action: Optional[str]

    enable_pilot: bool
    min_baseline_improvement: float
    max_corrective_retries: int
    max_unproductive_steps: int
    baseline_gate_passed: bool
    corrective_retries_used: int
    unproductive_steps: int
    outcome: str

    plan: List[str]
    candidate_results: List[Dict[str, Any]]
    best_candidate: Optional[Dict[str, Any]]
    raw_baseline_candidate: Optional[Dict[str, Any]]

    budget: Dict[str, Any]
    consumed_budget: Dict[str, Any]
    remaining_budget: Dict[str, Any]
    llm_usage: Dict[str, Any]

    next_action: Optional[Dict[str, Any]]
    last_error: Optional[str]
    consecutive_failures: int
    api_failure_counts: Dict[str, int]
    status: str
    stop_reason: Optional[str]
    errors: List[str]
    start_time: float
    deadline: float
    start_cpu_time: float
    cpu_deadline: float


EventCallback = Callable[[str, str, str, Dict[str, Any]], None]
CancelCheck = Callable[[], bool]
PersistStateCallback = Callable[[Dict[str, Any]], None]


def build_automl_graph(
    provider: LLMProvider,
    tools: ToolRegistry,
    emit_event: EventCallback,
    is_cancelled: CancelCheck,
    persist_state: Optional[PersistStateCallback] = None,
):
    """Compile the LangGraph agent with mandatory baseline, strict budgets, retries, and state sync."""

    def _elapsed(state: AgentGraphState) -> float:
        return round(time.monotonic() - state["start_time"], 3)

    def _cpu_elapsed(state: AgentGraphState) -> float:
        start_cpu = state.get("start_cpu_time")
        if start_cpu is None:
            return 0.0
        return round(max(0.0, time.process_time() - float(start_cpu)), 3)

    def _effective_cpu_budget(state: AgentGraphState) -> float:
        budget = state["budget"]
        return float(budget.get("max_cpu_seconds") or budget["max_wall_clock_seconds"])

    def _finalization_reserve(state: AgentGraphState) -> Tuple[float, float]:
        budget = state["budget"]
        max_wall = float(budget["max_wall_clock_seconds"])
        max_cpu = _effective_cpu_budget(state)
        best = state.get("best_candidate")
        if not best:
            return round(min(2.0, 0.1 * max_wall), 3), round(min(2.0, 0.1 * max_cpu), 3)
        fits = max(int(best.get("estimator_fits", 1)), 1)
        single_wall = float(best.get("fit_time_seconds", 0.2)) / fits
        single_cpu = float(best.get("cpu_time_seconds", single_wall)) / fits
        res_wall = min(max(2.0, 4.0 * single_wall + 2.0), 0.15 * max_wall, 45.0)
        res_cpu = min(max(2.0, 4.0 * single_cpu + 2.0), 0.15 * max_cpu, 45.0)
        return round(res_wall, 3), round(res_cpu, 3)

    def _compute_remaining(state: AgentGraphState, consumed: Dict[str, Any]) -> Dict[str, Any]:
        budget = state["budget"]
        max_wall = float(budget["max_wall_clock_seconds"])
        max_cpu = _effective_cpu_budget(state)
        wall_rem = max(0.0, round(max_wall - _elapsed(state), 2))
        cpu_rem = max(0.0, round(max_cpu - _cpu_elapsed(state), 2))
        res_wall, res_cpu = _finalization_reserve(state)
        return {
            "candidates_remaining": max(0, budget["max_candidates"] - consumed["candidates_run"]),
            "tuning_trials_remaining": max(0, budget["max_tuning_trials"] - consumed["tuning_trials_used"]),
            "llm_calls_remaining": max(0, budget["max_llm_calls"] - consumed["llm_calls_used"]),
            "wall_clock_remaining_seconds": wall_rem,
            "cpu_seconds_remaining": cpu_rem,
            "wall_clock_for_search_seconds": max(0.0, round(wall_rem - res_wall, 2)),
            "cpu_seconds_for_search": max(0.0, round(cpu_rem - res_cpu, 2)),
            "finalization_reserve_wall_seconds": res_wall,
            "finalization_reserve_cpu_seconds": res_cpu,
        }

    def _sync(state: AgentGraphState, updates: Dict[str, Any]) -> None:
        if persist_state is None:
            return
        merged = {**state, **updates}
        persist_state(merged)

    def _build_history_entry(
        cand: Dict[str, Any],
        *,
        dummy_baseline: Optional[Dict[str, Any]],
        raw_baseline: Optional[Dict[str, Any]],
        prev_best: Optional[Dict[str, Any]],
        primary_metric: str,
        acc_status: str,
        acc_reason: str,
    ) -> Dict[str, Any]:
        score = float(cand.get("primary_val_score", 0.0))
        imp_base = (
            round(compute_baseline_improvement(score, float(dummy_baseline["primary_val_score"]), primary_metric), 6)  # type: ignore[arg-type]
            if dummy_baseline is not None
            else None
        )
        imp_raw = (
            round(compute_baseline_improvement(score, float(raw_baseline["primary_val_score"]), primary_metric), 6)  # type: ignore[arg-type]
            if raw_baseline is not None
            else None
        )
        imp_best = (
            round(compute_baseline_improvement(score, float(prev_best["primary_val_score"]), primary_metric), 6)  # type: ignore[arg-type]
            if prev_best is not None
            else None
        )
        steps_list = [
            str(s.get("operation"))
            for s in ((cand.get("pipeline_spec") or {}).get("steps") or [])
        ]
        if not steps_list:
            from app.agent.tools import compute_preprocessing_diff

            diff = compute_preprocessing_diff(cand.get("preprocessing") or {})
            steps_list = [f"{k}={v}" for k, v in diff.items()] or ["minimal_default"]
        tr_score = (cand.get("train_metrics") or {}).get(primary_metric)
        cand["improvement_over_baseline"] = imp_base
        cand["improvement_over_raw_baseline"] = imp_raw
        cand["improvement_over_best"] = imp_best
        cand["acceptance_status"] = acc_status
        cand["acceptance_reason"] = acc_reason
        return TransformationHistoryEntry(
            experiment_id=f"exp_{cand.get('candidate_id')}",
            candidate_id=str(cand.get("candidate_id")),
            pipeline_fingerprint=str(cand.get("pipeline_fingerprint") or cand.get("candidate_id")),
            reference_estimator=str(cand.get("reference_estimator") or cand.get("model_family")),
            operations=steps_list,
            hypothesis=cand.get("hypothesis"),
            before_after_stats=cand.get("preprocessing_validation") or {},
            train_score=round(float(tr_score), 6) if tr_score is not None else None,
            val_score=round(score, 6),
            cv_mean_score=round(float(cand.get("cv_mean_score", 0.0)), 6),
            cv_std_score=round(float(cand.get("cv_std_score", 0.0)), 6),
            improvement_over_baseline=imp_base,
            improvement_over_raw_baseline=imp_raw,
            improvement_over_best=imp_best,
            cpu_time_seconds=float(cand.get("cpu_time_seconds", 0.0)),
            fit_time_seconds=float(cand.get("fit_time_seconds", 0.0)),
            memory_peak_bytes=int(cand.get("memory_peak_bytes", 0) or 0),
            transformation_complexity=int(cand.get("transformation_complexity", 0) or 0),
            acceptance_status=acc_status,  # type: ignore[arg-type]
            acceptance_reason=acc_reason,
        ).model_dump()

    def _check_limits(state: AgentGraphState) -> Optional[str]:
        if is_cancelled():
            return "cancelled"
        budget = state["budget"]
        consumed = state["consumed_budget"]
        if _elapsed(state) >= budget["max_wall_clock_seconds"]:
            return "wall_clock_exhausted"
        if _cpu_elapsed(state) >= _effective_cpu_budget(state):
            return "cpu_budget_exhausted"
        if state.get("best_candidate") is not None:
            rem = _compute_remaining(state, consumed)
            if rem["cpu_seconds_for_search"] <= 0.05 or rem["wall_clock_for_search_seconds"] <= 0.05:
                return "finalization_reserve_reached"
        if consumed["llm_calls_used"] >= budget["max_llm_calls"]:
            return "llm_budget_exhausted"
        return None

    def baseline_node(state: AgentGraphState) -> Dict[str, Any]:
        """Deterministically train the mandatory naive baseline independently of the LLM."""
        if is_cancelled():
            upd = {"status": "cancelled", "stop_reason": "Cancellation requested by user."}
            _sync(state, upd)
            return upd

        existing_cands = list(state.get("candidate_results") or [])
        if existing_cands:
            consumed_now = dict(state["consumed_budget"])
            consumed_now["elapsed_seconds"] = _elapsed(state)
            consumed_now["cpu_seconds"] = _cpu_elapsed(state)
            prioritized_now = list(state.get("prioritized_issues") or []) or prioritize_data_issues(
                signal_diagnostics=state.get("signal_diagnostics"),
                diagnosis_payload=state.get("diagnosis_payload"),
                modality=state.get("modality", "tabular"),
            )
            emit_event(
                "status_changed",
                "planning",
                f"Resuming agent from preserved checkpoint ({len(existing_cands)} candidate(s), {len(state.get('transformation_history') or [])} preprocessing step(s)).",
                {"resumed_candidates": len(existing_cands)},
            )
            upd = {
                "prioritized_issues": prioritized_now,
                "consumed_budget": consumed_now,
                "remaining_budget": _compute_remaining(state, consumed_now),
            }
            _sync(state, upd)
            return upd

        budget = state["budget"]
        consumed = dict(state["consumed_budget"])
        if _elapsed(state) >= budget["max_wall_clock_seconds"]:
            upd = {"status": "budget_exhausted", "stop_reason": "Wall-clock time budget exhausted."}
            _sync(state, upd)
            return upd
        if consumed["candidates_run"] >= budget["max_candidates"] or consumed["tuning_trials_used"] >= budget["max_tuning_trials"]:
            upd = {"status": "budget_exhausted", "stop_reason": "Candidate or trial budget exhausted before baseline."}
            _sync(state, upd)
            return upd

        emit_event(
            "tool_started",
            "baseline",
            "Training mandatory naive baseline (dummy_baseline) with CV.",
            {"tool": "train_candidate", "model_family": "dummy_baseline"},
        )
        try:
            res = tools.run_train_candidate(
                candidate_index=0,
                payload=TrainCandidateInput(model_family="dummy_baseline"),
            )
        except RunCancelledError:
            upd = {"status": "cancelled", "stop_reason": "Cancellation requested by user."}
            _sync(state, upd)
            return upd
        except WallClockTimeoutError:
            consumed["cpu_seconds"] = _cpu_elapsed(state)
            consumed["elapsed_seconds"] = _elapsed(state)
            upd = {"consumed_budget": consumed, "status": "budget_exhausted", "stop_reason": "Wall-clock time budget exhausted."}
            _sync(state, upd)
            return upd
        except CPUBudgetExhaustedError:
            consumed["cpu_seconds"] = _cpu_elapsed(state)
            consumed["elapsed_seconds"] = _elapsed(state)
            upd = {"consumed_budget": consumed, "status": "budget_exhausted", "stop_reason": "CPU time budget exhausted."}
            _sync(state, upd)
            return upd
        except (ToolValidationError, DatasetValidationError, PreprocessingLimitError, ValueError) as exc:
            err = sanitize_text(str(exc), max_length=300)
            consumed["candidates_run"] += 1
            consumed["tuning_trials_used"] += 1
            consumed["estimator_fits"] = tools.fit_counter.get("attempted_fits", 0)
            consumed["elapsed_seconds"] = _elapsed(state)
            consumed["cpu_seconds"] = _cpu_elapsed(state)
            emit_event("tool_failed", "baseline", f"Baseline failed: {err}", {"error": err})
            upd = {
                "consumed_budget": consumed,
                "remaining_budget": _compute_remaining(state, consumed),
                "errors": list(state.get("errors", [])) + [err],
                "status": "failed",
                "stop_reason": f"Mandatory baseline failed: {err}",
            }
            _sync(state, upd)
            return upd

        consumed["candidates_run"] += 1
        consumed["tuning_trials_used"] += 1
        consumed["estimator_fits"] = tools.fit_counter.get("attempted_fits", 0)
        consumed["elapsed_seconds"] = _elapsed(state)
        consumed["cpu_seconds"] = _cpu_elapsed(state)
        cand_dict = res.model_dump()
        remaining = _compute_remaining(state, consumed)

        emit_event(
            "tool_completed",
            "baseline",
            f"Baseline dummy_baseline complete: val {state['primary_metric']}={res.primary_val_score:.4f}.",
            {
                "candidate_id": res.candidate_id,
                "primary_val_score": res.primary_val_score,
                "cv_mean_score": res.cv_mean_score,
            },
        )
        candidates_list = [cand_dict]
        best_cand_dict = cand_dict
        raw_baseline_dict: Optional[Dict[str, Any]] = None
        enable_pilot = bool(state.get("enable_pilot", False))

        prioritized = list(state.get("prioritized_issues") or [])
        if not prioritized:
            prioritized = prioritize_data_issues(
                signal_diagnostics=state.get("signal_diagnostics"),
                diagnosis_payload=state.get("diagnosis_payload"),
                modality=state.get("modality", "tabular"),
            )
            emit_event(
                "issue_prioritized",
                "diagnosis",
                f"Prioritized {len(prioritized)} training data issue(s) for preprocessing planning.",
                {"prioritized_issues": prioritized[:8]},
            )
        unresolved = [str(it["issue"]) for it in prioritized]
        exec_plan = list(state.get("execution_plan") or [])
        if not exec_plan:
            est_ref = "logistic_regression" if state["task_type"] == "classification" else "ridge"
            exec_plan = [
                ExecutionPlanItem(
                    step_id=f"plan_{idx}",
                    issue=str(it["issue"]),
                    operation=(it.get("candidate_operations") or ["minimal_baseline"])[0],
                    reference_estimator=est_ref,
                    rationale=str(it.get("evidence", ""))[:180],
                    status="planned",
                ).model_dump()
                for idx, it in enumerate(prioritized[:6])
            ]
        trans_history: List[Dict[str, Any]] = [
            _build_history_entry(
                cand_dict,
                dummy_baseline=cand_dict,
                raw_baseline=None,
                prev_best=None,
                primary_metric=state["primary_metric"],
                acc_status="baseline",
                acc_reason="Mandatory naive baseline anchor.",
            )
        ]

        if enable_pilot:
            linear_family = "logistic_regression" if state["task_type"] == "classification" else "ridge"
            pilot_families = [linear_family, "decision_tree"]
            for pilot_family in pilot_families:
                if is_cancelled():
                    upd = {
                        "candidate_results": candidates_list,
                        "best_candidate": best_cand_dict,
                        "consumed_budget": consumed,
                        "remaining_budget": _compute_remaining(state, consumed),
                        "status": "cancelled",
                        "stop_reason": "Cancellation requested by user.",
                    }
                    _sync(state, upd)
                    return upd
                if _elapsed(state) >= budget["max_wall_clock_seconds"]:
                    upd = {
                        "candidate_results": candidates_list,
                        "best_candidate": best_cand_dict,
                        "consumed_budget": consumed,
                        "remaining_budget": _compute_remaining(state, consumed),
                        "status": "budget_exhausted",
                        "stop_reason": "Wall-clock time budget exhausted.",
                    }
                    _sync(state, upd)
                    return upd
                if (
                    consumed["candidates_run"] >= budget["max_candidates"]
                    or consumed["tuning_trials_used"] >= budget["max_tuning_trials"]
                ):
                    break

                pilot_prep = (
                    raw_representation_config()
                    if pilot_family == "decision_tree"
                    else PreprocessingConfig()
                )
                emit_event(
                    "tool_started",
                    "pilot",
                    f"Training lightweight pilot model ({pilot_family}) with {'raw unmodified features' if pilot_family == 'decision_tree' else 'default minimal features'}.",
                    {"tool": "train_candidate", "model_family": pilot_family, "pilot": True, "raw_baseline": pilot_family == "decision_tree"},
                )
                try:
                    pilot_res = tools.run_train_candidate(
                        candidate_index=len(candidates_list),
                        payload=TrainCandidateInput(model_family=pilot_family, preprocessing=pilot_prep),  # type: ignore[arg-type]
                    )
                    pilot_dict = pilot_res.model_dump()
                    candidates_list.append(pilot_dict)
                    if pilot_family == "decision_tree":
                        raw_baseline_dict = pilot_dict
                    consumed["candidates_run"] += 1
                    consumed["tuning_trials_used"] += 1
                    consumed["estimator_fits"] = tools.fit_counter.get("attempted_fits", 0)
                    consumed["elapsed_seconds"] = _elapsed(state)
                    consumed["cpu_seconds"] = _cpu_elapsed(state)
                    emit_event(
                        "tool_completed",
                        "pilot",
                        f"Pilot {pilot_family} complete: val {state['primary_metric']}={pilot_res.primary_val_score:.4f}.",
                        {
                            "candidate_id": pilot_res.candidate_id,
                            "primary_val_score": pilot_res.primary_val_score,
                            "cv_mean_score": pilot_res.cv_mean_score,
                        },
                    )
                except RunCancelledError:
                    upd = {
                        "candidate_results": candidates_list,
                        "best_candidate": best_cand_dict,
                        "consumed_budget": consumed,
                        "remaining_budget": _compute_remaining(state, consumed),
                        "status": "cancelled",
                        "stop_reason": "Cancellation requested by user.",
                    }
                    _sync(state, upd)
                    return upd
                except WallClockTimeoutError:
                    consumed["elapsed_seconds"] = _elapsed(state)
                    consumed["cpu_seconds"] = _cpu_elapsed(state)
                    upd = {
                        "candidate_results": candidates_list,
                        "best_candidate": best_cand_dict,
                        "consumed_budget": consumed,
                        "remaining_budget": _compute_remaining(state, consumed),
                        "status": "budget_exhausted",
                        "stop_reason": "Wall-clock time budget exhausted.",
                    }
                    _sync(state, upd)
                    return upd
                except CPUBudgetExhaustedError:
                    consumed["elapsed_seconds"] = _elapsed(state)
                    consumed["cpu_seconds"] = _cpu_elapsed(state)
                    upd = {
                        "candidate_results": candidates_list,
                        "best_candidate": best_cand_dict,
                        "consumed_budget": consumed,
                        "remaining_budget": _compute_remaining(state, consumed),
                        "status": "budget_exhausted",
                        "stop_reason": "CPU time budget exhausted.",
                    }
                    _sync(state, upd)
                    return upd
                except (ToolValidationError, DatasetValidationError, PreprocessingLimitError, ValueError, RuntimeError) as exc:
                    err = sanitize_text(str(exc), max_length=300)
                    consumed["candidates_run"] += 1
                    consumed["tuning_trials_used"] += 1
                    consumed["estimator_fits"] = tools.fit_counter.get("attempted_fits", 0)
                    consumed["elapsed_seconds"] = _elapsed(state)
                    consumed["cpu_seconds"] = _cpu_elapsed(state)
                    emit_event("tool_failed", "pilot", f"Pilot {pilot_family} failed: {err}", {"error": err})

            for p_item in candidates_list[1:]:
                p_is_raw = raw_baseline_dict is not None and p_item.get("candidate_id") == raw_baseline_dict.get("candidate_id")
                trans_history.append(
                    _build_history_entry(
                        p_item,
                        dummy_baseline=cand_dict,
                        raw_baseline=raw_baseline_dict,
                        prev_best=None,
                        primary_metric=state["primary_metric"],
                        acc_status="baseline",
                        acc_reason="Unmodified raw-feature tree reference." if p_is_raw else "Minimal preprocessing reference probe.",
                    )
                )

            if candidates_list:
                parsed_all = [CandidateResult.model_validate(c) for c in candidates_list]
                best_cand_dict = select_best_pipeline_candidate(
                    parsed_all, primary_metric=state["primary_metric"]  # type: ignore[arg-type]
                ).model_dump()

            min_imp = float(state.get("min_baseline_improvement", 0.005))
            model_diag = diagnose_experiment_state(
                candidates=candidates_list,
                signal_diagnostics=state.get("signal_diagnostics"),
                primary_metric=state["primary_metric"],  # type: ignore[arg-type]
                min_baseline_improvement=min_imp,
                raw_baseline_candidate=raw_baseline_dict,
            )
            gate_passed = bool(model_diag.get("meets_baseline_gate", False))
            remaining = _compute_remaining(state, consumed)

            if not gate_passed and int(state.get("max_corrective_retries", 1)) <= 0:
                reason = "No satisfactory model found: lightweight pilot models did not outperform baseline."
                emit_event("run_completed", "pilot", reason, {"outcome": "no_satisfactory_model", "diagnostics": model_diag})
                upd = {
                    "candidate_results": candidates_list,
                    "best_candidate": best_cand_dict,
                    "raw_baseline_candidate": raw_baseline_dict,
                    "prioritized_issues": prioritized,
                    "unresolved_issues": unresolved,
                    "execution_plan": exec_plan,
                    "transformation_history": trans_history,
                    "consumed_budget": consumed,
                    "remaining_budget": remaining,
                    "baseline_gate_passed": False,
                    "model_diagnostics": model_diag,
                    "outcome": "no_satisfactory_model",
                    "termination_category": "no_meaningful_improvement",
                    "status": "completed",
                    "stop_reason": reason,
                }
                _sync(state, upd)
                return upd

            upd = {
                "candidate_results": candidates_list,
                "best_candidate": best_cand_dict,
                "raw_baseline_candidate": raw_baseline_dict,
                "prioritized_issues": prioritized,
                "unresolved_issues": unresolved,
                "execution_plan": exec_plan,
                "transformation_history": trans_history,
                "consumed_budget": consumed,
                "remaining_budget": remaining,
                "baseline_gate_passed": gate_passed,
                "model_diagnostics": model_diag,
            }
            _sync(state, upd)
            return upd

        upd = {
            "candidate_results": candidates_list,
            "best_candidate": best_cand_dict,
            "prioritized_issues": prioritized,
            "unresolved_issues": unresolved,
            "execution_plan": exec_plan,
            "transformation_history": trans_history,
            "consumed_budget": consumed,
            "remaining_budget": remaining,
        }
        _sync(state, upd)
        return upd

    def plan_node(state: AgentGraphState) -> Dict[str, Any]:
        limit_hit = _check_limits(state)
        if limit_hit == "cancelled":
            upd = {
                "status": "cancelled",
                "termination_category": "cancelled",
                "stop_reason": "Cancellation requested by user.",
            }
            _sync(state, upd)
            return upd
        if limit_hit is not None:
            has_best = state.get("best_candidate") is not None
            upd = {
                "status": "budget_exhausted",
                "termination_category": "budget_exhausted",
                "stop_reason": f"Budget limit reached ({limit_hit}); {'preserved best validated pipeline.' if has_best else 'no valid pipeline completed.'}",
            }
            _sync(state, upd)
            return upd

        consumed = dict(state["consumed_budget"])
        remaining = _compute_remaining(state, consumed)

        gate_status: Optional[Dict[str, Any]] = None
        if state.get("enable_pilot", False):
            gate_status = {
                "baseline_gate_passed": bool(state.get("baseline_gate_passed", False)),
                "min_baseline_improvement": float(state.get("min_baseline_improvement", 0.005)),
                "corrective_retries_used": int(state.get("corrective_retries_used", 0)),
                "max_corrective_retries": int(state.get("max_corrective_retries", 1)),
                "unproductive_steps": int(state.get("unproductive_steps", 0)),
                "max_unproductive_steps": int(state.get("max_unproductive_steps", 2)),
            }

        context = build_sanitized_context(
            task_type=state["task_type"],
            primary_metric=state["primary_metric"],
            metric_direction=state["metric_direction"],
            objective=state["objective"],
            num_rows=state["num_rows"],
            num_features=state["num_features"],
            numeric_feature_count=state["numeric_feature_count"],
            categorical_feature_count=state["categorical_feature_count"],
            candidates=state["candidate_results"],
            remaining_budget=remaining,
            last_error=state.get("last_error"),
            missingness_summary=state.get("missingness_summary"),
            cardinality_summary=state.get("cardinality_summary"),
            class_balance=state.get("class_balance"),
            signal_diagnostics=state.get("signal_diagnostics"),
            model_diagnostics=state.get("model_diagnostics"),
            gate_status=gate_status,
            raw_baseline_candidate=state.get("raw_baseline_candidate"),
            prioritized_issues=state.get("prioritized_issues"),
            available_capabilities=state.get("available_capabilities"),
            accepted_operations=state.get("accepted_operations"),
            rejected_operations=state.get("rejected_operations"),
            resolved_issues=state.get("resolved_issues"),
            unresolved_issues=state.get("unresolved_issues"),
            execution_plan=state.get("execution_plan"),
            modality=state.get("modality", "tabular"),
            best_candidate=state.get("best_candidate"),
        )

        try:
            action, usage = provider.decide_next_action(context)
        except LLMProviderError as exc:
            failures = state.get("consecutive_failures", 0) + 1
            err_msg = sanitize_text(str(exc), max_length=300)
            errors = list(state.get("errors", [])) + [err_msg]
            err_cat = str(getattr(exc, "error_category", "provider_error") or "provider_error")
            retryable = bool(getattr(exc, "retryable", False))
            api_fp = str(getattr(exc, "error_fingerprint", None) or f"{err_cat}:{err_msg[:80]}")
            api_counts = dict(state.get("api_failure_counts") or {})
            api_counts[api_fp] = int(api_counts.get(api_fp, 0)) + 1

            # Failed provider connectivity/API calls must NOT consume LLM/candidate/trial execution budget
            consumed["elapsed_seconds"] = _elapsed(state)
            consumed["cpu_seconds"] = _cpu_elapsed(state)
            remaining = _compute_remaining(state, consumed)
            circuit_broken = (not retryable) or (api_counts[api_fp] >= 2) or (failures >= MAX_CONSECUTIVE_FAILURES)
            emit_event(
                "tool_failed",
                "planning",
                f"LLM planning call failed ({err_cat}, attempt {api_counts[api_fp]}): {err_msg}",
                {
                    "error": err_msg,
                    "error_category": err_cat,
                    "retryable": retryable,
                    "circuit_breaker_triggered": circuit_broken,
                    "budget_consumed_on_error": False,
                },
            )
            if circuit_broken:
                stop_msg = (
                    f"Non-retryable LLM provider error ({err_cat}); stopping before wasting execution budget."
                    if not retryable
                    else f"Repeated identical LLM API failure ({err_cat}); circuit breaker stopped retries cleanly."
                )
                upd = {
                    "consumed_budget": consumed,
                    "remaining_budget": remaining,
                    "consecutive_failures": failures,
                    "api_failure_counts": api_counts,
                    "errors": errors,
                    "last_error": err_msg,
                    "termination_category": err_cat if not retryable else "llm_connectivity_failure",
                    "status": "failed",
                    "stop_reason": stop_msg,
                }
                _sync(state, upd)
                return upd
            upd = {
                "consumed_budget": consumed,
                "remaining_budget": remaining,
                "consecutive_failures": failures,
                "api_failure_counts": api_counts,
                "errors": errors,
                "last_error": err_msg,
                "next_action": None,
            }
            _sync(state, upd)
            return upd

        if is_cancelled():
            upd = {"status": "cancelled", "stop_reason": "Cancellation requested by user."}
            _sync(state, upd)
            return upd

        consumed["llm_calls_used"] += 1
        consumed["elapsed_seconds"] = _elapsed(state)
        consumed["cpu_seconds"] = _cpu_elapsed(state)
        remaining = _compute_remaining(state, consumed)
        llm_usage = dict(state["llm_usage"])
        llm_usage["calls"] = llm_usage.get("calls", 0) + 1
        llm_usage["input_tokens"] = llm_usage.get("input_tokens", 0) + usage.get("input_tokens", 0)
        llm_usage["output_tokens"] = llm_usage.get("output_tokens", 0) + usage.get("output_tokens", 0)

        plan = action.plan_steps if action.plan_steps else state.get("plan", [])
        rationale_clean = sanitize_text(action.rationale, max_length=300)
        hyp_dump = action.hypothesis.model_dump() if action.hypothesis is not None else None
        if hyp_dump is not None:
            emit_event(
                "hypothesis_proposed",
                "planning",
                f"Hypothesis for '{hyp_dump['identified_problem']}': {hyp_dump['proposed_operation']} ({hyp_dump['expected_improvement']})",
                {"hypothesis": hyp_dump, "action": action.action},
            )
        emit_event(
            "plan_updated",
            "planning",
            rationale_clean or f"Agent selected action '{action.action}'.",
            {"action": action.action, "model_family": action.reference_estimator or action.model_family, "plan": plan},
        )

        upd = {
            "plan": plan,
            "current_hypothesis": hyp_dump,
            "last_corrective_action": sanitize_text(action.corrective_action, max_length=300)
            if action.corrective_action
            else state.get("last_corrective_action"),
            "consumed_budget": consumed,
            "remaining_budget": remaining,
            "llm_usage": llm_usage,
            "next_action": action.model_dump(),
            "last_error": None,
        }
        _sync(state, upd)
        return upd

    def execute_tool_node(state: AgentGraphState) -> Dict[str, Any]:
        if is_cancelled():
            upd = {"status": "cancelled", "stop_reason": "Cancellation requested by user."}
            _sync(state, upd)
            return upd

        raw_action = state.get("next_action")
        if raw_action is None:
            return {}

        action = AgentAction.model_validate(raw_action)
        budget = state["budget"]
        consumed = dict(state["consumed_budget"])
        candidates = list(state["candidate_results"])
        errors = list(state.get("errors", []))
        failures = state.get("consecutive_failures", 0)

        if _elapsed(state) >= budget["max_wall_clock_seconds"]:
            upd = {"status": "budget_exhausted", "stop_reason": "Wall-clock time budget exhausted."}
            _sync(state, upd)
            return upd

        if action.action == "stop":
            if not candidates or state.get("best_candidate") is None:
                err_msg = "Cannot stop without at least one valid evaluated candidate."
                failures += 1
                errors.append(err_msg)
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    upd = {
                        "status": "failed",
                        "consecutive_failures": failures,
                        "errors": errors,
                        "stop_reason": err_msg,
                    }
                    _sync(state, upd)
                    return upd
                upd = {"consecutive_failures": failures, "errors": errors, "last_error": err_msg}
                _sync(state, upd)
                return upd

            enable_pilot = bool(state.get("enable_pilot", False))
            gate_passed = bool(state.get("baseline_gate_passed", True))
            if action.no_satisfactory_model or (enable_pilot and not gate_passed):
                raw_reason = action.stop_reason or "Candidates did not meaningfully outperform baseline."
                stop_reason = (
                    raw_reason
                    if raw_reason.lower().startswith("no satisfactory model found")
                    else f"No satisfactory model found: {raw_reason}"
                )
                term_cat = action.termination_category or (
                    "weak_signal"
                    if (state.get("signal_diagnostics") or {}).get("signal_strength") == "weak"
                    else "no_meaningful_improvement"
                )
                upd = {
                    "status": "completed",
                    "outcome": "no_satisfactory_model",
                    "termination_category": term_cat,
                    "stop_reason": sanitize_text(stop_reason, 255),
                }
                _sync(state, upd)
                return upd

            upd = {
                "status": "completed",
                "outcome": "model_selected",
                "termination_category": action.termination_category or "objective_achieved",
                "stop_reason": sanitize_text(action.stop_reason or "Agent completed preprocessing optimization plan.", 255),
            }
            _sync(state, upd)
            return upd

        if action.action == "rollback_best":
            prev_best = state.get("best_candidate")
            reason = action.stop_reason or action.rationale or "Rolled back focus to preserved best pipeline."
            emit_event(
                "rollback_triggered",
                "rollback",
                sanitize_text(reason, 255),
                {"best_candidate_id": prev_best.get("candidate_id") if prev_best else None},
            )
            upd = {
                "current_hypothesis": None,
                "last_error": None,
                "consecutive_failures": 0,
            }
            _sync(state, upd)
            return upd

        attempted_ml_op = False
        attempted_trials = 0

        try:
            if action.action == "evaluate_pipeline":
                if consumed["candidates_run"] >= budget["max_candidates"]:
                    upd = {
                        "status": "budget_exhausted",
                        "termination_category": "budget_exhausted",
                        "stop_reason": "Maximum candidate count reached.",
                    }
                    _sync(state, upd)
                    return upd
                if consumed["tuning_trials_used"] >= budget["max_tuning_trials"]:
                    upd = {
                        "status": "budget_exhausted",
                        "termination_category": "budget_exhausted",
                        "stop_reason": "Tuning trial budget exhausted.",
                    }
                    _sync(state, upd)
                    return upd
                if action.pipeline_spec is None:
                    raise ToolValidationError("Action 'evaluate_pipeline' requires 'pipeline_spec'.")
                if action.hypothesis is None:
                    raise ToolValidationError(
                        "Action 'evaluate_pipeline' requires a structured 'hypothesis' linking diagnosed issues to expected gains."
                    )
                ref_est: Any = (
                    action.reference_estimator
                    or action.model_family
                    or ("logistic_regression" if state["task_type"] == "classification" else "ridge")
                )
                if state.get("enable_pilot", False) and not state.get("baseline_gate_passed", True):
                    if ref_est in ("random_forest", "xgboost", "svm", "knn"):
                        raise ToolValidationError(
                            f"Baseline improvement gate not met: model '{ref_est}' is blocked until a lightweight reference beats dummy_baseline."
                        )

                payload_ep = EvaluatePipelineInput(
                    pipeline_spec=action.pipeline_spec,
                    reference_estimator=ref_est,
                    hyperparameters=action.hyperparameters or {},
                    hypothesis=action.hypothesis,
                )
                eff_spec = payload_ep.pipeline_spec.model_copy(
                    update={"task_type": state["task_type"], "random_seed": payload_ep.pipeline_spec.random_seed or tools.random_seed}
                )
                res_est = tools.validate_pipeline_spec(
                    eff_spec,
                    ref_est,
                    prior_candidates=candidates,
                    rejected_operations=state.get("rejected_operations"),
                )
                fp = _pipeline_signature(
                    "evaluate_pipeline",
                    ref_est,
                    PreprocessingConfig(),
                    hyperparameters=payload_ep.hyperparameters,
                    pipeline_spec=eff_spec,
                )
                if fp in _existing_signatures(candidates):
                    raise ToolValidationError(
                        f"Duplicate pipeline evaluation: '{ref_est}' with this exact preprocessing pipeline was already evaluated."
                    )

                rem_now = _compute_remaining(state, consumed)
                est_wall, est_cpu = tools.estimate_pipeline_cost(eff_spec, ref_est, prior_candidates=candidates)
                if candidates and (
                    est_wall > rem_now["wall_clock_for_search_seconds"]
                    or est_cpu > rem_now["cpu_seconds_for_search"]
                ):
                    reason = (
                        f"Budget reserved for finalization: estimated pipeline cost ({est_cpu:.2f}s CPU / {est_wall:.2f}s wall) "
                        f"exceeds remaining search budget ({rem_now['cpu_seconds_for_search']:.1f}s CPU)."
                    )
                    emit_event("budget_exhausted", "budget", reason, {"estimated_cpu": est_cpu, "estimated_wall": est_wall})
                    upd = {
                        "candidate_results": candidates,
                        "consumed_budget": consumed,
                        "remaining_budget": rem_now,
                        "status": "budget_exhausted",
                        "termination_category": "budget_exhausted",
                        "stop_reason": reason,
                    }
                    _sync(state, upd)
                    return upd

                emit_event(
                    "tool_started",
                    "training",
                    f"Evaluating preprocessing pipeline ({len(eff_spec.steps)} step(s)) with {ref_est} (est {est_cpu:.2f}s CPU).",
                    {
                        "tool": "evaluate_pipeline",
                        "reference_estimator": ref_est,
                        "operations": [s.operation for s in eff_spec.steps],
                        "resource_estimate": res_est,
                        "estimated_cpu_seconds": est_cpu,
                    },
                )
                attempted_ml_op = True
                attempted_trials = 1
                res_wall, res_cpu = _finalization_reserve(state)
                max_cpu = _effective_cpu_budget(state)
                orig_wall_dl, orig_cpu_dl = tools.deadline, tools.cpu_deadline
                search_wall_dl = state["start_time"] + float(budget["max_wall_clock_seconds"]) - (res_wall if candidates else 0.0)
                search_cpu_dl = float(state.get("start_cpu_time", time.process_time())) + max_cpu - (res_cpu if candidates else 0.0)
                tools.deadline = min(orig_wall_dl, search_wall_dl) if orig_wall_dl is not None else search_wall_dl
                tools.cpu_deadline = min(orig_cpu_dl, search_cpu_dl) if orig_cpu_dl is not None else search_cpu_dl
                try:
                    res = tools.run_evaluate_pipeline(
                        candidate_index=len(candidates),
                        payload=payload_ep,
                        prior_candidates=candidates,
                        rejected_operations=state.get("rejected_operations"),
                    )
                finally:
                    tools.deadline = orig_wall_dl
                    tools.cpu_deadline = orig_cpu_dl
                cand_dict = res.model_dump()
                candidates.append(cand_dict)
                consumed["candidates_run"] += 1
                consumed["tuning_trials_used"] += 1
                verdict_info = summarize_probe_verdict(
                    cand_dict,
                    raw_baseline=state.get("raw_baseline_candidate"),
                    dummy_baseline=next((c for c in candidates if c.get("is_baseline")), None),
                    primary_metric=state["primary_metric"],  # type: ignore[arg-type]
                )
                emit_event(
                    "tool_completed",
                    "training",
                    f"Evaluated {res.candidate_id}: val {state['primary_metric']}={res.primary_val_score:.4f} ({res.cpu_time_seconds:.2f}s CPU).",
                    {
                        "candidate_id": res.candidate_id,
                        "primary_val_score": res.primary_val_score,
                        "cv_mean_score": res.cv_mean_score,
                        "preprocessing_validation": res.preprocessing_validation,
                        **verdict_info,
                    },
                )

            elif action.action == "train_candidate":
                if consumed["candidates_run"] >= budget["max_candidates"]:
                    upd = {"status": "budget_exhausted", "stop_reason": "Maximum candidate count reached."}
                    _sync(state, upd)
                    return upd
                if consumed["tuning_trials_used"] >= budget["max_tuning_trials"]:
                    upd = {"status": "budget_exhausted", "stop_reason": "Tuning trial budget exhausted."}
                    _sync(state, upd)
                    return upd
                if action.model_family is None and action.reference_estimator is None:
                    raise ToolValidationError("model_family is required for train_candidate.")
                resolved_fam: Any = action.model_family or action.reference_estimator
                if state.get("enable_pilot", False) and not state.get("baseline_gate_passed", True):
                    if resolved_fam in ("random_forest", "xgboost", "svm", "knn"):
                        raise ToolValidationError(
                            f"Baseline improvement gate not met: model '{resolved_fam}' is blocked "
                            "until a lightweight model meaningfully outperforms dummy_baseline."
                        )

                payload = TrainCandidateInput(
                    model_family=resolved_fam,
                    preprocessing=action.preprocessing or PreprocessingConfig(),
                    hyperparameters=action.hyperparameters or {},
                    pipeline_spec=(
                        action.pipeline_spec
                        if (action.pipeline_spec is not None and len(action.pipeline_spec.steps) > 0)
                        else None
                    ),
                    hypothesis=action.hypothesis,
                )
                tools.validate_model_family(payload.model_family)
                if state.get("enable_pilot", False):
                    if payload.pipeline_spec is not None:
                        tools.validate_pipeline_spec(
                            payload.pipeline_spec.model_copy(update={"task_type": state["task_type"]}),
                            payload.model_family,
                            prior_candidates=candidates,
                            rejected_operations=state.get("rejected_operations"),
                        )
                    else:
                        tools.validate_expensive_transforms(
                            payload.model_family,
                            payload.preprocessing,
                            require_justification=True,
                            prior_candidates=candidates,
                        )
                if (
                    state.get("enable_pilot", False)
                    and _pipeline_signature(
                        "train_candidate",
                        payload.model_family,
                        payload.preprocessing,
                        hyperparameters=payload.hyperparameters,
                        pipeline_spec=payload.pipeline_spec,
                    )
                    in _existing_signatures(candidates)
                ):
                    raise ToolValidationError(
                        f"Duplicate pipeline evaluation: '{payload.model_family}' with this exact preprocessing was already evaluated."
                    )

                rem_now = _compute_remaining(state, consumed)
                est_wall, est_cpu = tools.estimate_trial_cost(
                    payload.model_family,
                    payload.preprocessing,
                    prior_candidates=candidates,
                )
                if candidates and (
                    est_wall > rem_now["wall_clock_for_search_seconds"]
                    or est_cpu > rem_now["cpu_seconds_for_search"]
                ):
                    reason = (
                        f"Budget reserved for finalization: estimated cost for '{payload.model_family}' "
                        f"({est_cpu:.2f}s CPU / {est_wall:.2f}s wall) exceeds remaining search budget "
                        f"({rem_now['cpu_seconds_for_search']:.1f}s CPU / {rem_now['wall_clock_for_search_seconds']:.1f}s wall)."
                    )
                    emit_event("budget_exhausted", "budget", reason, {"estimated_cpu": est_cpu, "estimated_wall": est_wall})
                    upd = {
                        "candidate_results": candidates,
                        "consumed_budget": consumed,
                        "remaining_budget": rem_now,
                        "status": "budget_exhausted",
                        "stop_reason": reason,
                    }
                    _sync(state, upd)
                    return upd

                emit_event(
                    "tool_started",
                    "training",
                    f"Training {payload.model_family} with CV (est {est_cpu:.2f}s CPU).",
                    {"tool": "train_candidate", "model_family": payload.model_family, "estimated_cpu_seconds": est_cpu},
                )
                attempted_ml_op = True
                attempted_trials = 1
                res_wall, res_cpu = _finalization_reserve(state)
                max_cpu = _effective_cpu_budget(state)
                orig_wall_dl, orig_cpu_dl = tools.deadline, tools.cpu_deadline
                search_wall_dl = state["start_time"] + float(budget["max_wall_clock_seconds"]) - (res_wall if candidates else 0.0)
                search_cpu_dl = float(state.get("start_cpu_time", time.process_time())) + max_cpu - (res_cpu if candidates else 0.0)
                tools.deadline = min(orig_wall_dl, search_wall_dl) if orig_wall_dl is not None else search_wall_dl
                tools.cpu_deadline = min(orig_cpu_dl, search_cpu_dl) if orig_cpu_dl is not None else search_cpu_dl
                try:
                    res = tools.run_train_candidate(
                        candidate_index=len(candidates),
                        payload=payload,
                    )
                finally:
                    tools.deadline = orig_wall_dl
                    tools.cpu_deadline = orig_cpu_dl
                cand_dict = res.model_dump()
                candidates.append(cand_dict)
                consumed["candidates_run"] += 1
                consumed["tuning_trials_used"] += 1

                verdict_info = summarize_probe_verdict(
                    cand_dict,
                    raw_baseline=state.get("raw_baseline_candidate"),
                    dummy_baseline=next((c for c in candidates if c.get("is_baseline")), None),
                    primary_metric=state["primary_metric"],  # type: ignore[arg-type]
                )
                delta_tag = (
                    f", vs_raw={verdict_info['delta_vs_raw_baseline']:+.4f}"
                    if verdict_info["delta_vs_raw_baseline"] is not None
                    else ""
                )
                emit_event(
                    "tool_completed",
                    "training",
                    f"Completed {res.model_family}: val {state['primary_metric']}={res.primary_val_score:.4f}{delta_tag} ({res.cpu_time_seconds:.2f}s CPU).",
                    {
                        "candidate_id": res.candidate_id,
                        "primary_val_score": res.primary_val_score,
                        "cv_mean_score": res.cv_mean_score,
                        "cpu_time_seconds": res.cpu_time_seconds,
                        **verdict_info,
                    },
                )

            elif action.action == "tune_candidate":
                if consumed["candidates_run"] >= budget["max_candidates"]:
                    upd = {"status": "budget_exhausted", "stop_reason": "Maximum candidate count reached."}
                    _sync(state, upd)
                    return upd
                trials_remaining = budget["max_tuning_trials"] - consumed["tuning_trials_used"]
                if trials_remaining < 2:
                    upd = {"status": "budget_exhausted", "stop_reason": "Tuning trial budget exhausted."}
                    _sync(state, upd)
                    return upd
                if action.model_family is None:
                    raise ToolValidationError("model_family is required for tune_candidate.")
                if state.get("enable_pilot", False) and not state.get("baseline_gate_passed", True):
                    raise ToolValidationError(
                        "Baseline improvement gate not met: hyperparameter tuning is blocked until a lightweight model "
                        "meaningfully outperforms dummy_baseline."
                    )
                requested_trials = action.n_trials or 5
                prep_candidate = action.preprocessing or PreprocessingConfig()
                tune_spec = (
                    action.pipeline_spec
                    if (action.pipeline_spec is not None and len(action.pipeline_spec.steps) > 0)
                    else None
                )
                if state.get("enable_pilot", False) and not action.tune_preprocessing:
                    unresolved_critical = [
                        it.get("issue")
                        for it in (state.get("prioritized_issues") or [])
                        if it.get("status") != "resolved"
                        and str(it.get("severity", "")).lower() in ("critical", "high")
                        and str(it.get("issue", "")) in ("missing_values", "invalid_numeric_values", "leakage_suspects", "duplicate_rows")
                    ]
                    if unresolved_critical and tune_spec is None:
                        raise ToolValidationError(
                            f"Data-centric gate: unresolved {unresolved_critical[0]} should be addressed via corrective preprocessing "
                            "before running hyperparameter search."
                        )
                    diag_issues = set((state.get("model_diagnostics") or {}).get("issues") or [])
                    if "missingness_slice_gap" in diag_issues and not prep_candidate.add_missing_indicators and tune_spec is None:
                        raise ToolValidationError(
                            "Data-centric gate: validation error analysis detected missingness slice errors; "
                            "enable add_missing_indicators=true or set tune_preprocessing=true before HPO."
                        )
                    if (
                        "outlier_slice_gap" in diag_issues
                        and prep_candidate.outlier_clip == "none"
                        and prep_candidate.scaler != "robust"
                        and tune_spec is None
                    ):
                        raise ToolValidationError(
                            "Data-centric gate: validation error analysis detected outlier slice errors; "
                            "set outlier_clip='iqr' / scaler='robust' or tune_preprocessing=true before HPO."
                        )
                if state.get("enable_pilot", False) and candidates:
                    # Selective HPO: block tuning a family already shown to underperform the best candidate by > 0.05
                    family_cands = [c for c in candidates if c.get("model_family") == action.model_family]
                    best_cand = state.get("best_candidate")
                    if family_cands and best_cand is not None:
                        fam_best = max(
                            (c["primary_val_score"] for c in family_cands),
                            key=lambda s: compute_baseline_improvement(s, 0.0, state["primary_metric"]),  # type: ignore[arg-type]
                        )
                        gap = compute_baseline_improvement(
                            best_cand["primary_val_score"],
                            fam_best,
                            state["primary_metric"],  # type: ignore[arg-type]
                        )
                        if gap > 0.05:
                            raise ToolValidationError(
                                f"Selective HPO gate: '{action.model_family}' trails the best candidate by {gap:.4f}; "
                                "tune a top-performing family instead."
                            )
                tools.validate_model_family(action.model_family)
                if action.model_family == "dummy_baseline":
                    raise ToolValidationError("Cannot tune 'dummy_baseline'; use 'train_candidate' instead.")
                if state.get("enable_pilot", False) and not action.tune_preprocessing:
                    if tune_spec is not None:
                        tools.validate_pipeline_spec(
                            tune_spec.model_copy(update={"task_type": state["task_type"]}),
                            action.model_family,
                            prior_candidates=candidates,
                            rejected_operations=state.get("rejected_operations"),
                        )
                    else:
                        tools.validate_expensive_transforms(
                            action.model_family,
                            prep_candidate,
                            require_justification=True,
                            prior_candidates=candidates,
                        )
                if (
                    state.get("enable_pilot", False)
                    and _pipeline_signature(
                        "tune_candidate",
                        action.model_family,
                        prep_candidate,
                        tune_preprocessing=bool(action.tune_preprocessing),
                        pipeline_spec=tune_spec,
                    )
                    in _existing_signatures(candidates)
                ):
                    raise ToolValidationError(
                        f"Duplicate pipeline evaluation: '{action.model_family}' was already tuned with this exact preprocessing."
                    )

                rem_now = _compute_remaining(state, consumed)
                if tune_spec is not None:
                    est_wall, est_cpu = tools.estimate_pipeline_cost(
                        tune_spec,
                        action.model_family,
                        prior_candidates=candidates,
                    )
                else:
                    est_wall, est_cpu = tools.estimate_trial_cost(
                        action.model_family,
                        prep_candidate,
                        prior_candidates=candidates,
                    )
                best_cand_now = state.get("best_candidate")
                bounded_trials, prog_note = tools.allocate_progressive_trials(
                    model_family=action.model_family,
                    requested_trials=requested_trials,
                    remaining_trials_budget=trials_remaining,
                    est_wall_per_trial=est_wall,
                    est_cpu_per_trial=est_cpu,
                    wall_for_search=rem_now["wall_clock_for_search_seconds"],
                    cpu_for_search=rem_now["cpu_seconds_for_search"],
                    prior_candidates=candidates,
                    primary_metric=state["primary_metric"],  # type: ignore[arg-type]
                    best_val_score=float(best_cand_now["primary_val_score"]) if best_cand_now else None,
                    min_baseline_improvement=float(state.get("min_baseline_improvement", 0.005)),
                )
                if bounded_trials < 2:
                    reason = prog_note or "Insufficient remaining search budget for tuning while preserving finalization."
                    emit_event("budget_exhausted", "budget", reason, {"estimated_cpu_per_trial": est_cpu})
                    upd = {
                        "candidate_results": candidates,
                        "consumed_budget": consumed,
                        "remaining_budget": rem_now,
                        "status": "budget_exhausted",
                        "stop_reason": reason,
                    }
                    _sync(state, upd)
                    return upd

                payload = TuneCandidateInput(
                    model_family=action.model_family,
                    n_trials=bounded_trials,
                    preprocessing=prep_candidate,
                    pipeline_spec=tune_spec,
                    tune_preprocessing=bool(action.tune_preprocessing),
                )
                msg = f"Tuning {payload.model_family} ({bounded_trials} Optuna trials; est {est_cpu:.2f}s CPU/trial)."
                if prog_note:
                    msg = f"{msg} [{prog_note}]"
                emit_event(
                    "tool_started",
                    "tuning",
                    msg,
                    {
                        "tool": "tune_candidate",
                        "model_family": payload.model_family,
                        "n_trials": bounded_trials,
                        "requested_trials": requested_trials,
                        "estimated_cpu_per_trial": est_cpu,
                    },
                )
                attempted_ml_op = True
                attempted_trials = bounded_trials
                res_wall, res_cpu = _finalization_reserve(state)
                max_cpu = _effective_cpu_budget(state)
                orig_wall_dl, orig_cpu_dl = tools.deadline, tools.cpu_deadline
                search_wall_dl = state["start_time"] + float(budget["max_wall_clock_seconds"]) - (res_wall if candidates else 0.0)
                search_cpu_dl = float(state.get("start_cpu_time", time.process_time())) + max_cpu - (res_cpu if candidates else 0.0)
                tools.deadline = min(orig_wall_dl, search_wall_dl) if orig_wall_dl is not None else search_wall_dl
                tools.cpu_deadline = min(orig_cpu_dl, search_cpu_dl) if orig_cpu_dl is not None else search_cpu_dl
                try:
                    res = tools.run_tune_candidate(
                        candidate_index=len(candidates),
                        payload=payload,
                    )
                finally:
                    tools.deadline = orig_wall_dl
                    tools.cpu_deadline = orig_cpu_dl
                cand_dict = res.model_dump()
                candidates.append(cand_dict)
                consumed["candidates_run"] += 1
                consumed["tuning_trials_used"] += res.n_trials

                verdict_info = summarize_probe_verdict(
                    cand_dict,
                    raw_baseline=state.get("raw_baseline_candidate"),
                    dummy_baseline=next((c for c in candidates if c.get("is_baseline")), None),
                    primary_metric=state["primary_metric"],  # type: ignore[arg-type]
                )
                delta_tag = (
                    f", vs_raw={verdict_info['delta_vs_raw_baseline']:+.4f}"
                    if verdict_info["delta_vs_raw_baseline"] is not None
                    else ""
                )
                emit_event(
                    "tool_completed",
                    "tuning",
                    f"Tuned {res.model_family}: val {state['primary_metric']}={res.primary_val_score:.4f}{delta_tag} ({res.cpu_time_seconds:.2f}s CPU).",
                    {
                        "candidate_id": res.candidate_id,
                        "primary_val_score": res.primary_val_score,
                        "cv_mean_score": res.cv_mean_score,
                        "n_trials": res.n_trials,
                        "cpu_time_seconds": res.cpu_time_seconds,
                        **verdict_info,
                    },
                )

            elif action.action == "compare_candidates":
                parsed = [CandidateResult.model_validate(c) for c in candidates]
                ranked = tools.run_compare_candidates(parsed)
                candidates = [r.model_dump() for r in ranked]
                emit_event(
                    "tool_completed",
                    "evaluating",
                    f"Ranked {len(ranked)} candidate(s); best is {ranked[0].candidate_id}.",
                    {"best_candidate_id": ranked[0].candidate_id, "best_score": ranked[0].primary_val_score},
                )

        except RunCancelledError:
            if attempted_ml_op:
                consumed["candidates_run"] += 1
                consumed["tuning_trials_used"] = min(
                    budget["max_tuning_trials"],
                    consumed["tuning_trials_used"] + attempted_trials,
                )
            consumed["estimator_fits"] = tools.fit_counter.get("attempted_fits", 0)
            consumed["elapsed_seconds"] = _elapsed(state)
            upd = {
                "consumed_budget": consumed,
                "remaining_budget": _compute_remaining(state, consumed),
                "status": "cancelled",
                "stop_reason": "Cancellation requested by user.",
            }
            _sync(state, upd)
            return upd

        except WallClockTimeoutError:
            if attempted_ml_op:
                consumed["candidates_run"] += 1
                consumed["tuning_trials_used"] = min(
                    budget["max_tuning_trials"],
                    consumed["tuning_trials_used"] + attempted_trials,
                )
            consumed["estimator_fits"] = tools.fit_counter.get("attempted_fits", 0)
            consumed["elapsed_seconds"] = _elapsed(state)
            consumed["cpu_seconds"] = _cpu_elapsed(state)
            upd = {
                "candidate_results": candidates,
                "best_candidate": state.get("best_candidate"),
                "consumed_budget": consumed,
                "remaining_budget": _compute_remaining(state, consumed),
                "status": "budget_exhausted",
                "stop_reason": "Wall-clock time budget exhausted; preserved best validated candidate.",
            }
            _sync(state, upd)
            return upd

        except CPUBudgetExhaustedError as exc:
            if attempted_ml_op:
                consumed["candidates_run"] += 1
                consumed["tuning_trials_used"] = min(
                    budget["max_tuning_trials"],
                    consumed["tuning_trials_used"] + attempted_trials,
                )
            consumed["estimator_fits"] = tools.fit_counter.get("attempted_fits", 0)
            consumed["elapsed_seconds"] = _elapsed(state)
            consumed["cpu_seconds"] = _cpu_elapsed(state)
            reason = f"{sanitize_text(str(exc), max_length=180)} Preserved best validated candidate."
            emit_event("budget_exhausted", "budget", reason, {"cpu_seconds": consumed["cpu_seconds"]})
            upd = {
                "candidate_results": candidates,
                "best_candidate": state.get("best_candidate"),
                "consumed_budget": consumed,
                "remaining_budget": _compute_remaining(state, consumed),
                "status": "budget_exhausted",
                "stop_reason": reason,
            }
            _sync(state, upd)
            return upd

        except (ToolValidationError, DatasetValidationError, PreprocessingLimitError, ValueError, RuntimeError) as exc:
            failures += 1
            err_msg = sanitize_text(str(exc), max_length=300)
            errors.append(err_msg)
            if attempted_ml_op:
                consumed["candidates_run"] += 1
                consumed["tuning_trials_used"] = min(
                    budget["max_tuning_trials"],
                    consumed["tuning_trials_used"] + attempted_trials,
                )
            consumed["estimator_fits"] = tools.fit_counter.get("attempted_fits", 0)
            consumed["elapsed_seconds"] = _elapsed(state)
            consumed["cpu_seconds"] = _cpu_elapsed(state)
            remaining = _compute_remaining(state, consumed)
            emit_event(
                "tool_failed",
                "training",
                f"Recoverable tool/ML error ({failures}/{MAX_CONSECUTIVE_FAILURES}): {err_msg}",
                {"error": err_msg},
            )
            if failures >= MAX_CONSECUTIVE_FAILURES:
                upd = {
                    "consumed_budget": consumed,
                    "remaining_budget": remaining,
                    "consecutive_failures": failures,
                    "errors": errors,
                    "last_error": err_msg,
                    "status": "failed",
                    "stop_reason": "Exceeded maximum consecutive tool/ML failures.",
                }
                _sync(state, upd)
                return upd
            upd = {
                "consumed_budget": consumed,
                "remaining_budget": remaining,
                "consecutive_failures": failures,
                "errors": errors,
                "last_error": err_msg,
            }
            _sync(state, upd)
            return upd

        if is_cancelled():
            consumed["estimator_fits"] = tools.fit_counter.get("attempted_fits", 0)
            consumed["elapsed_seconds"] = _elapsed(state)
            upd = {
                "candidate_results": candidates,
                "consumed_budget": consumed,
                "remaining_budget": _compute_remaining(state, consumed),
                "status": "cancelled",
                "stop_reason": "Cancellation requested by user.",
            }
            _sync(state, upd)
            return upd

        consumed["estimator_fits"] = tools.fit_counter.get("attempted_fits", 0)
        consumed["elapsed_seconds"] = _elapsed(state)
        consumed["cpu_seconds"] = _cpu_elapsed(state)
        remaining = _compute_remaining(state, consumed)
        prev_best = state.get("best_candidate")
        best_cand = prev_best
        trans_history = list(state.get("transformation_history") or [])
        accepted_ops = list(state.get("accepted_operations") or [])
        rejected_ops = list(state.get("rejected_operations") or [])
        prioritized = [dict(it) for it in (state.get("prioritized_issues") or [])]
        exec_plan = [dict(it) for it in (state.get("execution_plan") or [])]
        resolved_issues = list(state.get("resolved_issues") or [])
        unresolved_issues = list(state.get("unresolved_issues") or [])

        if attempted_ml_op and candidates:
            new_cand = candidates[-1]
            dummy_base = next((c for c in candidates if c.get("is_baseline")), None)
            raw_base = state.get("raw_baseline_candidate")
            pm: Any = state["primary_metric"]
            min_imp = float(state.get("min_baseline_improvement", 0.005))

            if prev_best is None:
                acc_status = "accepted"
                acc_reason = "Initial evaluated candidate selected."
                best_cand = new_cand
            else:
                imp_best = compute_baseline_improvement(
                    float(new_cand["primary_val_score"]),
                    float(prev_best["primary_val_score"]),
                    pm,
                )
                imp_raw = (
                    compute_baseline_improvement(float(new_cand["primary_val_score"]), float(raw_base["primary_val_score"]), pm)
                    if raw_base is not None
                    else None
                )
                chosen = select_best_pipeline_candidate(
                    [CandidateResult.model_validate(prev_best), CandidateResult.model_validate(new_cand)],
                    primary_metric=pm,
                    tolerance=0.002,
                )
                if chosen.candidate_id == new_cand.get("candidate_id"):
                    acc_status = "accepted"
                    if imp_best > 0.002:
                        acc_reason = f"Improved validation {pm} by {imp_best:+.4f} over best '{prev_best['candidate_id']}'."
                    else:
                        acc_reason = f"Matched validation {pm} cleanly with simpler/lower-variance configuration."
                    best_cand = new_cand
                elif imp_raw is not None and imp_raw < -0.005:
                    acc_status = "rolled_back"
                    acc_reason = f"Degraded validation {pm} vs raw baseline ({imp_raw:+.4f}); preserved '{prev_best['candidate_id']}'."
                    best_cand = prev_best
                else:
                    acc_status = "rejected"
                    acc_reason = f"Did not beat current best '{prev_best['candidate_id']}' ({imp_best:+.4f}); preserved best pipeline."
                    best_cand = prev_best

            hist_entry = _build_history_entry(
                new_cand,
                dummy_baseline=dummy_base,
                raw_baseline=raw_base,
                prev_best=prev_best,
                primary_metric=pm,
                acc_status=acc_status,
                acc_reason=acc_reason,
            )
            trans_history.append(hist_entry)

            spec_steps = list(((new_cand.get("pipeline_spec") or {}).get("steps")) or [])
            if acc_status == "accepted":
                for st in spec_steps:
                    accepted_ops.append({"operation": st.get("operation"), "params": st.get("params") or {}, "candidate_id": new_cand["candidate_id"]})
                target_issue = action.resolved_issue or (action.hypothesis.identified_problem if action.hypothesis else None)
                if target_issue and target_issue not in resolved_issues:
                    resolved_issues.append(str(target_issue))
                unresolved_issues = [u for u in unresolved_issues if u not in set(resolved_issues)]
                for it in prioritized:
                    if it.get("issue") in set(resolved_issues):
                        it["status"] = "resolved"
                emit_event(
                    "pipeline_accepted",
                    "evaluating",
                    f"Accepted pipeline '{new_cand['candidate_id']}': {acc_reason}",
                    {"candidate_id": new_cand["candidate_id"], "history_entry": hist_entry},
                )
            else:
                foundational_ops = {
                    "invalid_value_clean",
                    "type_correct",
                    "mean_impute",
                    "median_impute",
                    "mode_impute",
                    "constant_impute",
                    "categorical_missing_handle",
                    "standard_scale",
                    "onehot_encode",
                    "constant_empty_remove",
                }
                if spec_steps:
                    proposed_op = action.hypothesis.proposed_operation if action.hypothesis is not None else None
                    to_record = [st for st in spec_steps if proposed_op and st.get("operation") == proposed_op]
                    if not to_record:
                        to_record = [st for st in spec_steps if st.get("operation") not in foundational_ops] or spec_steps[-1:]
                    for st in to_record:
                        rejected_ops.append({"operation": st.get("operation"), "params": st.get("params") or {}, "candidate_id": new_cand["candidate_id"], "reason": acc_reason})
                else:
                    from app.agent.tools import compute_preprocessing_diff

                    for k, v in compute_preprocessing_diff(new_cand.get("preprocessing") or {}).items():
                        rejected_ops.append({"operation": f"{k}={v}", "params": {}, "candidate_id": new_cand["candidate_id"], "reason": acc_reason})
                ev_type = "rollback_triggered" if acc_status == "rolled_back" else "pipeline_rejected"
                emit_event(
                    ev_type,
                    "evaluating",
                    f"{'Rolled back' if acc_status == 'rolled_back' else 'Rejected'} pipeline '{new_cand['candidate_id']}': {acc_reason}",
                    {"candidate_id": new_cand["candidate_id"], "history_entry": hist_entry, "preserved_best": prev_best.get("candidate_id") if prev_best else None},
                )

            if spec_steps:
                main_op = str(spec_steps[-1].get("operation"))
                exec_plan.append(
                    ExecutionPlanItem(
                        step_id=f"step_{len(exec_plan)}_{main_op}",
                        issue=str(action.hypothesis.identified_problem if action.hypothesis else "iterative_refinement"),
                        operation=main_op,
                        reference_estimator=str(new_cand.get("reference_estimator") or new_cand.get("model_family")),
                        rationale=acc_reason[:180],
                        status=acc_status if acc_status in ("rejected", "rolled_back") else "completed",
                    ).model_dump()
                )
        elif candidates and not attempted_ml_op:
            parsed_all = [CandidateResult.model_validate(c) for c in candidates]
            best_cand = select_best_pipeline_candidate(
                parsed_all, primary_metric=state["primary_metric"]  # type: ignore[arg-type]
            ).model_dump()

        upd: Dict[str, Any] = {
            "candidate_results": candidates,
            "best_candidate": best_cand,
            "transformation_history": trans_history,
            "accepted_operations": accepted_ops,
            "rejected_operations": rejected_ops,
            "prioritized_issues": prioritized,
            "execution_plan": exec_plan,
            "resolved_issues": resolved_issues,
            "unresolved_issues": unresolved_issues,
            "consumed_budget": consumed,
            "remaining_budget": remaining,
            "consecutive_failures": 0,
            "last_error": None,
        }

        if attempted_ml_op:
            min_imp = float(state.get("min_baseline_improvement", 0.005))
            was_gate_passed = bool(state.get("baseline_gate_passed", False))
            model_diag = diagnose_experiment_state(
                candidates=candidates,
                signal_diagnostics=state.get("signal_diagnostics"),
                primary_metric=state["primary_metric"],  # type: ignore[arg-type]
                min_baseline_improvement=min_imp,
                raw_baseline_candidate=state.get("raw_baseline_candidate"),
                rejected_operations=rejected_ops,
            )
            now_gate_passed = bool(model_diag.get("meets_baseline_gate", False))
            upd["model_diagnostics"] = model_diag
            emit_event(
                "error_diagnosed",
                "error_analysis",
                f"Error diagnosis ({model_diag.get('error_regime')}): hypotheses={model_diag.get('summary_hypotheses')}",
                model_diag,
            )

            if state.get("enable_pilot", False):
                upd["baseline_gate_passed"] = now_gate_passed
                if not was_gate_passed:
                    retries_used = int(state.get("corrective_retries_used", 0)) + 1
                    upd["corrective_retries_used"] = retries_used
                    if not now_gate_passed and retries_used >= int(state.get("max_corrective_retries", 1)):
                        reason = "No satisfactory model found: corrective retries did not beat the baseline improvement gate."
                        emit_event("run_completed", "evaluating", reason, {"outcome": "no_satisfactory_model", "diagnostics": model_diag})
                        upd["outcome"] = "no_satisfactory_model"
                        upd["termination_category"] = "no_meaningful_improvement"
                        upd["status"] = "completed"
                        upd["stop_reason"] = reason
                else:
                    # Check meaningful improvement over previous best
                    imp_over_prev = (
                        compute_baseline_improvement(
                            best_cand["primary_val_score"],
                            prev_best["primary_val_score"],
                            state["primary_metric"],  # type: ignore[arg-type]
                        )
                        if (best_cand is not None and prev_best is not None)
                        else 0.0
                    )
                    if imp_over_prev >= min_imp:
                        upd["unproductive_steps"] = 0
                    else:
                        unprod = int(state.get("unproductive_steps", 0)) + 1
                        upd["unproductive_steps"] = unprod
                        non_baseline = [c for c in candidates if not c.get("is_baseline")]
                        distinct_families = {c.get("model_family") for c in non_baseline}
                        distinct_preps = {
                            json.dumps({"p": c.get("preprocessing"), "s": c.get("pipeline_spec")}, sort_keys=True)
                            for c in non_baseline
                        }
                        has_sufficient_diversity = len(non_baseline) >= 4 and (
                            len(distinct_families) >= 3 or len(distinct_preps) >= 3
                        )
                        if has_sufficient_diversity and unprod >= int(state.get("max_unproductive_steps", 2)):
                            reason = "Early stop: validation performance plateaued without meaningful improvement."
                            emit_event("run_completed", "evaluating", reason, {"outcome": "model_selected", "diagnostics": model_diag})
                            upd["outcome"] = "model_selected"
                            upd["termination_category"] = "plateaued"
                            upd["status"] = "completed"
                            upd["stop_reason"] = reason

        _sync(state, upd)
        return upd

    def route_after_baseline(state: AgentGraphState) -> str:
        if state.get("status") in TERMINAL_GRAPH_STATUSES:
            return END
        return "plan"

    def route_after_plan(state: AgentGraphState) -> str:
        if state.get("status") in TERMINAL_GRAPH_STATUSES:
            return END
        if state.get("next_action") is None:
            return "plan"
        return "execute_tool"

    def route_after_execute(state: AgentGraphState) -> str:
        if state.get("status") in TERMINAL_GRAPH_STATUSES:
            return END
        return "plan"

    graph = StateGraph(AgentGraphState)
    graph.add_node("baseline", baseline_node)
    graph.add_node("plan", plan_node)
    graph.add_node("execute_tool", execute_tool_node)
    graph.set_entry_point("baseline")
    graph.add_conditional_edges("baseline", route_after_baseline, {"plan": "plan", END: END})
    graph.add_conditional_edges("plan", route_after_plan, {"execute_tool": "execute_tool", "plan": "plan", END: END})
    graph.add_conditional_edges("execute_tool", route_after_execute, {"plan": "plan", END: END})

    return graph.compile()


def create_initial_agent_state(
    run_id: str,
    objective: str,
    task_type: str,
    primary_metric: str,
    num_rows: int,
    num_features: int,
    numeric_feature_count: int,
    categorical_feature_count: int,
    budget: RunBudget,
    missingness_summary: Optional[Dict[str, Any]] = None,
    cardinality_summary: Optional[Dict[str, Any]] = None,
    class_balance: Optional[Dict[str, Any]] = None,
    signal_diagnostics: Optional[Dict[str, Any]] = None,
    enable_pilot: bool = False,
    min_baseline_improvement: float = 0.005,
    max_corrective_retries: int = 1,
    max_unproductive_steps: int = 2,
    modality: str = "tabular",
    modality_config: Optional[Dict[str, Any]] = None,
    diagnosis_payload: Optional[Dict[str, Any]] = None,
) -> AgentGraphState:
    """Construct the initial LangGraph state including Phase 4 data-centric tracking."""
    now = time.monotonic()
    cpu_now = time.process_time()
    max_cpu = float(budget.max_cpu_seconds or budget.max_wall_clock_seconds)
    cap_summaries = [
        {
            "name": c.name,
            "category": c.category,
            "operation_mode": c.operation_mode,
            "requires_justification": c.requires_justification or c.destructive,
            "cpu_cost": c.estimated_cost.get("relative_cpu", 1.0),
        }
        for c in default_capability_registry.list_capabilities(modality=modality)
    ]
    return AgentGraphState(
        run_id=run_id,
        objective=sanitize_text(objective, max_length=1000),
        modality=modality,
        modality_config=modality_config or {},
        task_type=task_type,
        primary_metric=primary_metric,
        metric_direction=get_metric_direction(primary_metric),  # type: ignore[arg-type]
        num_rows=num_rows,
        num_features=num_features,
        numeric_feature_count=numeric_feature_count,
        categorical_feature_count=categorical_feature_count,
        missingness_summary=missingness_summary,
        cardinality_summary=cardinality_summary,
        class_balance=class_balance,
        signal_diagnostics=signal_diagnostics,
        diagnosis_payload=diagnosis_payload,
        model_diagnostics=None,
        prioritized_issues=[],
        available_capabilities=cap_summaries,
        current_hypothesis=None,
        execution_plan=[],
        transformation_history=[],
        accepted_operations=[],
        rejected_operations=[],
        resolved_issues=[],
        unresolved_issues=[],
        termination_category=None,
        last_corrective_action=None,
        enable_pilot=enable_pilot,
        min_baseline_improvement=min_baseline_improvement,
        max_corrective_retries=max_corrective_retries,
        max_unproductive_steps=max_unproductive_steps,
        baseline_gate_passed=not enable_pilot,
        corrective_retries_used=0,
        unproductive_steps=0,
        outcome="model_selected",
        plan=[],
        candidate_results=[],
        best_candidate=None,
        raw_baseline_candidate=None,
        budget=budget.model_dump(),
        consumed_budget=ConsumedBudget().model_dump(),
        remaining_budget={
            "candidates_remaining": budget.max_candidates,
            "tuning_trials_remaining": budget.max_tuning_trials,
            "llm_calls_remaining": budget.max_llm_calls,
            "wall_clock_remaining_seconds": float(budget.max_wall_clock_seconds),
            "cpu_seconds_remaining": max_cpu,
        },
        llm_usage={"calls": 0, "input_tokens": 0, "output_tokens": 0},
        next_action=None,
        last_error=None,
        consecutive_failures=0,
        api_failure_counts={},
        status="running",
        stop_reason=None,
        errors=[],
        start_time=now,
        deadline=now + budget.max_wall_clock_seconds,
        start_cpu_time=cpu_now,
        cpu_deadline=cpu_now + max_cpu,
    )


def hydrate_resumed_agent_state(
    initial_state: AgentGraphState,
    *,
    checkpoint: Optional[Dict[str, Any]] = None,
    candidates: Optional[List[Dict[str, Any]]] = None,
    best_candidate: Optional[Dict[str, Any]] = None,
    consumed_budget: Optional[Dict[str, Any]] = None,
    llm_usage: Optional[Dict[str, Any]] = None,
    plan: Optional[List[str]] = None,
) -> AgentGraphState:
    """Restore preserved candidates, preprocessing history, and budgets when resuming an interrupted run."""
    resumed = dict(initial_state)
    cp = dict(checkpoint or {})
    if candidates:
        resumed["candidate_results"] = list(candidates)
    if best_candidate is not None:
        resumed["best_candidate"] = dict(best_candidate)
    if cp.get("raw_baseline_candidate") is not None:
        resumed["raw_baseline_candidate"] = dict(cp["raw_baseline_candidate"])
    for list_key in (
        "prioritized_issues",
        "execution_plan",
        "transformation_history",
        "accepted_operations",
        "rejected_operations",
        "resolved_issues",
        "unresolved_issues",
    ):
        if cp.get(list_key):
            resumed[list_key] = list(cp[list_key])
    if cp.get("model_diagnostics") is not None:
        resumed["model_diagnostics"] = dict(cp["model_diagnostics"])
    if plan:
        resumed["plan"] = list(plan)

    if consumed_budget:
        merged_consumed = dict(resumed["consumed_budget"])
        for k in ("candidates_run", "tuning_trials_used", "estimator_fits", "llm_calls_used"):
            if k in consumed_budget:
                merged_consumed[k] = int(consumed_budget.get(k) or 0)
        resumed["consumed_budget"] = merged_consumed
    if llm_usage:
        merged_llm = dict(resumed["llm_usage"])
        for k in ("calls", "input_tokens", "output_tokens"):
            if k in llm_usage:
                merged_llm[k] = int(llm_usage.get(k) or 0)
        resumed["llm_usage"] = merged_llm

    raw_base_cid = cp.get("raw_baseline_candidate_id")
    if resumed.get("raw_baseline_candidate") is None and raw_base_cid and resumed.get("candidate_results"):
        for c in resumed["candidate_results"]:
            if c.get("candidate_id") == raw_base_cid:
                resumed["raw_baseline_candidate"] = dict(c)
                break
    if resumed.get("candidate_results"):
        resumed["baseline_gate_passed"] = True

    resumed["status"] = "running"
    resumed["stop_reason"] = None
    resumed["last_error"] = None
    resumed["consecutive_failures"] = 0
    resumed["api_failure_counts"] = {}
    return AgentGraphState(**resumed)
