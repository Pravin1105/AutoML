from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field


class PrioritizedIssue(BaseModel):
    """Ranked dataset diagnosis issue linked to compatible registry capabilities."""

    issue_id: str
    issue: str
    severity: Literal["low", "medium", "high"] = "medium"
    priority_score: float = 0.0
    evidence: str = ""
    affected_features: List[str] = Field(default_factory=list)
    candidate_operations: List[str] = Field(default_factory=list)
    status: Literal["unresolved", "in_progress", "resolved", "accepted_risk"] = "unresolved"


class PreprocessingHypothesis(BaseModel):
    """Structured evidence-backed hypothesis required before executing a preprocessing experiment."""

    identified_problem: str = Field(..., min_length=2, max_length=240)
    supporting_evidence: str = Field(..., min_length=2, max_length=400)
    proposed_operation: str = Field(..., min_length=2, max_length=160)
    affected_target: str = Field(default="all_features", max_length=240)
    operation_parameters: Dict[str, Any] = Field(default_factory=dict)
    expected_improvement: str = Field(..., min_length=2, max_length=300)
    potential_risks: str = Field(default="May increase variance or dimensionality without validation gain.", max_length=300)
    cost_estimate: Dict[str, Any] = Field(default_factory=dict)
    evaluation_metric: str = Field(default="f1", max_length=64)
    acceptance_criteria: str = Field(..., min_length=2, max_length=240)
    rejection_criteria: str = Field(..., min_length=2, max_length=240)


class ExecutionPlanItem(BaseModel):
    """Single item in the adaptive preprocessing experimentation plan."""

    step_id: str
    issue: str
    operation: str
    reference_estimator: str = ""
    rationale: str = ""
    status: Literal["planned", "running", "completed", "rejected", "rolled_back", "skipped"] = "planned"


class ErrorDiagnosisReport(BaseModel):
    """Structured validation error diagnosis generated after an experiment."""

    summary_hypotheses: List[str] = Field(default_factory=list)
    issues: List[str] = Field(default_factory=list)
    error_regime: str = "balanced"
    train_vs_val_gap: Optional[float] = None
    cv_to_val_gap: Optional[float] = None
    recommendations: List[str] = Field(default_factory=list)
    corrective_suggestions: List[Dict[str, Any]] = Field(default_factory=list)
    details: Dict[str, Any] = Field(default_factory=dict)


class TransformationHistoryEntry(BaseModel):
    """Persistent comparison record for each evaluated pipeline experiment."""

    experiment_id: str
    candidate_id: str
    pipeline_fingerprint: str
    reference_estimator: str
    operations: List[str] = Field(default_factory=list)
    hypothesis: Optional[Dict[str, Any]] = None
    before_after_stats: Dict[str, Any] = Field(default_factory=dict)
    train_score: Optional[float] = None
    val_score: float
    cv_mean_score: float
    cv_std_score: float
    improvement_over_baseline: Optional[float] = None
    improvement_over_raw_baseline: Optional[float] = None
    improvement_over_best: Optional[float] = None
    cpu_time_seconds: float = 0.0
    fit_time_seconds: float = 0.0
    memory_peak_bytes: int = 0
    transformation_complexity: int = 0
    acceptance_status: Literal["baseline", "accepted", "rejected", "rolled_back"] = "accepted"
    acceptance_reason: str = ""
