from datetime import datetime
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field

from app.schemas.ml import CandidateResult

RunStatus = Literal["queued", "running", "completed", "failed", "cancelled", "budget_exhausted"]
LLMProviderName = Literal["gemini", "groq", "openai", "anthropic"]


class ProviderStatusResponse(BaseModel):
    """Non-secret configuration status for an LLM provider."""

    provider: LLMProviderName
    label: str
    configured: bool
    default_model: str
    suggested_models: List[str] = Field(default_factory=list)
    is_default: bool = False


class ConfigureProviderRequest(BaseModel):
    """Save an API key or default model for an LLM provider."""

    provider: LLMProviderName
    api_key: Optional[str] = Field(default=None, max_length=500)
    model: Optional[str] = Field(default=None, max_length=120)


class RunBudget(BaseModel):
    """Enforced execution limits for a run."""

    max_candidates: int = Field(default=8, ge=1, le=20)
    max_tuning_trials: int = Field(default=20, ge=1, le=100)
    max_llm_calls: int = Field(default=15, ge=1, le=50)
    max_wall_clock_seconds: int = Field(default=300, ge=10, le=3600)
    max_cpu_seconds: Optional[int] = Field(default=None, ge=10, le=7200)


class ConsumedBudget(BaseModel):
    """Tracked budget consumption during a run."""

    candidates_run: int = 0
    tuning_trials_used: int = 0
    llm_calls_used: int = 0
    elapsed_seconds: float = 0.0
    cpu_seconds: float = 0.0
    estimator_fits: int = 0


class CreateRunRequest(BaseModel):
    """Request payload to enqueue an AutoML agent run."""

    dataset_id: str = Field(..., min_length=1, max_length=36)
    configuration_id: str = Field(..., min_length=1, max_length=36)
    objective: str = Field(..., min_length=3, max_length=1000)
    budget: Optional[RunBudget] = None
    llm_provider: Optional[LLMProviderName] = None
    llm_model: Optional[str] = Field(default=None, max_length=120)


class RunEventResponse(BaseModel):
    """Serialized run progress event."""

    id: int
    run_id: str
    event_type: str
    stage: str
    summary: str
    payload: Dict[str, Any] = Field(default_factory=dict)
    created_at: datetime


class RunListItem(BaseModel):
    """Compact run summary for history listing."""

    id: str
    dataset_id: str
    configuration_id: str
    objective: str
    status: RunStatus
    current_stage: str
    created_at: datetime
    completed_at: Optional[datetime] = None


class RunResponse(BaseModel):
    """Full run status, plan, consumed budget, and validation results."""

    id: str
    dataset_id: str
    configuration_id: str
    objective: str
    status: RunStatus
    cancel_requested: bool
    current_stage: str
    plan: List[str] = Field(default_factory=list)
    budget: RunBudget
    consumed_budget: ConsumedBudget
    candidates: List[CandidateResult] = Field(default_factory=list)
    best_candidate: Optional[CandidateResult] = None
    llm_usage: Dict[str, Any] = Field(default_factory=dict)
    stop_reason: Optional[str] = None
    error_message: Optional[str] = None
    test_metrics: Optional[Dict[str, Optional[float]]] = None
    diagnostics: Optional[Dict[str, Any]] = None
    explanations: Optional[Dict[str, Any]] = None
    mlflow_run_id: Optional[str] = None
    finalized_at: Optional[datetime] = None
    approved_model_id: Optional[str] = None
    approval_state: Optional[str] = None
    approval_eligibility: Optional[Dict[str, Any]] = None
    model_version: Optional[str] = None
    pipeline_version: Optional[str] = None
    available_exports: List[str] = Field(default_factory=list)
    agent_state: Optional[Dict[str, Any]] = None
    created_at: datetime
    started_at: Optional[datetime] = None
    completed_at: Optional[datetime] = None
