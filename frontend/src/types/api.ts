export type TaskType = "classification" | "regression";
export type LLMProviderName = "gemini" | "groq" | "openai" | "anthropic";

export interface ProviderStatusResponse {
  provider: LLMProviderName;
  label: string;
  configured: boolean;
  default_model: string;
  suggested_models: string[];
  is_default: boolean;
}
export type SplitStrategy =
  | "stratified"
  | "random"
  | "duplicate_aware"
  | "group_aware"
  | "chronological"
  | "predefined";
export type PrimaryMetric =
  | "f1"
  | "precision"
  | "recall"
  | "accuracy"
  | "roc_auc"
  | "mae"
  | "rmse"
  | "r2";

export type RunStatus =
  | "queued"
  | "running"
  | "completed"
  | "failed"
  | "cancelled"
  | "budget_exhausted";

export interface DataWarning {
  code: string;
  severity: "low" | "medium" | "high";
  column?: string | null;
  message: string;
}

export interface ColumnProfile {
  name: string;
  dtype: string;
  inferred_type: "numeric" | "categorical" | "boolean" | "text" | "all_null";
  missing_count: number;
  missing_ratio: number;
  invalid_count?: number;
  invalid_ratio?: number;
  unique_count: number;
  unique_ratio: number;
  numeric_stats?: Record<string, number | null> | null;
  top_values?: Array<{ value: string; count: number }> | null;
  cardinality_tier?: string | null;
  rare_category_count?: number | null;
  metadata_role?: "identifier" | "temporal" | "split_marker" | null;
}

export interface EDADiscrepancy {
  code: string;
  severity: string;
  count: number;
  summary: string;
  suggested_strategy: string;
}

export interface EDAReport {
  modality?: string;
  schema_breakdown?: Record<string, number>;
  metadata_columns?: Record<string, string[]>;
  missingness?: { overall_missing_ratio?: number; rows_with_missing_ratio?: number };
  invalid_values?: { total_invalid_values?: number; columns_with_invalid_values?: string[] };
  collinearity?: { collinear_pair_count?: number; max_abs_feature_correlation?: number };
  image_analysis?: Record<string, Record<string, unknown>>;
  discrepancies?: EDADiscrepancy[];
}

export interface TaskRecommendation {
  recommended_target: string;
  recommended_task_type: TaskType;
  recommended_metric: PrimaryMetric;
  recommended_split_strategy: SplitStrategy;
  recommended_group_column?: string | null;
  recommended_time_column?: string | null;
  recommended_split_column?: string | null;
  confidence: "high" | "medium" | "low";
  reasoning: string;
}

export interface DataQualityIssue {
  issue: string;
  severity: "low" | "medium" | "high" | "critical";
  evidence: Record<string, unknown>;
  affected: string[];
  impact: string;
  recommended_strategies: string[];
}

export interface DataQualityDiagnosis {
  dataset_id?: string | null;
  configuration_id?: string | null;
  modality: string;
  task_type: TaskType;
  target_column: string;
  analysis_scope: "training_split_only";
  training_samples_analyzed: number;
  feature_count: number;
  test_set_isolated: boolean;
  class_distribution?: Record<string, unknown> | null;
  target_distribution?: Record<string, unknown> | null;
  contradictory_samples: Record<string, unknown>;
  missing_and_invalid_summary: Record<string, unknown>;
  duplicates_summary: Record<string, unknown>;
  correlation_and_redundancy: Record<string, unknown>;
  predictive_relationships: Record<string, unknown>;
  image_diagnostics?: Record<string, unknown> | null;
  findings: DataQualityIssue[];
}

export interface DatasetProfile {
  modality?: string;
  modality_config?: Record<string, unknown>;
  num_rows: number;
  num_columns: number;
  duplicate_rows: number;
  duplicate_feature_rows?: number;
  columns: ColumnProfile[];
  warnings: DataWarning[];
  task_recommendation?: TaskRecommendation | null;
  eda_report?: EDAReport;
}

export interface DatasetResponse {
  id: string;
  name: string;
  file_size_bytes: number;
  num_rows: number;
  num_columns: number;
  profile: DatasetProfile;
  created_at: string;
}

export interface DatasetConfigureRequest {
  target_column: string;
  task_type: TaskType;
  primary_metric: PrimaryMetric;
  excluded_columns: string[];
  split_strategy?: SplitStrategy;
  group_column?: string | null;
  time_column?: string | null;
  split_column?: string | null;
  test_size: number;
  val_size: number;
  random_seed: number;
}

export interface DatasetConfigurationResponse {
  id: string;
  dataset_id: string;
  target_column: string;
  task_type: TaskType;
  primary_metric: PrimaryMetric;
  excluded_columns: string[];
  feature_columns: string[];
  split_strategy: SplitStrategy;
  group_column?: string | null;
  time_column?: string | null;
  split_column?: string | null;
  test_size: number;
  val_size: number;
  random_seed: number;
  train_rows: number;
  val_rows: number;
  test_rows: number;
  warnings: DataWarning[];
  data_diagnosis?: DataQualityDiagnosis | null;
  created_at: string;
}

export interface RunBudget {
  max_candidates: number;
  max_tuning_trials: number;
  max_llm_calls: number;
  max_wall_clock_seconds: number;
  max_cpu_seconds?: number | null;
}

export interface ConsumedBudget {
  candidates_run: number;
  tuning_trials_used: number;
  llm_calls_used: number;
  elapsed_seconds: number;
  cpu_seconds?: number;
  estimator_fits?: number;
}

export interface PreprocessingSummary {
  numeric_impute: string;
  add_missing_indicators?: boolean;
  drop_constant_nzv?: boolean;
  collinearity_threshold?: number | null;
  scale_numeric: boolean;
  scaler?: string;
  numeric_transform?: string;
  outlier_clip?: string;
  feature_interactions?: string;
  feature_selection?: string;
  select_k?: number | null;
  pca_components?: number | null;
  categorical_encode: string;
  rare_category_min_freq?: number;
  text_encode?: string;
  class_weight?: string;
  augmentation?: string;
}

export interface PrioritizedIssue {
  issue_id: string;
  issue: string;
  severity: "low" | "medium" | "high" | string;
  priority_score: number;
  evidence?: string;
  affected_features?: string[];
  candidate_operations?: string[];
  status?: "unresolved" | "in_progress" | "resolved" | "accepted_risk" | string;
}

export interface PreprocessingHypothesis {
  identified_problem: string;
  supporting_evidence: string;
  proposed_operation: string;
  affected_target?: string;
  operation_parameters?: Record<string, unknown>;
  expected_improvement: string;
  potential_risks?: string;
  cost_estimate?: Record<string, unknown>;
  evaluation_metric?: string;
  acceptance_criteria: string;
  rejection_criteria: string;
}

export interface ExecutionPlanItem {
  step_id: string;
  issue: string;
  operation: string;
  reference_estimator?: string;
  rationale?: string;
  status: string;
}

export interface TransformationHistoryEntry {
  experiment_id: string;
  candidate_id: string;
  pipeline_fingerprint: string;
  reference_estimator: string;
  operations: string[];
  hypothesis?: PreprocessingHypothesis | null;
  before_after_stats?: Record<string, unknown>;
  train_score?: number | null;
  val_score: number;
  cv_mean_score: number;
  cv_std_score: number;
  improvement_over_baseline?: number | null;
  improvement_over_raw_baseline?: number | null;
  improvement_over_best?: number | null;
  cpu_time_seconds?: number;
  fit_time_seconds?: number;
  memory_peak_bytes?: number;
  transformation_complexity?: number;
  acceptance_status: string;
  acceptance_reason?: string;
}

export interface OperationRecord {
  operation: string;
  params?: Record<string, unknown>;
  candidate_id?: string;
  reason?: string;
}

export interface AgentRunState {
  prioritized_issues?: PrioritizedIssue[];
  execution_plan?: ExecutionPlanItem[];
  current_hypothesis?: PreprocessingHypothesis | null;
  transformation_history?: TransformationHistoryEntry[];
  accepted_operations?: Array<OperationRecord | string>;
  rejected_operations?: Array<OperationRecord | string>;
  resolved_issues?: string[];
  unresolved_issues?: string[];
  error_diagnosis?: Record<string, unknown> | null;
  baseline_candidate_id?: string | null;
  raw_baseline_candidate_id?: string | null;
  best_candidate_id?: string | null;
  termination_category?: string | null;
  termination_reason?: string | null;
  last_corrective_action?: string | null;
}

export interface CandidateResult {
  candidate_id: string;
  model_family: string;
  is_baseline: boolean;
  preprocessing: PreprocessingSummary;
  pipeline_spec?: Record<string, unknown> | null;
  pipeline_fingerprint?: string | null;
  reference_estimator?: string | null;
  hypothesis?: PreprocessingHypothesis | Record<string, unknown> | null;
  preprocessing_validation?: Record<string, unknown> | null;
  hyperparameters: Record<string, unknown>;
  n_trials: number;
  cv_mean_score: number;
  cv_std_score: number;
  train_metrics?: Record<string, number | null> | null;
  val_metrics: Record<string, number | null>;
  primary_val_score: number;
  improvement_over_baseline?: number | null;
  improvement_over_raw_baseline?: number | null;
  improvement_over_best?: number | null;
  acceptance_status?: string | null;
  acceptance_reason?: string | null;
  transformation_complexity?: number | null;
  resolved_issues?: string[];
  unresolved_issues?: string[];
  error_diagnosis?: Record<string, unknown> | null;
  fit_time_seconds: number;
  cpu_time_seconds?: number;
  memory_peak_bytes?: number | null;
}

export interface RunEventResponse {
  id: number;
  run_id: string;
  event_type: string;
  stage: string;
  summary: string;
  payload: Record<string, unknown>;
  created_at: string;
}

export interface RunListItem {
  id: string;
  dataset_id: string;
  configuration_id: string;
  objective: string;
  status: RunStatus;
  current_stage: string;
  created_at: string;
  completed_at?: string | null;
}

export interface GeneralizationEvaluation {
  cv_to_val_drop?: number | null;
  val_to_test_drop?: number | null;
  exact_feature_overlap_count?: number;
  exact_feature_overlap_ratio?: number;
  nearest_neighbor_rms_distance?: number | null;
  near_duplicate_ratio?: number | null;
  non_duplicate_test_metrics?: Record<string, number | null> | null;
}

export type RunArtifactKind =
  | "report_md"
  | "report_json"
  | "model_bundle"
  | "fitted_preprocessing"
  | "reliability_report"
  | "resource_report"
  | "processed_train_csv"
  | "processed_val_csv"
  | "processed_test_csv"
  | "augmented_train_csv"
  | "preprocessing_config_json"
  | "transformation_history_json"
  | "data_profile_json"
  | "data_diagnosis_json";

export interface PerClassMetricRow {
  class_index?: number;
  label: string;
  support: number;
  precision: number;
  recall: number;
  f1: number;
}

export interface RunDiagnostics {
  type: "confusion_matrix" | "residual_plot" | "no_satisfactory_model";
  labels?: string[];
  matrix?: number[][];
  per_class_metrics?: PerClassMetricRow[];
  y_true_sample?: number[];
  y_pred_sample?: number[];
  residuals_sample?: number[];
  residual_mean?: number;
  residual_std?: number;
  residual_summary?: Record<string, unknown>;
  generalization?: GeneralizationEvaluation;
  calibration?: {
    config?: {
      enabled?: boolean;
      method?: string;
      reason?: string;
      dev_raw?: Record<string, unknown> | null;
      dev_calibrated?: Record<string, unknown> | null;
    };
    test_calibration?: Record<string, unknown>;
  };
  regression_uncertainty?: {
    available?: boolean;
    nominal_coverage?: number;
    lower_offset?: number;
    upper_offset?: number;
    residual_std?: number;
    symmetric_half_width_80?: number;
    calibration_note?: string;
  };
  perturbation_stability?: {
    available?: boolean;
    stable?: boolean;
    prediction_agreement?: number;
    normalized_shift?: number;
    warning?: string | null;
  };
  training_serving_parity?: {
    passed: boolean;
    checked_samples: number;
    label_match_rate?: number;
    max_feature_diff?: number;
    max_prob_diff?: number;
    transformed_feature_count?: number;
    blocking_reasons?: string[];
    warnings?: string[];
  };
  group_leakage_audit?: {
    group_column?: string | null;
    critical_leakage_detected?: boolean;
    exact_duplicate_rows?: number;
    near_duplicate_count?: number;
    split_overlap_count?: number;
    warnings?: string[];
  };
  reliability_validation?: {
    reliability_passed: boolean;
    approval_state: string;
    blocking_issues: string[];
    warnings: string[];
  };
  approval_eligibility?: {
    eligible: boolean;
    approval_state: string;
    blocking_issues: string[];
    warnings: string[];
    rejected_reason?: string;
  };
  resource_report?: {
    wall_clock_seconds?: number;
    cpu_seconds?: number;
    estimator_fits_total?: number;
    sigxcpu_observed?: boolean;
    max_candidates?: number;
    max_tuning_trials?: number;
  };
  model_version?: string | null;
  pipeline_version?: string | null;
}

export interface ShapExplanations {
  available: boolean;
  method?: string;
  reason?: string;
  sample_size?: number;
  feature_importances: Array<{ feature: string; mean_abs_shap: number }>;
  class_importances?: Record<string, Array<{ feature: string; mean_abs_shap: number }>>;
}

export interface RunResponse {
  id: string;
  dataset_id: string;
  configuration_id: string;
  objective: string;
  status: RunStatus;
  cancel_requested: boolean;
  current_stage: string;
  plan: string[];
  budget: RunBudget;
  consumed_budget: ConsumedBudget;
  candidates: CandidateResult[];
  best_candidate?: CandidateResult | null;
  llm_usage: Record<string, unknown>;
  stop_reason?: string | null;
  error_message?: string | null;
  test_metrics?: Record<string, number | null> | null;
  diagnostics?: RunDiagnostics | null;
  explanations?: ShapExplanations | null;
  mlflow_run_id?: string | null;
  finalized_at?: string | null;
  approved_model_id?: string | null;
  approval_state?: string | null;
  approval_eligibility?: {
    eligible: boolean;
    approval_state: string;
    blocking_issues: string[];
    warnings: string[];
    rejected_reason?: string;
  } | null;
  model_version?: string | null;
  pipeline_version?: string | null;
  available_exports?: string[];
  agent_state?: AgentRunState | null;
  created_at: string;
  started_at?: string | null;
  completed_at?: string | null;
}

export interface ApprovedModelResponse {
  id: string;
  run_id: string;
  dataset_id: string;
  modality?: string;
  model_family: string;
  task_type: TaskType;
  primary_metric: PrimaryMetric;
  input_schema: Array<{ name: string; dtype: string }>;
  test_metrics: Record<string, number | null>;
  approved_at: string;
  model_version?: string | null;
  pipeline_version?: string | null;
  calibration_applied?: boolean;
  reliability_summary?: {
    reliability_passed?: boolean;
    approval_state?: string;
    parity_passed?: boolean;
    warnings?: string[];
  } | null;
}

export interface PredictResponse {
  model_id: string;
  task_type: TaskType;
  predictions: Array<string | number>;
  probabilities?: Array<Record<string, number>> | null;
  decision_scores?: Array<Record<string, number>> | null;
  preprocessed_image_data_url?: string | null;
  prediction_intervals?: Array<{ lower: number; upper: number; nominal_coverage: number }> | null;
  validation_warnings?: string[];
  reliability_warnings?: string[];
  ood_detected?: boolean;
  abstain_recommended?: boolean;
  confidence_status?: string | null;
  model_version?: string | null;
  pipeline_version?: string | null;
  calibration_applied?: boolean;
  local_explanation?: {
    available: boolean;
    contributions: Array<{ feature: string; contribution: number }>;
  } | null;
}

export type CapabilityCategory =
  | "cleaning"
  | "numerical"
  | "categorical"
  | "image"
  | "imbalance"
  | "augmentation"
  | "feature_engineering"
  | "feature_selection"
  | "dimensionality_reduction";

export type OperationMode =
  | "fitted_transform"
  | "training_only_resampling"
  | "diagnostic_only";

export interface CapabilityDescriptor {
  name: string;
  category: CapabilityCategory;
  operation_mode?: OperationMode;
  description: string;
  supported_modalities: string[];
  supported_feature_types: string[];
  applicable_issues: string[];
  parameters_schema: Record<string, unknown>;
  preconditions: string[];
  compatibility_restrictions: string[];
  requires_fit: boolean;
  destructive: boolean;
  requires_justification: boolean;
  estimated_cost: Record<string, unknown>;
  training_behavior: string;
  inference_behavior: string;
}

export interface PipelineStepSpec {
  step_id?: string | null;
  operation: string;
  columns?: string[] | null;
  params?: Record<string, unknown>;
  justification?: string | null;
}

export interface PreprocessingPipelineSpec {
  version: string;
  name?: string | null;
  task_type?: string | null;
  steps: PipelineStepSpec[];
  image_config?: Record<string, unknown> | null;
  resource_limits?: Record<string, unknown> | null;
  random_seed: number;
}

export interface StepExecutionStats {
  step_id: string;
  operation: string;
  category: string;
  operation_mode?: OperationMode;
  parameters: Record<string, unknown>;
  justification?: string | null;
  input_shape: number[];
  output_shape: number[];
  missing_before: number;
  missing_after: number;
  invalid_before: number;
  invalid_after: number;
  affected_records: number;
  generated_samples?: number;
  removed_samples?: number;
  class_counts_before?: Record<string, number>;
  class_counts_after?: Record<string, number>;
  imbalance_ratio_before?: number | null;
  imbalance_ratio_after?: number | null;
  removed_features: string[];
  modified_features: string[];
  added_features: string[];
  distribution_changes: Record<string, Record<string, unknown>>;
  execution_time_seconds: number;
  cpu_time_seconds?: number;
  memory_bytes_before: number;
  memory_bytes_after: number;
  peak_traced_memory_bytes: number;
  explained_variance_ratio?: number | null;
  synthetic_constraint_violations?: number;
  selection_criterion?: string | null;
  retained_features?: string[];
}

export interface TransformationValidationReport {
  pipeline_version_id: string;
  spec_hash: string;
  cache_key_fingerprint?: string | null;
  dataset_id?: string | null;
  configuration_id?: string | null;
  analysis_scope: "training_split_only";
  predictive_utility_evaluated: boolean;
  predictive_note: string;
  cache_hit: boolean;
  is_baseline: boolean;
  rolled_back: boolean;
  rollback_reason?: string | null;
  input_shape: number[];
  output_shape: number[];
  total_samples_before?: number;
  total_samples_after?: number;
  generated_samples?: number;
  removed_samples?: number;
  feature_names_in: string[];
  feature_names_out: string[];
  total_missing_before: number;
  total_missing_after: number;
  total_invalid_before: number;
  total_invalid_after: number;
  total_execution_time_seconds: number;
  total_cpu_time_seconds?: number;
  estimated_memory_bytes: number;
  resource_estimate: Record<string, unknown>;
  duplicate_and_contradiction_audit: Record<string, unknown>;
  class_counts_before?: Record<string, number>;
  class_counts_after?: Record<string, number>;
  imbalance_ratio_before?: number | null;
  imbalance_ratio_after?: number | null;
  sample_lineage_count?: number;
  sample_weights_applied?: boolean;
  class_weights?: Record<string, number>;
  image_preprocessing_summary?: Record<string, unknown> | null;
  steps: StepExecutionStats[];
}

export interface PreprocessingCapabilitiesResponse {
  dataset_id: string;
  configuration_id: string;
  modality: string;
  capabilities: CapabilityDescriptor[];
  recommended_by_issue: Array<{
    issue: string;
    severity: string;
    affected: string[];
    candidate_operations: string[];
    note: string;
  }>;
  feature_columns: string[];
  numeric_columns: string[];
  categorical_columns: string[];
  text_columns: string[];
}

export interface VersionedPreprocessingResponse {
  version_id: string;
  dataset_id: string;
  configuration_id: string;
  created_at: string;
  is_active: boolean;
  is_baseline: boolean;
  spec: PreprocessingPipelineSpec;
  validation_report: TransformationValidationReport;
  artifact_path?: string | null;
}
