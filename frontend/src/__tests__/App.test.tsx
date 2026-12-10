import { fireEvent, render, screen, waitFor } from "@testing-library/react";
import { beforeEach, describe, expect, it, vi } from "vitest";
import App from "../App";
import { ActiveRunScreen } from "../screens/ActiveRunScreen";
import { ApprovedModelsScreen } from "../screens/ApprovedModelsScreen";
import { RunResultsScreen } from "../screens/RunResultsScreen";
import type {
  ApprovedModelResponse,
  DatasetConfigurationResponse,
  DatasetResponse,
  RunResponse,
} from "../types/api";

const mockDataset: DatasetResponse = {
  id: "ds-1",
  name: "churn.csv",
  file_size_bytes: 1024,
  num_rows: 40,
  num_columns: 3,
  profile: {
    num_rows: 40,
    num_columns: 3,
    duplicate_rows: 0,
    warnings: [],
    columns: [
      { name: "x1", dtype: "float64", inferred_type: "numeric", missing_count: 0, missing_ratio: 0, unique_count: 40, unique_ratio: 1 },
      { name: "cat", dtype: "object", inferred_type: "categorical", missing_count: 0, missing_ratio: 0, unique_count: 2, unique_ratio: 0.05 },
      { name: "target", dtype: "int64", inferred_type: "numeric", missing_count: 0, missing_ratio: 0, unique_count: 2, unique_ratio: 0.05 },
    ],
  },
  created_at: "2026-12-05T09:50:00Z",
};

const mockConfig: DatasetConfigurationResponse = {
  id: "cfg-1",
  dataset_id: "ds-1",
  target_column: "target",
  task_type: "classification",
  primary_metric: "f1",
  excluded_columns: [],
  feature_columns: ["x1", "cat"],
  split_strategy: "stratified",
  test_size: 0.2,
  val_size: 0.2,
  random_seed: 42,
  train_rows: 24,
  val_rows: 8,
  test_rows: 8,
  warnings: [],
  created_at: "2026-12-05T09:51:00Z",
};

const mockRunningRun: RunResponse = {
  id: "run-12345678",
  dataset_id: "ds-1",
  configuration_id: "cfg-1",
  objective: "Predict churn",
  status: "running",
  cancel_requested: false,
  current_stage: "training",
  plan: ["Baseline", "Random Forest"],
  budget: { max_candidates: 8, max_tuning_trials: 20, max_llm_calls: 15, max_wall_clock_seconds: 300 },
  consumed_budget: { candidates_run: 1, tuning_trials_used: 1, llm_calls_used: 1, elapsed_seconds: 1.0 },
  candidates: [
    {
      candidate_id: "cand_0_dummy_baseline",
      model_family: "dummy_baseline",
      is_baseline: true,
      preprocessing: { numeric_impute: "median", scale_numeric: true, categorical_encode: "onehot" },
      hyperparameters: {},
      n_trials: 1,
      cv_mean_score: 0.5,
      cv_std_score: 0.05,
      val_metrics: { f1: 0.5, accuracy: 0.5 },
      primary_val_score: 0.5,
      fit_time_seconds: 0.1,
    },
  ],
  best_candidate: null,
  llm_usage: { calls: 1 },
  created_at: "2026-12-05T09:59:00Z",
};

const mockRunCompleted: RunResponse = {
  ...mockRunningRun,
  status: "completed",
  current_stage: "completed",
  consumed_budget: { candidates_run: 2, tuning_trials_used: 5, llm_calls_used: 3, elapsed_seconds: 2.1 },
  candidates: [
    ...mockRunningRun.candidates,
    {
      candidate_id: "cand_1_random_forest",
      model_family: "random_forest",
      is_baseline: false,
      preprocessing: { numeric_impute: "median", scale_numeric: true, categorical_encode: "onehot" },
      hyperparameters: { n_estimators: 100 },
      n_trials: 4,
      cv_mean_score: 0.85,
      cv_std_score: 0.02,
      val_metrics: { f1: 0.86, accuracy: 0.88 },
      primary_val_score: 0.86,
      fit_time_seconds: 0.4,
    },
  ],
  best_candidate: {
    candidate_id: "cand_1_random_forest",
    model_family: "random_forest",
    is_baseline: false,
    preprocessing: { numeric_impute: "median", scale_numeric: true, categorical_encode: "onehot" },
    hyperparameters: { n_estimators: 100 },
    n_trials: 4,
    cv_mean_score: 0.85,
    cv_std_score: 0.02,
    val_metrics: { f1: 0.86, accuracy: 0.88 },
    primary_val_score: 0.86,
    fit_time_seconds: 0.4,
  },
  stop_reason: "Done.",
  test_metrics: { f1: 0.84, accuracy: 0.87 },
  diagnostics: { type: "confusion_matrix", labels: ["no", "yes"], matrix: [[10, 1], [2, 9]] },
  explanations: {
    available: true,
    method: "TreeExplainer",
    feature_importances: [{ feature: "x1", mean_abs_shap: 0.42 }],
  },
  mlflow_run_id: "mlf-123",
  finalized_at: "2026-12-05T10:00:00Z",
  approved_model_id: null,
};

const mockApprovedModel: ApprovedModelResponse = {
  id: "model-abc12345",
  run_id: "run-12345678",
  dataset_id: "ds-1",
  model_family: "random_forest",
  task_type: "classification",
  primary_metric: "f1",
  input_schema: [
    { name: "x1", dtype: "numeric" },
    { name: "cat", dtype: "categorical" },
  ],
  test_metrics: { f1: 0.84 },
  approved_at: "2026-12-05T10:05:00Z",
};

describe("Phase 5 & 6 Frontend Integration", () => {
  beforeEach(() => {
    vi.restoreAllMocks();
  });

  it("executes upload, configure, and start run workflow", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch");
    fetchMock.mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.endsWith("/runs/providers")) {
        return new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url.endsWith("/datasets")) {
        return new Response(JSON.stringify(mockDataset), { status: 201, headers: { "Content-Type": "application/json" } });
      }
      if (url.endsWith("/configure")) {
        return new Response(JSON.stringify(mockConfig), { status: 201, headers: { "Content-Type": "application/json" } });
      }
      if (url.endsWith("/runs")) {
        return new Response(JSON.stringify(mockRunningRun), { status: 201, headers: { "Content-Type": "application/json" } });
      }
      return new Response(JSON.stringify(mockRunningRun), { status: 200, headers: { "Content-Type": "application/json" } });
    });

    render(<App />);
    const fileInput = screen.getByLabelText("Dataset File (.csv or .zip)");
    const file = new File(["x1,cat,target\n1,A,0\n"], "churn.csv", { type: "text/csv" });
    fireEvent.change(fileInput, { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload & Profile Dataset" }));

    await waitFor(() => {
      expect(screen.getByText("2. Configure Task, Splits & Budget")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Validate & Lock Splits" }));
    await waitFor(() => {
      expect(screen.getByText(/Splits locked/i)).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Start AutoML Run" }));
    await waitFor(() => {
      expect(screen.getByRole("heading", { name: "Active Run" })).toBeInTheDocument();
      expect(screen.getByText("cand_0_dummy_baseline")).toBeInTheDocument();
    });
  });

  it("handles two-step cancellation confirmation on ActiveRunScreen", async () => {
    const onRunUpdated = vi.fn();
    const cancelledRun: RunResponse = { ...mockRunningRun, status: "cancelled", cancel_requested: true };
    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(JSON.stringify(mockRunningRun), { status: 200, headers: { "Content-Type": "application/json" } })
      )
      .mockResolvedValueOnce(
        new Response(JSON.stringify(cancelledRun), { status: 200, headers: { "Content-Type": "application/json" } })
      );

    render(
      <ActiveRunScreen run={mockRunningRun} onRunUpdated={onRunUpdated} onViewResults={vi.fn()} />
    );

    fireEvent.click(screen.getByRole("button", { name: "Cancel Run" }));
    expect(screen.getByRole("button", { name: "Confirm Cancel" })).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Confirm Cancel" }));
    await waitFor(() => {
      expect(onRunUpdated).toHaveBeenCalledWith(cancelledRun);
    });
  });

  it("separates validation and test metrics and requires confirmation before approval", async () => {
    const onApproved = vi.fn();
    vi.spyOn(globalThis, "fetch").mockResolvedValueOnce(
      new Response(JSON.stringify(mockApprovedModel), {
        status: 200,
        headers: { "Content-Type": "application/json" },
      })
    );

    render(
      <RunResultsScreen
        run={mockRunCompleted}
        onApproved={onApproved}
        onGoToApprovedModels={vi.fn()}
      />
    );

    expect(screen.getByText("Validation Metrics (Model Selection)")).toBeInTheDocument();
    expect(screen.getByText("Held-Out Test Metrics (Final Evaluation)")).toBeInTheDocument();
    expect(screen.getByText("SHAP Feature Explanations")).toBeInTheDocument();

    fireEvent.click(screen.getByRole("button", { name: "Approve Model for Prediction" }));
    fireEvent.click(screen.getByRole("button", { name: "Confirm Approval" }));
    await waitFor(() => {
      expect(onApproved).toHaveBeenCalledWith(mockApprovedModel);
    });
  });

  it("submits prediction form on Approved Models screen", async () => {
    const fetchMock = vi.spyOn(globalThis, "fetch");
    fetchMock
      .mockResolvedValueOnce(
        new Response(JSON.stringify([mockApprovedModel]), {
          status: 200,
          headers: { "Content-Type": "application/json" },
        })
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            model_id: mockApprovedModel.id,
            task_type: "classification",
            predictions: ["yes"],
            probabilities: [{ no: 0.15, yes: 0.85 }],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      );

    render(<App />);
    fireEvent.click(screen.getByRole("button", { name: "Approved Models" }));

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Predict" })).toBeInTheDocument();
    });

    fireEvent.change(screen.getByLabelText(/x1/i), { target: { value: "5.2" } });
    fireEvent.change(screen.getByLabelText(/cat/i), { target: { value: "A" } });
    fireEvent.click(screen.getByRole("button", { name: "Predict" }));

    await waitFor(() => {
      expect(screen.getByText("yes")).toBeInTheDocument();
      expect(screen.getByText(/yes: 85.0%/i)).toBeInTheDocument();
    });
  });

  it("renders Data Scientist EDA findings and Data Pipeline diffs across screens", async () => {
    const edaDataset: DatasetResponse = {
      ...mockDataset,
      profile: {
        ...mockDataset.profile,
        eda_report: {
          discrepancies: [
            {
              code: "high_collinearity",
              severity: "medium",
              count: 1,
              summary: "Detected 1 strongly collinear pair.",
              suggested_strategy: "Apply collinearity pruning or selection.",
            },
          ],
        },
      },
    };
    const dataCentricRun: RunResponse = {
      ...mockRunCompleted,
      best_candidate: {
        ...mockRunCompleted.best_candidate!,
        preprocessing: {
          numeric_impute: "median",
          scale_numeric: true,
          scaler: "robust",
          categorical_encode: "frequency",
          drop_constant_nzv: true,
          augmentation: "minority_jitter",
        },
      },
      candidates: [
        ...mockRunCompleted.candidates.slice(0, 1),
        {
          ...mockRunCompleted.candidates[1],
          preprocessing: {
            numeric_impute: "median",
            scale_numeric: true,
            scaler: "robust",
            categorical_encode: "frequency",
            drop_constant_nzv: true,
            augmentation: "minority_jitter",
          },
        },
      ],
    };

    const fetchMock = vi.spyOn(globalThis, "fetch");
    fetchMock.mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.endsWith("/runs/providers")) {
        return new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url.endsWith("/datasets")) {
        return new Response(JSON.stringify(edaDataset), { status: 201, headers: { "Content-Type": "application/json" } });
      }
      return new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } });
    });

    render(<App />);
    const fileInput = screen.getByLabelText("Dataset File (.csv or .zip)");
    const file = new File(["x1,cat,target\n1,A,0\n"], "churn.csv", { type: "text/csv" });
    fireEvent.change(fileInput, { target: { files: [file] } });
    fireEvent.click(screen.getByRole("button", { name: "Upload & Profile Dataset" }));

    await waitFor(() => {
      expect(screen.getByText("Data Scientist EDA Findings:")).toBeInTheDocument();
      expect(screen.getByText(/Detected 1 strongly collinear pair\./)).toBeInTheDocument();
    });

    render(
      <RunResultsScreen
        run={dataCentricRun}
        onApproved={vi.fn()}
        onGoToApprovedModels={vi.fn()}
      />
    );
    expect(screen.getByText("Winning Data-Centric Pipeline:")).toBeInTheDocument();
    expect(screen.getAllByText(/drop_nzv, scaler=robust, cat=frequency, aug=minority_jitter/).length).toBeGreaterThanOrEqual(1);
    expect(screen.getByText(/training-only augmentation is automatically omitted at serving/i)).toBeInTheDocument();
  });

  it("renders Phase 1 split modes and structured training-only diagnosis findings", async () => {
    const { NewRunScreen } = await import("../screens/NewRunScreen");
    const diagConfig: DatasetConfigurationResponse = {
      ...mockConfig,
      split_strategy: "group_aware",
      group_column: "cat",
      data_diagnosis: {
        dataset_id: "ds-1",
        configuration_id: "cfg-1",
        modality: "tabular",
        task_type: "classification",
        target_column: "target",
        analysis_scope: "training_split_only",
        training_samples_analyzed: 24,
        feature_count: 2,
        test_set_isolated: true,
        contradictory_samples: { contradictory_groups: 1, contradictory_rows: 2, contradictory_ratio: 0.08 },
        missing_and_invalid_summary: {},
        duplicates_summary: {},
        correlation_and_redundancy: {},
        predictive_relationships: {},
        findings: [
          {
            issue: "contradictory_samples",
            severity: "high",
            evidence: { contradictory_groups: 1, contradictory_rows: 2 },
            affected: ["target", "x1"],
            impact: "Identical feature profiles carry conflicting labels.",
            recommended_strategies: ["Audit noisy labels cleanly."],
          },
        ],
      },
    };

    render(
      <NewRunScreen
        dataset={mockDataset}
        configuration={diagConfig}
        onDatasetUploaded={vi.fn()}
        onConfigured={vi.fn()}
        onRunCreated={vi.fn()}
      />
    );

    expect(screen.getByRole("option", { name: /Group-Aware/i })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /Chronological/i })).toBeInTheDocument();
    expect(screen.getByRole("option", { name: /Predefined Split/i })).toBeInTheDocument();
    expect(screen.getByText(/Training-Only Data Diagnosis/i)).toBeInTheDocument();
    expect(screen.getByText("contradictory_samples")).toBeInTheDocument();
    expect(screen.getByText(/Audit noisy labels cleanly/i)).toBeInTheDocument();

    const fetchMock = vi.spyOn(globalThis, "fetch");
    fetchMock.mockImplementation(async (input) => {
      const url = typeof input === "string" ? input : input instanceof Request ? input.url : String(input);
      if (url.endsWith("/runs/providers")) {
        return new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } });
      }
      if (url.endsWith("/preprocessing/capabilities")) {
        return new Response(
          JSON.stringify({
            dataset_id: "ds-1",
            configuration_id: "cfg-1",
            modality: "tabular",
            capabilities: [
              {
                name: "invalid_value_clean",
                category: "cleaning",
                operation_mode: "fitted_transform",
                description: "Clean invalid values",
                supported_modalities: ["tabular"],
                supported_feature_types: ["numeric"],
                applicable_issues: ["invalid_values"],
                parameters_schema: {},
                preconditions: [],
                compatibility_restrictions: [],
                requires_fit: true,
                destructive: false,
                requires_justification: false,
                estimated_cost: {},
                training_behavior: "train",
                inference_behavior: "serve",
              },
            ],
            recommended_by_issue: [
              {
                issue: "contradictory_samples",
                severity: "high",
                affected: ["target"],
                candidate_operations: ["deduplicate_training"],
                note: "Inspect before cleaning.",
              },
            ],
            feature_columns: ["x1", "cat"],
            numeric_columns: ["x1"],
            categorical_columns: ["cat"],
            text_columns: [],
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        );
      }
      if (url.endsWith("/preprocessing/apply")) {
        return new Response(
          JSON.stringify({
            version_id: "v1_abc",
            dataset_id: "ds-1",
            configuration_id: "cfg-1",
            created_at: "2026-12-08T14:30:00Z",
            is_active: true,
            is_baseline: false,
            spec: { version: "v1", steps: [], random_seed: 42 },
            validation_report: {
              pipeline_version_id: "v1_abc",
              spec_hash: "abc",
              analysis_scope: "training_split_only",
              predictive_utility_evaluated: false,
              predictive_note: "Evaluated in Phase 4.",
              cache_hit: false,
              is_baseline: false,
              rolled_back: false,
              input_shape: [24, 2],
              output_shape: [24, 2],
              feature_names_in: ["x1", "cat"],
              feature_names_out: ["x1", "cat"],
              total_missing_before: 2,
              total_missing_after: 0,
              total_invalid_before: 1,
              total_invalid_after: 0,
              total_execution_time_seconds: 0.01,
              estimated_memory_bytes: 512,
              resource_estimate: {},
              duplicate_and_contradiction_audit: {},
              imbalance_ratio_before: 3.0,
              imbalance_ratio_after: 1.5,
              sample_lineage_count: 10,
              total_cpu_time_seconds: 0.012,
              cache_key_fingerprint: "fp1234567890abcd",
              steps: [
                {
                  step_id: "step_0",
                  operation: "invalid_value_clean",
                  category: "cleaning",
                  operation_mode: "fitted_transform",
                  parameters: {},
                  input_shape: [24, 2],
                  output_shape: [24, 2],
                  missing_before: 2,
                  missing_after: 0,
                  invalid_before: 1,
                  invalid_after: 0,
                  affected_records: 2,
                  generated_samples: 4,
                  removed_samples: 0,
                  removed_features: [],
                  modified_features: ["x1"],
                  added_features: [],
                  distribution_changes: {},
                  execution_time_seconds: 0.004,
                  cpu_time_seconds: 0.003,
                  memory_bytes_before: 512,
                  memory_bytes_after: 512,
                  peak_traced_memory_bytes: 1024,
                  explained_variance_ratio: 0.92,
                },
              ],
            },
          }),
          { status: 201, headers: { "Content-Type": "application/json" } }
        );
      }
      return new Response(JSON.stringify([]), { status: 200, headers: { "Content-Type": "application/json" } });
    });

    fireEvent.click(screen.getByRole("button", { name: "Inspect Preprocessing Capabilities" }));
    await waitFor(() => {
      expect(screen.getByText(/Preprocessing Capability Registry/i)).toBeInTheDocument();
      expect(screen.getByText("deduplicate_training")).toBeInTheDocument();
    });

    fireEvent.click(screen.getByRole("button", { name: "Validate Cleaning Pipeline (Train Only)" }));
    await waitFor(() => {
      expect(screen.getByText(/Version v1_abc \(training_split_only\)/i)).toBeInTheDocument();
      expect(screen.getByText(/missing 2→0, invalid 1→0/i)).toBeInTheDocument();
      expect(screen.getByText(/imbalance: 3\.00 → 1\.50/i)).toBeInTheDocument();
      expect(screen.getByText(/lineage records: 10/i)).toBeInTheDocument();
    });
  });

  it("renders Phase 4 prioritized issues, hypothesis, error diagnosis, and preprocessing leaderboard", () => {
    vi.spyOn(globalThis, "fetch").mockResolvedValue(
      new Response(JSON.stringify(mockRunningRun), { status: 200, headers: { "Content-Type": "application/json" } })
    );

    const phase4Run: RunResponse = {
      ...mockRunCompleted,
      agent_state: {
        baseline_candidate_id: "cand_1_random_forest",
        raw_baseline_candidate_id: "cand_0_dummy_baseline",
        best_candidate_id: "cand_1_random_forest",
        accepted_operations: ["median_impute", "robust_scale"],
        rejected_operations: ["pca_reduce"],
        resolved_issues: ["missing_values"],
        unresolved_issues: ["high_dimensionality"],
        termination_category: "success",
        termination_reason: "Completed preprocessing optimization cleanly.",
        last_corrective_action: "Rolled back pca_reduce after validation drop.",
        prioritized_issues: [
          {
            issue_id: "iss-1",
            issue: "missing_values",
            severity: "high",
            priority_score: 0.9,
            evidence: "12 missing cells in x1",
            affected_features: ["x1"],
            candidate_operations: ["median_impute", "missing_indicator"],
            status: "resolved",
          },
        ],
        current_hypothesis: {
          identified_problem: "outliers",
          supporting_evidence: "High kurtosis on x1",
          proposed_operation: "robust_scale",
          affected_target: "x1",
          expected_improvement: "Stabilize linear margins",
          acceptance_criteria: "Gain >= 0.005 without excess CV std",
          rejection_criteria: "Rollback if val score drops",
        },
        error_diagnosis: {
          error_regime: "overfitting",
          summary_hypotheses: ["overfitting"],
          train_vs_val_gap: 0.08,
          corrective_suggestions: [
            { operation: "select_kbest", rationale: "Reduce redundant feature variance." },
          ],
        },
        transformation_history: [
          {
            experiment_id: "exp-1",
            candidate_id: "cand_1_random_forest",
            pipeline_fingerprint: "fp-1",
            reference_estimator: "logistic_regression",
            operations: ["median_impute", "robust_scale"],
            before_after_stats: { input_shape: [24, 2], output_shape: [24, 3], total_missing_before: 12, total_missing_after: 0 },
            val_score: 0.86,
            cv_mean_score: 0.85,
            cv_std_score: 0.02,
            improvement_over_baseline: 0.12,
            transformation_complexity: 2,
            acceptance_status: "accepted",
            acceptance_reason: "Improved validation f1 by +0.1200",
          },
          {
            experiment_id: "exp-2",
            candidate_id: "cand_2_pca",
            pipeline_fingerprint: "fp-2",
            reference_estimator: "logistic_regression",
            operations: ["median_impute", "pca_reduce"],
            before_after_stats: { input_shape: [24, 2], output_shape: [24, 1], total_missing_before: 12, total_missing_after: 0 },
            val_score: 0.71,
            cv_mean_score: 0.70,
            cv_std_score: 0.04,
            improvement_over_baseline: -0.03,
            transformation_complexity: 3,
            acceptance_status: "rolled_back",
            acceptance_reason: "Degraded validation f1; rolled back.",
          },
        ],
      },
    };

    render(
      <ActiveRunScreen
        run={phase4Run}
        onRunUpdated={vi.fn()}
        onViewResults={vi.fn()}
      />
    );

    expect(screen.getByText("Data-Centric Pipeline Progress")).toBeInTheDocument();
    expect(screen.getByText("Prioritized Data Issues")).toBeInTheDocument();
    expect(screen.getByText("Preprocessing Experiment Leaderboard")).toBeInTheDocument();
    expect(screen.getByText(/median_impute → robust_scale/i)).toBeInTheDocument();
    expect(screen.getByText("rolled_back")).toBeInTheDocument();
    expect(screen.getByText(/Completed preprocessing optimization cleanly/i)).toBeInTheDocument();

    render(
      <RunResultsScreen
        run={phase4Run}
        onApproved={vi.fn()}
        onGoToApprovedModels={vi.fn()}
      />
    );
    expect(screen.getByText("Data-Centric Experiment Outcome:")).toBeInTheDocument();
    expect(screen.getAllByText(/median_impute → pca_reduce/i).length).toBeGreaterThanOrEqual(1);
  });

  it("displays Phase 5 parity, reliability gates, per-class metrics, exports, and OOD inference warnings", async () => {
    const blockedRun: RunResponse = {
      ...mockRunCompleted,
      id: "run-p5-blocked",
      approval_state: "reliability_validation_failed",
      model_version: "model-runp5",
      pipeline_version: "cand_1_random_forest",
      available_exports: [
        "report_md",
        "report_json",
        "model_bundle",
        "fitted_preprocessing",
        "reliability_report",
        "resource_report",
        "processed_train_csv",
        "processed_val_csv",
        "processed_test_csv",
      ],
      diagnostics: {
        type: "confusion_matrix",
        labels: ["0", "1"],
        matrix: [[10, 1], [1, 8]],
        per_class_metrics: [
          { class_index: 0, label: "0", support: 11, precision: 0.9091, recall: 0.9091, f1: 0.9091 },
          { class_index: 1, label: "1", support: 9, precision: 0.8889, recall: 0.8889, f1: 0.8889 },
        ],
        calibration: { config: { enabled: true, method: "sigmoid" } },
        perturbation_stability: { available: true, stable: true, prediction_agreement: 0.95 },
        training_serving_parity: { passed: false, checked_samples: 8, blocking_reasons: ["prob mismatch"] },
        reliability_validation: {
          reliability_passed: false,
          approval_state: "reliability_validation_failed",
          blocking_issues: ["Training-serving parity failure: prob mismatch"],
          warnings: [],
        },
        approval_eligibility: {
          eligible: false,
          approval_state: "reliability_validation_failed",
          blocking_issues: ["Training-serving parity failure: prob mismatch"],
          warnings: [],
        },
        resource_report: {
          cpu_seconds: 1.4,
          wall_clock_seconds: 2.1,
          estimator_fits_total: 12,
        },
      },
    };

    render(
      <RunResultsScreen
        run={blockedRun}
        onApproved={vi.fn()}
        onGoToApprovedModels={vi.fn()}
      />
    );

    expect(screen.getByText(/Reliability, Calibration & Training-Serving Parity/i)).toBeInTheDocument();
    expect(screen.getByText(/Per-Class Held-Out Test Metrics/i)).toBeInTheDocument();
    expect(screen.getByText("FAILED")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Approve Model for Prediction" })).toBeDisabled();
    expect(screen.getByRole("link", { name: "Fitted Preprocessing (.joblib)" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Processed Test (.csv)" })).toBeInTheDocument();

    vi.spyOn(globalThis, "fetch")
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify([
            {
              ...mockApprovedModel,
              model_version: "model-v5",
              pipeline_version: "cand_1_random_forest",
              calibration_applied: true,
              reliability_summary: { reliability_passed: true, approval_state: "approved", warnings: ["Borderline calibration"] },
            },
          ]),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      )
      .mockResolvedValueOnce(
        new Response(
          JSON.stringify({
            model_id: "model-abc12345",
            task_type: "classification",
            predictions: ["yes"],
            probabilities: [{ no: 0.42, yes: 0.58 }],
            ood_detected: true,
            abstain_recommended: false,
            confidence_status: "out_of_distribution",
            model_version: "model-v5",
            pipeline_version: "cand_1_random_forest",
            calibration_applied: true,
            reliability_warnings: ["Input lies outside training feature distribution: extreme feature values (x1)."],
            local_explanation: { available: true, contributions: [{ feature: "x1", contribution: 0.35 }] },
          }),
          { status: 200, headers: { "Content-Type": "application/json" } }
        )
      );

    render(<ApprovedModelsScreen />);
    await waitFor(() => {
      expect(screen.getByText(/Borderline calibration/i)).toBeInTheDocument();
    });
    fireEvent.change(screen.getByLabelText(/x1/i), { target: { value: "9999" } });
    fireEvent.change(screen.getByLabelText(/cat/i), { target: { value: "A" } });
    fireEvent.click(screen.getByRole("button", { name: "Predict" }));

    await waitFor(() => {
      expect(screen.getByText(/Out-of-Distribution Warning:/i)).toBeInTheDocument();
      expect(screen.getByText(/Top Local Feature Contributions/i)).toBeInTheDocument();
      expect(screen.getByText(/x1: \+0.3500/i)).toBeInTheDocument();
    });
  });
});
