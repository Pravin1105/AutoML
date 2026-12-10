import React, { useState } from "react";
import { approveRun, getArtifactDownloadUrl, rejectRun } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { ApprovedModelResponse, RunResponse } from "../types/api";
import { formatPreprocessingDiff } from "../utils/preprocessing";

const EXPORT_LABELS: Record<string, string> = {
  report_md: "Report (.md)",
  report_json: "Report (.json)",
  model_bundle: "Complete Model (.joblib)",
  fitted_preprocessing: "Fitted Preprocessing (.joblib)",
  reliability_report: "Reliability Report (.json)",
  resource_report: "Resource Report (.json)",
  processed_train_csv: "Processed Train (.csv)",
  processed_val_csv: "Processed Validation (.csv)",
  processed_test_csv: "Processed Test (.csv)",
  augmented_train_csv: "Augmented Train (.csv)",
  preprocessing_config_json: "Preprocessing Config (.json)",
  transformation_history_json: "Transformation History (.json)",
  data_profile_json: "Data Profile (.json)",
  data_diagnosis_json: "Data Diagnosis (.json)",
};

interface RunResultsScreenProps {
  run: RunResponse;
  onApproved: (model: ApprovedModelResponse) => void;
  onGoToApprovedModels: () => void;
}

export const RunResultsScreen: React.FC<RunResultsScreenProps> = ({
  run,
  onApproved,
  onGoToApprovedModels,
}) => {
  const [confirmApprove, setConfirmApprove] = useState(false);
  const [approving, setApproving] = useState(false);
  const [rejecting, setRejecting] = useState(false);
  const [rejectedState, setRejectedState] = useState(run.approval_state === "rejected");
  const [error, setError] = useState<string | null>(null);

  const eligibility = run.approval_eligibility ?? run.diagnostics?.approval_eligibility;
  const parity = run.diagnostics?.training_serving_parity;
  const reliability = run.diagnostics?.reliability_validation;
  const isBlockedByReliability =
    (eligibility && !eligibility.eligible) ||
    run.approval_state === "reliability_validation_failed" ||
    run.approval_state === "no_satisfactory_model";
  const canApprove = Boolean(
    run.finalized_at &&
      run.best_candidate &&
      !run.approved_model_id &&
      !rejectedState &&
      !isBlockedByReliability
  );

  const handleApprove = async () => {
    setApproving(true);
    setError(null);
    try {
      const approved = await approveRun(run.id);
      onApproved(approved);
      setConfirmApprove(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Approval failed.");
    } finally {
      setApproving(false);
    }
  };

  const handleReject = async () => {
    setRejecting(true);
    setError(null);
    try {
      await rejectRun(run.id);
      setRejectedState(true);
      setConfirmApprove(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to record rejection.");
    } finally {
      setRejecting(false);
    }
  };

  const maxShap =
    run.explanations?.feature_importances.reduce(
      (acc, item) => Math.max(acc, item.mean_abs_shap),
      0
    ) || 1;

  const exportList =
    run.available_exports && run.available_exports.length > 0
      ? run.available_exports
      : ["report_md", "report_json", "model_bundle"];

  return (
    <div className="stack stack--lg">
      {error && (
        <div className="alert alert--error" role="alert">
          {error}
        </div>
      )}

      <section className="card stack">
        <div className="header-actions" style={{ justifyContent: "space-between" }}>
          <div className="header-context">
            <h2 className="card-title" style={{ margin: 0 }}>
              Run Results
            </h2>
            <StatusBadge status={run.status} />
            {run.approved_model_id ? (
              <StatusBadge status="approved" />
            ) : rejectedState ? (
              <span className="badge badge--failed">rejected</span>
            ) : run.approval_state ? (
              <span className="mono" style={{ fontSize: 12 }}>
                [{run.approval_state}]
              </span>
            ) : null}
          </div>

          <div className="header-actions">
            {run.approved_model_id ? (
              <button type="button" className="btn btn--primary" onClick={onGoToApprovedModels}>
                Open Approved Models
              </button>
            ) : !confirmApprove ? (
              <>
                <button
                  type="button"
                  className="btn btn--primary"
                  disabled={!canApprove}
                  onClick={() => setConfirmApprove(true)}
                  title={
                    isBlockedByReliability
                      ? "Approval blocked by reliability or parity checks."
                      : !canApprove
                        ? "Only finalized eligible models can be approved."
                        : undefined
                  }
                >
                  Approve Model for Prediction
                </button>
                {run.finalized_at && !rejectedState && (
                  <button
                    type="button"
                    className="btn"
                    disabled={rejecting}
                    onClick={handleReject}
                  >
                    {rejecting ? "Recording..." : "Reject Model"}
                  </button>
                )}
              </>
            ) : (
              <>
                <button
                  type="button"
                  className="btn btn--primary"
                  onClick={handleApprove}
                  disabled={approving}
                >
                  {approving ? "Approving..." : "Confirm Approval"}
                </button>
                <button type="button" className="btn" onClick={() => setConfirmApprove(false)}>
                  Cancel
                </button>
              </>
            )}
          </div>
        </div>

        <p className="card-subtitle">
          Objective: {run.objective}
          {run.stop_reason ? ` — ${run.stop_reason}` : ""}
        </p>

        {run.best_candidate ? (
          <div className="grid-4">
            <div className="metric-box">
              <div className="metric-label">Selected Model</div>
              <div className="mono">{run.best_candidate.model_family}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Validation Primary Score</div>
              <div className="metric-value">{run.best_candidate.primary_val_score.toFixed(4)}</div>
            </div>
            <div className="metric-box">
              <div className="metric-label">CV Mean (± Std)</div>
              <div className="mono">
                {run.best_candidate.cv_mean_score.toFixed(4)} (±
                {run.best_candidate.cv_std_score.toFixed(4)})
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">MLflow Run ID</div>
              <div className="mono" style={{ fontSize: 12 }}>
                {run.mlflow_run_id || "Not logged"}
              </div>
            </div>
          </div>
        ) : (
          <div className="alert alert--warning">No valid candidate model was completed for this run.</div>
        )}
        {run.agent_state && (
          <div className="alert alert--info stack">
            <div>
              <strong>Data-Centric Experiment Outcome:</strong>{" "}
              <span className="mono">
                {run.agent_state.termination_category ?? run.status}
              </span>
              {(run.agent_state.termination_reason || run.stop_reason) && (
                <> — {run.agent_state.termination_reason ?? run.stop_reason}</>
              )}
            </div>
            <div>
              <strong>Accepted Operations:</strong>{" "}
              <span className="mono">
                {(run.agent_state.accepted_operations ?? []).length > 0
                  ? run.agent_state.accepted_operations!
                      .map((op) => (typeof op === "string" ? op : op.operation))
                      .join(" → ")
                  : "None (baseline retained)"}
              </span>
              {(run.agent_state.rejected_operations ?? []).length > 0 && (
                <>
                  {" | "}
                  <strong>Rejected:</strong>{" "}
                  <span className="mono">
                    {run.agent_state.rejected_operations!
                      .map((op) => (typeof op === "string" ? op : op.operation))
                      .join(", ")}
                  </span>
                </>
              )}
            </div>
            {((run.agent_state.resolved_issues ?? []).length > 0 ||
              (run.agent_state.unresolved_issues ?? []).length > 0) && (
              <div>
                <strong>Resolved Issues:</strong>{" "}
                {(run.agent_state.resolved_issues ?? []).join(", ") || "None"}
                {" | "}
                <strong>Unresolved:</strong>{" "}
                {(run.agent_state.unresolved_issues ?? []).join(", ") || "None"}
              </div>
            )}
            {(run.agent_state.transformation_history?.length ?? 0) > 0 && (
              <div className="table-wrap">
                <table className="data-table">
                  <thead>
                    <tr>
                      <th>Experiment</th>
                      <th>Operations</th>
                      <th>Val Score</th>
                      <th>Δ Base</th>
                      <th>Complexity</th>
                      <th>Status</th>
                    </tr>
                  </thead>
                  <tbody>
                    {run.agent_state.transformation_history!.map((entry) => (
                      <tr key={entry.experiment_id}>
                        <td className="mono">{entry.candidate_id}</td>
                        <td className="mono">{entry.operations.length > 0 ? entry.operations.join(" → ") : "raw"}</td>
                        <td className="mono">{entry.val_score.toFixed(4)}</td>
                        <td className="mono">
                          {typeof entry.improvement_over_baseline === "number"
                            ? `${entry.improvement_over_baseline >= 0 ? "+" : ""}${entry.improvement_over_baseline.toFixed(4)}`
                            : "—"}
                        </td>
                        <td className="mono">{entry.transformation_complexity ?? 0}</td>
                        <td className="mono">{entry.acceptance_status}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}
          </div>
        )}
        {run.best_candidate && (
          <div className="alert alert--info">
            <strong>Winning Data-Centric Pipeline:</strong>{" "}
            <span className="mono">{formatPreprocessingDiff(run.best_candidate.preprocessing)}</span>
            {run.best_candidate.preprocessing.augmentation &&
              run.best_candidate.preprocessing.augmentation !== "none" && (
                <span> (training-only augmentation is automatically omitted at serving)</span>
              )}
          </div>
        )}
      </section>

      <div className="grid-2">
        <section className="card stack">
          <h3 className="card-title">Validation Metrics (Model Selection)</h3>
          {run.best_candidate ? (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Validation Value</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(run.best_candidate.val_metrics).map(([k, v]) => (
                    <tr key={k}>
                      <td className="mono">{k}</td>
                      <td className="mono">{v !== null ? v.toFixed(4) : "N/A"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="card-subtitle">No validation metrics recorded.</p>
          )}
  </section>

        <section className="card stack">
          <h3 className="card-title">Held-Out Test Metrics (Final Evaluation)</h3>
          {run.finalized_at && run.test_metrics ? (
            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Metric</th>
                    <th>Held-Out Test Value</th>
                  </tr>
                </thead>
                <tbody>
                  {Object.entries(run.test_metrics).map(([k, v]) => (
                    <tr key={k}>
                      <td className="mono">{k}</td>
                      <td className="mono">{v !== null ? v.toFixed(4) : "N/A"}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          ) : (
            <p className="card-subtitle">
              Held-out test evaluation has not been finalized for this run.
            </p>
          )}
  </section>
      </div>

      {run.finalized_at && (parity || reliability) && (
        <section className="card stack">
          <h3 className="card-title">Reliability, Calibration &amp; Training-Serving Parity</h3>
          <div className="grid-4">
            <div className="metric-box">
              <div className="metric-label">Training-Serving Parity</div>
              <div className="mono">
                {parity ? (parity.passed ? `PASSED (${parity.checked_samples} rows)` : "FAILED") : "N/A"}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Reliability Gate</div>
              <div className="mono">
                {reliability ? (reliability.reliability_passed ? "ELIGIBLE" : "BLOCKED") : "N/A"}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Probability Calibration</div>
              <div className="mono">
                {run.diagnostics?.calibration?.config?.enabled
                  ? String(run.diagnostics.calibration.config.method ?? "calibrated")
                  : "none (uncalibrated)"}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Perturbation Stability</div>
              <div className="mono">
                {run.diagnostics?.perturbation_stability?.available
                  ? run.diagnostics.perturbation_stability.stable
                    ? `Stable${typeof run.diagnostics.perturbation_stability.prediction_agreement === "number" ? ` (${(run.diagnostics.perturbation_stability.prediction_agreement * 100).toFixed(1)}%)` : ""}`
                    : "Unstable"
                  : "N/A"}
              </div>
            </div>
          </div>
          {run.diagnostics?.regression_uncertainty?.available && (
            <p className="card-subtitle">
              Empirical {Math.round((run.diagnostics.regression_uncertainty.nominal_coverage ?? 0.8) * 100)}% dev residual interval offset:{" "}
              <span className="mono">
                [{run.diagnostics.regression_uncertainty.lower_offset?.toFixed(3)}, +{run.diagnostics.regression_uncertainty.upper_offset?.toFixed(3)}]
              </span>
            </p>
          )}
          {(reliability?.blocking_issues?.length ?? 0) > 0 && (
            <div className="alert alert--error">
              <strong>Approval Blocked:</strong> {reliability!.blocking_issues.join(" | ")}
            </div>
          )}
          {(reliability?.warnings?.length ?? 0) > 0 && (
            <div className="alert alert--warning">
              <strong>Reliability Warnings:</strong> {reliability!.warnings.join(" | ")}
            </div>
          )}
        </section>
      )}

      {run.finalized_at && run.diagnostics?.per_class_metrics && run.diagnostics.per_class_metrics.length > 0 && (
        <section className="card stack">
          <h3 className="card-title">Per-Class Held-Out Test Metrics</h3>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Class</th>
                  <th>Support</th>
                  <th>Precision</th>
                  <th>Recall</th>
                  <th>F1</th>
                </tr>
              </thead>
              <tbody>
                {run.diagnostics.per_class_metrics.map((row) => (
                  <tr key={row.label}>
                    <td className="mono">{row.label}</td>
                    <td className="mono">{row.support}</td>
                    <td className="mono">{row.precision.toFixed(4)}</td>
                    <td className="mono">{row.recall.toFixed(4)}</td>
                    <td className="mono">{row.f1.toFixed(4)}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </section>
      )}

      {run.finalized_at && run.diagnostics?.generalization && (
        <section className="card stack">
          <h3 className="card-title">Generalization &amp; Duplicate Audit</h3>
          <div className="grid-4">
            <div className="metric-box">
              <div className="metric-label">CV → Val Drop</div>
              <div className="mono">
                {run.diagnostics.generalization.cv_to_val_drop !== null &&
                run.diagnostics.generalization.cv_to_val_drop !== undefined
                  ? run.diagnostics.generalization.cv_to_val_drop.toFixed(4)
                  : "N/A"}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Val → Test Drop</div>
              <div className="mono">
                {run.diagnostics.generalization.val_to_test_drop !== null &&
                run.diagnostics.generalization.val_to_test_drop !== undefined
                  ? run.diagnostics.generalization.val_to_test_drop.toFixed(4)
                  : "N/A"}
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">Train+Val / Test Overlap</div>
              <div className="mono">
                {run.diagnostics.generalization.exact_feature_overlap_count ?? 0} (
                {((run.diagnostics.generalization.exact_feature_overlap_ratio ?? 0) * 100).toFixed(1)}%)
              </div>
            </div>
            <div className="metric-box">
              <div className="metric-label">1-NN RMS Distance (Median)</div>
              <div className="mono">
                {run.diagnostics.generalization.nearest_neighbor_rms_distance !== null &&
                run.diagnostics.generalization.nearest_neighbor_rms_distance !== undefined
                  ? run.diagnostics.generalization.nearest_neighbor_rms_distance.toFixed(4)
                  : "N/A"}
              </div>
            </div>
          </div>
          {run.diagnostics.generalization.non_duplicate_test_metrics && (
            <p className="card-subtitle">
              Non-duplicate test score:{" "}
              <span className="mono">
                {Object.entries(run.diagnostics.generalization.non_duplicate_test_metrics)
                  .filter(([, v]) => v !== null)
                  .map(([k, v]) => `${k}=${Number(v).toFixed(4)}`)
                  .join(" | ")}
              </span>
            </p>
          )}
  </section>
      )}

      {run.finalized_at && run.diagnostics && (
        <section className="card stack">
          <h3 className="card-title">
            {run.diagnostics.type === "confusion_matrix"
              ? "Held-Out Test Confusion Matrix"
              : "Held-Out Test Residual Plot"}
          </h3>

          {run.diagnostics.type === "confusion_matrix" &&
            run.diagnostics.matrix &&
            run.diagnostics.labels && (
              <div className="table-wrap">
                <table className="data-table" aria-label="Confusion matrix">
                  <thead>
                    <tr>
                      <th>Actual \ Predicted</th>
                      {run.diagnostics.labels.map((lbl) => (
                        <th key={lbl} className="mono">
                          {lbl}
                        </th>
                      ))}
                    </tr>
                  </thead>
                  <tbody>
                    {run.diagnostics.matrix.map((row, rIdx) => (
                      <tr key={rIdx}>
                        <th className="mono">{run.diagnostics?.labels?.[rIdx]}</th>
                        {row.map((val, cIdx) => (
                          <td key={cIdx} className="mono">
                            {val}
                          </td>
                        ))}
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            )}

          {run.diagnostics.type === "residual_plot" &&
            run.diagnostics.y_pred_sample &&
            run.diagnostics.residuals_sample && (
              <div className="stack">
                <p className="card-subtitle">
                  Residual mean: <span className="mono">{run.diagnostics.residual_mean}</span> | Std:{" "}
                  <span className="mono">{run.diagnostics.residual_std}</span> (closer to 0 is better)
                </p>
                {(() => {
                  const preds = run.diagnostics!.y_pred_sample!;
                  const resids = run.diagnostics!.residuals_sample!;
                  const minX = Math.min(...preds);
                  const maxX = Math.max(...preds) || minX + 1;
                  const maxAbsY = Math.max(...resids.map((v) => Math.abs(v))) || 1;
                  return (
                    <svg
                      viewBox="0 0 420 200"
                      width="100%"
                      height="200"
                      role="img"
                      aria-label="Residual scatter plot of predicted values versus residuals"
                    >
                      <line x1="40" y1="100" x2="400" y2="100" stroke="currentColor" strokeOpacity="0.4" />
                      <line x1="40" y1="15" x2="40" y2="180" stroke="currentColor" strokeOpacity="0.4" />
                      {preds.map((px, idx) => {
                        const x = 40 + ((px - minX) / (maxX - minX || 1)) * 350;
                        const y = 100 - (resids[idx] / maxAbsY) * 75;
                        return <circle key={idx} cx={x} cy={y} r="3" fill="var(--accent-primary)" />;
                      })}
                      <text x="210" y="196" fontSize="11" textAnchor="middle" fill="currentColor">
                        Predicted Value
                      </text>
                      <text x="14" y="100" fontSize="11" textAnchor="middle" fill="currentColor" transform="rotate(-90 14 100)">
                        Residual
                      </text>
                    </svg>
                  );
                })()}
              </div>
            )}
  </section>
      )}

      {run.finalized_at && run.explanations && (
        <section className="card stack">
          <h3 className="card-title">SHAP Feature Explanations</h3>
          {run.explanations.available ? (
            <div className="stack">
              <p className="card-subtitle">
                Method: {run.explanations.method} (mean |SHAP| impact; higher indicates stronger feature influence)
              </p>
              {run.explanations.feature_importances.map((item) => (
                <div key={item.feature} className="shap-bar-row">
                  <span className="mono">{item.feature}</span>
                  <div className="shap-bar-track">
                    <div
                      className="shap-bar-fill"
                      style={{ width: `${(item.mean_abs_shap / maxShap) * 100}%` }}
                    />
                  </div>
                  <span className="mono">{item.mean_abs_shap.toFixed(4)}</span>
                </div>
              ))}
            </div>
          ) : (
            <p className="card-subtitle">{run.explanations.reason || "SHAP unavailable."}</p>
          )}
  </section>
      )}

      <section className="card stack">
        <h3 className="card-title">Candidate Comparison</h3>
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Candidate</th>
                <th>Model</th>
                <th>Data Pipeline</th>
                <th>CV Mean (± Std)</th>
                <th>Validation Score</th>
                <th>Trials</th>
              </tr>
            </thead>
            <tbody>
              {run.candidates.map((cand) => (
                <tr key={cand.candidate_id}>
                  <td className="mono">{cand.candidate_id}</td>
                  <td>{cand.model_family}</td>
                  <td className="mono" style={{ fontSize: 12 }}>
                    {formatPreprocessingDiff(cand.preprocessing)}
                  </td>
                  <td className="mono">
                    {cand.cv_mean_score.toFixed(4)} (±{cand.cv_std_score.toFixed(4)})
                  </td>
                  <td className="mono">{cand.primary_val_score.toFixed(4)}</td>
                  <td>{cand.n_trials}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
</section>

      <div className="grid-2">
        <section className="card stack">
          <h3 className="card-title">Artifacts, Reports &amp; Dataset Exports</h3>
          {run.finalized_at ? (
            <div className="stack">
              <div className="header-actions" style={{ flexWrap: "wrap", gap: 8 }}>
                {exportList.map((kind) => (
                  <a
                    key={kind}
                    className="btn"
                    href={getArtifactDownloadUrl(run.id, kind)}
                    target="_blank"
                    rel="noreferrer"
                  >
                    {EXPORT_LABELS[kind] ?? kind}
                  </a>
                ))}
              </div>
              {run.diagnostics?.resource_report && (
                <p className="card-subtitle mono" style={{ fontSize: 12 }}>
                  Resources: {run.diagnostics.resource_report.cpu_seconds ?? 0}s CPU |{" "}
                  {run.diagnostics.resource_report.wall_clock_seconds ?? 0}s wall |{" "}
                  {run.diagnostics.resource_report.estimator_fits_total ?? 0} estimator fits
                  {run.diagnostics.resource_report.sigxcpu_observed ? " | SIGXCPU recovered" : ""}
                </p>
              )}
            </div>
          ) : (
            <p className="card-subtitle">Artifacts are available only after finalization.</p>
          )}
  </section>

        <section className="card stack">
          <h3 className="card-title">Limitations</h3>
          <ul style={{ margin: 0, paddingLeft: 20, fontSize: 13 }}>
            <li>Held-out test evaluation is executed once after freezing the selected configuration.</li>
            <li>Models expect the same feature schema observed during training.</li>
            <li>Predictions are disabled until explicit user approval is confirmed.</li>
          </ul>
  </section>
      </div>
    </div>
  );
};
