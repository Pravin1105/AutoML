import React, { useEffect, useRef, useState } from "react";
import { cancelRun, getRun, subscribeToRunEvents } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { RunEventResponse, RunResponse } from "../types/api";
import { formatPreprocessingDiff } from "../utils/preprocessing";

interface ActiveRunScreenProps {
  run: RunResponse;
  onRunUpdated: (run: RunResponse) => void;
  onViewResults: () => void;
}

const TERMINAL_STATUSES = new Set(["completed", "failed", "cancelled", "budget_exhausted"]);

export const ActiveRunScreen: React.FC<ActiveRunScreenProps> = ({
  run,
  onRunUpdated,
  onViewResults,
}) => {
  const [events, setEvents] = useState<RunEventResponse[]>([]);
  const [confirmCancel, setConfirmCancel] = useState(false);
  const [cancelling, setCancelling] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const lastEventIdRef = useRef(0);

  const isTerminal = TERMINAL_STATUSES.has(run.status);

  useEffect(() => {
    setEvents([]);
    lastEventIdRef.current = 0;

    let cancelled = false;
    const syncRun = async () => {
      try {
        const latest = await getRun(run.id);
        if (!cancelled) {
          onRunUpdated(latest);
        }
      } catch {
        // ignore transient poll errors
      }
    };
    void syncRun();

    if (TERMINAL_STATUSES.has(run.status)) {
      return () => {
        cancelled = true;
      };
    }

    const unsubscribe = subscribeToRunEvents(
      run.id,
      lastEventIdRef.current,
      (ev) => {
        lastEventIdRef.current = Math.max(lastEventIdRef.current, ev.id);
        setEvents((prev) => (prev.some((p) => p.id === ev.id) ? prev : [...prev, ev]));
      },
      () => {
        // Reconnect / fallback handled by polling
      }
    );

    const interval = window.setInterval(async () => {
      try {
        const latest = await getRun(run.id);
        if (!cancelled) {
          onRunUpdated(latest);
        }
        if (TERMINAL_STATUSES.has(latest.status)) {
          unsubscribe();
          window.clearInterval(interval);
        }
      } catch {
        // ignore transient poll errors
      }
    }, 1500);

    return () => {
      cancelled = true;
      unsubscribe();
      window.clearInterval(interval);
    };
  }, [run.id, run.status, onRunUpdated]);

  const handleCancel = async () => {
    setCancelling(true);
    setError(null);
    try {
      const updated = await cancelRun(run.id);
      onRunUpdated(updated);
      setConfirmCancel(false);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Cancellation failed.");
    } finally {
      setCancelling(false);
    }
  };

  return (
    <div className="stack stack--lg">
      {error && (
        <div className="alert alert--error" role="alert">
          {error}
        </div>
      )}

      {run.status === "failed" && run.error_message && (
        <div className="alert alert--error" role="alert">
          <strong>Run Failed:</strong> {run.error_message}
        </div>
      )}

      {run.status === "budget_exhausted" && (
        <div className="alert alert--warning">
          <strong>Budget Exhausted:</strong> {run.stop_reason || "Configured limit reached."}
        </div>
      )}

      <section className="card stack">
        <div className="header-actions" style={{ justifyContent: "space-between" }}>
          <div className="header-context">
            <h2 className="card-title" style={{ margin: 0 }}>
              Active Run
            </h2>
            <StatusBadge status={run.status} />
            <span className="mono" style={{ fontSize: 12 }}>
              Stage: {run.current_stage}
            </span>
          </div>

          <div className="header-actions">
            {!isTerminal && !confirmCancel && (
              <button
                type="button"
                className="btn btn--danger"
                onClick={() => setConfirmCancel(true)}
                disabled={run.cancel_requested}
              >
                {run.cancel_requested ? "Cancellation Requested..." : "Cancel Run"}
              </button>
            )}
            {confirmCancel && (
              <>
                <button
                  type="button"
                  className="btn btn--danger"
                  onClick={handleCancel}
                  disabled={cancelling}
                >
                  {cancelling ? "Cancelling..." : "Confirm Cancel"}
                </button>
                <button
                  type="button"
                  className="btn"
                  onClick={() => setConfirmCancel(false)}
                >
                  Keep Running
                </button>
              </>
            )}
            {isTerminal && (
              <button type="button" className="btn btn--primary" onClick={onViewResults}>
                Review Run Results
              </button>
            )}
          </div>
        </div>

        <div className="grid-4">
          <div className="metric-box">
            <div className="metric-label">Candidates</div>
            <div className="metric-value">
              {run.consumed_budget.candidates_run} / {run.budget.max_candidates}
            </div>
          </div>
          <div className="metric-box">
            <div className="metric-label">Tuning Trials</div>
            <div className="metric-value">
              {run.consumed_budget.tuning_trials_used} / {run.budget.max_tuning_trials}
            </div>
          </div>
          <div className="metric-box">
            <div className="metric-label">LLM Calls</div>
            <div className="metric-value">
              {run.consumed_budget.llm_calls_used} / {run.budget.max_llm_calls}
            </div>
          </div>
          <div className="metric-box">
            <div className="metric-label">Elapsed / CPU</div>
            <div className="metric-value">
              {run.consumed_budget.elapsed_seconds.toFixed(1)}s / {run.budget.max_wall_clock_seconds}s
            </div>
            <div className="mono" style={{ fontSize: 12 }}>
              CPU: {(run.consumed_budget.cpu_seconds ?? 0).toFixed(1)}s /{" "}
              {run.budget.max_cpu_seconds ?? run.budget.max_wall_clock_seconds}s
            </div>
          </div>
        </div>
      </section>

      {(run.agent_state || run.candidates.length > 0) &&
        (() => {
          const agentState = run.agent_state ?? null;
          const prioritizedIssues = agentState?.prioritized_issues ?? [];
          const hypothesis = agentState?.current_hypothesis ?? null;
          const errorDiag = (agentState?.error_diagnosis ?? null) as Record<string, unknown> | null;
          const baselineCand =
            run.candidates.find((c) => c.candidate_id === agentState?.baseline_candidate_id) ??
            run.candidates.find((c) => !c.is_baseline && c.reference_estimator) ??
            run.candidates.find((c) => c.is_baseline);
          const rawBaselineCand =
            run.candidates.find((c) => c.candidate_id === agentState?.raw_baseline_candidate_id) ??
            run.candidates.find((c) => c.is_baseline);
          const deltaVsBase =
            run.best_candidate && baselineCand
              ? run.best_candidate.primary_val_score - baselineCand.primary_val_score
              : null;
          const deltaVsRaw =
            run.best_candidate && rawBaselineCand
              ? run.best_candidate.primary_val_score - rawBaselineCand.primary_val_score
              : null;
          const acceptedOps = (agentState?.accepted_operations ?? []).map((op) =>
            typeof op === "string" ? op : op.operation
          );
          const rejectedOps = (agentState?.rejected_operations ?? []).map((op) =>
            typeof op === "string" ? op : op.operation
          );
          const resolvedIssues = agentState?.resolved_issues ?? [];
          const unresolvedIssues = agentState?.unresolved_issues ?? [];
          const summaryHypotheses = Array.isArray(errorDiag?.summary_hypotheses)
            ? (errorDiag.summary_hypotheses as string[])
            : [];
          const correctiveSuggestions = Array.isArray(errorDiag?.corrective_suggestions)
            ? (errorDiag.corrective_suggestions as Array<Record<string, unknown>>)
            : [];

          const statusBadgeClass = (st?: string) => {
            if (st === "resolved" || st === "accepted") return "status-badge status-badge--green";
            if (st === "in_progress" || st === "baseline") return "status-badge status-badge--amber";
            if (st === "rejected" || st === "rolled_back" || st === "high")
              return "status-badge status-badge--red";
            return "status-badge status-badge--neutral";
          };

          return (
            <div className="stack">
              <section className="card stack">
                <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center", flexWrap: "wrap", gap: 8 }}>
                  <div>
                    <h3 className="card-title">Data-Centric Pipeline Progress</h3>
                    <p className="card-subtitle">
                      Baseline vs best pipeline progression, accepted/rejected transformations, and resource bounds.
                    </p>
                  </div>
                  {(agentState?.termination_category || run.stop_reason) && (
                    <span className="status-badge status-badge--neutral">
                      {agentState?.termination_category ?? run.status}
                    </span>
                  )}
                </div>

                <div className="grid-4">
                  <div className="metric-box">
                    <div className="metric-label">Naive Raw Baseline</div>
                    <div className="metric-value">
                      {rawBaselineCand ? rawBaselineCand.primary_val_score.toFixed(4) : "—"}
                    </div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label">Minimal Ref Baseline</div>
                    <div className="metric-value">
                      {baselineCand ? baselineCand.primary_val_score.toFixed(4) : "—"}
                    </div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label">Best Pipeline Val</div>
                    <div className="metric-value">
                      {run.best_candidate ? run.best_candidate.primary_val_score.toFixed(4) : "—"}
                    </div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label">Gain vs Ref / Raw</div>
                    <div className="metric-value">
                      {deltaVsBase !== null ? `${deltaVsBase >= 0 ? "+" : ""}${deltaVsBase.toFixed(4)}` : "—"}
                      {deltaVsRaw !== null ? ` / ${deltaVsRaw >= 0 ? "+" : ""}${deltaVsRaw.toFixed(4)}` : ""}
                    </div>
                  </div>
                </div>

                <div className="grid-2">
                  <div className="alert alert--info">
                    <strong>Accepted Ops:</strong>{" "}
                    <span className="mono">{acceptedOps.length > 0 ? acceptedOps.join(", ") : "None yet"}</span>
                    <br />
                    <strong>Rejected Ops:</strong>{" "}
                    <span className="mono">{rejectedOps.length > 0 ? rejectedOps.join(", ") : "None"}</span>
                  </div>
                  <div className="alert alert--info">
                    <strong>Resolved Issues:</strong>{" "}
                    <span>{resolvedIssues.length > 0 ? resolvedIssues.join(", ") : "None yet"}</span>
                    <br />
                    <strong>Unresolved Issues:</strong>{" "}
                    <span>{unresolvedIssues.length > 0 ? unresolvedIssues.join(", ") : "None"}</span>
                    {typeof run.consumed_budget.cpu_seconds === "number" && (
                      <>
                        <br />
                        <strong>CPU Time:</strong>{" "}
                        <span className="mono">{run.consumed_budget.cpu_seconds.toFixed(2)}s</span>
                      </>
                    )}
                  </div>
                </div>

                {(agentState?.termination_reason || run.stop_reason) && (
                  <div className="alert alert--info">
                    <strong>Termination Reason:</strong> {agentState?.termination_reason ?? run.stop_reason}
                  </div>
                )}
              </section>

              {(prioritizedIssues.length > 0 || hypothesis || summaryHypotheses.length > 0) && (
                <div className="grid-2">
                  <section className="card stack">
                    <h3 className="card-title">Prioritized Data Issues</h3>
                    {prioritizedIssues.length === 0 ? (
                      <p className="card-subtitle">No significant data-quality defects flagged on training split.</p>
                    ) : (
                      <ul className="timeline-list">
                        {prioritizedIssues.map((iss) => (
                          <li key={iss.issue_id} className="timeline-item">
                            <div style={{ display: "flex", justifyContent: "space-between", gap: 8, alignItems: "center" }}>
                              <strong>{iss.issue}</strong>
                              <span className={statusBadgeClass(iss.status ?? iss.severity)}>
                                {iss.status ?? iss.severity} (p={iss.priority_score.toFixed(2)})
                              </span>
                            </div>
                            {iss.evidence && <div className="card-subtitle">{iss.evidence}</div>}
                            {iss.candidate_operations && iss.candidate_operations.length > 0 && (
                              <div className="mono" style={{ fontSize: 12 }}>
                                Candidates: {iss.candidate_operations.join(", ")}
                              </div>
                            )}
                          </li>
                        ))}
                      </ul>
                    )}
                  </section>

                  <section className="card stack">
                    <h3 className="card-title">Hypothesis & Error Diagnosis</h3>
                    {hypothesis && (
                      <div className="alert alert--info stack">
                        <div>
                          <strong>Current Hypothesis:</strong>{" "}
                          <span className="mono">{hypothesis.proposed_operation}</span> ({hypothesis.identified_problem})
                        </div>
                        <div>
                          <strong>Evidence:</strong> {hypothesis.supporting_evidence}
                        </div>
                        <div>
                          <strong>Expected / Criteria:</strong> {hypothesis.expected_improvement} —{" "}
                          {hypothesis.acceptance_criteria}
                        </div>
                      </div>
                    )}
                    {summaryHypotheses.length > 0 && (
                      <div className="alert alert--warning stack">
                        <div>
                          <strong>Diagnosed Error Regime:</strong>{" "}
                          <span className="mono">
                            {String(errorDiag?.error_regime ?? "balanced")} ({summaryHypotheses.join(", ")})
                          </span>
                          {typeof errorDiag?.train_vs_val_gap === "number" && (
                            <> — train-val gap {errorDiag.train_vs_val_gap.toFixed(4)}</>
                          )}
                        </div>
                        {correctiveSuggestions.length > 0 && (
                          <div>
                            <strong>Corrective Suggestions:</strong>{" "}
                            {correctiveSuggestions
                              .slice(0, 3)
                              .map((s) => `${String(s.operation ?? "")}: ${String(s.rationale ?? "")}`)
                              .join(" | ")}
                          </div>
                        )}
                      </div>
                    )}
                    {agentState?.last_corrective_action && (
                      <div className="card-subtitle">
                        <strong>Last Corrective Decision:</strong> {agentState.last_corrective_action}
                      </div>
                    )}
                  </section>
                </div>
              )}
            </div>
          );
        })()}

      <div className="grid-2">
        <section className="card stack">
          <h3 className="card-title">Agent Plan</h3>
          {run.plan.length === 0 ? (
            <p className="card-subtitle">Waiting for initial plan from agent...</p>
          ) : (
            <ol style={{ margin: 0, paddingLeft: 20 }}>
              {run.plan.map((step, i) => (
                <li key={i}>{step}</li>
              ))}
            </ol>
          )}
        </section>

        <section className="card stack">
          <h3 className="card-title">Chronological Tool Timeline</h3>
          {events.length === 0 ? (
            <p className="card-subtitle">Listening for SSE run events...</p>
          ) : (
            <ul className="timeline-list">
              {events.map((ev) => (
                <li key={ev.id} className="timeline-item">
                  <div style={{ fontWeight: 600 }}>
                    [{ev.stage}] {ev.event_type}
                  </div>
                  <div>{ev.summary}</div>
                </li>
              ))}
            </ul>
          )}
        </section>
      </div>

      {(run.agent_state?.transformation_history?.length ?? 0) > 0 && (
        <section className="card stack">
          <div>
            <h3 className="card-title">Preprocessing Experiment Leaderboard</h3>
            <p className="card-subtitle">
              Hypothesis-driven preprocessing pipelines evaluated with fixed reference estimators and complexity guards.
            </p>
          </div>
          <div className="table-wrap">
            <table className="data-table">
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Estimator</th>
                  <th>Operations</th>
                  <th>Before → After</th>
                  <th>Val / CV</th>
                  <th>Δ Base</th>
                  <th>Complexity</th>
                  <th>Status</th>
                </tr>
              </thead>
              <tbody>
                {run.agent_state!.transformation_history!.map((entry) => {
                  const stats = entry.before_after_stats ?? {};
                  const inShape = Array.isArray(stats.input_shape) ? stats.input_shape.join("×") : "?";
                  const outShape = Array.isArray(stats.output_shape) ? stats.output_shape.join("×") : "?";
                  const badgeCls =
                    entry.acceptance_status === "accepted"
                      ? "status-badge status-badge--green"
                      : entry.acceptance_status === "baseline"
                      ? "status-badge status-badge--amber"
                      : "status-badge status-badge--red";
                  return (
                    <tr key={entry.experiment_id}>
                      <td className="mono">{entry.candidate_id}</td>
                      <td>{entry.reference_estimator}</td>
                      <td className="mono">{entry.operations.length > 0 ? entry.operations.join(" → ") : "raw"}</td>
                      <td className="mono">
                        {inShape} → {outShape}
                        {typeof stats.total_missing_before === "number" &&
                        typeof stats.total_missing_after === "number"
                          ? ` (miss ${stats.total_missing_before}→${stats.total_missing_after})`
                          : ""}
                      </td>
                      <td className="mono">
                        {entry.val_score.toFixed(4)} / {entry.cv_mean_score.toFixed(4)}±{entry.cv_std_score.toFixed(4)}
                      </td>
                      <td className="mono">
                        {typeof entry.improvement_over_baseline === "number"
                          ? `${entry.improvement_over_baseline >= 0 ? "+" : ""}${entry.improvement_over_baseline.toFixed(4)}`
                          : "—"}
                      </td>
                      <td className="mono">{entry.transformation_complexity ?? 0}</td>
                      <td>
                        <span className={badgeCls} title={entry.acceptance_reason ?? ""}>
                          {entry.acceptance_status}
                        </span>
                      </td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>
      )}

      <section className="card stack">
        <div>
          <h3 className="card-title">Validation Candidate Leaderboard</h3>
          <p className="card-subtitle">
            Validation metrics only — held-out test set is never exposed during candidate selection.
          </p>
        </div>
        {run.candidates.length === 0 ? (
          <p className="card-subtitle">No candidates evaluated yet.</p>
        ) : (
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
                  <th>Fit Time</th>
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
                    <td>
                      {cand.fit_time_seconds.toFixed(2)}s
                      {cand.cpu_time_seconds !== undefined && ` (CPU ${cand.cpu_time_seconds.toFixed(2)}s)`}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        )}
      </section>
    </div>
  );
};
