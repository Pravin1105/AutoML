import React, { useEffect, useState } from "react";
import { getRun, listRuns } from "../api/client";
import { StatusBadge } from "../components/StatusBadge";
import type { RunListItem, RunResponse } from "../types/api";

interface RunHistoryScreenProps {
  onOpenRun: (run: RunResponse) => void;
}

export const RunHistoryScreen: React.FC<RunHistoryScreenProps> = ({ onOpenRun }) => {
  const [runs, setRuns] = useState<RunListItem[]>([]);
  const [loading, setLoading] = useState(true);
  const [openingId, setOpeningId] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);

  const fetchHistory = async () => {
    setLoading(true);
    setError(null);
    try {
      const items = await listRuns();
      setRuns(items);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load run history.");
    } finally {
      setLoading(false);
    }
  };

  useEffect(() => {
    void fetchHistory();
  }, []);

  const handleOpen = async (runId: string) => {
    setOpeningId(runId);
    setError(null);
    try {
      const fullRun = await getRun(runId);
      onOpenRun(fullRun);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to open run.");
    } finally {
      setOpeningId(null);
    }
  };

  return (
    <section className="card stack">
      <div className="header-actions" style={{ justifyContent: "space-between" }}>
        <div>
          <h2 className="card-title">Run History</h2>
          <p className="card-subtitle">Inspect past and active AutoML runs.</p>
        </div>
        <button type="button" className="btn" onClick={fetchHistory} disabled={loading}>
          Refresh
        </button>
      </div>

      {error && (
        <div className="alert alert--error" role="alert">
          {error}
        </div>
      )}

      {loading ? (
        <p className="card-subtitle">Loading run history...</p>
      ) : runs.length === 0 ? (
        <p className="card-subtitle">No runs found yet. Start a New Run to begin.</p>
      ) : (
        <div className="table-wrap">
          <table className="data-table">
            <thead>
              <tr>
                <th>Run ID</th>
                <th>Objective</th>
                <th>Status</th>
                <th>Stage</th>
                <th>Created</th>
                <th>Action</th>
              </tr>
            </thead>
            <tbody>
              {runs.map((r) => (
                <tr key={r.id}>
                  <td className="mono">{r.id.slice(0, 8)}</td>
                  <td>{r.objective}</td>
                  <td>
                    <StatusBadge status={r.status} />
                  </td>
                  <td>{r.current_stage}</td>
                  <td>{new Date(r.created_at).toLocaleString()}</td>
                  <td>
                    <button
                      type="button"
                      className="btn"
                      disabled={openingId === r.id}
                      onClick={() => handleOpen(r.id)}
                    >
                      {openingId === r.id ? "Opening..." : "Open"}
                    </button>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </section>
  );
};
