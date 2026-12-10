import React, { useEffect, useState } from "react";
import { listApprovedModels, predictWithImageModel, predictWithModel } from "../api/client";
import type { ApprovedModelResponse, PredictResponse } from "../types/api";

export const ApprovedModelsScreen: React.FC = () => {
  const [models, setModels] = useState<ApprovedModelResponse[]>([]);
  const [selectedModelId, setSelectedModelId] = useState<string>("");
  const [formValues, setFormValues] = useState<Record<string, string>>({});
  const [imageFile, setImageFile] = useState<File | null>(null);
  const [prediction, setPrediction] = useState<PredictResponse | null>(null);
  const [loading, setLoading] = useState(true);
  const [predicting, setPredicting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const load = async () => {
      setLoading(true);
      setError(null);
      try {
        const list = await listApprovedModels();
        setModels(list);
        if (list.length > 0) {
          setSelectedModelId(list[0].id);
        }
      } catch (err) {
        setError(err instanceof Error ? err.message : "Failed to load approved models.");
      } finally {
        setLoading(false);
      }
    };
    void load();
  }, []);

  const selectedModel = models.find((m) => m.id === selectedModelId) || null;
  const isImageModel = Boolean(
    selectedModel &&
      (selectedModel.modality === "image_archive" ||
        (selectedModel.input_schema.some((f) => f.name === "r_mean") &&
          selectedModel.input_schema.some((f) => f.name === "grid_0")))
  );

  useEffect(() => {
    if (!selectedModel) return;
    const initial: Record<string, string> = {};
    for (const field of selectedModel.input_schema) {
      initial[field.name] = "";
    }
    setFormValues(initial);
    setImageFile(null);
    setPrediction(null);
  }, [selectedModel]);

  const handleImagePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedModel || !imageFile) return;
    setError(null);
    setPredicting(true);
    try {
      const resp = await predictWithImageModel(selectedModel.id, imageFile);
      setPrediction(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Image prediction failed.");
    } finally {
      setPredicting(false);
    }
  };

  const handlePredict = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedModel) return;
    setError(null);
    setPredicting(true);
    try {
      const record: Record<string, unknown> = {};
      for (const field of selectedModel.input_schema) {
        const raw = formValues[field.name] ?? "";
        if (raw === "") {
          record[field.name] = null;
        } else if (field.dtype === "numeric") {
          const parsed = Number(raw);
          if (Number.isNaN(parsed)) {
            throw new Error(`Feature '${field.name}' must be a valid number.`);
          }
          record[field.name] = parsed;
        } else {
          record[field.name] = raw;
        }
      }
      const resp = await predictWithModel(selectedModel.id, [record]);
      setPrediction(resp);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Prediction failed.");
    } finally {
      setPredicting(false);
    }
  };

  return (
    <div className="stack stack--lg">
      {error && (
        <div className="alert alert--error" role="alert">
          {error}
        </div>
      )}

      <section className="card stack">
        <h2 className="card-title">Approved Models</h2>
        {loading ? (
          <p className="card-subtitle">Loading approved models...</p>
        ) : models.length === 0 ? (
          <p className="card-subtitle">
            No models have been approved yet. Complete a run and approve it on the Run Results screen.
          </p>
        ) : (
          <div className="stack">
            <div className="form-field">
              <label htmlFor="approved-model-select" className="form-label">
                Select Approved Model
              </label>
              <select
                id="approved-model-select"
                className="form-select"
                value={selectedModelId}
                onChange={(e) => setSelectedModelId(e.target.value)}
              >
                {models.map((m) => (
                  <option key={m.id} value={m.id}>
                    {m.model_family} ({m.task_type} / {m.primary_metric}) — {m.id.slice(0, 8)}
                  </option>
                ))}
              </select>
            </div>

            {selectedModel && (
              <div className="stack">
                <div className="grid-4">
                  <div className="metric-box">
                    <div className="metric-label">Model Version</div>
                    <div className="mono">{selectedModel.model_version ?? selectedModel.id.slice(0, 8)}</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label">Family ({selectedModel.modality ?? "tabular"})</div>
                    <div className="mono">{selectedModel.model_family}</div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label">Pipeline / Calibration</div>
                    <div className="mono" style={{ fontSize: 12 }}>
                      {selectedModel.pipeline_version ?? "default"}
                      {selectedModel.calibration_applied ? " (calibrated)" : ""}
                    </div>
                  </div>
                  <div className="metric-box">
                    <div className="metric-label">Test {selectedModel.primary_metric}</div>
                    <div className="metric-value">
                      {selectedModel.test_metrics[selectedModel.primary_metric] !== null &&
                      selectedModel.test_metrics[selectedModel.primary_metric] !== undefined
                        ? Number(selectedModel.test_metrics[selectedModel.primary_metric]).toFixed(4)
                        : "N/A"}
                    </div>
                  </div>
                </div>
                {selectedModel.reliability_summary?.warnings &&
                  selectedModel.reliability_summary.warnings.length > 0 && (
                    <div className="alert alert--warning">
                      <strong>Model Warnings:</strong>{" "}
                      {selectedModel.reliability_summary.warnings.join(" | ")}
                    </div>
                  )}
              </div>
            )}
          </div>
        )}
      </section>

      {selectedModel && (
        <section className="card stack">
          <h3 className="card-title">Run Prediction</h3>
          {isImageModel ? (
            <form onSubmit={handleImagePredict} className="stack">
              <div className="form-field">
                <label htmlFor="pred-image-file" className="form-label">
                  Image File (.jpg, .png, .bmp, .webp)
                </label>
                <input
                  id="pred-image-file"
                  type="file"
                  accept=".jpg,.jpeg,.png,.bmp,.webp,.tif,.tiff,image/*"
                  className="form-input"
                  onChange={(e) => setImageFile(e.target.files?.[0] ?? null)}
                />
              </div>
              <div>
                <button type="submit" className="btn btn--primary" disabled={predicting || !imageFile}>
                  {predicting ? "Predicting..." : "Predict Image"}
                </button>
              </div>
            </form>
          ) : (
            <form onSubmit={handlePredict} className="stack">
              <div className="grid-2">
                {selectedModel.input_schema.map((field) => (
                  <div key={field.name} className="form-field">
                    <label htmlFor={`pred-${field.name}`} className="form-label">
                      <span className="mono">{field.name}</span> ({field.dtype})
                    </label>
                    <input
                      id={`pred-${field.name}`}
                      type={field.dtype === "numeric" ? "number" : "text"}
                      step="any"
                      className="form-input"
                      value={formValues[field.name] ?? ""}
                      onChange={(e) =>
                        setFormValues((prev) => ({ ...prev, [field.name]: e.target.value }))
                      }
                    />
                  </div>
                ))}
              </div>
              <div>
                <button type="submit" className="btn btn--primary" disabled={predicting}>
                  {predicting ? "Predicting..." : "Predict"}
                </button>
              </div>
            </form>
          )}

          {prediction && (
            <div className="metric-box stack">
              <div className="metric-label">Prediction Output</div>
              <div style={{ display: "flex", alignItems: "flex-start", gap: 16, flexWrap: "wrap" }}>
                {prediction.preprocessed_image_data_url && (
                  <div className="stack" style={{ gap: 4 }}>
                    <div className="metric-label" style={{ fontSize: 11 }}>
                      Preprocessed Input
                    </div>
                    <img
                      src={prediction.preprocessed_image_data_url}
                      alt="Preprocessed inference input"
                      style={{
                        width: 96,
                        height: 96,
                        imageRendering: "pixelated",
                        border: "1px solid var(--border-color, #d0d7de)",
                        borderRadius: 6,
                        backgroundColor: "#000",
                      }}
                    />
                  </div>
                )}
                <div className="stack" style={{ flex: 1, minWidth: 220 }}>
                  <div className="metric-value">{String(prediction.predictions[0])}</div>
                  <div className="mono" style={{ fontSize: 12 }}>
                    {prediction.model_version ?? selectedModel.id.slice(0, 8)}
                    {prediction.pipeline_version ? ` | pipeline: ${prediction.pipeline_version}` : ""}
                    {prediction.calibration_applied ? " | calibrated probabilities" : ""}
                    {prediction.confidence_status ? ` | status: ${prediction.confidence_status}` : ""}
                  </div>
                  {prediction.prediction_intervals && prediction.prediction_intervals[0] && (
                    <div className="mono" style={{ fontSize: 13 }}>
                      Empirical {Math.round(prediction.prediction_intervals[0].nominal_coverage * 100)}% interval: [
                      {prediction.prediction_intervals[0].lower.toFixed(4)},{" "}
                      {prediction.prediction_intervals[0].upper.toFixed(4)}]
                    </div>
                  )}
                  {(prediction.ood_detected ||
                    prediction.abstain_recommended ||
                    (prediction.validation_warnings?.length ?? 0) > 0 ||
                    (prediction.reliability_warnings?.length ?? 0) > 0) && (
                    <div className="alert alert--warning">
                      {prediction.abstain_recommended && (
                        <div>
                          <strong>Abstention Recommended:</strong> Input may lie outside safe operating range.
                        </div>
                      )}
                      {prediction.ood_detected && !prediction.abstain_recommended && (
                        <div>
                          <strong>Out-of-Distribution Warning:</strong> Feature distribution differs from training data.
                        </div>
                      )}
                      {[...(prediction.validation_warnings ?? []), ...(prediction.reliability_warnings ?? [])].map(
                        (warn, idx) => (
                          <div key={idx}>{warn}</div>
                        )
                      )}
                    </div>
                  )}
                  {prediction.probabilities && prediction.probabilities[0] && (
                    <div className="stack" style={{ gap: 4 }}>
                      <div className="metric-label" style={{ fontSize: 11 }}>
                        Class Probabilities (sorted)
                      </div>
                      <div className="mono" style={{ fontSize: 13 }}>
                        {Object.entries(prediction.probabilities[0])
                          .sort((a, b) => b[1] - a[1])
                          .map(([cls, p]) => `${cls}: ${(p * 100).toFixed(1)}%`)
                          .join(" | ")}
                      </div>
                    </div>
                  )}
                  {prediction.decision_scores && prediction.decision_scores[0] && (
                    <div className="stack" style={{ gap: 4 }}>
                      <div className="metric-label" style={{ fontSize: 11 }}>
                        Decision Scores (sorted)
                      </div>
                      <div className="mono" style={{ fontSize: 13 }}>
                        {Object.entries(prediction.decision_scores[0])
                          .sort((a, b) => b[1] - a[1])
                          .map(([cls, s]) => `${cls}: ${s.toFixed(3)}`)
                          .join(" | ")}
                      </div>
                    </div>
                  )}
                  {prediction.local_explanation?.available &&
                    prediction.local_explanation.contributions.length > 0 && (
                      <div className="stack" style={{ gap: 4 }}>
                        <div className="metric-label" style={{ fontSize: 11 }}>
                          Top Local Feature Contributions
                        </div>
                        <div className="mono" style={{ fontSize: 12 }}>
                          {prediction.local_explanation.contributions
                            .map(
                              (c) =>
                                `${c.feature}: ${c.contribution >= 0 ? "+" : ""}${c.contribution.toFixed(4)}`
                            )
                            .join(" | ")}
                        </div>
                      </div>
                    )}
                </div>
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
