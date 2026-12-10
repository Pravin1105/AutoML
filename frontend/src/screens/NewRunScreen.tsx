import React, { useEffect, useState } from "react";
import {
  applyPreprocessingPipeline,
  configureDataset,
  configureProvider,
  createRun,
  getPreprocessingCapabilities,
  listProviders,
  rollbackPreprocessingPipeline,
  uploadDataset,
} from "../api/client";
import type {
  DatasetConfigurationResponse,
  DatasetResponse,
  LLMProviderName,
  PreprocessingCapabilitiesResponse,
  PrimaryMetric,
  ProviderStatusResponse,
  RunBudget,
  RunResponse,
  SplitStrategy,
  TaskType,
  VersionedPreprocessingResponse,
} from "../types/api";

interface NewRunScreenProps {
  dataset: DatasetResponse | null;
  configuration: DatasetConfigurationResponse | null;
  onDatasetUploaded: (ds: DatasetResponse) => void;
  onConfigured: (cfg: DatasetConfigurationResponse) => void;
  onRunCreated: (run: RunResponse) => void;
}

const CLASSIFICATION_METRICS: Array<{ value: PrimaryMetric; label: string }> = [
  { value: "f1", label: "F1 Score (higher is better)" },
  { value: "roc_auc", label: "ROC-AUC (higher is better)" },
  { value: "accuracy", label: "Accuracy (higher is better)" },
  { value: "precision", label: "Precision (higher is better)" },
  { value: "recall", label: "Recall (higher is better)" },
];

const REGRESSION_METRICS: Array<{ value: PrimaryMetric; label: string }> = [
  { value: "rmse", label: "RMSE (lower is better)" },
  { value: "mae", label: "MAE (lower is better)" },
  { value: "r2", label: "R² (higher is better)" },
];

export const NewRunScreen: React.FC<NewRunScreenProps> = ({
  dataset,
  configuration,
  onDatasetUploaded,
  onConfigured,
  onRunCreated,
}) => {
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [uploading, setUploading] = useState(false);
  const [configuring, setConfiguring] = useState(false);
  const [starting, setStarting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const [objective, setObjective] = useState("Predict the target variable accurately.");
  const [targetColumn, setTargetColumn] = useState("");
  const [taskType, setTaskType] = useState<TaskType>("classification");
  const [primaryMetric, setPrimaryMetric] = useState<PrimaryMetric>("f1");
  const [excludedColumns, setExcludedColumns] = useState<string[]>([]);
  const [splitStrategy, setSplitStrategy] = useState<SplitStrategy>("stratified");
  const [groupColumn, setGroupColumn] = useState("");
  const [timeColumn, setTimeColumn] = useState("");
  const [splitColumn, setSplitColumn] = useState("");
  const [testSize, setTestSize] = useState(0.2);
  const [valSize, setValSize] = useState(0.2);
  const [randomSeed, setRandomSeed] = useState(42);
  const [budget, setBudget] = useState<RunBudget>({
    max_candidates: 8,
    max_tuning_trials: 20,
    max_llm_calls: 15,
    max_wall_clock_seconds: 300,
  });

  const [providers, setProviders] = useState<ProviderStatusResponse[]>([]);
  const [llmProvider, setLlmProvider] = useState<LLMProviderName>("gemini");
  const [llmModel, setLlmModel] = useState("gemini-2.5-flash");
  const [apiKeyInput, setApiKeyInput] = useState("");
  const [savingKey, setSavingKey] = useState(false);
  const [keyMessage, setKeyMessage] = useState<string | null>(null);
  const [capabilities, setCapabilities] = useState<PreprocessingCapabilitiesResponse | null>(null);
  const [prepVersion, setPrepVersion] = useState<VersionedPreprocessingResponse | null>(null);
  const [prepBusy, setPrepBusy] = useState(false);

  useEffect(() => {
    if (!dataset) return;
    let active = true;
    listProviders()
      .then((items) => {
        if (!active || !Array.isArray(items) || items.length === 0) return;
        setProviders(items);
        const def = items.find((p) => p.is_default) ?? items[0];
        setLlmProvider(def.provider);
        setLlmModel(def.default_model);
      })
      .catch(() => {
        // Keep fallback defaults if provider status endpoint is unavailable
      });
    return () => {
      active = false;
    };
  }, [dataset]);

  const selectedProviderMeta = providers.find((p) => p.provider === llmProvider);

  const handleProviderChange = (next: LLMProviderName) => {
    setLlmProvider(next);
    setApiKeyInput("");
    setKeyMessage(null);
    const meta = providers.find((p) => p.provider === next);
    if (meta) {
      setLlmModel(meta.default_model);
    } else if (next === "groq") {
      setLlmModel("openai/gpt-oss-120b");
    } else if (next === "openai") {
      setLlmModel("gpt-4o-mini");
    } else if (next === "anthropic") {
      setLlmModel("claude-3-5-sonnet-latest");
    } else {
      setLlmModel("gemini-2.5-flash");
    }
  };

  const handleSaveKey = async () => {
    if (!apiKeyInput.trim()) {
      setError("Enter an API key before saving.");
      return;
    }
    setError(null);
    setKeyMessage(null);
    setSavingKey(true);
    try {
      const updated = await configureProvider({
        provider: llmProvider,
        api_key: apiKeyInput.trim(),
        model: llmModel.trim() || undefined,
      });
      setProviders(updated);
      setApiKeyInput("");
      setKeyMessage(`${selectedProviderMeta?.label ?? llmProvider} API key saved.`);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to save API key.");
    } finally {
      setSavingKey(false);
    }
  };

  const handleUpload = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!selectedFile) {
      setError("Please select a CSV file to upload.");
      return;
    }
    setError(null);
    setUploading(true);
    try {
      const ds = await uploadDataset(selectedFile);
      onDatasetUploaded(ds);
      const rec = ds.profile.task_recommendation;
      const lastCol = ds.profile.columns[ds.profile.columns.length - 1]?.name || "";
      setTargetColumn(rec?.recommended_target || lastCol);
      if (rec) {
        setTaskType(rec.recommended_task_type);
        setPrimaryMetric(rec.recommended_metric);
        setSplitStrategy(rec.recommended_split_strategy);
        setGroupColumn(rec.recommended_group_column || "");
        setTimeColumn(rec.recommended_time_column || "");
        setSplitColumn(rec.recommended_split_column || "");
      } else {
        setGroupColumn("");
        setTimeColumn("");
        setSplitColumn("");
      }
      setExcludedColumns([]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Upload failed.");
    } finally {
      setUploading(false);
    }
  };

  const handleTaskChange = (nextTask: TaskType) => {
    setTaskType(nextTask);
    if (nextTask === "classification") {
      setPrimaryMetric("f1");
      setSplitStrategy("stratified");
    } else {
      setPrimaryMetric("rmse");
      setSplitStrategy("random");
    }
  };

  const toggleExcluded = (col: string) => {
    setExcludedColumns((prev) =>
      prev.includes(col) ? prev.filter((c) => c !== col) : [...prev, col]
    );
  };

  const handleConfigure = async (e: React.FormEvent) => {
    e.preventDefault();
    if (!dataset) return;
    if (!targetColumn) {
      setError("Please select a target column.");
      return;
    }
    setError(null);
    setConfiguring(true);
    try {
      const cfg = await configureDataset(dataset.id, {
        target_column: targetColumn,
        task_type: taskType,
        primary_metric: primaryMetric,
        excluded_columns: excludedColumns.filter((c) => c !== targetColumn),
        split_strategy: splitStrategy,
        group_column: splitStrategy === "group_aware" && groupColumn ? groupColumn : undefined,
        time_column: splitStrategy === "chronological" && timeColumn ? timeColumn : undefined,
        split_column: splitStrategy === "predefined" && splitColumn ? splitColumn : undefined,
        test_size: testSize,
        val_size: valSize,
        random_seed: randomSeed,
      });
      onConfigured(cfg);
      setCapabilities(null);
      setPrepVersion(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Configuration failed.");
    } finally {
      setConfiguring(false);
    }
  };

  const handleLoadCapabilities = async () => {
    if (!dataset || !configuration) return;
    setError(null);
    setPrepBusy(true);
    try {
      const caps = await getPreprocessingCapabilities(dataset.id, configuration.id);
      setCapabilities(caps);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to inspect preprocessing capabilities.");
    } finally {
      setPrepBusy(false);
    }
  };

  const handleValidateCleaningPipeline = async () => {
    if (!dataset || !configuration) return;
    setError(null);
    setPrepBusy(true);
    try {
      const result = await applyPreprocessingPipeline(dataset.id, configuration.id, {
        version: "v1",
        name: "Training-Only Cleaning & Encoding Validation",
        steps: [
          {
            operation: "invalid_value_clean",
            justification: "Sanitize ±inf and sentinel strings before imputation.",
          },
          {
            operation: "median_impute",
            params: { add_indicator: true },
          },
        ],
        random_seed: configuration.random_seed,
      });
      setPrepVersion(result);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to apply Phase 2 pipeline.");
    } finally {
      setPrepBusy(false);
    }
  };

  const handleRollbackPreprocessing = async () => {
    if (!dataset || !configuration) return;
    setError(null);
    setPrepBusy(true);
    try {
      const rolled = await rollbackPreprocessingPipeline(dataset.id, configuration.id);
      setPrepVersion(rolled);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to roll back preprocessing version.");
    } finally {
      setPrepBusy(false);
    }
  };

  const handleStartRun = async () => {
    if (!dataset || !configuration) return;
    if (objective.trim().length < 3) {
      setError("Please enter a prediction objective (at least 3 characters).");
      return;
    }
    setError(null);
    setStarting(true);
    try {
      if (apiKeyInput.trim()) {
        const updated = await configureProvider({
          provider: llmProvider,
          api_key: apiKeyInput.trim(),
          model: llmModel.trim() || undefined,
        });
        setProviders(updated);
        setApiKeyInput("");
      }
      const run = await createRun({
        dataset_id: dataset.id,
        configuration_id: configuration.id,
        objective: objective.trim(),
        budget,
        llm_provider: llmProvider,
        llm_model: llmModel.trim() || undefined,
      });
      onRunCreated(run);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to start run.");
    } finally {
      setStarting(false);
    }
  };

  const metricsForTask = taskType === "classification" ? CLASSIFICATION_METRICS : REGRESSION_METRICS;

  return (
    <div className="stack stack--lg">
      {error && (
        <div className="alert alert--error" role="alert">
          {error}
        </div>
      )}

      <section className="card stack">
        <div>
          <h2 className="card-title">1. Upload Dataset (CSV or Image ZIP)</h2>
          <p className="card-subtitle">
            Upload a tabular CSV file or a ZIP folder of class-labeled images (up to 1 GB).
          </p>
        </div>

        <form onSubmit={handleUpload} className="stack">
          <div className="form-field">
            <label htmlFor="csv-upload" className="form-label">
              Dataset File (.csv or .zip)
            </label>
            <input
              id="csv-upload"
              type="file"
              accept=".csv,.zip,text/csv,application/zip"
              className="form-input"
              onChange={(e) => setSelectedFile(e.target.files?.[0] ?? null)}
            />
          </div>
          <div>
            <button type="submit" className="btn btn--primary" disabled={uploading}>
              {uploading ? "Uploading & Profiling..." : "Upload & Profile Dataset"}
            </button>
          </div>
        </form>

        {dataset && (
          <div className="stack">
            <div className="grid-4">
              <div className="metric-box">
                <div className="metric-label">Dataset</div>
                <div className="mono">{dataset.name}</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Detected Modality</div>
                <div className="mono">{dataset.profile.modality ?? "tabular"}</div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Rows × Columns</div>
                <div className="metric-value">
                  {dataset.num_rows} × {dataset.num_columns}
                </div>
              </div>
              <div className="metric-box">
                <div className="metric-label">Duplicate Rows (Features)</div>
                <div className="metric-value">
                  {dataset.profile.duplicate_rows} ({dataset.profile.duplicate_feature_rows ?? 0})
                </div>
              </div>
            </div>

            {dataset.profile.task_recommendation && (
              <div className="alert alert--info" style={{ display: "flex", justifyContent: "space-between", alignItems: "center", gap: 12, flexWrap: "wrap" }}>
                <div>
                  <strong>Detected Task Suggestion ({dataset.profile.task_recommendation.confidence}):</strong>{" "}
                  {dataset.profile.task_recommendation.reasoning}
                </div>
                <button
                  type="button"
                  className="btn"
                  onClick={() => {
                    const rec = dataset.profile.task_recommendation!;
                    setTargetColumn(rec.recommended_target);
                    setTaskType(rec.recommended_task_type);
                    setPrimaryMetric(rec.recommended_metric);
                    setSplitStrategy(rec.recommended_split_strategy);
                  }}
                >
                  Apply Suggested Setup
                </button>
              </div>
            )}

            {dataset.profile.warnings.length > 0 && (
              <div className="alert alert--warning">
                <strong>Profile Warnings:</strong>
                <ul>
                  {dataset.profile.warnings.map((w, i) => (
                    <li key={`${w.code}-${i}`}>{w.message}</li>
                  ))}
                </ul>
              </div>
            )}

            {dataset.profile.eda_report?.discrepancies && dataset.profile.eda_report.discrepancies.length > 0 && (
              <div className="alert alert--info">
                <strong>Data Scientist EDA Findings:</strong>
                <ul>
                  {dataset.profile.eda_report.discrepancies.map((d, i) => (
                    <li key={`${d.code}-${i}`}>
                      <strong>[{d.severity}]</strong> {d.summary} <em>Strategy: {d.suggested_strategy}</em>
                    </li>
                  ))}
                </ul>
              </div>
            )}

            {dataset.profile.eda_report?.image_analysis && (
              <div className="alert alert--info">
                <strong>Image Archive Quality &amp; Similarity EDA:</strong>
                <ul>
                  <li>
                    Images: valid={String(dataset.profile.eda_report.image_analysis.integrity?.valid_image_count ?? 0)}, corrupted=
                    {String(dataset.profile.eda_report.image_analysis.integrity?.corrupted_image_count ?? 0)}, exact_file_dups=
                    {String(dataset.profile.eda_report.image_analysis.similarity?.exact_duplicate_image_files ?? 0)}
                  </li>
                  <li>
                    Dimensions: unique_sizes={String(dataset.profile.eda_report.image_analysis.dimensions?.unique_dimensions_count ?? 1)}, width=[
                    {String(dataset.profile.eda_report.image_analysis.dimensions?.width_min ?? "?")}..
                    {String(dataset.profile.eda_report.image_analysis.dimensions?.width_max ?? "?")}], blur_count=
                    {String(dataset.profile.eda_report.image_analysis.photometrics?.blurry_image_count ?? 0)}
                  </li>
                  <li>
                    Foreground/Background: light_bg_ratio=
                    {String(dataset.profile.eda_report.image_analysis.background_foreground?.light_background_ratio ?? 0)}, fg_coverage_mean=
                    {String(dataset.profile.eda_report.image_analysis.background_foreground?.fg_area_ratio_mean ?? 0)}, border_noise=
                    {String(dataset.profile.eda_report.image_analysis.background_foreground?.border_noise_count ?? 0)}
                  </li>
                </ul>
              </div>
            )}

            <div className="table-wrap">
              <table className="data-table">
                <thead>
                  <tr>
                    <th>Column</th>
                    <th>Type &amp; Role</th>
                    <th>Missing / Invalid</th>
                    <th>Unique</th>
                  </tr>
                </thead>
                <tbody>
                  {dataset.profile.columns.map((col) => (
                    <tr key={col.name}>
                      <td className="mono">{col.name}</td>
                      <td>
                        {col.inferred_type}
                        {col.cardinality_tier ? ` (${col.cardinality_tier})` : ""}
                        {col.metadata_role ? ` [${col.metadata_role}]` : ""}
                      </td>
                      <td>
                        {col.missing_count} ({(col.missing_ratio * 100).toFixed(1)}%)
                        {col.invalid_count ? ` / ${col.invalid_count} invalid` : ""}
                      </td>
                      <td>{col.unique_count}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
        )}
      </section>

      {dataset && (
        <section className="card stack">
          <div>
            <h2 className="card-title">2. Configure Task, Splits &amp; Budget</h2>
            <p className="card-subtitle">
              Confirm the target column, task, evaluation metric, exclusions, and experiment limits.
            </p>
          </div>

          <form onSubmit={handleConfigure} className="stack">
            <div className="form-field">
              <label htmlFor="objective-input" className="form-label">
                Prediction Objective
              </label>
              <textarea
                id="objective-input"
                className="form-textarea"
                value={objective}
                onChange={(e) => setObjective(e.target.value)}
              />
            </div>

            <div className="grid-2">
              <div className="form-field">
                <label htmlFor="target-select" className="form-label">
                  Target Column
                </label>
                <select
                  id="target-select"
                  className="form-select"
                  value={targetColumn}
                  onChange={(e) => setTargetColumn(e.target.value)}
                >
                  {dataset.profile.columns.map((col) => (
                    <option key={col.name} value={col.name}>
                      {col.name} ({col.inferred_type})
                    </option>
                  ))}
                </select>
              </div>

              <div className="form-field">
                <label htmlFor="task-select" className="form-label">
                  Task Type
                </label>
                <select
                  id="task-select"
                  className="form-select"
                  value={taskType}
                  onChange={(e) => handleTaskChange(e.target.value as TaskType)}
                >
                  <option value="classification">Classification</option>
                  <option value="regression">Regression</option>
                </select>
              </div>

              <div className="form-field">
                <label htmlFor="metric-select" className="form-label">
                  Primary Metric
                </label>
                <select
                  id="metric-select"
                  className="form-select"
                  value={primaryMetric}
                  onChange={(e) => setPrimaryMetric(e.target.value as PrimaryMetric)}
                >
                  {metricsForTask.map((m) => (
                    <option key={m.value} value={m.value}>
                      {m.label}
                    </option>
                  ))}
                </select>
              </div>

              <div className="form-field">
                <label htmlFor="split-select" className="form-label">
                  Split Strategy
                </label>
                <select
                  id="split-select"
                  className="form-select"
                  value={splitStrategy}
                  onChange={(e) => setSplitStrategy(e.target.value as SplitStrategy)}
                >
                  <option value="stratified" disabled={taskType === "regression"}>
                    Stratified (Classification only)
                  </option>
                  <option value="random">Seeded Random</option>
                  <option value="duplicate_aware">Duplicate-Aware (Group identical features)</option>
                  <option value="group_aware">Group-Aware (Keep entity/patient IDs together)</option>
                  <option value="chronological">Chronological (Time-ordered future test)</option>
                  <option value="predefined">Predefined Split (Column or ZIP train/val/test)</option>
                </select>
              </div>
            </div>

            {splitStrategy === "group_aware" && (
              <div className="form-field">
                <label htmlFor="group-col-select" className="form-label">
                  Group Column (Required for Group-Aware Split)
                </label>
                <select
                  id="group-col-select"
                  className="form-select"
                  value={groupColumn}
                  onChange={(e) => setGroupColumn(e.target.value)}
                >
                  <option value="">-- Select group identifier column --</option>
                  {dataset.profile.columns
                    .filter((col) => col.name !== targetColumn)
                    .map((col) => (
                      <option key={col.name} value={col.name}>
                        {col.name} ({col.unique_count} groups)
                      </option>
                    ))}
                </select>
              </div>
            )}

            {splitStrategy === "chronological" && (
              <div className="form-field">
                <label htmlFor="time-col-select" className="form-label">
                  Timestamp / Order Column (Optional; blank uses row order)
                </label>
                <select
                  id="time-col-select"
                  className="form-select"
                  value={timeColumn}
                  onChange={(e) => setTimeColumn(e.target.value)}
                >
                  <option value="">Use existing row order</option>
                  {dataset.profile.columns
                    .filter((col) => col.name !== targetColumn)
                    .map((col) => (
                      <option key={col.name} value={col.name}>
                        {col.name}
                      </option>
                    ))}
                </select>
              </div>
            )}

            {splitStrategy === "predefined" && (
              <div className="form-field">
                <label htmlFor="split-col-select" className="form-label">
                  Predefined Split Column (Optional for ZIP train/val/test archives)
                </label>
                <select
                  id="split-col-select"
                  className="form-select"
                  value={splitColumn}
                  onChange={(e) => setSplitColumn(e.target.value)}
                >
                  <option value="">Use ZIP folder structure (train/val/test)</option>
                  {dataset.profile.columns
                    .filter((col) => col.name !== targetColumn)
                    .map((col) => (
                      <option key={col.name} value={col.name}>
                        {col.name}
                      </option>
                    ))}
                </select>
              </div>
            )}

            <div className="form-field">
              <span className="form-label">Exclude Columns (optional)</span>
              <div className="checkbox-grid">
                {dataset.profile.columns
                  .filter((col) => col.name !== targetColumn)
                  .map((col) => (
                    <label key={col.name} className="checkbox-chip">
                      <input
                        type="checkbox"
                        checked={excludedColumns.includes(col.name)}
                        onChange={() => toggleExcluded(col.name)}
                      />
                      <span className="mono">{col.name}</span>
                    </label>
                  ))}
              </div>
            </div>

            <div className="grid-4">
              <div className="form-field">
                <label htmlFor="test-size" className="form-label">
                  Test Size
                </label>
                <input
                  id="test-size"
                  type="number"
                  step="0.05"
                  min="0.05"
                  max="0.4"
                  className="form-input"
                  value={testSize}
                  onChange={(e) => setTestSize(Number(e.target.value))}
                />
              </div>
              <div className="form-field">
                <label htmlFor="val-size" className="form-label">
                  Validation Size
                </label>
                <input
                  id="val-size"
                  type="number"
                  step="0.05"
                  min="0.05"
                  max="0.4"
                  className="form-input"
                  value={valSize}
                  onChange={(e) => setValSize(Number(e.target.value))}
                />
              </div>
              <div className="form-field">
                <label htmlFor="seed-input" className="form-label">
                  Random Seed
                </label>
                <input
                  id="seed-input"
                  type="number"
                  min="0"
                  className="form-input"
                  value={randomSeed}
                  onChange={(e) => setRandomSeed(Number(e.target.value))}
                />
              </div>
              <div className="form-field">
                <label htmlFor="max-candidates" className="form-label">
                  Max Candidates
                </label>
                <input
                  id="max-candidates"
                  type="number"
                  min="1"
                  max="20"
                  className="form-input"
                  value={budget.max_candidates}
                  onChange={(e) =>
                    setBudget((b) => ({ ...b, max_candidates: Number(e.target.value) }))
                  }
                />
              </div>
            </div>

            <div className="grid-2">
              <div className="form-field">
                <label htmlFor="max-trials" className="form-label">
                  Max Tuning Trials
                </label>
                <input
                  id="max-trials"
                  type="number"
                  min="1"
                  max="100"
                  className="form-input"
                  value={budget.max_tuning_trials}
                  onChange={(e) =>
                    setBudget((b) => ({ ...b, max_tuning_trials: Number(e.target.value) }))
                  }
                />
              </div>
              <div className="form-field">
                <label htmlFor="max-llm-calls" className="form-label">
                  Max LLM Calls
                </label>
                <input
                  id="max-llm-calls"
                  type="number"
                  min="1"
                  max="50"
                  className="form-input"
                  value={budget.max_llm_calls}
                  onChange={(e) =>
                    setBudget((b) => ({ ...b, max_llm_calls: Number(e.target.value) }))
                  }
                />
              </div>
            </div>

            <div className="form-field">
              <label htmlFor="max-wall-clock" className="form-label">
                Max Elapsed Time (seconds — {(budget.max_wall_clock_seconds / 60).toFixed(1)} min, max 3600s)
              </label>
              <input
                id="max-wall-clock"
                type="number"
                min="10"
                max="3600"
                className="form-input"
                value={budget.max_wall_clock_seconds}
                onChange={(e) =>
                  setBudget((b) => ({ ...b, max_wall_clock_seconds: Number(e.target.value) }))
                }
              />
            </div>

            <div className="grid-2">
              <div className="form-field">
                <label htmlFor="llm-provider-select" className="form-label">
                  LLM Provider
                </label>
                <select
                  id="llm-provider-select"
                  className="form-select"
                  value={llmProvider}
                  onChange={(e) => handleProviderChange(e.target.value as LLMProviderName)}
                >
                  <option value="gemini">Google Gemini</option>
                  <option value="groq">Groq</option>
                  <option value="openai">OpenAI</option>
                  <option value="anthropic">Anthropic</option>
                </select>
              </div>
              <div className="form-field">
                <label htmlFor="llm-model-input" className="form-label">
                  Model
                </label>
                <input
                  id="llm-model-input"
                  list="llm-model-suggestions"
                  className="form-input"
                  value={llmModel}
                  onChange={(e) => setLlmModel(e.target.value)}
                  placeholder="Model name"
                />
                <datalist id="llm-model-suggestions">
                  {(selectedProviderMeta?.suggested_models ?? []).map((m) => (
                    <option key={m} value={m} />
                  ))}
                </datalist>
              </div>
            </div>

            <div className="form-field">
              <label htmlFor="llm-api-key-input" className="form-label">
                {selectedProviderMeta?.label ?? llmProvider} API Key{" "}
                {selectedProviderMeta?.configured ? "(Configured)" : "(Not configured)"}
              </label>
              <div className="header-actions">
                <input
                  id="llm-api-key-input"
                  type="password"
                  className="form-input"
                  value={apiKeyInput}
                  onChange={(e) => setApiKeyInput(e.target.value)}
                  placeholder={
                    selectedProviderMeta?.configured
                      ? "Key saved on server (paste new key to replace)"
                      : "Paste API key here"
                  }
                  autoComplete="off"
                />
                <button
                  type="button"
                  className="btn"
                  disabled={savingKey || !apiKeyInput.trim()}
                  onClick={handleSaveKey}
                >
                  {savingKey ? "Saving..." : "Save Key"}
                </button>
              </div>
              {keyMessage && <p className="muted">{keyMessage}</p>}
            </div>

            <div className="header-actions">
              <button type="submit" className="btn" disabled={configuring}>
                {configuring ? "Validating..." : "Validate & Lock Splits"}
              </button>
              <button
                type="button"
                className="btn btn--primary"
                disabled={!configuration || starting}
                onClick={handleStartRun}
                title={!configuration ? "Validate configuration and lock splits first" : undefined}
              >
                {starting ? "Enqueueing Run..." : "Start AutoML Run"}
              </button>
            </div>
          </form>

          {configuration && (
            <div className="stack">
              <div className="alert alert--info">
                Splits locked ({configuration.split_strategy}, seed {configuration.random_seed}):{" "}
                <strong>{configuration.train_rows}</strong> train /{" "}
                <strong>{configuration.val_rows}</strong> validation /{" "}
                <strong>{configuration.test_rows}</strong> held-out test rows.
              </div>
              {configuration.warnings.length > 0 && (
                <div className="alert alert--warning">
                  <strong>Configuration &amp; Leakage Warnings:</strong>
                  <ul>
                    {configuration.warnings.map((w, i) => (
                      <li key={`${w.code}-${i}`}>{w.message}</li>
                    ))}
                  </ul>
                </div>
              )}
              {configuration.data_diagnosis && (
                <div className="stack">
                  <div className="alert alert--info">
                    <strong>
                      Training-Only Data Diagnosis ({configuration.data_diagnosis.training_samples_analyzed} train rows analyzed; test set isolated)
                    </strong>
                    {Number(configuration.data_diagnosis.contradictory_samples?.contradictory_groups ?? 0) > 0 && (
                      <span>
                        {" "}
                        | Contradictory profiles: {String(configuration.data_diagnosis.contradictory_samples.contradictory_groups)} group(s) (
                        {String(configuration.data_diagnosis.contradictory_samples.contradictory_rows)} rows)
                      </span>
                    )}
                  </div>
                  {configuration.data_diagnosis.findings.length > 0 && (
                    <div className="table-wrap">
                      <table className="data-table">
                        <thead>
                          <tr>
                            <th>Issue</th>
                            <th>Severity</th>
                            <th>Affected</th>
                            <th>Impact &amp; Recommended Strategies</th>
                          </tr>
                        </thead>
                        <tbody>
                          {configuration.data_diagnosis.findings.map((f, idx) => (
                            <tr key={`${f.issue}-${idx}`}>
                              <td className="mono">{f.issue}</td>
                              <td>{f.severity}</td>
                              <td className="mono">{f.affected.join(", ")}</td>
                              <td>
                                <div>{f.impact}</div>
                                <div className="muted">
                                  Strategies: {f.recommended_strategies.join(" ")}
                                </div>
                              </td>
                            </tr>
                          ))}
                        </tbody>
                      </table>
                    </div>
                  )}
                </div>
              )}

              <div className="stack">
                <div className="header-actions">
                  <button
                    type="button"
                    className="btn"
                    disabled={prepBusy}
                    onClick={handleLoadCapabilities}
                  >
                    {prepBusy ? "Working..." : "Inspect Preprocessing Capabilities"}
                  </button>
                  <button
                    type="button"
                    className="btn"
                    disabled={prepBusy}
                    onClick={handleValidateCleaningPipeline}
                  >
                    Validate Cleaning Pipeline (Train Only)
                  </button>
                  {prepVersion && (
                    <button
                      type="button"
                      className="btn"
                      disabled={prepBusy}
                      onClick={handleRollbackPreprocessing}
                    >
                      Rollback to Baseline
                    </button>
                  )}
                </div>

                {capabilities && (
                  <div className="alert alert--info">
                    <strong>
                      Preprocessing Capability Registry ({capabilities.capabilities.length} operations for {capabilities.modality}):
                    </strong>
                    {capabilities.capabilities.some((c) => Boolean(c.operation_mode)) && (
                      <div className="muted">
                        Modes:{" "}
                        {Array.from(
                          new Set(capabilities.capabilities.map((c) => c.operation_mode).filter(Boolean))
                        ).join(", ")}
                      </div>
                    )}
                    {capabilities.recommended_by_issue.length > 0 && (
                      <ul>
                        {capabilities.recommended_by_issue.map((rec, i) => (
                          <li key={`${rec.issue}-${i}`}>
                            <span className="mono">{rec.issue}</span> ({rec.severity}):{" "}
                            <span className="mono">{rec.candidate_operations.join(", ")}</span>
                          </li>
                        ))}
                      </ul>
                    )}
                  </div>
                )}

                {prepVersion && (
                  <div className="stack">
                    <div className="alert alert--info">
                      <strong>
                        Version {prepVersion.version_id} ({prepVersion.validation_report.analysis_scope})
                      </strong>{" "}
                      | shape=[{prepVersion.validation_report.input_shape.join("x")}] → [
                      {prepVersion.validation_report.output_shape.join("x")}] | missing:{" "}
                      {prepVersion.validation_report.total_missing_before} →{" "}
                      {prepVersion.validation_report.total_missing_after} | invalid:{" "}
                      {prepVersion.validation_report.total_invalid_before} →{" "}
                      {prepVersion.validation_report.total_invalid_after}
                      {prepVersion.validation_report.imbalance_ratio_before != null &&
                        prepVersion.validation_report.imbalance_ratio_after != null && (
                          <>
                            {" "}
                            | imbalance: {prepVersion.validation_report.imbalance_ratio_before.toFixed(2)} →{" "}
                            {prepVersion.validation_report.imbalance_ratio_after.toFixed(2)}
                          </>
                        )}
                      {typeof prepVersion.validation_report.sample_lineage_count === "number" && (
                        <> | lineage records: {prepVersion.validation_report.sample_lineage_count}</>
                      )}
                      {typeof prepVersion.validation_report.total_cpu_time_seconds === "number" && (
                        <> | CPU: {prepVersion.validation_report.total_cpu_time_seconds.toFixed(4)}s</>
                      )}
                      {prepVersion.validation_report.cache_key_fingerprint && (
                        <> | key={prepVersion.validation_report.cache_key_fingerprint.slice(0, 12)}</>
                      )}
                      {prepVersion.validation_report.cache_hit ? " | [CACHE HIT]" : ""}
                      {prepVersion.validation_report.rolled_back ? " | [ROLLED BACK]" : ""}
                    </div>
                    {prepVersion.validation_report.steps.length > 0 && (
                      <div className="table-wrap">
                        <table className="data-table">
                          <thead>
                            <tr>
                              <th>Step &amp; Mode</th>
                              <th>Before → After Missing / Invalid</th>
                              <th>Samples / Variance</th>
                              <th>Wall / CPU / Memory</th>
                            </tr>
                          </thead>
                          <tbody>
                            {prepVersion.validation_report.steps.map((s) => (
                              <tr key={s.step_id}>
                                <td>
                                  <span className="mono">{s.operation}</span>
                                  {s.operation_mode && <div className="muted">{s.operation_mode}</div>}
                                </td>
                                <td>
                                  missing {s.missing_before}→{s.missing_after}, invalid {s.invalid_before}→
                                  {s.invalid_after}
                                </td>
                                <td>
                                  affected={s.affected_records}
                                  {Boolean(s.generated_samples) && `, +${s.generated_samples}`}
                                  {Boolean(s.removed_samples) && `, -${s.removed_samples}`}
                                  {s.explained_variance_ratio != null &&
                                    `, EV=${(s.explained_variance_ratio * 100).toFixed(1)}%`}
                                </td>
                                <td>
                                  {s.execution_time_seconds.toFixed(4)}s
                                  {typeof s.cpu_time_seconds === "number"
                                    ? ` (${s.cpu_time_seconds.toFixed(4)}s CPU)`
                                    : ""}{" "}
                                  / {(s.memory_bytes_after / 1024).toFixed(1)} KB
                                </td>
                              </tr>
                            ))}
                          </tbody>
                        </table>
                      </div>
                    )}
                  </div>
                )}
              </div>
            </div>
          )}
        </section>
      )}
    </div>
  );
};
