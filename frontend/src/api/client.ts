import type {
  ApprovedModelResponse,
  DatasetConfigurationResponse,
  DatasetConfigureRequest,
  DatasetResponse,
  PredictResponse,
  PreprocessingCapabilitiesResponse,
  PreprocessingPipelineSpec,
  ProviderStatusResponse,
  RunBudget,
  RunEventResponse,
  RunListItem,
  RunResponse,
  VersionedPreprocessingResponse,
} from "../types/api";

export const API_BASE_URL =
  import.meta.env.VITE_API_BASE_URL?.replace(/\/$/, "") || "http://localhost:8000";

async function handleResponse<T>(resp: Response): Promise<T> {
  if (!resp.ok) {
    let detail = `Request failed with status ${resp.status}`;
    try {
      const body = await resp.json();
      if (typeof body?.detail === "string") {
        detail = body.detail;
      } else if (Array.isArray(body?.detail)) {
        detail = body.detail.map((e: { msg?: string }) => e.msg || JSON.stringify(e)).join("; ");
      }
    } catch {
      // keep default detail
    }
    throw new Error(detail);
  }
  return resp.json() as Promise<T>;
}

export async function uploadDataset(file: File): Promise<DatasetResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const resp = await fetch(`${API_BASE_URL}/datasets`, {
    method: "POST",
    body: formData,
  });
  return handleResponse<DatasetResponse>(resp);
}

export async function configureDataset(
  datasetId: string,
  payload: DatasetConfigureRequest
): Promise<DatasetConfigurationResponse> {
  const resp = await fetch(`${API_BASE_URL}/datasets/${datasetId}/configure`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse<DatasetConfigurationResponse>(resp);
}

export async function getPreprocessingCapabilities(
  datasetId: string,
  configId: string
): Promise<PreprocessingCapabilitiesResponse> {
  const resp = await fetch(
    `${API_BASE_URL}/datasets/${datasetId}/configurations/${configId}/preprocessing/capabilities`
  );
  return handleResponse<PreprocessingCapabilitiesResponse>(resp);
}

export async function listPreprocessingVersions(
  datasetId: string,
  configId: string
): Promise<VersionedPreprocessingResponse[]> {
  const resp = await fetch(
    `${API_BASE_URL}/datasets/${datasetId}/configurations/${configId}/preprocessing/versions`
  );
  return handleResponse<VersionedPreprocessingResponse[]>(resp);
}

export async function applyPreprocessingPipeline(
  datasetId: string,
  configId: string,
  spec: PreprocessingPipelineSpec
): Promise<VersionedPreprocessingResponse> {
  const resp = await fetch(
    `${API_BASE_URL}/datasets/${datasetId}/configurations/${configId}/preprocessing/apply`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(spec),
    }
  );
  return handleResponse<VersionedPreprocessingResponse>(resp);
}

export async function rollbackPreprocessingPipeline(
  datasetId: string,
  configId: string,
  targetVersionId?: string
): Promise<VersionedPreprocessingResponse> {
  const q = targetVersionId ? `?target_version_id=${encodeURIComponent(targetVersionId)}` : "";
  const resp = await fetch(
    `${API_BASE_URL}/datasets/${datasetId}/configurations/${configId}/preprocessing/rollback${q}`,
    { method: "POST" }
  );
  return handleResponse<VersionedPreprocessingResponse>(resp);
}

export async function listProviders(): Promise<ProviderStatusResponse[]> {
  const resp = await fetch(`${API_BASE_URL}/runs/providers`);
  return handleResponse<ProviderStatusResponse[]>(resp);
}

export async function configureProvider(payload: {
  provider: string;
  api_key?: string;
  model?: string;
}): Promise<ProviderStatusResponse[]> {
  const resp = await fetch(`${API_BASE_URL}/runs/providers`, {
    method: "PUT",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse<ProviderStatusResponse[]>(resp);
}

export async function createRun(payload: {
  dataset_id: string;
  configuration_id: string;
  objective: string;
  budget: RunBudget;
  llm_provider?: string;
  llm_model?: string;
}): Promise<RunResponse> {
  const resp = await fetch(`${API_BASE_URL}/runs`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  return handleResponse<RunResponse>(resp);
}

export async function listRuns(): Promise<RunListItem[]> {
  const resp = await fetch(`${API_BASE_URL}/runs`);
  return handleResponse<RunListItem[]>(resp);
}

export async function getRun(runId: string): Promise<RunResponse> {
  const resp = await fetch(`${API_BASE_URL}/runs/${runId}`);
  return handleResponse<RunResponse>(resp);
}

export async function cancelRun(runId: string): Promise<RunResponse> {
  const resp = await fetch(`${API_BASE_URL}/runs/${runId}/cancel`, {
    method: "POST",
  });
  return handleResponse<RunResponse>(resp);
}

export async function approveRun(runId: string): Promise<ApprovedModelResponse> {
  const resp = await fetch(`${API_BASE_URL}/runs/${runId}/approve`, {
    method: "POST",
  });
  return handleResponse<ApprovedModelResponse>(resp);
}

export async function rejectRun(
  runId: string,
  reason = "Rejected after review."
): Promise<{ run_id: string; approval_state: string; reason: string }> {
  const resp = await fetch(
    `${API_BASE_URL}/runs/${runId}/reject?reason=${encodeURIComponent(reason)}`,
    { method: "POST" }
  );
  return handleResponse<{ run_id: string; approval_state: string; reason: string }>(resp);
}

export function getArtifactDownloadUrl(runId: string, kind: string): string {
  return `${API_BASE_URL}/runs/${runId}/artifacts?kind=${encodeURIComponent(kind)}`;
}

export function getPreprocessingExportUrl(
  datasetId: string,
  configId: string,
  versionId: string,
  kind: "joblib" | "metadata" | "lineage" = "joblib"
): string {
  return `${API_BASE_URL}/datasets/${datasetId}/configurations/${configId}/preprocessing/versions/${versionId}/export?kind=${kind}`;
}

export async function listApprovedModels(): Promise<ApprovedModelResponse[]> {
  const resp = await fetch(`${API_BASE_URL}/models`);
  return handleResponse<ApprovedModelResponse[]>(resp);
}

export async function predictWithModel(
  modelId: string,
  records: Array<Record<string, unknown>>
): Promise<PredictResponse> {
  const resp = await fetch(`${API_BASE_URL}/models/${modelId}/predict`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ records }),
  });
  return handleResponse<PredictResponse>(resp);
}

export async function predictWithImageModel(modelId: string, file: File): Promise<PredictResponse> {
  const formData = new FormData();
  formData.append("file", file);
  const resp = await fetch(`${API_BASE_URL}/models/${modelId}/predict-image`, {
    method: "POST",
    body: formData,
  });
  return handleResponse<PredictResponse>(resp);
}

export function subscribeToRunEvents(
  runId: string,
  afterId: number,
  onEvent: (event: RunEventResponse) => void,
  onError?: () => void
): () => void {
  if (typeof EventSource === "undefined") {
    return () => {};
  }
  const source = new EventSource(`${API_BASE_URL}/runs/${runId}/events?after_id=${afterId}`);
  const eventTypes = [
    "status_changed",
    "plan_updated",
    "tool_started",
    "tool_completed",
    "tool_failed",
    "model_approved",
    "run_completed",
    "run_failed",
    "run_cancelled",
  ];

  const handler = (ev: MessageEvent) => {
    try {
      const parsed = JSON.parse(ev.data) as RunEventResponse;
      onEvent(parsed);
    } catch {
      // ignore malformed frame
    }
  };

  for (const t of eventTypes) {
    source.addEventListener(t, handler);
  }
  source.onerror = () => {
    if (onError) onError();
  };

  return () => {
    source.close();
  };
}
