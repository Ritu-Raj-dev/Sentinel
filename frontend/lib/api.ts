import type {
  AnalyticsDistributionResponse,
  AnalyticsOverviewResponse,
  AnalyticsTrendsResponse,
  BatchPredictionResponse,
  ExplanationPayload,
  GlobalExplanationResponse,
  HealthResponse,
  ModelsSummaryResponse,
  PaginatedPredictionsResponse,
  PredictionDetailResponse,
  PredictionMode,
  SinglePredictionResponse,
} from "@/types/api";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") || "http://localhost:8000";

export class ApiError extends Error {
  status: number;
  constructor(message: string, status: number) {
    super(message);
    this.name = "ApiError";
    this.status = status;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const url = `${API_BASE_URL}${path}`;
  let response: Response;
  try {
    response = await fetch(url, {
      ...init,
      headers: {
        ...(init?.body instanceof FormData ? {} : { "Content-Type": "application/json" }),
        ...init?.headers,
      },
      cache: "no-store",
    });
  } catch {
    throw new ApiError(
      `Unable to reach SENTINEL API at ${API_BASE_URL}. Verify the backend server is running.`,
      0
    );
  }

  if (!response.ok) {
    let detail = `Request failed with status ${response.status}`;
    try {
      const payload = (await response.json()) as { detail?: string };
      if (payload?.detail) detail = payload.detail;
    } catch {
      // keep default status text
    }
    throw new ApiError(detail, response.status);
  }

  return (await response.json()) as T;
}

export const sentinelApi = {
  getHealth: () => requestJson<HealthResponse>("/health"),

  getModels: () => requestJson<ModelsSummaryResponse>("/api/v1/models"),

  getAnalyticsOverview: (mode?: PredictionMode) =>
    requestJson<AnalyticsOverviewResponse>(
      mode ? `/api/v1/analytics/overview?mode=${mode}` : "/api/v1/analytics/overview"
    ),

  getAnalyticsTrends: () => requestJson<AnalyticsTrendsResponse>("/api/v1/analytics/trends"),

  getAnalyticsDistribution: (params?: {
    category?: string;
    start_date?: string;
    end_date?: string;
  }) => {
    const query = new URLSearchParams();
    if (params?.category) query.set("category", params.category);
    if (params?.start_date) query.set("start_date", params.start_date);
    if (params?.end_date) query.set("end_date", params.end_date);
    const qs = query.toString();
    return requestJson<AnalyticsDistributionResponse>(
      `/api/v1/analytics/distribution${qs ? `?${qs}` : ""}`
    );
  },

  getPredictions: (params?: {
    page?: number;
    page_size?: number;
    search?: string;
    label?: string;
    risk_level?: string;
    is_attack?: boolean;
    mode?: PredictionMode;
    start_date?: string;
    end_date?: string;
  }) => {
    const query = new URLSearchParams();
    if (params?.page) query.set("page", String(params.page));
    if (params?.page_size) query.set("page_size", String(params.page_size));
    if (params?.search) query.set("search", params.search);
    if (params?.label) query.set("label", params.label);
    if (params?.risk_level) query.set("risk_level", params.risk_level);
    if (params?.is_attack !== undefined) query.set("is_attack", String(params.is_attack));
    if (params?.mode) query.set("mode", params.mode);
    if (params?.start_date) query.set("start_date", params.start_date);
    if (params?.end_date) query.set("end_date", params.end_date);
    const qs = query.toString();
    return requestJson<PaginatedPredictionsResponse>(
      `/api/v1/predictions${qs ? `?${qs}` : ""}`
    );
  },

  getPredictionDetail: (predictionId: string) =>
    requestJson<PredictionDetailResponse>(`/api/v1/predictions/${predictionId}`),

  explainPrediction: (predictionId: string) =>
    requestJson<ExplanationPayload>(`/api/v1/predictions/${predictionId}/explain`, {
      method: "POST",
    }),

  predictSingle: (payload: {
    features: Record<string, number>;
    mode: PredictionMode;
    include_explanation: boolean;
  }) =>
    requestJson<SinglePredictionResponse>("/api/v1/predict", {
      method: "POST",
      body: JSON.stringify(payload),
    }),

  predictBatch: (file: File, mode: PredictionMode) => {
    const formData = new FormData();
    formData.append("file", file);
    formData.append("mode", mode);
    return requestJson<BatchPredictionResponse>("/api/v1/predict/batch", {
      method: "POST",
      body: formData,
    });
  },

  getBatchJobStatus: (jobId: string) =>
    requestJson<BatchPredictionResponse>(`/api/v1/predict/batch/${jobId}`),

  getGlobalExplanations: (mode: PredictionMode = "binary") =>
    requestJson<GlobalExplanationResponse>(`/api/v1/explanations/global?mode=${mode}`),

  getFigureUrl: (filename: string) => `${API_BASE_URL}/api/v1/reports/figures/${filename}`,

  getBatchDownloadUrl: (downloadPath: string) =>
    downloadPath.startsWith("http") ? downloadPath : `${API_BASE_URL}${downloadPath}`,
};
