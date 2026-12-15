import type {
  BenchmarkInfo,
  Comparison,
  ConditionInfo,
  ExperimentConfig,
  ModelsResponse,
  PromptDefaults,
  RunDetail,
  RunMetrics,
  RunSummary,
  Trajectories,
  ValidationPreview,
} from "./types";

export const API_URL = process.env.NEXT_PUBLIC_API_URL ?? "http://127.0.0.1:8000";

export class ApiError extends Error {
  constructor(
    message: string,
    public status: number,
  ) {
    super(message);
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(`${API_URL}${path}`, {
      ...init,
      headers: { "Content-Type": "application/json", ...init?.headers },
    });
  } catch {
    throw new ApiError(
      `Cannot reach the backend at ${API_URL}. Start it with \`make dev\`.`,
      0,
    );
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail =
        typeof body.detail === "string"
          ? body.detail
          : Array.isArray(body.detail)
            ? body.detail
                .map((d: { loc?: string[]; msg: string }) => `${(d.loc ?? []).slice(1).join(".")}: ${d.msg}`)
                .join("; ")
            : JSON.stringify(body.detail);
    } catch {}
    throw new ApiError(detail, res.status);
  }
  return res.json() as Promise<T>;
}

const post = <T>(path: string, body?: unknown) =>
  request<T>(path, { method: "POST", body: body === undefined ? undefined : JSON.stringify(body) });

export const api = {
  models: (provider?: string, baseUrl?: string | null) => {
    const q = new URLSearchParams();
    if (provider) q.set("provider", provider);
    if (baseUrl) q.set("base_url", baseUrl);
    return request<ModelsResponse>(`/models?${q}`);
  },
  benchmarks: () => request<BenchmarkInfo[]>("/benchmarks"),
  conditions: () => request<ConditionInfo[]>("/conditions"),
  compare: (ids: string[], reference?: string) => {
    const q = new URLSearchParams({ ids: ids.join(",") });
    if (reference) q.set("reference", reference);
    return request<Comparison>(`/compare?${q}`);
  },
  compareCsvUrl: (ids: string[], reference?: string) => {
    const q = new URLSearchParams({ ids: ids.join(","), format: "csv" });
    if (reference) q.set("reference", reference);
    return `${API_URL}/compare?${q}`;
  },
  prompts: () => request<PromptDefaults>("/prompts"),
  validate: (config: ExperimentConfig) => post<ValidationPreview>("/experiments/validate", config),
  start: (config: ExperimentConfig) => post<RunSummary>("/experiments", config),
  list: () => request<RunSummary[]>("/experiments"),
  get: (id: string) => request<RunDetail>(`/experiments/${id}`),
  metrics: (id: string) => request<RunMetrics>(`/experiments/${id}/metrics`),
  trajectories: (id: string) => request<Trajectories>(`/experiments/${id}/trajectories`),
  cancel: (id: string) => post<RunSummary>(`/experiments/${id}/cancel`),
  resume: (id: string) => post<RunSummary>(`/experiments/${id}/resume`),
  exportUrl: (id: string, format: "json" | "jsonl" | "csv" | "parquet" | "bundle") =>
    `${API_URL}/experiments/${id}/export?format=${format}`,
  eventsUrl: (id: string) => `${API_URL}/experiments/${id}/events`,
};
