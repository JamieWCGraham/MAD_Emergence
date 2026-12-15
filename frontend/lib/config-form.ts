import type { AnalysisConfig, BenchmarkName, Condition, ExperimentConfig, Provider, TopologyType } from "./types";

export interface EndpointForm {
  name: string;
  provider: Provider;
  baseUrl: string;
  apiKeyEnv: string;
  maxConcurrency: number | null;
  contextLength: number | null;
  quantization: string;
}

export interface PopulationGroup {
  id: string;
  count: number;
  /** Name of an additional endpoint (see FormState.endpoints); empty = the default endpoint. */
  endpoint?: string;
  /** Overrides the default system prompt for this group; empty = inherit. */
  systemPrompt?: string;
  /** Passed through unchanged so duplicating a run keeps e.g. Gemma-2's merge_into_user. */
  systemRole?: "native" | "merge_into_user" | null;
}

export interface FormState {
  name: string;
  provider: Provider;
  baseUrl: string;
  maxConcurrency: number;
  apiKeyEnv: string;
  maxRetries: number;
  contextLength: number | null;
  structuredOutput: boolean;
  /** Extra inference servers for heterogeneous populations. */
  endpoints: EndpointForm[];
  population: PopulationGroup[];
  /** Default system prompt for all agents; empty = built-in. */
  systemPrompt: string;
  topology: TopologyType;
  directed: boolean;
  rounds: number;
  temperature: number;
  topP: number;
  maxTokens: number;
  condition: Condition;
  benchmark: BenchmarkName;
  sampleSize: number | null;
  /** Pinned question ids (from `project-c freeze` or a duplicated run); null = seeded sampling. */
  questionIds: string[] | null;
  /** Not editable in the form; carried through so duplicating a run keeps its statistics settings. */
  analysis?: AnalysisConfig;
  nearConsensusThresholds?: number[];
  customText: string; // one question per line; optional ground truth after " => "
  seed: number;
  peerOrder: "fixed" | "randomized";
  reasoningVisibility: "full" | "answer_only";
  tieBreak: "seeded_random" | "lexicographic" | "first";
  customAdjacency?: number[][] | null;
}

export const PROVIDER_DEFAULTS: Record<Provider, { models: PopulationGroup[]; baseUrl: string; maxTokens: number }> = {
  mock: { models: [{ id: "mock-a", count: 2 }, { id: "mock-b", count: 2 }], baseUrl: "", maxTokens: 1024 },
  ollama: {
    models: [{ id: "qwen3:4b", count: 2 }, { id: "gemma3:4b", count: 2 }],
    baseUrl: "http://localhost:11434/v1",
    maxTokens: 2048,
  },
  vllm: { models: [{ id: "Qwen/Qwen3-4B", count: 4 }], baseUrl: "http://localhost:8000/v1", maxTokens: 2048 },
};

export const DEFAULT_FORM: FormState = {
  name: "ring_debate",
  provider: "mock",
  baseUrl: "",
  maxConcurrency: 4,
  apiKeyEnv: "",
  maxRetries: 0,
  contextLength: null,
  structuredOutput: false,
  endpoints: [],
  population: PROVIDER_DEFAULTS.mock.models,
  systemPrompt: "",
  topology: "ring",
  directed: false,
  rounds: 2,
  temperature: 0.7,
  topP: 1.0,
  maxTokens: 1024,
  condition: "debate",
  benchmark: "synthetic",
  sampleSize: 6,
  questionIds: null,
  customText: "What is 17 * 24?  => 408\nA bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How many cents does the ball cost? => 5",
  seed: 42,
  peerOrder: "randomized",
  reasoningVisibility: "full",
  tieBreak: "seeded_random",
};

export function parseCustomQuestions(text: string) {
  return text
    .split("\n")
    .map((l) => l.trim())
    .filter(Boolean)
    .map((line) => {
      const idx = line.lastIndexOf("=>");
      if (idx === -1) return { question: line, answer: null };
      const q = line.slice(0, idx).trim();
      const a = line.slice(idx + 2).trim();
      return { question: q || line, answer: a || null };
    });
}

export const newEndpoint = (n: number): EndpointForm => ({
  name: `endpoint_${n}`,
  provider: "vllm",
  baseUrl: `http://localhost:${8000 + n}/v1`,
  apiKeyEnv: "",
  maxConcurrency: null,
  contextLength: null,
  quantization: "",
});

export function formToConfig(f: FormState): ExperimentConfig {
  const questions = f.benchmark === "custom" ? parseCustomQuestions(f.customText) : null;
  return {
    name: f.name.trim() || "untitled",
    seed: f.seed,
    inference: {
      provider: f.provider,
      base_url: f.baseUrl.trim() || null,
      max_concurrency: f.maxConcurrency,
      api_key_env: f.apiKeyEnv.trim() || null,
      max_retries: f.maxRetries,
      structured_output: f.structuredOutput,
      context_length: f.contextLength,
      endpoints: Object.fromEntries(
        f.endpoints
          .filter((e) => e.name.trim())
          .map((e) => [
            e.name.trim(),
            {
              provider: e.provider,
              base_url: e.baseUrl.trim() || null,
              api_key_env: e.apiKeyEnv.trim() || null,
              max_concurrency: e.maxConcurrency,
              context_length: e.contextLength,
              quantization: e.quantization.trim() || null,
            },
          ]),
      ),
    },
    population: {
      models: f.population
        .filter((m) => m.id.trim() && m.count > 0)
        .map((m) => ({
          id: m.id.trim(),
          count: m.count,
          system_prompt: m.systemPrompt?.trim() || null,
          endpoint: m.endpoint && f.endpoints.some((e) => e.name.trim() === m.endpoint) ? m.endpoint : null,
          ...(m.systemRole ? { system_role: m.systemRole } : {}),
        })),
    },
    topology: {
      type: f.topology,
      directed: f.directed,
      adjacency: f.topology === "custom" ? (f.customAdjacency ?? null) : null,
    },
    dynamics: {
      condition: f.condition,
      update: "synchronous",
      // The single-sample control has no rounds; the backend rejects anything else.
      rounds: f.condition === "independent" ? 0 : f.rounds,
      temperature: f.temperature,
      top_p: f.topP,
      max_tokens: f.maxTokens,
      history_policy: "previous_round",
      peer_order: f.peerOrder,
      reasoning_visibility: f.reasoningVisibility,
      prompt_version: "v1",
      system_prompt: f.systemPrompt.trim() || null,
    },
    benchmark: {
      name: f.benchmark,
      split: "test",
      sample_size: f.benchmark !== "custom" && !f.questionIds ? f.sampleSize : null,
      questions,
      ...(f.questionIds && f.benchmark !== "custom" ? { question_ids: f.questionIds } : {}),
    },
    aggregation: {
      method: "majority_vote",
      tie_break: f.tieBreak,
      ...(f.nearConsensusThresholds ? { near_consensus_thresholds: f.nearConsensusThresholds } : {}),
    },
    ...(f.analysis ? { analysis: f.analysis } : {}),
  };
}

export function configToForm(c: ExperimentConfig): FormState {
  return {
    name: c.name,
    provider: c.inference.provider,
    baseUrl: c.inference.base_url ?? "",
    maxConcurrency: c.inference.max_concurrency,
    apiKeyEnv: c.inference.api_key_env ?? "",
    maxRetries: c.inference.max_retries ?? 0,
    contextLength: c.inference.context_length ?? null,
    structuredOutput: c.inference.structured_output ?? false,
    endpoints: Object.entries(c.inference.endpoints ?? {}).map(([name, e]) => ({
      name,
      provider: e.provider,
      baseUrl: e.base_url ?? "",
      apiKeyEnv: e.api_key_env ?? "",
      maxConcurrency: e.max_concurrency ?? null,
      contextLength: e.context_length ?? null,
      quantization: e.quantization ?? "",
    })),
    population: c.population.models.map((m) => ({
      id: m.id,
      count: m.count,
      systemPrompt: m.system_prompt ?? "",
      endpoint: m.endpoint ?? "",
      systemRole: m.system_role ?? null,
    })),
    systemPrompt: c.dynamics.system_prompt ?? "",
    topology: c.topology.type,
    directed: c.topology.directed,
    rounds: c.dynamics.rounds,
    temperature: c.dynamics.temperature,
    topP: c.dynamics.top_p,
    maxTokens: c.dynamics.max_tokens,
    condition: c.dynamics.condition ?? "debate",
    benchmark: c.benchmark.name,
    sampleSize: c.benchmark.sample_size,
    questionIds: c.benchmark.question_ids ?? null,
    analysis: c.analysis,
    nearConsensusThresholds: c.aggregation.near_consensus_thresholds,
    customText: (c.benchmark.questions ?? [])
      .map((q) => (q.answer ? `${q.question} => ${q.answer}` : q.question))
      .join("\n"),
    seed: c.seed,
    peerOrder: c.dynamics.peer_order,
    reasoningVisibility: c.dynamics.reasoning_visibility,
    tieBreak: c.aggregation.tie_break,
    customAdjacency: c.topology.adjacency ?? null,
  };
}

const KEY = "project-c.saved-configs";

export function loadSavedConfigs(): Record<string, ExperimentConfig> {
  if (typeof window === "undefined") return {};
  try {
    return JSON.parse(window.localStorage.getItem(KEY) ?? "{}");
  } catch {
    return {};
  }
}

function write(all: Record<string, ExperimentConfig>) {
  window.localStorage.setItem(KEY, JSON.stringify(all));
  window.dispatchEvent(new Event(CHANGED));
}

export function saveConfig(config: ExperimentConfig) {
  write({ ...loadSavedConfigs(), [config.name]: config });
}

export function deleteSavedConfig(name: string) {
  const all = loadSavedConfigs();
  delete all[name];
  write(all);
}

const CHANGED = "project-c.saved-configs-changed";

export function subscribeSavedConfigs(cb: () => void) {
  window.addEventListener(CHANGED, cb);
  window.addEventListener("storage", cb);
  return () => {
    window.removeEventListener(CHANGED, cb);
    window.removeEventListener("storage", cb);
  };
}

/** Raw JSON snapshot (a primitive, so it is stable between renders). */
export const savedConfigsSnapshot = () =>
  typeof window === "undefined" ? "{}" : (window.localStorage.getItem(KEY) ?? "{}");
