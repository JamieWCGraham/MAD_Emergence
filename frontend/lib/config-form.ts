import type { ExperimentConfig, Provider, TopologyType } from "./types";

export interface PopulationGroup {
  id: string;
  count: number;
  /** Overrides the default system prompt for this group; empty = inherit. */
  systemPrompt?: string;
}

export interface FormState {
  name: string;
  provider: Provider;
  baseUrl: string;
  maxConcurrency: number;
  population: PopulationGroup[];
  /** Default system prompt for all agents; empty = built-in. */
  systemPrompt: string;
  topology: TopologyType;
  directed: boolean;
  rounds: number;
  temperature: number;
  maxTokens: number;
  benchmark: "synthetic" | "synthetic_hard" | "custom";
  sampleSize: number | null;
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
  population: PROVIDER_DEFAULTS.mock.models,
  systemPrompt: "",
  topology: "ring",
  directed: false,
  rounds: 2,
  temperature: 0.7,
  maxTokens: 1024,
  benchmark: "synthetic",
  sampleSize: 6,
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

export function formToConfig(f: FormState): ExperimentConfig {
  const questions = f.benchmark === "custom" ? parseCustomQuestions(f.customText) : null;
  return {
    name: f.name.trim() || "untitled",
    seed: f.seed,
    inference: {
      provider: f.provider,
      base_url: f.baseUrl.trim() || null,
      max_concurrency: f.maxConcurrency,
    },
    population: {
      models: f.population
        .filter((m) => m.id.trim() && m.count > 0)
        .map((m) => ({ id: m.id.trim(), count: m.count, system_prompt: m.systemPrompt?.trim() || null })),
    },
    topology: {
      type: f.topology,
      directed: f.directed,
      adjacency: f.topology === "custom" ? (f.customAdjacency ?? null) : null,
    },
    dynamics: {
      condition: "debate",
      update: "synchronous",
      rounds: f.rounds,
      temperature: f.temperature,
      top_p: 1.0,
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
      sample_size: f.benchmark !== "custom" ? f.sampleSize : null,
      questions,
    },
    aggregation: { method: "majority_vote", tie_break: f.tieBreak },
  };
}

export function configToForm(c: ExperimentConfig): FormState {
  return {
    name: c.name,
    provider: c.inference.provider,
    baseUrl: c.inference.base_url ?? "",
    maxConcurrency: c.inference.max_concurrency,
    population: c.population.models.map((m) => ({ id: m.id, count: m.count, systemPrompt: m.system_prompt ?? "" })),
    systemPrompt: c.dynamics.system_prompt ?? "",
    topology: c.topology.type,
    directed: c.topology.directed,
    rounds: c.dynamics.rounds,
    temperature: c.dynamics.temperature,
    maxTokens: c.dynamics.max_tokens,
    benchmark: c.benchmark.name,
    sampleSize: c.benchmark.sample_size,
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
