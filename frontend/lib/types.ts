// Mirrors backend/src/project_c/schemas (config + records) and API payloads.

export type Provider = "mock" | "ollama" | "vllm";
export type TopologyType = "ring" | "fully_connected" | "custom";

export interface ExperimentConfig {
  name: string;
  seed: number;
  inference: {
    provider: Provider;
    base_url: string | null;
    max_concurrency: number;
    request_timeout_s?: number;
    collect_logprobs?: boolean;
  };
  population: {
    models: { id: string; count: number; family?: string | null; system_prompt?: string | null }[];
  };
  topology: { type: TopologyType; directed: boolean; adjacency?: number[][] | null };
  dynamics: {
    condition: "debate";
    update: "synchronous";
    rounds: number;
    temperature: number;
    top_p: number;
    max_tokens: number;
    history_policy: "previous_round";
    peer_order: "fixed" | "randomized";
    reasoning_visibility: "full" | "answer_only";
    prompt_version: "v1";
    system_prompt?: string | null;
  };
  benchmark: {
    name: "custom" | "synthetic" | "synthetic_hard";
    split: string;
    sample_size: number | null;
    questions?: { id?: string | null; question: string; answer?: string | null }[] | null;
  };
  aggregation: { method: "majority_vote"; tie_break: "seeded_random" | "lexicographic" | "first" };
}

export interface AgentInfo {
  id: string;
  model: string;
  family: string;
  /** Effective system prompt (group override > global default > built-in). */
  system_prompt?: string;
  custom_system_prompt?: boolean;
}

export interface PromptDefaults {
  version: string;
  system_prompt: string;
  answer_marker: string;
}

export interface Diagnostics {
  n_nodes: number;
  n_edges: number;
  mean_degree: number;
  degree_distribution: Record<string, number>;
  clustering_coefficient: number;
  connected_components: number;
  spectral_radius: number;
  algebraic_connectivity: number | null;
  laplacian_eigenvalues: number[] | null;
  adjacency_eigenvalues: number[] | null;
}

export interface ValidationPreview {
  valid: boolean;
  agents: AgentInfo[];
  adjacency: number[][];
  diagnostics: Diagnostics;
  n_questions: number;
  estimated_calls: number;
  family_entropy_bits: number;
  warnings: string[];
}

export type RunStatus =
  | "created"
  | "running"
  | "completed"
  | "failed"
  | "cancelled"
  | "interrupted";

export interface RunSummary {
  id: string;
  name: string;
  status: RunStatus;
  created_at: string;
  updated_at: string;
  population_size: number;
  model_composition: Record<string, number>;
  topology: string;
  benchmark: string;
  rounds: number;
  n_questions: number;
  provider: string;
  final_collective_accuracy: number | null;
  total_tokens: number | null;
  error: string | null;
  config: ExperimentConfig;
  active?: boolean;
}

export interface Question {
  id: string;
  text: string;
  ground_truth: string | null;
  dataset: string;
  dataset_revision: string;
  split: string;
  difficulty: Record<string, unknown>;
}

export interface RunDetail extends RunSummary {
  manifest: {
    adjacency: number[][];
    population: AgentInfo[];
    graph_diagnostics: Diagnostics;
    git?: { commit: string | null; dirty: boolean | null };
    provider_info?: Record<string, unknown>;
    [k: string]: unknown;
  };
  questions: Question[];
}

export type Transition =
  | "correction"
  | "corruption"
  | "stay_correct"
  | "stay_incorrect"
  | "invalid"
  | "unknown";

export interface PeerView {
  agent_id: string;
  answer: string | null;
  text: string;
}

export interface AgentTurn {
  agent_id: string;
  model: string;
  family: string;
  round: number;
  messages: { role: string; content: string }[];
  request_params: Record<string, unknown>;
  own_previous_text: string | null;
  peers_seen: PeerView[];
  raw_text: string;
  reasoning: string;
  answer: string | null;
  answer_raw: string | null;
  parse_status: "ok" | "parse_failure" | "error";
  error: string | null;
  correct: boolean | null;
  previous_answer: string | null;
  previous_correct: boolean | null;
  transition: Transition | null;
  provider: string;
  input_tokens: number | null;
  output_tokens: number | null;
  latency_s: number;
  stop_reason: string | null;
  unsupported: string[];
}

export interface RoundRecord {
  run_id: string;
  question_id: string;
  round: number;
  agents: AgentTurn[];
}

export interface Trajectories {
  questions: Question[];
  rounds: RoundRecord[];
}

export interface IndividualStats {
  n_total: number;
  n_valid: number;
  n_invalid: number;
  n_correct: number;
  accuracy: number | null;
}

export interface RoundMetrics {
  round: number;
  n_questions: number;
  individual: IndividualStats;
  parser_coverage: number | null;
  collective: {
    n_scored: number;
    n_correct: number;
    accuracy: number | null;
    n_no_valid_vote: number;
    n_ties_broken: number;
  };
  mean_answer_entropy: number | null;
  mean_consensus: number | null;
  erroneous_consensus: { n_scored: number; n: number; frequency: number | null };
  transitions: {
    n_correction: number;
    n_corruption: number;
    denominator_prev_incorrect: number;
    denominator_prev_correct: number;
    n_invalid_transitions: number;
    p_correction: number | null;
    p_corruption: number | null;
  } | null;
  by_family: Record<string, IndividualStats>;
  tokens: { input: number; output: number; total: number; calls: number };
}

export interface RunMetrics {
  definitions: Record<string, string>;
  n_questions: number;
  n_agents: number;
  family_composition_entropy_bits: number | null;
  rounds: RoundMetrics[];
  total_tokens: number;
  total_calls: number;
  final_collective_accuracy: number | null;
  final_individual_accuracy: number | null;
}

export interface ModelsResponse {
  registry: { id: string; family: string; providers?: string[]; description?: string }[];
  installed: string[] | null;
  endpoint_available?: boolean;
}

export interface BenchmarkInfo {
  name: string;
  description: string;
  revision: string;
  size?: number;
}

export type RunEvent =
  | { seq: number; type: "run_started"; total_calls: number; completed_calls: number; n_questions: number; rounds: number; resumed: boolean }
  | { seq: number; type: "question_start"; question_id: string; question_index: number; text: string; resume_round: number }
  | { seq: number; type: "round_start"; question_id: string; round: number }
  | {
      seq: number;
      type: "call";
      question_id: string;
      round: number;
      agent_id: string;
      model: string;
      family: string;
      answer: string | null;
      correct: boolean | null;
      parse_status: string;
      transition: Transition | null;
      latency_s: number;
      completed_calls: number;
      total_calls: number;
      input_tokens: number;
      output_tokens: number;
      elapsed_s: number;
    }
  | { seq: number; type: "round_complete"; question_id: string; round: number }
  | { seq: number; type: "warning"; question_id: string; round: number; agent_id: string; message: string; kind: string }
  | { seq: number; type: "error"; message: string }
  | { seq: number; type: "run_finished"; status: RunStatus; elapsed_s: number; completed_calls: number; total_calls: number };
