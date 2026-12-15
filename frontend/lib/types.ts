// Mirrors backend/src/project_c/schemas (config + records) and API payloads.

export type Provider = "mock" | "ollama" | "vllm";
export type TopologyType = "ring" | "fully_connected" | "custom";
/** What agents see between rounds; the three controls never communicate (see docs/methodology.md). */
export type Condition = "debate" | "independent" | "independent_matched" | "private_revision";
export type BenchmarkName = "custom" | "synthetic" | "synthetic_hard" | "mmlu_pro" | "gsm8k";

export const CONDITION_LABELS: Record<Condition, string> = {
  debate: "Debate (synchronous)",
  private_revision: "Private revision (own answer only)",
  independent_matched: "Independent sampling (call-matched)",
  independent: "Independent, single sample",
};

export interface AnalysisConfig {
  bootstrap_samples: number;
  confidence_level: number;
  min_questions_for_ci: number;
}

export interface EndpointConfig {
  provider: Provider;
  base_url?: string | null;
  /** Name of the environment variable holding the API key (the key itself is never stored). */
  api_key_env?: string | null;
  max_concurrency?: number | null;
  context_length?: number | null;
  quantization?: string | null;
}

export interface ExperimentConfig {
  name: string;
  seed: number;
  inference: {
    provider: Provider;
    base_url: string | null;
    max_concurrency: number;
    request_timeout_s?: number;
    collect_logprobs?: boolean;
    api_key_env?: string | null;
    max_retries?: number;
    retry_backoff_s?: number;
    structured_output?: boolean;
    context_length?: number | null;
    quantization?: string | null;
    endpoints?: Record<string, EndpointConfig>;
  };
  population: {
    models: {
      id: string;
      count: number;
      family?: string | null;
      system_prompt?: string | null;
      /** Key of `inference.endpoints`; null/absent = the default endpoint. */
      endpoint?: string | null;
      /** "merge_into_user" for chat templates without a system role (Gemma-2); null = registry default. */
      system_role?: "native" | "merge_into_user" | null;
    }[];
  };
  topology: { type: TopologyType; directed: boolean; adjacency?: number[][] | null };
  dynamics: {
    condition: Condition;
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
    name: BenchmarkName;
    split: string;
    sample_size: number | null;
    /** Pins the exact questions (see `project-c freeze`); overrides seeded sampling. */
    question_ids?: string[] | null;
    questions?: { id?: string | null; question: string; answer?: string | null }[] | null;
  };
  aggregation: {
    method: "majority_vote";
    tie_break: "seeded_random" | "lexicographic" | "first";
    near_consensus_thresholds?: number[];
  };
  analysis?: AnalysisConfig;
}

export interface AgentInfo {
  id: string;
  model: string;
  family: string;
  endpoint?: string | null;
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
  final_individual_accuracy?: number | null;
  total_tokens: number | null;
  error: string | null;
  condition?: Condition;
  /** Small digest of the run's metrics (headline with interval, consensus, error correlation). */
  summary?: RunDigest | null;
  config: ExperimentConfig;
  active?: boolean;
}

export interface RunDigest {
  condition: Condition | null;
  headline: Headline | null;
  final_individual_ci: Interval | null;
  final_mean_consensus: number | null;
  final_erroneous_consensus: number | null;
  mean_error_correlation: number | null;
  total_calls: number | null;
}

/** Question-level percentile bootstrap interval; `lo`/`hi` are null (with a reason) when withheld. */
export interface Interval {
  estimate: number | null;
  lo: number | null;
  hi: number | null;
  n_questions: number;
  n_boot: number;
  level: number;
  method: string;
  reason: string | null;
  p_boot_nonpositive?: number;
}

export interface Headline {
  metric: "collective_accuracy" | "pooled_vote_accuracy";
  value: number | null;
  ci: Interval;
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
    /** Per-endpoint provenance: engine version, served checkpoints, declared quantisation/context. */
    endpoints?: Record<string, Record<string, unknown>>;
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
  endpoint?: string | null;
  attempts?: number;
  retry_log?: { attempt: number; kind: string; error: string }[];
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

export interface VoteStats {
  n_scored: number;
  n_correct: number;
  accuracy: number | null;
  n_no_valid_vote: number;
  n_ties_broken: number;
}

export interface ErrorCorrelation {
  /** Agent-by-agent phi matrix of correctness; null where undefined (zero variance / < 2 shared questions). */
  matrix: (number | null)[][];
  n_shared_questions: number[][];
  agents: string[];
  mean: number | null;
  mean_within_family: number | null;
  mean_cross_family: number | null;
  n_pairs_defined: number;
  n_pairs_undefined: number;
  n_questions: number;
}

export interface RoundMetrics {
  round: number;
  n_questions: number;
  individual: IndividualStats;
  parser_coverage: number | null;
  collective: VoteStats;
  /** Independent conditions: plurality vote over every sample drawn up to this round. */
  pooled_vote: (VoteStats & { samples_per_agent: number; votes_per_question: number; ci: Interval }) | null;
  mean_answer_entropy: number | null;
  mean_consensus: number | null;
  erroneous_consensus: { n_scored: number; n: number; frequency: number | null };
  near_consensus?: Record<string, { threshold: number; n_scored: number; n: number; frequency: number | null }>;
  error_correlation?: ErrorCorrelation | null;
  cumulative?: { calls: number; tokens: number };
  ci?: Partial<
    Record<
      | "individual_accuracy"
      | "collective_accuracy"
      | "erroneous_consensus"
      | "p_correction"
      | "p_corruption"
      | "mean_answer_entropy"
      | "mean_consensus",
      Interval
    >
  >;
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
  condition?: Condition;
  analysis?: AnalysisConfig;
  headline?: Headline | null;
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

export interface ConditionInfo {
  name: Condition;
  description: string;
}

// ---- run comparison (GET /compare) -----------------------------------------------------------
export interface PairedStats {
  difference: Interval;
  mcnemar: {
    n_pairs: number;
    a_only_correct: number;
    b_only_correct: number;
    n_discordant: number;
    p_value: number | null;
  };
  accuracy_a: number | null;
  accuracy_b: number | null;
  individual_difference?: Interval;
}

export interface MatchedPoint {
  matched_on: "calls" | "tokens";
  reason?: string;
  round?: number;
  samples_per_agent?: number;
  cumulative_calls?: number;
  cumulative_tokens?: number;
  budget_ratio?: number | null;
  accuracy?: number | null;
  ci?: Interval;
  under_budget?: boolean;
}

export type Bounds = [number | null, number | null];

export interface SeriesPoint {
  round: number;
  n_questions: number;
  individual_accuracy: number | null;
  individual_accuracy_ci: Bounds;
  collective_accuracy: number | null;
  collective_accuracy_ci: Bounds;
  pooled_vote_accuracy: number | null;
  pooled_vote_accuracy_ci: Bounds | null;
  mean_answer_entropy: number | null;
  mean_consensus: number | null;
  erroneous_consensus: number | null;
  erroneous_consensus_ci: Bounds;
  p_correction: number | null;
  p_correction_ci: Bounds;
  p_corruption: number | null;
  p_corruption_ci: Bounds;
  mean_error_correlation: number | null;
  mean_error_correlation_cross_family: number | null;
  mean_error_correlation_within_family: number | null;
  parser_coverage: number | null;
  cumulative_calls: number;
  cumulative_tokens: number;
}

export interface ComparedRun {
  id: string;
  name: string;
  status: RunStatus;
  condition: Condition;
  n_agents: number;
  n_questions: number;
  rounds: number;
  topology: string;
  benchmark: string | null;
  models: Record<string, number>;
  family_entropy_bits: number | null;
  temperature: number;
  headline: Headline | null;
  final_individual: { accuracy: number | null; ci: Interval } | null;
  total_calls: number;
  total_tokens: number;
  tokens_per_call: number | null;
  calls_vs_reference: number | null;
  tokens_vs_reference: number | null;
  series: SeriesPoint[];
  gain_over_round0?: PairedStats;
  vs_reference?: PairedStats;
  compute_matched?: {
    reference_total_calls: number;
    reference_total_tokens: number;
    calls: MatchedPoint;
    tokens: MatchedPoint;
  };
}

export interface Comparison {
  reference: string;
  runs: ComparedRun[];
  n_shared_questions: number;
  warnings: string[];
}
