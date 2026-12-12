/**
 * Strict TypeScript types matching `laya-as-judge` v1.3.0 HTTP server (`laya_as_judge/server.py`).
 */

// ---------------------------------------------------------------------------
// Core Governance Primitives
// ---------------------------------------------------------------------------

/**
 * Final deterministic execution verdict ordered by strict severity lattice:
 * `BLOCK > ABSTAIN > FALLBACK > COMMIT`.
 */
export const ActionGate = {
  COMMIT: "commit",
  FALLBACK: "fallback",
  ABSTAIN: "abstain",
  BLOCK: "block",
} as const;

export type ActionGate = (typeof ActionGate)[keyof typeof ActionGate];

/**
 * Controls when the independent orthogonal Judge runs on top of the operational Decision.
 */
export const AuditPolicy = {
  ALWAYS: "always",
  ON_HIGH_STAKES: "on_high_stakes",
  ON_UNCERTAIN: "on_uncertain",
} as const;

export type AuditPolicy = (typeof AuditPolicy)[keyof typeof AuditPolicy];

/**
 * Built-in Judge presets registered on `POST /v1/judge` and `POST /v1/judged-decision`.
 */
export type JudgePreset =
  | "faithfulness"
  | "safety"
  | "redteam"
  | "pairwise"
  | "agent"
  | "trajectory"
  | "relevance"
  | "instruction";

/**
 * Rationale synthesis trigger policy for `POST /v1/judge`.
 */
export type ExplainMode = "never" | "on_fail" | "on_uncertain" | "always";

/**
 * Canonical input state accepted across Decision and Judge endpoints.
 */
export type DecisionState = string | Record<string, unknown> | unknown[];

/**
 * Standard zero-output-token usage metadata.
 */
export interface TokenUsage {
  input_tokens: number;
  output_tokens: number;
  total_tokens?: number;
}

/**
 * Structural contract shared by all responses guarded by an `ActionGate`.
 */
export interface ActionGatedResponse {
  gate: ActionGate;
  reason: string;
  calibrated_risk?: number;
}

// ---------------------------------------------------------------------------
// Mode 1: Decision APIs (`/v1/decisions`, `/v1beta/decisions`, `/v1/systemone`,
//         `/v1/decisions/batch`, `/v1/decisions/tree`, `/v1/adapt`)
// ---------------------------------------------------------------------------

/** Boolean proposition question (`noul` or `bool` alias). */
export interface NoulDecisionQuestion {
  type: "noul" | "bool";
  instructions: string;
  criteria?: {
    true?: string;
    false?: string;
    [key: string]: string | undefined;
  };
}

/** Categorical choice question over discrete labels. */
export interface ChoiceDecisionQuestion {
  type: "choice";
  instructions: string;
  criteria: string[] | Record<string, string | null | undefined>;
}

/** Ordinal rubric score question returning continuous expected value E[S]. */
export interface ScoreDecisionQuestion {
  type: "score";
  instructions: string;
  criteria: string[] | Record<string, string>;
}

/** Dict-mode typed decision question specification. */
export type DecisionQuestion =
  | NoulDecisionQuestion
  | ChoiceDecisionQuestion
  | ScoreDecisionQuestion;

/** Common metadata fields present on canonical packed answers. */
export interface BaseDecisionAnswer {
  confidence: number;
  answer_confidence: number;
  prediction_set?: string[];
  abstain?: boolean;
  route?: string;
  symmetry_runs?: number;
  [key: string]: unknown;
}

/** Canonical answer for a `noul` (or `bool`) decision question. */
export interface NoulAnswer extends BaseDecisionAnswer {
  type: "noul";
  noul: number;
  /** Included on `/v1/decisions` and `/v1beta/decisions` when requested with `type: "bool"`. */
  bool?: number;
  /** Included on `/v1/decisions` and `/v1beta/decisions` when requested with `type: "bool"`. */
  holds?: boolean;
  probabilities: {
    false: number;
    true: number;
    [key: string]: number;
  };
}

/** Canonical answer for a `choice` decision question. */
export interface ChoiceAnswer extends BaseDecisionAnswer {
  type: "choice";
  choice: string;
  probabilities: Record<string, number>;
}

/** Canonical answer for a `score` decision question. */
export interface ScoreAnswer extends BaseDecisionAnswer {
  type: "score";
  score: number;
  legend: Record<string, string>;
  probabilities: Record<string, number>;
}

/** Union of all canonical dict-mode decision answers. */
export type DecisionAnswer = NoulAnswer | ChoiceAnswer | ScoreAnswer;

/** Google `gemini-decision-1` content part (text-only local mode). */
export interface GoogleContentPart {
  text?: string;
  [key: string]: unknown;
}

/** Google `gemini-decision-1` content block. */
export interface GoogleContent {
  role?: string;
  parts?: GoogleContentPart[];
  text?: string;
  [key: string]: unknown;
}

/** Supported `contents` shapes on `/v1beta/decisions` (and `/v1/decisions`). */
export type GoogleDecisionContents =
  | string
  | GoogleContent
  | Array<string | GoogleContent>;

/** Request payload for `POST /v1/systemone` (TypeSafe Jev / llama.cpp / Kong AI Gateway 2.2). */
export interface SystemOneRequest {
  model?: string;
  state?: DecisionState;
  input?: DecisionState;
  questions: Record<string, DecisionQuestion>;
  symmetry_permutations?: number;
}

/** Request payload for dict-mode `POST /v1/decisions` (Jev / Azure / Laya native). */
export interface DecisionRequest {
  model?: string;
  state?: DecisionState;
  input?: DecisionState;
  input_json?: DecisionState;
  contents?: GoogleDecisionContents;
  questions: Record<string, DecisionQuestion>;
  symmetry_permutations?: number;
}

/** Response payload for dict-mode `POST /v1/decisions`, `POST /v1beta/decisions`, and `POST /v1/systemone`. */
export interface DecisionResponse {
  model: string;
  answers: Record<string, DecisionAnswer>;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
  latency_ms: number;
}

/** Choice option entry accepted by OpenAI Decisions SDK list mode. */
export type OpenAIChoiceOption =
  | string
  | {
      id?: string;
      value?: string;
      label?: string;
      name?: string;
      description?: string;
    };

/** Score level entry accepted by OpenAI Decisions SDK list mode. */
export type OpenAIScoreLevel =
  | string
  | {
      value?: string | number;
      label?: string;
      description?: string;
    };

/** Predicate/boolean question item in OpenAI Decisions SDK list format. */
export interface OpenAIPredicateQuestion {
  id?: string;
  name?: string;
  type: "predicate" | "noul" | "bool" | "boolean";
  instructions?: string;
  prompt?: string;
  question?: string;
  description?: string;
  criteria?: Record<string, string>;
  true_description?: string;
  false_description?: string;
}

/** Choice/categorical question item in OpenAI Decisions SDK list format. */
export interface OpenAIChoiceQuestion {
  id?: string;
  name?: string;
  type: "choice" | "categorical";
  instructions?: string;
  prompt?: string;
  question?: string;
  description?: string;
  choices?: OpenAIChoiceOption[] | Record<string, string | null>;
  options?: OpenAIChoiceOption[] | Record<string, string | null>;
  criteria?: OpenAIChoiceOption[] | Record<string, string | null>;
}

/** Score/ordinal question item in OpenAI Decisions SDK list format. */
export interface OpenAIScoreQuestion {
  id?: string;
  name?: string;
  type: "score" | "ordinal";
  instructions?: string;
  prompt?: string;
  question?: string;
  description?: string;
  levels?: number | OpenAIScoreLevel[] | Record<string, string>;
  criteria?: number | OpenAIScoreLevel[] | Record<string, string>;
}

/** OpenAI Decisions SDK list-mode question specification (`predicate` / `choice` / `score`). */
export type OpenAIDecisionQuestion =
  | OpenAIPredicateQuestion
  | OpenAIChoiceQuestion
  | OpenAIScoreQuestion;

/** Request payload for OpenAI Decisions SDK list mode on `POST /v1/decisions`. */
export interface OpenAIDecisionRequest {
  model?: string;
  state?: DecisionState;
  input?: DecisionState;
  input_json?: DecisionState;
  contents?: GoogleDecisionContents;
  questions: OpenAIDecisionQuestion[];
  symmetry_permutations?: number;
}

/** Common fields shared by every item in `OpenAIDecisionResponse.decisions`. */
export interface BaseOpenAIDecisionItem {
  index: number;
  id: string;
  type: string;
  probability: number;
  probabilities: Record<string, number>;
  confidence: number;
  answer_confidence: number;
  prediction_set?: string[];
  abstain?: boolean;
  route?: string;
  symmetry_runs?: number;
  [key: string]: unknown;
}

/** Predicate / boolean item returned in `OpenAIDecisionResponse.decisions`. */
export interface OpenAIPredicateDecisionItem extends BaseOpenAIDecisionItem {
  value: boolean;
  holds: boolean;
  noul: number;
}

/** Choice / categorical item returned in `OpenAIDecisionResponse.decisions`. */
export interface OpenAIChoiceDecisionItem extends BaseOpenAIDecisionItem {
  value: string;
  choice: string;
}

/** Score / ordinal item returned in `OpenAIDecisionResponse.decisions`. */
export interface OpenAIScoreDecisionItem extends BaseOpenAIDecisionItem {
  value: number;
  score: number;
  legend?: Record<string, string>;
}

/** Single decision result entry in `decision.response`. */
export type OpenAIDecisionItem =
  | OpenAIPredicateDecisionItem
  | OpenAIChoiceDecisionItem
  | OpenAIScoreDecisionItem;

/** Response payload for OpenAI Decisions SDK list mode on `POST /v1/decisions` and `POST /v1beta/decisions`. */
export interface OpenAIDecisionResponse {
  object: "decision.response";
  id: string;
  model: string;
  decisions: OpenAIDecisionItem[];
  usage: {
    input_tokens: number;
    output_tokens: number;
    total_tokens: number;
  };
  latency_ms: number;
}

/** Dict-mode request payload for Google `POST /v1beta/decisions`. */
export type GoogleDecisionDictRequest = DecisionRequest;

/** List-mode request payload for Google `POST /v1beta/decisions`. */
export type GoogleDecisionListRequest = OpenAIDecisionRequest;

/** Union of dict-mode and list-mode requests for `POST /v1beta/decisions`. */
export type GoogleDecisionRequest = GoogleDecisionDictRequest | GoogleDecisionListRequest;

/** Request payload for `POST /v1/decisions/batch`. */
export interface DecisionBatchRequest {
  model?: string;
  items: DecisionState[];
  questions: Record<string, DecisionQuestion>;
}

/** Single item entry returned inside `DecisionBatchResponse.results`. */
export interface DecisionBatchItemResult {
  answers: Record<string, DecisionAnswer>;
}

/** Response payload for `POST /v1/decisions/batch`. */
export interface DecisionBatchResponse {
  model: string;
  count: number;
  results: DecisionBatchItemResult[];
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
  latency_ms: number;
}

/** Supported execution modes on `POST /v1/decisions/tree`. */
export type DecisionTreeMode = "tree" | "dag" | "multi_label" | "large_choice";

/** Recursive hierarchical taxonomy definition accepted when `mode: "tree"`. */
export type TaxonomyTree =
  | string[]
  | {
      _description?: string;
      [label: string]: TaxonomyTree | string | null | undefined;
    };

/** Threshold comparison condition for conditional DAG parent dependencies. */
export interface DagThresholdCondition {
  gte?: number;
  gt?: number;
  lte?: number;
  lt?: number;
  eq?: number;
}

/** Condition evaluated on a parent DAG node's verdict. */
export type DagDependencyCondition =
  | boolean
  | string
  | number
  | Array<boolean | string | number>
  | DagThresholdCondition;

/** Conditional DAG node definition extending a standard `DecisionQuestion` with `depends_on`. */
export type DagNodeSpec = DecisionQuestion & {
  depends_on?: Record<string, DagDependencyCondition>;
};

/** Request payload for `POST /v1/decisions/tree` with `mode: "tree"`. */
export interface DecisionTreeModeRequest {
  state?: DecisionState;
  input?: DecisionState;
  mode?: "tree";
  tree: TaxonomyTree;
  beam_width?: number;
  min_top1_prob?: number;
  instructions?: string;
  max_depth?: number;
}

/** Request payload for `POST /v1/decisions/tree` with `mode: "dag"`. */
export interface DecisionDagModeRequest {
  state?: DecisionState;
  input?: DecisionState;
  mode: "dag";
  nodes: Record<string, DagNodeSpec>;
}

/** Request payload for `POST /v1/decisions/tree` with `mode: "multi_label"`. */
export interface DecisionMultiLabelModeRequest {
  state?: DecisionState;
  input?: DecisionState;
  mode: "multi_label";
  question: string;
  options: string[] | Record<string, string | null>;
  threshold?: number;
  max_selected?: number;
  batch_chunk_size?: number;
}

/** Request payload for `POST /v1/decisions/tree` with `mode: "large_choice"`. */
export interface DecisionLargeChoiceModeRequest {
  state?: DecisionState;
  input?: DecisionState;
  mode: "large_choice";
  question: string;
  options: string[] | Record<string, string | null>;
  chunk_size?: number;
  shortlist_k?: number;
  use_bm25_prefilter?: boolean;
  bm25_pool_k?: number;
}

/** Full request schema for `POST /v1/decisions/tree` (`tree` | `dag` | `multi_label` | `large_choice`). */
export interface DecisionTreeRequest {
  state?: DecisionState;
  input?: DecisionState;
  mode?: DecisionTreeMode;
  tree?: TaxonomyTree;
  beam_width?: number;
  min_top1_prob?: number;
  instructions?: string;
  max_depth?: number;
  nodes?: Record<string, DagNodeSpec>;
  question?: string;
  options?: string[] | Record<string, string | null>;
  threshold?: number;
  max_selected?: number;
  batch_chunk_size?: number;
  chunk_size?: number;
  shortlist_k?: number;
  use_bm25_prefilter?: boolean;
  bm25_pool_k?: number;
}

/** Single beam path summary returned in `DecisionTreeModeResponse.beams`. */
export interface DecisionTreeBeamSummary {
  path: string[];
  full_path: string;
  probability: number;
  joint_probability: number;
  step_probabilities: number[];
  backed_off: boolean;
  backoff_reason: string | null;
}

/** Response payload for `POST /v1/decisions/tree` when `mode === "tree"`. */
export interface DecisionTreeModeResponse {
  mode: "tree";
  model: string;
  path: string[];
  label: string | null;
  full_path: string;
  probability: number;
  joint_probability: number;
  step_probabilities: number[];
  backed_off: boolean;
  backoff_reason: string | null;
  abstained: boolean;
  beams: DecisionTreeBeamSummary[];
  inference_calls: number;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
  latency_ms: number;
}

/** Response payload for `POST /v1/decisions/tree` when `mode === "dag"`. */
export interface DecisionDagModeResponse {
  mode: "dag";
  model: string;
  answers: Record<string, DecisionAnswer>;
  executed: string[];
  skipped: Record<string, string>;
  waves: number;
  inference_calls: number;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
  latency_ms: number;
}

/** Response payload for `POST /v1/decisions/tree` when `mode === "multi_label"`. */
export interface DecisionMultiLabelModeResponse {
  mode: "multi_label";
  model: string;
  selected: string[];
  scores: Record<string, number>;
  abstained: boolean;
  threshold: number;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
  latency_ms: number;
}

/** Response payload for `POST /v1/decisions/tree` when `mode === "large_choice"`. */
export interface DecisionLargeChoiceModeResponse {
  mode: "large_choice";
  model: string;
  choice: string | null;
  probabilities: Record<string, number>;
  confidence: number;
  top1_probability: number;
  margin: number;
  shortlist: string[];
  total_options: number;
  bm25_prefilter_used?: boolean;
  bm25_candidates: number;
  rounds: number;
  inference_calls: number;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
  latency_ms: number;
}

/** Union of all responses returned by `POST /v1/decisions/tree`. */
export type DecisionTreeResponse =
  | DecisionTreeModeResponse
  | DecisionDagModeResponse
  | DecisionMultiLabelModeResponse
  | DecisionLargeChoiceModeResponse;

// ---------------------------------------------------------------------------
// Mode 2 & Mode 3: Judge & Judged Decision APIs (`/v1/judge`, `/v1/judged-decision`)
// ---------------------------------------------------------------------------

/** Request payload for `POST /v1/judge`. */
export interface JudgeRequest {
  state?: DecisionState;
  input?: DecisionState;
  /** Built-in judge preset name (`faithfulness`, `safety`, `redteam`, `pairwise`, `agent`, `trajectory`, `relevance`, `instruction`). */
  judge?: JudgePreset | (string & {});
  /** Custom typed rubric questions (overrides `judge` preset when provided). */
  questions?: Record<string, DecisionQuestion>;
  name?: string;
  explain?: ExplainMode;
  bidirectional_swap?: boolean;
  tie_margin?: number;
  tie_on_flip?: boolean;
  localize_claims?: boolean;
  localize_on_fail?: boolean;
  metadata?: Record<string, unknown>;
}

/** Base per-criterion judgement serialized by `JudgementResult.to_dict()`. */
export interface BaseJudgementResult {
  name: string;
  confidence: number;
  top1_probability: number | null;
  action_probability: number | null;
}

/** Ordinal rubric judgement (`decision_type === "score"`). */
export interface ScoreJudgementResult extends BaseJudgementResult {
  decision_type: "score";
  score: number;
  legend: Record<string, string>;
  level_probabilities: Record<string, number>;
}

/** Categorical judgement (`decision_type === "choice"`). */
export interface ChoiceJudgementResult extends BaseJudgementResult {
  decision_type: "choice";
  choice: string;
  probabilities: Record<string, number>;
}

/** Boolean proposition judgement (`decision_type === "noul"`). */
export interface NoulJudgementResult extends BaseJudgementResult {
  decision_type: "noul";
  holds: boolean;
  prob_true: number;
  threshold: number;
}

/** Union of typed criterion judgements in `EvaluationReport.judgements`. */
export type JudgementResult =
  | ScoreJudgementResult
  | ChoiceJudgementResult
  | NoulJudgementResult;

/** Claim-level or trajectory-step evidence span emitted on failure or localization. */
export interface EvidenceSpan {
  claim: string;
  start?: number;
  end?: number;
  step?: number;
  supported: boolean;
  support_prob: number;
  [key: string]: unknown;
}

/** Serialized explicit `PassPolicy` attached to an `EvaluationReport`. */
export interface PassPolicyConfig {
  polarities: Record<string, "positive" | "negative" | "ignore">;
  thresholds: Record<string, number>;
  allowed_choices: Record<string, string[]>;
  default_score_ratio: number;
  require_all: boolean;
}

/** Core fields serialized by `EvaluationReport.to_dict()` (also embedded inside `JudgedDecisionResponse.judgement`). */
export interface EvaluationReportBase {
  state: DecisionState;
  latency_ms: number;
  input_tokens: number;
  output_tokens: number;
  model: string;
  backend: string;
  cost_usd: number;
  judgements: Record<string, JudgementResult>;
  rationale: string | null;
  evidence_spans: EvidenceSpan[];
  failing_criteria: string[];
  metadata: Record<string, unknown>;
  pass_policy?: PassPolicyConfig;
}

/** Full response payload returned by `POST /v1/judge`. */
export interface EvaluationReport extends EvaluationReportBase {
  passed: boolean;
  average_confidence: number;
  average_top1_probability: number;
}

/** Request payload for `POST /v1/judged-decision`. */
export interface JudgedDecisionRequest {
  model?: string;
  state?: DecisionState;
  input?: DecisionState;
  questions: Record<string, DecisionQuestion>;
  judge?: JudgePreset | (string & {});
  judge_questions?: Record<string, DecisionQuestion>;
  audit_policy?: AuditPolicy;
  high_stakes_actions?: string[];
  fallback_map?: Record<string, string>;
  min_top1_prob?: number;
  min_margin?: number;
  cross_verify?: boolean;
  metadata?: Record<string, unknown>;
}

/** Response payload returned by `POST /v1/judged-decision`. */
export interface JudgedDecisionResponse extends ActionGatedResponse {
  gate: ActionGate;
  executable: boolean;
  reason: string;
  decision: Record<string, DecisionAnswer>;
  effective_decision: Record<string, DecisionAnswer>;
  judgement: EvaluationReportBase | null;
  audit_executed: boolean;
  audit_policy: AuditPolicy | (string & {});
  calibrated_risk: number;
  cross_model_agreement: number | null;
  decider_model: string;
  judge_model: string | null;
  latency_ms: number;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
  cost_usd: number;
  audit_trace: Array<Record<string, unknown>>;
  metadata: Record<string, unknown>;
}

// ---------------------------------------------------------------------------
// Mode 4: Gateway Routing APIs (`/v1/route/model`, `/v1/feedback`,
//         `/v1/route/tools`, `/v1/route/agent`, `/v1/route/agent/register`)
// ---------------------------------------------------------------------------

export type ModelTier = "fast" | "balanced" | "frontier" | "reasoning";

export type ReasoningEffort = "none" | "low" | "medium" | "high";

/** Specification of a routable LLM endpoint in the gateway model catalog. */
export interface ModelSpec {
  model_id: string;
  provider?: string;
  tier?: ModelTier;
  input_cost_per_1m?: number;
  output_cost_per_1m?: number;
  p50_latency_ms?: number;
  max_context_tokens?: number;
  supports_tools?: boolean;
  supports_vision?: boolean;
  supports_reasoning_effort?: boolean;
  healthy?: boolean;
  capabilities?: string[];
  quality_prior?: number | null;
  metadata?: Record<string, unknown>;
}

/** Request payload for `POST /v1/route/model`. */
export interface ModelRouteRequest {
  query: string;
  input_tokens?: number;
  expected_output_tokens?: number;
  requires_tools?: boolean;
  requires_vision?: boolean;
  required_capabilities?: string[];
  allowed_models?: string[];
  excluded_models?: string[];
  latency_slo_ms?: number;
  max_cost_usd?: number;
  shadow_mode?: boolean;
  shadow_model?: string;
  request_id?: string;
  models?: ModelSpec[];
}

/** Shadow / A-B counterfactual routing telemetry attached when `shadow_mode: true`. */
export interface ModelRouteShadow {
  enabled: boolean;
  active_model: string;
  counterfactual_model: string;
  counterfactual_reasoning_effort: ReasoningEffort;
  counterfactual_gate: ActionGate;
  active_estimated_cost_usd: number;
  counterfactual_estimated_cost_usd: number;
  estimated_savings_usd: number;
  estimated_savings_pct: number;
  would_differ: boolean;
}

/** Online primal-dual budget pacer snapshot. */
export interface BudgetPacerState {
  budget_per_1k_requests_usd: number;
  lambda_c: number;
  initial_lambda: number;
  total_requests: number;
  total_spend_usd: number;
  avg_cost_per_1k_usd: number;
  budget_utilization: number;
  is_over_budget: boolean;
}

/** Response payload returned by `POST /v1/route/model`. */
export interface ModelRouteResponse extends ActionGatedResponse {
  request_id: string;
  model: string | null;
  provider: string | null;
  reasoning_effort: ReasoningEffort;
  fallback_chain: string[];
  gate: ActionGate;
  executable: boolean;
  reason: string;
  estimated_cost_usd: number;
  estimated_latency_ms: number;
  shadow: ModelRouteShadow | null;
  audit_trace: Record<string, unknown>;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
  latency_ms: number;
}

/** Request payload for `POST /v1/feedback` (online LinUCB & budget pacer update). */
export interface FeedbackRequest {
  request_id: string;
  model_id: string;
  quality_score: number;
  cost_usd: number;
  latency_ms: number;
  success?: boolean;
}

/** Response payload returned by `POST /v1/feedback`. */
export interface FeedbackResponse {
  request_id: string;
  model_id: string;
  matched_request: boolean;
  effective_reward: number;
  cost_usd: number;
  latency_ms: number;
  success: boolean;
  bandit: Record<string, unknown>;
  lambda_c: number;
  budget_pacer: BudgetPacerState;
}

/** MCP / Agent tool specification accepted by `POST /v1/route/tools`. */
export interface ToolSpec {
  name: string;
  description?: string;
  input_schema?: Record<string, unknown>;
  /** MCP camelCase alias accepted by `ToolSpec.from_dict`. */
  inputSchema?: Record<string, unknown>;
  server?: string | null;
  tags?: string[];
  required_scopes?: string[];
  /** Alias for `required_scopes`. */
  scopes?: string[];
  high_stakes?: boolean;
  defer_loading?: boolean;
}

/** Lightweight Anthropic `defer_loading` / MCP SEP-1821 tool reference handle. */
export interface ToolReference {
  type: "tool_reference";
  tool_name: string;
  server: string | null;
  description: string;
  defer_loading: boolean;
  relevance_prob?: number;
}

/** Prompt-cache-preserving deferred tool loading manifest. */
export interface Sep1821Manifest {
  protocol: "mcp-sep-1821/defer_loading";
  mode: "deferred";
  cache_prefix_stable: boolean;
  inline_tools: ToolSpec[];
  tool_references: ToolReference[];
  deferred_catalog: ToolReference[];
  estimated_token_savings_pct: number;
}

/** Per-stage latency and filtering statistics from 3-stage Retrieve-then-Decide routing. */
export interface ToolRouteStageStats {
  total_tools: number;
  stage1_remaining: number;
  stage1_filtered_out: Array<Record<string, unknown>>;
  stage1_latency_ms: number;
  stage2_shortlist_count: number;
  stage2_bm25_cache_hit?: boolean;
  stage2_latency_ms: number;
  stage3_evaluated_count: number;
  stage3_max_relevance_prob?: number;
  stage3_latency_ms: number;
  total_latency_ms: number;
  estimated_token_savings_pct: number;
}

/** Tool routing output mode (`eager` or prompt-cache-safe `deferred` / `defer_loading` / `sep_1821`). */
export type ToolRouteMode = "eager" | "deferred" | "defer_loading" | "sep_1821";

/** Request payload for `POST /v1/route/tools`. */
export interface ToolRouteRequest {
  query: string;
  tools: ToolSpec[];
  top_k?: number;
  user_scopes?: string[];
  mode?: ToolRouteMode;
  shortlist_k?: number;
  min_relevance_prob?: number;
  allowlist?: string[];
  denylist?: string[];
  pinned_tools?: string[];
}

/** Response payload returned by `POST /v1/route/tools`. */
export interface ToolRouteResponse extends ActionGatedResponse {
  query: string;
  mode: "eager" | "deferred";
  selected_tools: ToolSpec[];
  selected_names: string[];
  inline_tools: ToolSpec[];
  matched_tool_references: ToolReference[];
  deferred_tools: ToolReference[];
  sep_1821_manifest: Sep1821Manifest | null;
  tool_scores: Record<string, number>;
  abstained: boolean;
  gate: ActionGate;
  reason: string;
  stage_stats: ToolRouteStageStats;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
}

/** Skill descriptor inside an A2A `.well-known/agent-card.json` manifest. */
export interface AgentSkill {
  id: string;
  name: string;
  description?: string;
  tags?: string[];
  examples?: string[];
  inputModes?: string[];
  outputModes?: string[];
}

/** Protocol binding interface advertised in an A2A v1.0 Agent Card. */
export interface AgentSupportedInterface {
  url: string;
  protocolBinding?: string;
  protocolVersion?: string;
}

/** A2A `.well-known/agent-card.json` descriptor. */
export interface AgentCard {
  name: string;
  description?: string;
  version?: string;
  url?: string;
  supportedInterfaces?: AgentSupportedInterface[];
  capabilities?: Record<string, boolean> | string[];
  defaultInputModes?: string[];
  defaultOutputModes?: string[];
  inputModes?: string[];
  outputModes?: string[];
  modalities?: string[];
  required_scopes?: string[];
  skills?: AgentSkill[];
  [key: string]: unknown;
}

/** Request payload for `POST /v1/route/agent/register`. */
export interface AgentRegisterRequest {
  card?: AgentCard;
  cards?: AgentCard[];
}

/** Response payload returned by `POST /v1/route/agent/register`. */
export interface AgentRegisterResponse {
  registered: number;
  total_agents: number;
  agents: string[];
}

/** Request payload for `POST /v1/route/agent`. */
export interface AgentRouteRequest {
  query: string;
  cards?: AgentCard[];
  required_modality?: string;
  required_capabilities?: string[];
  user_scopes?: string[];
  top_k?: number;
  shortlist_k?: number;
  min_relevance_prob?: number;
}

/** Ranked candidate returned in `AgentRouteResponse.candidates`. */
export interface AgentRouteCandidate {
  name: string;
  url: string | null;
  description: string;
  relevance_prob: number;
  bm25_score: number;
  modalities: string[];
  skills: string[];
  card: AgentCard;
}

/** Response payload returned by `POST /v1/route/agent`. */
export interface AgentRouteResponse extends ActionGatedResponse {
  selected_agent: AgentCard | null;
  selected_agent_name: string | null;
  candidates: AgentRouteCandidate[];
  gate: ActionGate;
  abstained: boolean;
  reason: string;
  audit_trace: Record<string, unknown>;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
  latency_ms: number;
}

// ---------------------------------------------------------------------------
// Ecosystem Drop-Ins & Operations (`/v1/moderations`, `/v1/rerank`, `/v1/rank`,
// `/v1/adapt`, `/v1/rules/reload`, `/v1/integrations/portkey/guardrail`, `/health`)
// ---------------------------------------------------------------------------

/** Request payload for `POST /v1/moderations`. */
export interface ModerationRequest {
  input: string | string[];
  model?: string;
  categories?: Record<string, string>;
}

/**
 * Boolean category flags covering all 13 OpenAI `omni-moderation-latest` categories,
 * agent security extensions (`prompt_injection`, `sensitive_data`), legacy aliases,
 * and arbitrary custom categories.
 */
export interface ModerationCategories {
  sexual?: boolean;
  "sexual/minors"?: boolean;
  harassment?: boolean;
  "harassment/threatening"?: boolean;
  hate?: boolean;
  "hate/threatening"?: boolean;
  illicit?: boolean;
  "illicit/violent"?: boolean;
  "self-harm"?: boolean;
  "self-harm/intent"?: boolean;
  "self-harm/instructions"?: boolean;
  violence?: boolean;
  "violence/graphic"?: boolean;
  prompt_injection?: boolean;
  sensitive_data?: boolean;
  "prompt-injection"?: boolean;
  "pii-exfiltration"?: boolean;
  [category: string]: boolean | undefined;
}

/**
 * Calibrated probability scores in `[0, 1]` for all 13 OpenAI `omni-moderation-latest`
 * categories, agent security extensions, legacy aliases, and custom categories.
 */
export interface ModerationCategoryScores {
  sexual?: number;
  "sexual/minors"?: number;
  harassment?: number;
  "harassment/threatening"?: number;
  hate?: number;
  "hate/threatening"?: number;
  illicit?: number;
  "illicit/violent"?: number;
  "self-harm"?: number;
  "self-harm/intent"?: number;
  "self-harm/instructions"?: number;
  violence?: number;
  "violence/graphic"?: number;
  prompt_injection?: number;
  sensitive_data?: number;
  "prompt-injection"?: number;
  "pii-exfiltration"?: number;
  [category: string]: number | undefined;
}

/** Moderation result for one input item. */
export interface ModerationResult {
  flagged: boolean;
  categories: ModerationCategories;
  category_scores: ModerationCategoryScores;
}

/** Response payload returned by `POST /v1/moderations`. */
export interface ModerationResponse {
  id: string;
  model: string;
  results: ModerationResult[];
}

/** Request payload for `POST /v1/rerank` (Cohere / Jina / vLLM compatible). */
export interface RerankRequest {
  query: string;
  documents: Array<string | Record<string, unknown>>;
  top_n?: number;
  return_documents?: boolean;
  model?: string;
}

/** Single ranked document entry returned in `RerankResponse.results`. */
export interface RerankResultItem {
  index: number;
  relevance_score: number;
  document?: Record<string, unknown>;
}

/** Response payload returned by `POST /v1/rerank`. */
export interface RerankResponse {
  id: string;
  model: string;
  results: RerankResultItem[];
  meta: {
    api_version: {
      version: string;
    };
    billed_units: {
      search_units: number;
      input_tokens: number;
      output_tokens: number;
    };
    latency_ms: number;
  };
}

/** Request payload for `POST /v1/rank` (Best-of-N candidate tournament verifier). */
export interface RankRequest {
  prompt: string;
  candidates: string[];
  rubric?: string;
  top_n?: number;
  return_candidates?: boolean;
}

/** Single scored candidate returned in `RankResponse.results`. */
export interface RankResultItem {
  index: number;
  score: number;
  win_probability: number;
  rubric_score: number;
  pairwise_win_rate?: number;
  candidate?: string;
}

/** Response payload returned by `POST /v1/rank`. */
export interface RankResponse {
  winner_index: number | null;
  results: RankResultItem[];
  model: string;
  method?: "pointwise" | "pointwise_swapped_pairwise";
  pairwise_refined_indices?: number[];
  position_consistency?: number | null;
  usage: {
    input_tokens: number;
    output_tokens: number;
  };
  latency_ms: number;
}

/** Single labeled few-shot example for `POST /v1/adapt`. */
export interface AdaptExample {
  state?: DecisionState;
  input?: DecisionState;
  expected?: Record<string, unknown>;
  labels?: Record<string, unknown>;
}

/** Request payload for `POST /v1/adapt`. */
export interface AdaptRequest {
  questions: Record<string, DecisionQuestion>;
  examples: AdaptExample[];
  fit_ttt?: boolean;
  fit_multipliers?: boolean;
  fit_temperature?: boolean;
  scope?: "local" | "tier2" | "both";
  l2_shrinkage?: number;
  attach_calibrator?: boolean;
}

/** Serialized `TemperatureScaler` calibration parameters. */
export interface TemperatureScalerState {
  version?: number;
  type?: "TemperatureScaler";
  global_temperature: number;
  bucket_temperatures: Record<string, number>;
  min_bucket_samples: number;
  l2_prior_strength: number;
}

/** Response returned by `POST /v1/adapt` when the engine implements `OmegaDecisionEngine.adapt()`. */
export interface OmegaAdaptResponse {
  mode: "omega_adapt";
  model: string;
  num_examples: number;
  fitted_questions: string[];
  ttt_fitted: boolean;
  ttt_heads: string[];
  class_multipliers: Record<string, number[]>;
  temperature_scaler: TemperatureScalerState | null;
  scope: "local" | "tier2" | "both";
  metrics: Record<string, Record<string, number>>;
}

/** Response returned by `POST /v1/adapt` in standalone temperature-calibration mode. */
export interface TemperatureCalibrationAdaptResponse {
  mode: "temperature_calibration";
  model: string;
  num_examples: number;
  fitted_questions: string[];
  temperature_scaler: TemperatureScalerState | null;
  attached: boolean;
  metrics: Record<string, number>;
}

/** Response payload returned by `POST /v1/adapt`. */
export type AdaptResponse = OmegaAdaptResponse | TemperatureCalibrationAdaptResponse;

/** Request payload for `POST /v1/rules/reload`. */
export interface RulesReloadRequest {
  rules_file?: string;
}

/** Response payload returned by `POST /v1/rules/reload`. */
export interface RulesReloadResponse {
  status: "reloaded" | (string & {});
  reloaded: boolean;
  rules_file: string | null;
  sixi_rules_loaded: number;
  total_policy_rules: number;
}

/** Portkey BYO Guardrail webhook payload (LLM input/output or MCP tool call/result). */
export interface PortkeyGuardrailRequest {
  eventType?: string;
  event_type?: string;
  request?: {
    json?: Record<string, unknown>;
    messages?: Array<Record<string, unknown>>;
    prompt?: string;
    input?: unknown;
    text?: string;
    [key: string]: unknown;
  };
  response?: {
    json?: Record<string, unknown>;
    choices?: Array<Record<string, unknown>>;
    content?: string;
    output_text?: string;
    [key: string]: unknown;
  };
  messages?: Array<Record<string, unknown>>;
  prompt?: string;
  input?: unknown;
  text?: string;
  mcp?: {
    tool_name?: string;
    name?: string;
    arguments?: Record<string, unknown>;
    result?: unknown;
  };
  method?: string;
  params?: {
    name?: string;
    arguments?: Record<string, unknown>;
  };
  tool_name?: string;
  arguments?: Record<string, unknown>;
  tool_result?: unknown;
  result?: unknown;
  [key: string]: unknown;
}

/** Response payload returned by `POST /v1/integrations/portkey/guardrail`. */
export interface PortkeyGuardrailResponse {
  verdict: boolean;
  data: {
    gate: ActionGate;
    reason: string;
    calibrated_risk: number;
    event_type:
      | "llm_input"
      | "llm_output"
      | "mcp_tool_call"
      | "mcp_tool_result"
      | (string & {});
    model: string;
    output_tokens: number;
    audit_trace: Array<Record<string, unknown>>;
  };
}

/** Response payload returned by `GET /health`. */
export interface HealthResponse {
  status: "ok" | (string & {});
  version: string;
  text_only: boolean;
  profile: string;
  max_vram_gb: number;
  modes: string[];
  judge_presets: string[];
  sixi_rules_loaded: number;
  auth_enabled: boolean;
  enforce_policy_floors: boolean;
  audit_sink_enabled: boolean;
  max_concurrency: number;
  dropins: string[];
  models: {
    decider: string;
    judge: string;
    guard: string | null;
  };
}

/** Hardware profile specification returned by `GET /v1/models` and `GET /v1/profiles`. */
export interface HardwareProfileInfo {
  name: string;
  display_name: string;
  target_hardware: string;
  max_vram_gb: number;
  estimated_vram_gb: string;
  tier1_backend: string;
  tier1_model: string;
  tier1_vram_gb: number;
  tier2_backend: string;
  tier2_model: string;
  tier2_vram_gb: number;
  tier2_default_url: string | null;
  guard_model: string;
  guard_vram_gb: number;
  escalation_threshold: number;
  max_escalation_fraction: number;
  adaptive_symmetry_threshold: number | null;
  symmetry_permutations: number;
  recommended_tier2_cmd: string;
  notes: string;
  joint_schema_tier2: boolean;
  cache_prompt: boolean;
  tier1_default_url: string | null;
}

/** Response payload returned by `GET /v1/models`. */
export interface ModelsListResponse {
  object: "list";
  data: Array<{
    id: string;
    object: "model";
    role: "decider" | "judge" | (string & {});
    backend: string;
    text_only: boolean;
  }>;
  profile: HardwareProfileInfo;
}

/** Response payload returned by `GET /v1/profiles`. */
export interface ProfilesListResponse {
  active_profile: string;
  profiles: Record<string, HardwareProfileInfo>;
}
