import {
  LayaActionBlockedError,
  LayaError,
  LayaHTTPError,
  LayaTimeoutError,
} from "./errors.ts";
import { ActionGate } from "./types.ts";
import type {
  ActionGatedResponse,
  AdaptRequest,
  AdaptResponse,
  AgentCard,
  AgentRegisterRequest,
  AgentRegisterResponse,
  AgentRouteRequest,
  AgentRouteResponse,
  DecisionBatchRequest,
  DecisionBatchResponse,
  DecisionDagModeRequest,
  DecisionDagModeResponse,
  DecisionLargeChoiceModeRequest,
  DecisionLargeChoiceModeResponse,
  DecisionMultiLabelModeRequest,
  DecisionMultiLabelModeResponse,
  DecisionRequest,
  DecisionResponse,
  DecisionTreeModeRequest,
  DecisionTreeModeResponse,
  DecisionTreeRequest,
  DecisionTreeResponse,
  EvaluationReport,
  FeedbackRequest,
  FeedbackResponse,
  GoogleDecisionDictRequest,
  GoogleDecisionListRequest,
  GoogleDecisionRequest,
  HealthResponse,
  JudgedDecisionRequest,
  JudgedDecisionResponse,
  JudgeRequest,
  ModelRouteRequest,
  ModelRouteResponse,
  ModelsListResponse,
  ModerationRequest,
  ModerationResponse,
  OpenAIDecisionRequest,
  OpenAIDecisionResponse,
  PortkeyGuardrailRequest,
  PortkeyGuardrailResponse,
  ProfilesListResponse,
  RankRequest,
  RankResponse,
  RerankRequest,
  RerankResponse,
  RulesReloadRequest,
  RulesReloadResponse,
  SystemOneRequest,
  ToolRouteRequest,
  ToolRouteResponse,
} from "./types.ts";

/** Standard Fetch API signature for injectable custom transports and tests. */
export type FetchLike = (
  input: string | URL,
  init?: RequestInit,
) => Promise<Response>;

/**
 * Configuration options for `LayaClient`.
 */
export interface LayaClientOptions {
  /** Base URL of the `laya-judge serve` server (default: `"http://127.0.0.1:8000"`). */
  baseUrl?: string;
  /** Optional Bearer API key sent as `Authorization: Bearer <apiKey>`. */
  apiKey?: string;
  /** Per-attempt request timeout in milliseconds (default: `30_000`; `0` or `Infinity` disables). */
  timeoutMs?: number;
  /** Maximum retries on transient `429`, `5xx`, timeout, or network errors (default: `2`). Never retries non-429 `4xx`. */
  maxRetries?: number;
  /** Base exponential backoff delay in milliseconds (default: `200`). */
  retryBaseDelayMs?: number;
  /** Maximum backoff delay in milliseconds (default: `5_000`). */
  retryMaxDelayMs?: number;
  /** When `true`, sends `TypeSafe-Danger-Zone-Long-Context: true` to lift server input-size caps. */
  longContext?: boolean;
  /** When `true`, throws `LayaActionBlockedError` if an ActionGate endpoint returns `gate === "block"`. */
  throwOnBlock?: boolean;
  /** Extra default HTTP headers merged into every request. */
  headers?: Record<string, string>;
  /** Custom `fetch` implementation (defaults to `globalThis.fetch`). */
  fetch?: FetchLike;
}

/**
 * Per-request execution overrides accepted by every `LayaClient` method.
 */
export interface RequestOptions {
  /** Override per-attempt timeout in milliseconds. */
  timeoutMs?: number;
  /** Override maximum retry attempts for this call. */
  maxRetries?: number;
  /** Override `TypeSafe-Danger-Zone-Long-Context` header for this call. */
  longContext?: boolean;
  /** Additional HTTP headers merged onto this request. */
  headers?: Record<string, string>;
  /** External `AbortSignal` to cancel the request immediately without retrying. */
  signal?: AbortSignal;
}

/**
 * Per-request options for ActionGate-protected endpoints (`judgedDecision`, `routeModel`, `routeTools`, `routeAgent`).
 */
export interface ActionGateRequestOptions extends RequestOptions {
  /** Override client-level `throwOnBlock` for this call. */
  throwOnBlock?: boolean;
}

/**
 * Per-request options for `portkeyGuardrail()`.
 */
export interface PortkeyGuardrailOptions extends RequestOptions {
  /** Treat `ActionGate.ABSTAIN` as a failed (`verdict: false`) Portkey guardrail check. */
  blockOnAbstain?: boolean;
  /** Snake-case alias for `blockOnAbstain` matching the FastAPI query parameter name. */
  block_on_abstain?: boolean;
}

const DEFAULT_BASE_URL = "http://127.0.0.1:8000";
const DEFAULT_TIMEOUT_MS = 30_000;
const DEFAULT_MAX_RETRIES = 2;
const DEFAULT_RETRY_BASE_DELAY_MS = 200;
const DEFAULT_RETRY_MAX_DELAY_MS = 5_000;
const MAX_RETRY_AFTER_MS = 60_000;
const LONG_CONTEXT_HEADER = "TypeSafe-Danger-Zone-Long-Context";

function hasHeader(headers: Record<string, string>, name: string): boolean {
  const lower = name.toLowerCase();
  return Object.keys(headers).some((k) => k.toLowerCase() === lower);
}

function setHeaderCaseInsensitive(
  headers: Record<string, string>,
  name: string,
  value: string,
): void {
  const lower = name.toLowerCase();
  for (const existing of Object.keys(headers)) {
    if (existing.toLowerCase() === lower && existing !== name) {
      delete headers[existing];
    }
  }
  headers[name] = value;
}

function normalizeHeadersToRecord(headers: Headers): Record<string, string> {
  const out: Record<string, string> = {};
  headers.forEach((value, key) => {
    out[key.toLowerCase()] = value;
  });
  return out;
}

function parseRetryAfterMs(headerVal: string | undefined): number | undefined {
  if (!headerVal) {
    return undefined;
  }
  const trimmed = headerVal.trim();
  if (!trimmed) {
    return undefined;
  }
  const seconds = Number(trimmed);
  if (Number.isFinite(seconds) && seconds >= 0) {
    return Math.min(MAX_RETRY_AFTER_MS, Math.round(seconds * 1000));
  }
  const parsedDate = Date.parse(trimmed);
  if (Number.isFinite(parsedDate)) {
    const delta = parsedDate - Date.now();
    return delta > 0 ? Math.min(MAX_RETRY_AFTER_MS, delta) : 0;
  }
  return undefined;
}

function extractRequestId(
  headers: Record<string, string>,
  body: unknown,
): string | undefined {
  const fromHeader =
    headers["x-request-id"] ??
    headers["request-id"] ??
    headers["x-correlation-id"];
  if (fromHeader && fromHeader.trim().length > 0) {
    return fromHeader.trim();
  }
  if (body && typeof body === "object") {
    const record = body as Record<string, unknown>;
    if (typeof record["request_id"] === "string" && record["request_id"].trim().length > 0) {
      return record["request_id"].trim();
    }
  }
  return undefined;
}

function sleepAbortable(ms: number, signal?: AbortSignal): Promise<void> {
  if (ms <= 0) {
    return signal?.aborted
      ? Promise.reject(
          signal.reason instanceof Error
            ? signal.reason
            : new LayaError("Request aborted"),
        )
      : Promise.resolve();
  }
  return new Promise<void>((resolve, reject) => {
    if (signal?.aborted) {
      reject(
        signal.reason instanceof Error
          ? signal.reason
          : new LayaError("Request aborted"),
      );
      return;
    }
    const onAbort = (): void => {
      clearTimeout(timer);
      reject(
        signal?.reason instanceof Error
          ? signal.reason
          : new LayaError("Request aborted"),
      );
    };
    const timer: ReturnType<typeof setTimeout> = setTimeout(() => {
      signal?.removeEventListener("abort", onAbort);
      resolve();
    }, ms);
    signal?.addEventListener("abort", onAbort, { once: true });
  });
}

function isAgentRegisterRequest(
  input: AgentCard | AgentCard[] | AgentRegisterRequest,
): input is AgentRegisterRequest {
  if (Array.isArray(input)) {
    return false;
  }
  return ("card" in input || "cards" in input) && !("name" in input);
}

/**
 * Zero-runtime-dependency TypeScript client for `laya-as-judge` v1.3.0.
 *
 * Works across Node 18+/24+, Deno, Bun, Cloudflare Workers, and modern browsers
 * using standard Web `fetch` and `AbortController`.
 */
export class LayaClient {
  readonly baseUrl: string;
  private readonly apiKey: string | undefined;
  private readonly timeoutMs: number;
  private readonly maxRetries: number;
  private readonly retryBaseDelayMs: number;
  private readonly retryMaxDelayMs: number;
  private readonly longContext: boolean;
  private readonly throwOnBlock: boolean;
  private readonly defaultHeaders: Record<string, string>;
  private readonly fetchFn: FetchLike;

  constructor(options: LayaClientOptions = {}) {
    const rawBase = (options.baseUrl ?? DEFAULT_BASE_URL).trim().replace(/\/+$/, "");
    if (!rawBase) {
      throw new LayaError("LayaClient 'baseUrl' must be a non-empty URL string.");
    }
    this.baseUrl = rawBase;
    this.apiKey =
      typeof options.apiKey === "string" && options.apiKey.trim().length > 0
        ? options.apiKey.trim()
        : undefined;
    this.timeoutMs = options.timeoutMs ?? DEFAULT_TIMEOUT_MS;
    this.maxRetries = Math.max(0, Math.floor(options.maxRetries ?? DEFAULT_MAX_RETRIES));
    this.retryBaseDelayMs = Math.max(0, options.retryBaseDelayMs ?? DEFAULT_RETRY_BASE_DELAY_MS);
    this.retryMaxDelayMs = Math.max(
      this.retryBaseDelayMs,
      options.retryMaxDelayMs ?? DEFAULT_RETRY_MAX_DELAY_MS,
    );
    this.longContext = Boolean(options.longContext);
    this.throwOnBlock = Boolean(options.throwOnBlock);
    this.defaultHeaders = { ...(options.headers ?? {}) };

    if (options.fetch) {
      this.fetchFn = options.fetch;
    } else if (typeof globalThis.fetch === "function") {
      this.fetchFn = (input, init) => globalThis.fetch(input, init);
    } else {
      this.fetchFn = () => {
        throw new LayaError(
          "No global 'fetch' implementation found. Pass a custom 'fetch' function in LayaClientOptions.",
        );
      };
    }
  }

  // -------------------------------------------------------------------------
  // Mode 1: Decision APIs
  // -------------------------------------------------------------------------

  /**
   * Evaluate typed dict-mode decisions (`noul`, `bool`, `choice`, `score`) via `POST /v1/decisions`.
   */
  decide(request: DecisionRequest, options?: RequestOptions): Promise<DecisionResponse> {
    return this.requestJson<DecisionResponse>("POST", "/v1/decisions", request, options);
  }

  /**
   * Evaluate OpenAI Decisions SDK list-mode questions (`predicate`, `choice`, `score`)
   * returning a `decision.response` payload via `POST /v1/decisions`.
   */
  decideOpenAI(
    request: OpenAIDecisionRequest,
    options?: RequestOptions,
  ): Promise<OpenAIDecisionResponse> {
    return this.requestJson<OpenAIDecisionResponse>("POST", "/v1/decisions", request, options);
  }

  /**
   * Evaluate Google `gemini-decision-1` wire-parity decisions via `POST /v1beta/decisions`.
   * Accepts `contents`, `state`, `input`, or `input_json`, with either dict or list `questions`.
   */
  decideGoogle(
    request: GoogleDecisionListRequest,
    options?: RequestOptions,
  ): Promise<OpenAIDecisionResponse>;
  decideGoogle(
    request: GoogleDecisionDictRequest,
    options?: RequestOptions,
  ): Promise<DecisionResponse>;
  decideGoogle(
    request: GoogleDecisionRequest,
    options?: RequestOptions,
  ): Promise<DecisionResponse | OpenAIDecisionResponse>;
  decideGoogle(
    request: GoogleDecisionRequest,
    options?: RequestOptions,
  ): Promise<DecisionResponse | OpenAIDecisionResponse> {
    return this.requestJson<DecisionResponse | OpenAIDecisionResponse>(
      "POST",
      "/v1beta/decisions",
      request,
      options,
    );
  }

  /**
   * Evaluate TypeSafe Jev / llama.cpp / Kong AI Gateway 2.2 decisions via `POST /v1/systemone`.
   */
  decideSystemOne(
    request: SystemOneRequest,
    options?: RequestOptions,
  ): Promise<DecisionResponse> {
    return this.requestJson<DecisionResponse>("POST", "/v1/systemone", request, options);
  }

  /**
   * High-throughput batched decision evaluation via `POST /v1/decisions/batch`.
   */
  decideBatch(
    request: DecisionBatchRequest,
    options?: RequestOptions,
  ): Promise<DecisionBatchResponse> {
    return this.requestJson<DecisionBatchResponse>(
      "POST",
      "/v1/decisions/batch",
      request,
      options,
    );
  }

  /**
   * Hierarchical taxonomy beam search (`tree`), conditional `dag`, `multi_label`,
   * or `>255`-option `large_choice` via `POST /v1/decisions/tree`.
   */
  decideTree(
    request: DecisionTreeModeRequest,
    options?: RequestOptions,
  ): Promise<DecisionTreeModeResponse>;
  decideTree(
    request: DecisionDagModeRequest,
    options?: RequestOptions,
  ): Promise<DecisionDagModeResponse>;
  decideTree(
    request: DecisionMultiLabelModeRequest,
    options?: RequestOptions,
  ): Promise<DecisionMultiLabelModeResponse>;
  decideTree(
    request: DecisionLargeChoiceModeRequest,
    options?: RequestOptions,
  ): Promise<DecisionLargeChoiceModeResponse>;
  decideTree(
    request: DecisionTreeRequest,
    options?: RequestOptions,
  ): Promise<DecisionTreeResponse>;
  decideTree(
    request: DecisionTreeRequest,
    options?: RequestOptions,
  ): Promise<DecisionTreeResponse> {
    return this.requestJson<DecisionTreeResponse>("POST", "/v1/decisions/tree", request, options);
  }

  /**
   * On-prem few-shot adaptation (`OmegaDecisionEngine.adapt` or `TemperatureScaler`) via `POST /v1/adapt`.
   */
  adapt(request: AdaptRequest, options?: RequestOptions): Promise<AdaptResponse> {
    return this.requestJson<AdaptResponse>("POST", "/v1/adapt", request, options);
  }

  // -------------------------------------------------------------------------
  // Mode 2 & Mode 3: Judge, Judged Decision & Governance Drop-Ins
  // -------------------------------------------------------------------------

  /**
   * Run a built-in judge preset (`faithfulness`, `safety`, `redteam`, `pairwise`, `agent`,
   * `trajectory`, `relevance`, `instruction`) or custom typed rubric via `POST /v1/judge`.
   */
  judge(request: JudgeRequest, options?: RequestOptions): Promise<EvaluationReport> {
    return this.requestJson<EvaluationReport>("POST", "/v1/judge", request, options);
  }

  /**
   * Hybrid Decide -> Orthogonal Judge -> Deterministic ActionGate (`commit | fallback | abstain | block`)
   * with server-enforced policy floors via `POST /v1/judged-decision`.
   */
  async judgedDecision(
    request: JudgedDecisionRequest,
    options?: ActionGateRequestOptions,
  ): Promise<JudgedDecisionResponse> {
    const result = await this.requestJson<JudgedDecisionResponse>(
      "POST",
      "/v1/judged-decision",
      request,
      options,
    );
    return this.maybeThrowOnBlock(result, options);
  }

  /**
   * Air-gapped OpenAI `omni-moderation-latest` 13-category + agent-security moderation via `POST /v1/moderations`.
   */
  moderate(request: ModerationRequest, options?: RequestOptions): Promise<ModerationResponse> {
    return this.requestJson<ModerationResponse>("POST", "/v1/moderations", request, options);
  }

  /**
   * Cohere / Jina / vLLM compatible zero-output-token RAG reranker via `POST /v1/rerank`.
   */
  rerank(request: RerankRequest, options?: RequestOptions): Promise<RerankResponse> {
    return this.requestJson<RerankResponse>("POST", "/v1/rerank", request, options);
  }

  /**
   * Order-debiased Best-of-N candidate tournament verifier via `POST /v1/rank`.
   */
  rank(request: RankRequest, options?: RequestOptions): Promise<RankResponse> {
    return this.requestJson<RankResponse>("POST", "/v1/rank", request, options);
  }

  /**
   * Hot-reload deterministic `sixi-scanner` security rules without restarting the server via `POST /v1/rules/reload`.
   */
  reloadRules(
    request?: RulesReloadRequest,
    options?: RequestOptions,
  ): Promise<RulesReloadResponse> {
    return this.requestJson<RulesReloadResponse>(
      "POST",
      "/v1/rules/reload",
      request ?? {},
      options,
    );
  }

  /**
   * Evaluate a Portkey BYO Guardrail webhook payload (LLM input/output or MCP tool call/result)
   * via `POST /v1/integrations/portkey/guardrail`.
   */
  portkeyGuardrail(
    payload: PortkeyGuardrailRequest,
    options?: PortkeyGuardrailOptions,
  ): Promise<PortkeyGuardrailResponse> {
    const blockOnAbstain = options?.blockOnAbstain ?? options?.block_on_abstain;
    const query =
      blockOnAbstain !== undefined
        ? `?block_on_abstain=${blockOnAbstain ? "true" : "false"}`
        : "";
    return this.requestJson<PortkeyGuardrailResponse>(
      "POST",
      `/v1/integrations/portkey/guardrail${query}`,
      payload,
      options,
    );
  }

  // -------------------------------------------------------------------------
  // Mode 4: In-Gateway Calibrated Routing Control Plane
  // -------------------------------------------------------------------------

  /**
   * Calibrated Pareto + LinUCB + primal-dual budget LLM model selection via `POST /v1/route/model`.
   */
  async routeModel(
    request: ModelRouteRequest,
    options?: ActionGateRequestOptions,
  ): Promise<ModelRouteResponse> {
    const result = await this.requestJson<ModelRouteResponse>(
      "POST",
      "/v1/route/model",
      request,
      options,
    );
    return this.maybeThrowOnBlock(result, options);
  }

  /**
   * Ingest online quality/cost/latency feedback to update the LinUCB bandit and budget pacer via `POST /v1/feedback`.
   */
  recordFeedback(
    request: FeedbackRequest,
    options?: RequestOptions,
  ): Promise<FeedbackResponse> {
    return this.requestJson<FeedbackResponse>("POST", "/v1/feedback", request, options);
  }

  /**
   * 3-stage Retrieve-then-Decide MCP tool selector (50-500+ tools -> Top-K, eager or deferred SEP-1821)
   * via `POST /v1/route/tools`.
   */
  async routeTools(
    request: ToolRouteRequest,
    options?: ActionGateRequestOptions,
  ): Promise<ToolRouteResponse> {
    const result = await this.requestJson<ToolRouteResponse>(
      "POST",
      "/v1/route/tools",
      request,
      options,
    );
    return this.maybeThrowOnBlock(result, options);
  }

  /**
   * Route intents across registered or inline A2A `.well-known/agent-card.json` manifests via `POST /v1/route/agent`.
   */
  async routeAgent(
    request: AgentRouteRequest,
    options?: ActionGateRequestOptions,
  ): Promise<AgentRouteResponse> {
    const result = await this.requestJson<AgentRouteResponse>(
      "POST",
      "/v1/route/agent",
      request,
      options,
    );
    return this.maybeThrowOnBlock(result, options);
  }

  /**
   * Register one or more A2A Agent Cards for `/v1/route/agent` via `POST /v1/route/agent/register`.
   * Accepts a single `AgentCard`, an `AgentCard[]` array, or an explicit `{ card?, cards? }` object.
   */
  registerAgentCard(
    cardOrRequest: AgentCard | AgentCard[] | AgentRegisterRequest,
    options?: RequestOptions,
  ): Promise<AgentRegisterResponse> {
    let payload: AgentRegisterRequest;
    if (Array.isArray(cardOrRequest)) {
      payload = { cards: cardOrRequest };
    } else if (isAgentRegisterRequest(cardOrRequest)) {
      payload = cardOrRequest;
    } else {
      payload = { card: cardOrRequest };
    }
    return this.requestJson<AgentRegisterResponse>(
      "POST",
      "/v1/route/agent/register",
      payload,
      options,
    );
  }

  // -------------------------------------------------------------------------
  // Operational & Observability Endpoints
  // -------------------------------------------------------------------------

  /**
   * Server health, active profile, capabilities, and loaded models via `GET /health`.
   */
  health(options?: RequestOptions): Promise<HealthResponse> {
    return this.requestJson<HealthResponse>("GET", "/health", undefined, options);
  }

  /**
   * Prometheus text exposition metrics via `GET /metrics`.
   */
  metrics(options?: RequestOptions): Promise<string> {
    return this.requestText("GET", "/metrics", undefined, options);
  }

  /**
   * List active decider/judge models and hardware profile via `GET /v1/models`.
   */
  listModels(options?: RequestOptions): Promise<ModelsListResponse> {
    return this.requestJson<ModelsListResponse>("GET", "/v1/models", undefined, options);
  }

  /**
   * List all available local hardware VRAM profiles via `GET /v1/profiles`.
   */
  listProfiles(options?: RequestOptions): Promise<ProfilesListResponse> {
    return this.requestJson<ProfilesListResponse>("GET", "/v1/profiles", undefined, options);
  }

  /**
   * Fetch this Laya server's A2A v1.0 Agent Card discovery document via `GET /.well-known/agent-card.json`.
   */
  getAgentCard(options?: RequestOptions): Promise<AgentCard> {
    return this.requestJson<AgentCard>(
      "GET",
      "/.well-known/agent-card.json",
      undefined,
      options,
    );
  }

  // -------------------------------------------------------------------------
  // Internal HTTP Transport with Retries & Timeout
  // -------------------------------------------------------------------------

  private maybeThrowOnBlock<T extends ActionGatedResponse>(
    result: T,
    options?: ActionGateRequestOptions,
  ): T {
    const shouldThrow = options?.throwOnBlock ?? this.throwOnBlock;
    if (shouldThrow && result.gate === ActionGate.BLOCK) {
      throw new LayaActionBlockedError(result);
    }
    return result;
  }

  private buildHeaders(
    hasBody: boolean,
    accept: string,
    options?: RequestOptions,
  ): Record<string, string> {
    const merged: Record<string, string> = {};
    for (const [k, v] of Object.entries(this.defaultHeaders)) {
      setHeaderCaseInsensitive(merged, k, v);
    }
    if (this.apiKey && !hasHeader(merged, "authorization")) {
      setHeaderCaseInsensitive(merged, "Authorization", `Bearer ${this.apiKey}`);
    }
    const useLongContext = options?.longContext ?? this.longContext;
    if (useLongContext) {
      setHeaderCaseInsensitive(merged, LONG_CONTEXT_HEADER, "true");
    }
    if (!hasHeader(merged, "accept")) {
      setHeaderCaseInsensitive(merged, "Accept", accept);
    }
    if (hasBody && !hasHeader(merged, "content-type")) {
      setHeaderCaseInsensitive(merged, "Content-Type", "application/json");
    }
    if (options?.headers) {
      for (const [k, v] of Object.entries(options.headers)) {
        setHeaderCaseInsensitive(merged, k, v);
      }
    }
    return merged;
  }

  private computeBackoffMs(attempt: number, retryAfterMs?: number): number {
    if (retryAfterMs !== undefined) {
      return Math.min(this.retryMaxDelayMs, retryAfterMs);
    }
    const exp = Math.min(this.retryMaxDelayMs, this.retryBaseDelayMs * 2 ** attempt);
    // Equal jitter in [0.5 * exp, exp]
    return Math.round(exp * (0.5 + 0.5 * Math.random()));
  }

  private async requestJson<T>(
    method: "GET" | "POST",
    path: string,
    body?: unknown,
    options?: RequestOptions,
  ): Promise<T> {
    const raw = await this.execute(method, path, body, "application/json", options);
    try {
      return JSON.parse(raw) as T;
    } catch (err) {
      throw new LayaError(
        `Failed to parse JSON response from ${method} ${this.baseUrl}${path}`,
        { cause: err },
      );
    }
  }

  private requestText(
    method: "GET" | "POST",
    path: string,
    body?: unknown,
    options?: RequestOptions,
  ): Promise<string> {
    return this.execute(
      method,
      path,
      body,
      "text/plain; version=0.0.4, text/plain, */*",
      options,
    );
  }

  private async execute(
    method: "GET" | "POST",
    path: string,
    body: unknown,
    accept: string,
    options?: RequestOptions,
  ): Promise<string> {
    const url = `${this.baseUrl}${path.startsWith("/") ? path : `/${path}`}`;
    const hasBody = body !== undefined;
    const serializedBody = hasBody ? JSON.stringify(body) : undefined;
    const headers = this.buildHeaders(hasBody, accept, options);
    const timeoutMs = options?.timeoutMs ?? this.timeoutMs;
    const maxRetries = Math.max(0, Math.floor(options?.maxRetries ?? this.maxRetries));
    const externalSignal = options?.signal;

    for (let attempt = 0; attempt <= maxRetries; attempt++) {
      if (externalSignal?.aborted) {
        throw externalSignal.reason instanceof Error
          ? externalSignal.reason
          : new LayaError(`Request aborted before attempt ${attempt + 1}: ${method} ${url}`);
      }

      const controller = new AbortController();
      let timedOut = false;
      let timer: ReturnType<typeof setTimeout> | undefined;

      const onExternalAbort = (): void => {
        controller.abort(externalSignal?.reason);
      };

      if (externalSignal) {
        externalSignal.addEventListener("abort", onExternalAbort, { once: true });
      }
      if (timeoutMs > 0 && Number.isFinite(timeoutMs)) {
        timer = setTimeout(() => {
          timedOut = true;
          controller.abort();
        }, timeoutMs);
      }

      try {
        const init: RequestInit = {
          method,
          headers,
          signal: controller.signal,
        };
        if (serializedBody !== undefined) {
          init.body = serializedBody;
        }

        const response = await this.fetchFn(url, init);
        const rawText = await response.text();

        if (!response.ok) {
          let parsedBody: unknown = rawText;
          if (rawText.trim().length > 0) {
            try {
              parsedBody = JSON.parse(rawText);
            } catch {
              parsedBody = rawText;
            }
          } else {
            parsedBody = null;
          }

          const respHeaders = normalizeHeadersToRecord(response.headers);
          const retryAfterMs = parseRetryAfterMs(respHeaders["retry-after"]);
          const requestId = extractRequestId(respHeaders, parsedBody);
          const httpError = new LayaHTTPError({
            status: response.status,
            url,
            method,
            body: parsedBody,
            rawBody: rawText,
            requestId,
            headers: respHeaders,
            retryAfterMs,
          });

          // Never retry non-429 4xx client errors.
          if (!httpError.isRetryable || attempt >= maxRetries) {
            throw httpError;
          }

          const delayMs = this.computeBackoffMs(attempt, retryAfterMs);
          await sleepAbortable(delayMs, externalSignal);
          continue;
        }

        return rawText;
      } catch (err) {
        if (err instanceof LayaHTTPError) {
          throw err;
        }

        if (timedOut) {
          const timeoutErr = new LayaTimeoutError(method, url, timeoutMs, { cause: err });
          if (attempt >= maxRetries) {
            throw timeoutErr;
          }
          await sleepAbortable(this.computeBackoffMs(attempt), externalSignal);
          continue;
        }

        if (externalSignal?.aborted) {
          throw err;
        }

        // Transient network / socket / DNS failure
        if (attempt >= maxRetries) {
          if (err instanceof LayaError) {
            throw err;
          }
          const detail = err instanceof Error ? err.message : String(err);
          throw new LayaError(`Laya network error on ${method} ${url}: ${detail}`, {
            cause: err,
          });
        }

        await sleepAbortable(this.computeBackoffMs(attempt), externalSignal);
      } finally {
        if (timer !== undefined) {
          clearTimeout(timer);
        }
        if (externalSignal) {
          externalSignal.removeEventListener("abort", onExternalAbort);
        }
      }
    }

    throw new LayaError(`Laya request exhausted retries: ${method} ${url}`);
  }
}
