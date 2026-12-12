import type { ActionGate, ActionGatedResponse } from "./types.ts";

/**
 * Base error class thrown by `@laya-judge/sdk`.
 */
export class LayaError extends Error {
  constructor(message: string, options?: { cause?: unknown }) {
    super(message, options);
    this.name = "LayaError";
    Object.setPrototypeOf(this, new.target.prototype);
  }
}

export interface LayaHTTPErrorOptions {
  status: number;
  url: string;
  method: string;
  body: unknown;
  rawBody: string;
  requestId?: string;
  headers?: Record<string, string>;
  retryAfterMs?: number;
  cause?: unknown;
}

/**
 * Extract a concise human-readable detail string from common FastAPI / JSON error payloads.
 */
function extractErrorDetail(body: unknown, rawBody: string): string {
  if (body && typeof body === "object") {
    const record = body as Record<string, unknown>;
    if (typeof record["detail"] === "string" && record["detail"].trim().length > 0) {
      return record["detail"].trim();
    }
    if (Array.isArray(record["detail"])) {
      const parts = record["detail"]
        .map((item) => {
          if (item && typeof item === "object") {
            const entry = item as Record<string, unknown>;
            const loc = Array.isArray(entry["loc"]) ? entry["loc"].join(".") : "";
            const msg = typeof entry["msg"] === "string" ? entry["msg"] : JSON.stringify(entry);
            return loc ? `${loc}: ${msg}` : msg;
          }
          return String(item);
        })
        .filter((part) => part.length > 0);
      if (parts.length > 0) {
        return parts.join("; ");
      }
    }
    if (record["error"] && typeof record["error"] === "object") {
      const errObj = record["error"] as Record<string, unknown>;
      if (typeof errObj["message"] === "string" && errObj["message"].trim().length > 0) {
        return errObj["message"].trim();
      }
    }
    if (typeof record["message"] === "string" && record["message"].trim().length > 0) {
      return record["message"].trim();
    }
  }
  const trimmed = rawBody.trim();
  if (trimmed.length > 0) {
    return trimmed.length > 300 ? `${trimmed.slice(0, 300)}...` : trimmed;
  }
  return "Request failed";
}

/**
 * Thrown when the Laya server returns a non-2xx HTTP response.
 */
export class LayaHTTPError extends LayaError {
  readonly status: number;
  readonly body: unknown;
  readonly rawBody: string;
  readonly requestId: string | undefined;
  readonly url: string;
  readonly method: string;
  readonly headers: Record<string, string>;
  readonly retryAfterMs: number | undefined;

  constructor(options: LayaHTTPErrorOptions) {
    const detail = extractErrorDetail(options.body, options.rawBody);
    const reqIdSuffix = options.requestId ? ` (request_id=${options.requestId})` : "";
    super(
      `Laya HTTP ${options.status} on ${options.method.toUpperCase()} ${options.url}: ${detail}${reqIdSuffix}`,
      options.cause !== undefined ? { cause: options.cause } : undefined,
    );
    this.name = "LayaHTTPError";
    this.status = options.status;
    this.body = options.body;
    this.rawBody = options.rawBody;
    this.requestId = options.requestId;
    this.url = options.url;
    this.method = options.method.toUpperCase();
    this.headers = options.headers ?? {};
    this.retryAfterMs = options.retryAfterMs;
  }

  /**
   * True when the HTTP status code is transient and eligible for automatic retry (429 or 5xx).
   */
  get isRetryable(): boolean {
    return this.status === 429 || this.status >= 500;
  }
}

/**
 * Thrown when an HTTP request exceeds its configured `timeoutMs`.
 */
export class LayaTimeoutError extends LayaError {
  readonly timeoutMs: number;
  readonly url: string;
  readonly method: string;

  constructor(method: string, url: string, timeoutMs: number, options?: { cause?: unknown }) {
    super(
      `Laya request timed out after ${timeoutMs}ms: ${method.toUpperCase()} ${url}`,
      options,
    );
    this.name = "LayaTimeoutError";
    this.timeoutMs = timeoutMs;
    this.url = url;
    this.method = method.toUpperCase();
  }
}

/**
 * Optionally thrown when `throwOnBlock: true` and an ActionGate-protected endpoint
 * returns `gate === ActionGate.BLOCK` (`"block"`).
 */
export class LayaActionBlockedError<
  T extends ActionGatedResponse = ActionGatedResponse,
> extends LayaError {
  readonly gate: ActionGate;
  readonly reason: string;
  readonly response: T;
  readonly calibratedRisk: number | undefined;

  constructor(response: T, message?: string) {
    super(message ?? `Action blocked by Laya ActionGate (${response.gate}): ${response.reason}`);
    this.name = "LayaActionBlockedError";
    this.gate = response.gate;
    this.reason = response.reason;
    this.response = response;
    this.calibratedRisk =
      typeof response.calibrated_risk === "number" ? response.calibrated_risk : undefined;
  }
}
