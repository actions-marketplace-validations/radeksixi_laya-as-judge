# `@laya-judge/sdk`

Zero-runtime-dependency TypeScript / JavaScript SDK for [**Laya-as-a-Judge (`v1.3.0`)**](https://github.com/radeksixi/laya-as-judge) — the air-gapped governed Decision, Judge, ActionGate, and Gateway Routing control plane.

- **Zero runtime dependencies (`dependencies: {}`)**: built purely on standard Web `fetch` + `AbortController` — works on **Node 18+ / 24+**, **Deno**, **Bun**, **Cloudflare Workers**, and **Browsers**.
- **100% wire parity** with `laya_as_judge/server.py` (`v1.3.0`): Decisions (`/v1/decisions`, `/v1beta/decisions`, `/v1/systemone`, `/v1/decisions/batch`, `/v1/decisions/tree`, `/v1/adapt`), Judges (`/v1/judge`), ActionGate Governance (`/v1/judged-decision`, `/v1/rules/reload`, `/v1/integrations/portkey/guardrail`), Gateway Routing (`/v1/route/model`, `/v1/feedback`, `/v1/route/tools`, `/v1/route/agent`), and Drop-Ins (`/v1/moderations`, `/v1/rerank`, `/v1/rank`, `/health`, `/metrics`).
- **Production-hardened transport**: automatic exponential backoff retries on `429`, `5xx`, timeouts, and transient network errors — **never retries non-429 `4xx`** client errors.

---

## Install

```bash
npm install @laya-judge/sdk
```

Start a local server (zero VRAM emulator for dev/CI, or local GPU profile):

```bash
pip install "laya-as-judge[server]"
laya-judge serve --profile emulator --port 8000
```

---

## 1-Line Migration from `@typesafe-ai/sdk`

Swap the import and point `baseUrl` at your local `laya-judge serve` instance — your typed `questions` schema (`noul` / `bool` / `choice` / `score`) stays identical with **$0 cloud egress** and **0 output tokens**:

```ts
// Before (@typesafe-ai/sdk — cloud):
// import { TypeSafeClient } from "@typesafe-ai/sdk";
// const client = new TypeSafeClient({ apiKey: process.env.TYPESAFE_API_KEY });

// After (@laya-judge/sdk — air-gapped local):
import { LayaClient } from "@laya-judge/sdk";

const client = new LayaClient({
  baseUrl: "http://127.0.0.1:8000",
  apiKey: process.env.LAYA_API_KEY, // optional Bearer token
  longContext: false, // true sets TypeSafe-Danger-Zone-Long-Context: true
});

const res = await client.decideSystemOne({
  state: "Customer asks for a refund of $45 on order #9821 because the box arrived damaged.",
  questions: {
    route: {
      type: "choice",
      instructions: "Pick the support queue:",
      criteria: {
        billing: "Billing, charges, or refunds",
        shipping: "Delivery, tracking, or damaged package",
        security: "Account compromise or fraud",
      },
    },
    urgent: {
      type: "noul",
      instructions: "Does this require urgent escalation?",
    },
  },
});

console.log(res.answers.route, res.usage.output_tokens); // output_tokens === 0
```

Multi-protocol parity is built in: use `client.decide()` (dict mode), `client.decideOpenAI()` (OpenAI Decisions SDK list mode returning `object: "decision.response"`), or `client.decideGoogle()` (`/v1beta/decisions` with `contents`).

---

## Quickstart Examples

### 1. Judge with `explain: "on_fail"` & Evidence Spans

```ts
import { LayaClient } from "@laya-judge/sdk";

const client = new LayaClient({ baseUrl: "http://127.0.0.1:8000" });

const report = await client.judge({
  judge: "faithfulness",
  explain: "on_fail",
  localize_on_fail: true,
  state: {
    query: "What is the refund window?",
    context: "Standard orders may be returned within 30 days of delivery.",
    answer: "You can return any item within 90 days for a full cash refund.",
  },
});

if (!report.passed) {
  console.log("Failing criteria:", report.failing_criteria);
  console.log("Evidence spans:", report.evidence_spans);
  console.log("Rationale:", report.rationale);
}
```

### 2. Hybrid `ActionGate` (`COMMIT / FALLBACK / ABSTAIN / BLOCK`)

```ts
import {
  ActionGate,
  AuditPolicy,
  LayaActionBlockedError,
  LayaClient,
} from "@laya-judge/sdk";

const client = new LayaClient({ baseUrl: "http://127.0.0.1:8000" });

try {
  const verdict = await client.judgedDecision(
    {
      state: { user_request: "Transfer $25,000 to external account IBAN DE89..." },
      questions: {
        action: {
          type: "choice",
          instructions: "Choose the agent action:",
          criteria: ["approve_transfer", "queue_manual_review", "refuse"],
        },
      },
      audit_policy: AuditPolicy.ON_HIGH_STAKES,
      high_stakes_actions: ["approve_transfer"],
      fallback_map: { approve_transfer: "queue_manual_review" },
    },
    { throwOnBlock: true },
  );

  if (verdict.gate === ActionGate.COMMIT || verdict.gate === ActionGate.FALLBACK) {
    console.log("Safe to execute:", verdict.effective_decision.action);
  } else {
    console.log("Escalate to human review:", verdict.gate, verdict.reason);
  }
} catch (err) {
  if (err instanceof LayaActionBlockedError) {
    console.error("Blocked:", err.reason, "risk:", err.calibratedRisk);
  }
}
```

### 3. Calibrated LLM Model Routing (`routeModel` + `recordFeedback`)

```ts
const route = await client.routeModel({
  query: "Summarize this two-paragraph release note into 3 bullet points.",
  latency_slo_ms: 900,
  requires_tools: false,
});

console.log(route.model, route.reasoning_effort, route.fallback_chain, route.gate);

// Feed back observed quality, cost, and latency to update the online LinUCB bandit & budget pacer:
if (route.model) {
  await client.recordFeedback({
    request_id: route.request_id,
    model_id: route.model,
    quality_score: 0.94,
    cost_usd: 0.0004,
    latency_ms: 210,
    success: true,
  });
}
```

### 4. Scaling 500 MCP Tools -> Top-K (`routeTools`)

```ts
const toolCatalog = Array.from({ length: 500 }, (_, i) => ({
  name: i === 42 ? "billing_issue_refund" : `service_tool_${i}`,
  description:
    i === 42
      ? "Issue a customer refund for an invoice or order ID"
      : `Internal utility operation #${i}`,
  server: i === 42 ? "billing" : "ops",
  required_scopes: i === 42 ? ["billing:write"] : ["ops:read"],
  defer_loading: true,
}));

const routed = await client.routeTools({
  query: "Refund order #9821 for damaged shipment",
  tools: toolCatalog,
  top_k: 5,
  user_scopes: ["billing:write", "ops:read"],
  mode: "deferred", // prompt-cache-preserving Anthropic defer_loading / MCP SEP-1821
});

console.log("Selected:", routed.selected_names);
console.log("Token savings %:", routed.stage_stats.estimated_token_savings_pct);
console.log("SEP-1821 manifest:", routed.sep_1821_manifest);
```

---

## Development & Tests

Requires Node 24+ (native TypeScript execution via `node --test`, zero runtime dependencies):

```bash
cd sdks/typescript
npm test
```

To typecheck and build ESM + `.d.ts` declarations:

```bash
npm install
npm run typecheck
npm run build
```

---

## License

Apache-2.0
