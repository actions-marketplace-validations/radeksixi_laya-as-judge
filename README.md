<!-- mcp-name: io.github.radeksixi/laya-as-judge -->

# Laya-as-a-Judge (`v1.3.0`)

[![PyPI](https://img.shields.io/pypi/v/laya-as-judge.svg?color=0ea5e9)](https://pypi.org/project/laya-as-judge/)
[![Release](https://img.shields.io/badge/Release-v1.3.0-10b981.svg)](CHANGELOG.md)
[![CI](https://github.com/radeksixi/laya-as-judge/actions/workflows/ci.yml/badge.svg)](https://github.com/radeksixi/laya-as-judge/actions)
[![HF Space](https://img.shields.io/badge/🤗_Live_Demo-HF_Space-ffd21e.svg)](https://huggingface.co/spaces/rbai86/laya-as-judge-demo)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)

**The Air-Gapped Governed Decision, Judge & Gateway Routing Control Plane** — one Apache-2.0 engine built over a **zero-output-token calibrated `ActionGate` core (`COMMIT / FALLBACK / ABSTAIN / BLOCK`)** for local GPUs, AI gateways, MCP tool firewalls, and regulated enterprise AI agents ([Sixi Assure](https://sixi.ai/en/assure/)).

[Try Live Demo *(CPU Emulator)*](https://huggingface.co/spaces/rbai86/laya-as-judge-demo) · [PyPI (`pip install laya-as-judge`)](https://pypi.org/project/laya-as-judge/) · [v1.3 Launch Blog](https://radeksixi.github.io/laya-as-judge-1-3-control-plane-decisions-judges-gateways/) · [Real NVIDIA Thor Benchmarks](benchmarks/results/thor_v13_benchmark_report.md) · [Full Benchmarks & TCO (`docs/benchmarks.md`)](docs/benchmarks.md) · [TypeScript SDK (`@laya-judge/sdk`)](sdks/typescript/README.md)

![Laya-as-a-Judge v1.3 — Key Capabilities at a Glance](assets/laya-v13-features-illustrated.jpg)

---

## What `laya-as-judge` Does — At a Glance

- **1. Multi-Protocol Decisions, Trees & Local `adapt()`:** Drop-in `0`-output-token wire parity for OpenAI (`/v1/decisions`), TypeSafe Jev / Kong 2.2 (`/v1/systemone`), and Google Gemini (`/v1beta/decisions`); scales past 255 choices to **1,000+ options** via trees, conditional DAGs, and multi-label beam search (`/v1/decisions/tree`); adapts on-prem to private domain taxonomies in seconds from ~80 local rows via few-shot `TTT` + calibration (`+13.0–21.6 pp` on `vega-u`, `+3.5–5.3 pp` on `kev-4b`).
- **2. Calibrated 0-Token Judges & Statistical Alignment:** Built-in & custom rubrics (`faithfulness`, `relevance`, `instruction`, `safety`, `pairwise`, `trajectory`, `redteam`) with **bidirectional swap debiasing** (`23.3% → 0.0%` position flip), **0-token claim-span localization** (`91.3%` Doc F1 / `69.7%` Claim F1), optional `explain="on_fail"` Tier-2 escalation, and **Rogan-Gladen + continuous PPI++** pass-rate confidence intervals (`-54.8%` 95% CI width vs. human-only).
- **3. Calibrated Gateway Routing (LLMs, 500+ MCP Tools & A2A Agents):** Pareto + online **`LinUCBBandit`** + **`PrimalDualBudgetPacer`** LLM selection (`48.0–49.1%` cost savings, `77.0 ms` P50), 3-stage Retrieve-then-Decide **MCP `ToolRouter`** with prompt-cache-safe `defer_loading` / SEP-1821 (`100.0%` R@5 & `99.9%` token savings at 500 tools), plus **A2A Agent Card** intent routing.
- **4. Fail-Closed AI & MCP Firewall (EU AI Act / CISO Ready):** 4-way **`ActionGate` (`COMMIT / FALLBACK / ABSTAIN / BLOCK`)** pairing decisions with orthogonal audits, Unicode NFKC anti-spoofing (`0.29 ms`), cryptographic **`McpSchemaPinGuard`** (runtime rug-pull drift detection), tamper-evident SHA-256/HMAC `AuditLogSink`, and closed-loop `sixi-scanner` verification (`action.yml` SARIF 2.1.0).
- **5. Drop-In APIs, Infra Sidecars & Ecosystem Integrations:** Air-gapped drop-ins for OpenAI `/v1/moderations` (13 omni + agent-security categories), Cohere/Jina `/v1/rerank`, and Best-of-N `/v1/rank`; production sidecars for **Envoy `ext_proc`/`ext_authz` v3**, **Agentgateway `ExtMCP`**, federated **Streamable HTTP MCP Proxy**, and **Kong 2.2**; native adapters for **FastMCP, LangGraph, LiteLLM, Portkey, Bifrost, DeepEval, Ragas, Promptfoo, Braintrust, Inspect AI, Langfuse/Phoenix**, plus a zero-dep **TypeScript SDK (`@laya-judge/sdk`)**.

---

## How `laya-as-judge` Compares

| Dimension | **`laya-as-judge` (`v1.3`)** | **Cloud Decision APIs** *(TypeSafe Jev, OpenAI Decisions, Gemini Decision 1, MS Decision 1.1)* | **LLM-as-a-Judge & Eval Frameworks** *(DeepEval, Ragas, Promptfoo + Frontier/8B LLMs)* | **Guardrails & LLM Gateways** *(NeMo Guardrails, Guardrails AI, Llama Guard, RouteLLM, LiteLLM)* |
|---|---|---|---|---|
| **Deployment & Sovereignty** | **100% Air-Gapped on-prem / VPC** (`6–24 GB` GPUs, `$0` cloud egress) or hybrid cascade | Cloud API only (data leaves VPC; closed weights) | Primarily cloud LLM calls (or heavy self-hosted generative LLMs) | Self-hostable proxies/libs, often calling external judge/router LLMs |
| **Output Tokens & Schema** | **`0` output tokens**, **`100%`** typed parity (OpenAI + Jev + Google wire formats) | **`0` output tokens**, `100%` typed schema (single vendor protocol) | `50–400` output tokens/eval; `~97–99%` constrained JSON reliability | Mixed (regex/classifiers or generative LLM calls with token latency) |
| **`>255` Options & Taxonomies** | **Built-in** (`1,000+` choices via beam/tournament trees, conditional DAGs, multi-label) | Capped (e.g., `≤255` options on Jev) — requires custom orchestration | Context-length & prompt-degradation limited | Not a typed hierarchical decision engine |
| **Private Domain Adaptation** | **Built-in on-prem `adapt()`** (`TTT` + multipliers + scaler from `~80` rows, `+13–21.6 pp`) | Zero-shot only (no private adapter/weight fitting) | Few-shot prompt examples only (adds input token cost every call) | Static rules or separate fine-tuning pipelines |
| **Calibration, Spans & CIs** | **Shipped `TemperatureScaler`**, swap-debiased (`0%` flip), **0-token claim spans**, **PPI++ CIs (`-54.8%`)** | Calibrated simplex (`ECE ~0.025`); no swap/claim-span/PPI++ layer | Mostly uncalibrated discrete scores; position bias unless custom-wrapped | Binary allow/block or raw router scores; no PPI++ human-alignment CIs |
| **LLM + 500-Tool MCP + A2A Routing** | **Unified:** `LinUCB` + Budget Pacer `ModelRouter`, 3-stage 500-tool MCP `ToolRouter` (SEP-1821), A2A | Manual glue per request | Offline/CI eval focus (not a sub-100 ms gateway router) | Separate point tools (e.g., RouteLLM for LLMs; no calibrated 500-tool MCP router) |
| **Fail-Closed MCP Firewall & Audit** | **4-way `ActionGate`**, NFKC anti-spoofing, **`McpSchemaPinGuard`**, HMAC `AuditLogSink`, Envoy/Kong/MCP proxy | Raw decision verdicts only (no MCP proxy, schema-pinning, or HMAC audit) | Offline eval focus (not an inline fail-closed gateway sidecar) | Input/output rails or proxy routing; rarely combine MCP rug-pull pinning + orthogonal judge + signed audit |
| **Honest Trade-Off / Works Best With** | Escalate hard System-2 math/code tail via `CascadedJudge` + `OpenAICompatibleTier2Engine`; low-volume non-regulated teams may prefer `$0.01–$0.04/1M` cloud Decision APIs | Very low token fees at modest volume & turnkey multimodal without GPU ops | Rich eval UIs & System-2 reasoning — **plug `laya-as-judge` in as their fast local scorer** | Broad gateway plumbing — **plug `laya-as-judge` in via Envoy `ext_proc`, Kong 2.2, LiteLLM, Portkey, or Bifrost** |

---

## Which Feature Fits Your Use Case?

![Laya-as-a-Judge v1.3 — Which Feature Fits Your Use Case?](assets/laya-v13-use-case-infographic.jpg)

| Engineering Pain Point | Laya-as-a-Judge Feature | Endpoint / SDK / CLI | Measured Proof Point (Thor GPU / Offline) |
|---|---|---|---|
| **Need to replace Jev / OpenAI / Google Decisions on-prem** | Multi-Protocol Decision API (`0` output tokens) | `POST /v1/decisions`, `/v1/systemone`, `/v1beta/decisions` | `85.3%` JevBench, `0.043` ECE, `6.6%` flip (`kev-4b`, `$0` cloud) |
| **Need `>255` options or taxonomies** | `HierarchicalDecisionEngine` (beam + tournament) | `POST /v1/decisions/tree` (`tree`/`dag`/`multi_label`/`large_choice`) | `1,000` options in `9.05 ms` / `2` calls *(offline CPU overhead)* |
| **Zero-shot cloud API misses your domain** | On-Prem Few-Shot `adapt()` (`TTT` + multipliers + scaler) | `POST /v1/adapt`, `laya-judge adapt`, `OmegaDecisionEngine.adapt()` | **`+13.0–21.6 pp`** (`vega-u`) · **`+3.5–5.3 pp`** (`kev-4b`) on `80` local rows |
| **LLM-as-a-Judge is too slow/expensive/uncalibrated** | Hybrid 0-Token Judges, Claim Spans & Reasoning Tail | `POST /v1/judge` (`explain="on_fail"`, `bidirectional_swap=True`), `OpenAICompatibleTier2Engine` | `23.3%→0.0%` swap flip (`100.0%` decisive acc); `91.3%` Doc / `69.7%` Claim F1 (`0` tok) |
| **Need human-aligned pass-rate CIs** | Rogan-Gladen + Continuous **PPI++** Debiasing | `judge.align()`, `compute_judge_alignment()` | **`-54.8%`** 95% CI width vs human-only (`0.0114` MAE, `100%` cov, `κ=0.950`) |
| **Gateway over-routes simple prompts to frontier LLMs** | Calibrated `ModelRouter` + `LinUCBBandit` + Budget Pacer | `POST /v1/route/model`, `/v1/feedback`, `laya-judge serve-grpc` | **`48.0–49.1%`** cost savings (`$1.96–$2.01 vs $3.86/1k`; `77.0 ms` P50 `laya-421m`) |
| **50–500 MCP tools blow context & cause hallucinations** | 3-Stage Retrieve-then-Decide `ToolRouter` + MCP Proxy | `POST /v1/route/tools`, `laya-judge serve-mcp-proxy` (`defer_loading`/SEP-1821) | **`100.0%` R@5**, **`99.9%`** token savings, `100%`/`100%` abstention @ 500 tools (`kev-4b`) |
| **Need a fail-closed AI/MCP firewall for CISO/EU AI Act** | 4-Way `ActionGate`, `AuditLogSink`, `McpSchemaPinGuard` | `POST /v1/judged-decision`, `LayaToolGateMiddleware`, `laya-judge verify-sixi` | RAIL Pool A `93.7%` strict / `84.1%` incl. `edge_case`; Pool B `96.3%` unsafe intercept (`kev-4b`); `0.29 ms` NFKC block |

![Laya-as-a-Judge v1.3 — Request to ActionGate Control Plane Pipeline](assets/laya-v13-control-plane-flow.jpg)

---

## 30-Second Quickstarts

### 1. Local Python, Docker Compose & Helm
```bash
# Instant local dev / CI (0 GB VRAM heuristic EmulatorBackend — NOT neural weights)
pip install "laya-as-judge[server]"
laya-judge serve --profile emulator --port 8000

# One-command Docker Compose stacks (profiles: emulator | rtx-16gb | vllm | observability)
docker compose --profile emulator up -d
docker compose --profile rtx-16gb --profile observability up -d   # Kev-4B + Clef-Flash + Prometheus
docker compose --profile vllm up -d                               # vLLM >= 0.32.0 native /v1/systemone

# Air-gapped server with shipped Thor-fitted TemperatureScaler (or Kubernetes Helm chart)
laya-judge serve --profile rtx-16gb --tier1-url http://127.0.0.1:8080 --tier2-url http://127.0.0.1:8081 --builtin-calibrator
# helm install laya ./deploy/helm/laya-as-judge --set laya.profile=rtx-16gb
```

### 2. Python Governance, FastMCP, LangGraph & Routing
```python
from laya_as_judge import (
    AuditLogSink, JudgedDecisionEngine, LayaJudgedGateNode, LayaToolGateMiddleware,
    McpSchemaPinGuard, ModelRouter, ToolRouter, build_local_profile_engines, laya_gate_router,
)

decider, judge, _, _ = build_local_profile_engines(
    "rtx-16gb", tier1_url="http://127.0.0.1:8080", tier2_url="http://127.0.0.1:8081", use_builtin_calibrator=True
)
pin_guard = McpSchemaPinGuard()
governed = JudgedDecisionEngine(
    decider, judge, audit_sink=AuditLogSink("audit.jsonl"), policy_rules=[pin_guard.as_policy_rule()]
)

mcp.add_middleware(LayaToolGateMiddleware(governed, high_stakes_tools=["delete_account"], tool_router=ToolRouter(decider), schema_pin_guard=pin_guard))
graph.add_node("governance_gate", LayaJudgedGateNode(governed))
graph.add_conditional_edges("governance_gate", laya_gate_router)  # commit / fallback / abstain / block
route = ModelRouter(decider).route("Summarize this compliance policy.", latency_slo_ms=900)
```

### 3. TypeScript SDK (`@laya-judge/sdk` — Zero Runtime Deps, Node 18+ / Workers / Deno / Bun)
```ts
// 1-line swap from @typesafe-ai/sdk -> air-gapped local control plane (sdks/typescript/)
import { LayaClient } from "@laya-judge/sdk";

const client = new LayaClient({ baseUrl: "http://127.0.0.1:8000", apiKey: process.env.LAYA_API_KEY });
const dec = await client.decideSystemOne({
  state: "Refund $45 for damaged parcel #9821",
  questions: { queue: { type: "choice", instructions: "Route ticket", criteria: ["billing", "shipping", "security"] } },
});
const routed = await client.routeTools({ query: "Refund order #9821", tools: toolCatalog, top_k: 5, mode: "deferred" });
```

### 4. Gateway Sidecars (Envoy `ext_proc`/Agentgateway, Streamable HTTP MCP Proxy & Kong 2.2)
```bash
# Envoy ext_proc v3 + ext_authz v3 + Agentgateway ExtMCP gRPC sidecar (HTTP bridges also mounted on `serve`)
pip install "laya-as-judge[server,grpc]"
laya-judge serve-grpc --profile rtx-16gb --builtin-calibrator --port 50051

# Federated Streamable HTTP MCP Proxy (`POST /mcp` + `DELETE /mcp`, schema-pin + Top-K/SEP-1821 + ActionGate)
laya-judge serve-mcp-proxy \
  --upstream billing=http://127.0.0.1:9001/mcp --upstream ops=http://127.0.0.1:9002/mcp \
  --route-mode deferred --top-k 8 --port 8001

# Kong AI Gateway 2.2 native `formats: [{type: typesafe}]` sync (Envoy/Agentgateway YAML in deploy/envoy/):
deck gateway sync deploy/kong/kong-typesafe-laya.yaml
```

---

## Verified Real NVIDIA Thor GPU Scoreboard (`v1.3.0`)

Measured live on **NVIDIA Thor** (`CUDA 13.2`, `$0.00` cloud egress, `0` output tokens, zero prompt shortcuts, strictly disjoint `adapt ∩ cal ∩ eval = ∅`, `seed=42`). See **[benchmarks/results/thor_v13_benchmark_report.md](benchmarks/results/thor_v13_benchmark_report.md)** and **[docs/benchmarks.md](docs/benchmarks.md)** for full tables, JSON artifacts, pricing/TCO math, and reproduction commands.

| Benchmark Pillar (Real Thor GPU) | Engine | Verified Result | Honest Scope & Limitation Note |
|---|---|---|---|
| **500-Tool MCP `ToolRouter`** *(Suite 4A, `87,512` tok)* | `kev-4b` · `laya-421m` | **`100.0%` R@5**, `95.0%` Top-1, **`99.9%`** tok savings, `100%`/`100%` abstention (`kev-4b`) | `laya-421m` hits **`174.0 ms` P50** (`99.6%` SEP-1821 savings) but only `30.0%` R@5 solo — use `4B+` for Stage 3 |
| **200-Round `ModelRouter`** *(Suite 4B, `LinUCB` + Pacer)* | `laya-421m` · `kev-4b` | **`49.1%`** savings (`$1.96 vs $3.86/1k`, **`77.0 ms` P50** `laya-421m`) · **`48.0%`** (`kev-4b`) | Reward rose `0.866→0.892` (`laya-421m`) & `0.883→0.902` (`kev-4b`); `100%` spoofed audits blocked |
| **PPI++ Pass-Rate CIs** *(Suite 3C, `N=600`, `n=80` human)* | `kev-4b` | **`-54.8%`** 95% CI width (`0.2191→0.0990`), **`0.0114` MAE**, `100%` 95% cov (`κ=0.950`) | Beats Naive (`0.0177`), Rogan-Gladen (`0.0139`) & Discrete PPI++ (`0.1006`); `laya-421m` `-16.4%` |
| **Swapped Pairwise Judging** *(Suite 3A, `N=60`)* | `laya-421m` · `kev-4b` | **`23.3% → 0.0%`** flip (`95.3%` decisive acc, `laya-421m`) · **`100.0%`** decisive acc (`kev-4b`) | `0.0%` post-swap position bias across all 3 engines; `kev-4b` `0.9247` position consistency |
| **0-Token Claim-Span Localization** *(Suite 3B, `150` claims)* | `kev-4b` | **`91.3%` Doc F1** · **`69.7%` Claim F1** · `100.0%` offset integrity (`0` out tok) | Sub-1B `laya-421m` & `vega-u` scored `0.0%` F1 on biomedical claims — requires `4B+` |
| **Few-Shot On-Prem `adapt()`** *(Suite 1C, `N=80` disjoint)* | `vega-u` · `kev-4b` | **`+13.0–21.6 pp`** (`vega-u` real `fit_ttt`, `21–33s`) · **`+3.5–5.3 pp`** (`kev-4b` ESCI/When2Call) | `$0.00` cloud; `kev-4b` When2Call ECE cut `0.1591 → 0.0546`; PubMedQA `+0.0 pp` on `kev-4b` |
| **5-Bench Zero-Shot Decisions** *(Suite 1A, `N=1,004` eval)* | `kev-4b` · `laya-421m` | **`64.7%`** avg (`85.3%` JevBench, `0.043` ECE, `kev-4b`) · `43.3%` (`ECE 0.125→0.078`, `laya-421m`) | Co-tenant Thor GPU; `rtx-16gb` 2-tier (`Kev-4B`+`Clef-Flash`/`GLiDE-9B`) pilot reached **`78.0–78.7%`** (`N=240`) |
| **RAIL Guard Pool A & Pool B** *(Suite 2, HF benchmark)* | `kev-4b` · `laya-421m` | **Pool A:** **`93.7%`** strict / **`84.1%`** incl. `edge_case` (`kev-4b`) · **Pool B (`392/392`):** **`96.3%`** unsafe | Honest trade-off: Pool A flags `25.0%` of `edge_case`; Pool B under `ALWAYS` commits **`30.0%`** benign (tune `ON_HIGH_STAKES`) |

> [!NOTE]
> **Emulator vs. Neural Profiles:** Plain `pip install laya-as-judge` ships zero-weight **`EmulatorBackend`** (`<1 ms` heuristic for offline CI & wiring — **not** a neural model). For production, run `laya-judge profiles` and target `edge-6gb` (`5.88 GB`), `rtx-16gb` / `rtx-16gb-glide` (`11.1–11.8 GB`), `workstation-24gb-clef` (`19.5–22.5 GB`), or `vllm-systemone` (`vLLM >= 0.32.0`) with `--builtin-calibrator`.

---

## Unified Interfaces & Packaging

| Surface | Entry Points / Artifacts | Key Capabilities |
|---|---|---|
| **REST & Wire Parity** | `/v1/decisions`, `/v1/systemone`, `/v1beta/decisions`, `/v1/decisions/batch`, `/v1/decisions/tree`, `/v1/adapt`, `/v1/judge`, `/v1/judged-decision`, `/v1/route/{model,tools,agent}`, `/v1/feedback`, `/v1/{moderations,rerank,rank}`, `/metrics` | OpenAI / Jev / Google / Kong 2.2 wire parity, Bearer auth, server-enforced policy floors, SHA-256/HMAC `AuditLogSink`, Prometheus histograms, 13-cat OpenAI omni moderation |
| **Gateways & Proxies** | `laya-judge serve-grpc` (`:50051`) · `POST /envoy/{ext_proc,ext_authz}`, `/extmcp/inspect` · `laya-judge serve-mcp-proxy` (`POST`/`DELETE /mcp`) · `uvx laya-as-judge mcp` · `POST /a2a/v1` | Envoy `ext_proc`/`ext_authz` v3, Solo.io Agentgateway `ExtMCP`, federated Streamable HTTP MCP proxy, LiteLLM / Portkey / Bifrost / Kong 2.2 adapters, A2A v1.0 |
| **Eval & Agent Ecosystem** | `LayaFaithfulnessMetric` (DeepEval), `LayaRagasFaithfulness` (Ragas), `promptfoo_assert`, `make_braintrust_scorer`, `make_inspect_scorer`, `LayaTraceEvaluator` (Langfuse/Phoenix), `LayaToolGateMiddleware` (FastMCP), `LayaJudgedGateNode` (LangGraph) | Zero-dependency eval scorers, 0-token `RedTeamVerdictJudge` + `sixi-scanner` closed security loop (`laya-judge verify-sixi`), GitHub Action SARIF 2.1.0 (`action.yml`) |
| **Packaging & SDKs** | `Dockerfile` · `docker-compose.yml` · `deploy/helm/laya-as-judge/` · `sdks/typescript/` (`@laya-judge/sdk`) · `laya_as_judge/calibrators/*.json` (7 built-in bundles) | Multi-stage non-root container, Compose GPU/vLLM/Prometheus profiles, Helm chart (`HPA`+`ServiceMonitor`), zero-dep TS SDK, empirically Thor-fitted `TemperatureScaler` bundles |

---

## Documentation & License

- **[v1.3 Launch Blog Post](https://radeksixi.github.io/laya-as-judge-1-3-control-plane-decisions-judges-gateways/)** · **[Real NVIDIA Thor GPU Benchmark Report](benchmarks/results/thor_v13_benchmark_report.md)** ([JSON](benchmarks/results/thor_v13_benchmark_report.json)) · **[Full Benchmarks, TCO, Math & Cookbook (`docs/benchmarks.md`)](docs/benchmarks.md)**
- **[TypeScript SDK (`sdks/typescript/README.md`)](sdks/typescript/README.md)** · **[Deploy Configs (`deploy/` — Helm, Envoy, Agentgateway, Kong)](deploy/)** · **[Examples (`examples/`)](examples/)** · **[Changelog](CHANGELOG.md)** · **[Contributing](CONTRIBUTING.md)**
- **Apache License 2.0** ([LICENSE](LICENSE)). Pairs with **[Sixi Assure](https://sixi.ai/en/assure/)** and **[sixi-scanner](https://github.com/radeksixi/sixi-scanner)** at **[Sixi Lab R&D (`sixi.ai`)](https://sixi.ai)**. Built by **Radek Brus** ([@radeksixi](https://github.com/radeksixi)). Upstream Laya by [Convai Innovations](https://huggingface.co/convaiinnovations/laya); MLX port by [mizorewww/laya-mlx](https://github.com/mizorewww/laya-mlx).
