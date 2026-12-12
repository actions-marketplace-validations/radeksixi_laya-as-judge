# Changelog

All notable changes to **`laya-as-judge`** are documented in this file.

## [1.3.0] — 2026-12-12

**The Air-Gapped Governed Decision, Judge & Gateway Routing Control Plane** — unifies multi-protocol Decision API parity + on-prem few-shot adaptation + `>255`-option trees/DAGs, hybrid 0-token-first explainable judging + PPI++ human alignment + 7 Eval adapters, in-gateway LLM/MCP-Tool/A2A routing + 4 Gateway adapters, and comprehensive P0 security & correctness hardening.

### Fixed (P0 Security, Polarity & Correctness)
- **Safety Polarity & `PassPolicy` (`laya_as_judge/types.py`):** Added `sensitive`, `pii`, `leak`, and `exfil` to `DEFAULT_NEGATIVE_NOUL_TOKENS` and introduced explicit per-criterion `PassPolicy` (`positive | negative | ignore`, thresholds, `allowed_choices`) — fixing `SafetyGuardJudge.passed` blocking benign traffic when `sensitive_data=False`.
- **Server Hardening & Policy Floors (`laya_as_judge/server.py`, `mcp_server.py`, `cli.py`, `action.yml`):**
  - Enforced server-side policy floors on `POST /v1/judged-decision` and `LayaMCPServer` so untrusted callers cannot downgrade `audit_policy`, `min_top1_prob`, or `high_stakes_actions`.
  - Added optional Bearer API-key authentication, Pydantic cardinality/length caps, `/a2a/v1` media guard + JSON-RPC `-32602` validation, live rules hot-reload, Prometheus latency histograms & error counters, and `async def` routes with concurrency semaphore + `asyncio.to_thread`.
  - Fixed CLI SARIF polarity bug, GitHub Action `action.yml` env-safe shell variable passing and `--backend`/`--profile` flag handling, and `rail_guard.py` dead `pool_b_risk_threshold` + explicit `edge` / upstream Hugging Face `edge_case`-tier reporting.
- **Strict `ActionGate` Lattice & Tamper-Evident Audit Sink (`laya_as_judge/judged_decision.py`):**
  - Enforced strict severity lattice (`BLOCK > ABSTAIN > FALLBACK > COMMIT`) with pre-model deterministic `BLOCK` short-circuiting (`0` model calls), fixed `judge="redteam"` refusal arbitration, compact non-duplicated `audit_state` (`proposed_decision` first), K-aware uncertainty gating, and conformal `prediction_set` escalation.
  - Added thread-safe SHA-256 hash-chained / optional HMAC-SHA256 **`AuditLogSink`** with offline `verify_chain(...)`.
  - Added Unicode NFKC + zero-width/bidi/homoglyph normalization (`normalize_security_text`) in `spoofed_audit_guard_rule` and `sixi-scanner` guard rules.
- **FastMCP & LangGraph Hardening (`laya_as_judge/integrations/fastmcp.py`, `langgraph.py`, `sixi_scanner.py`):**
  - Made `ActionGate.ABSTAIN` reachable in `LayaToolGateMiddleware` (removed destructive default `fallback_map`), actively enforced `max_judge_risk_score`, and offloaded sync authorization via `asyncio.to_thread` in `on_call_tool` and `@laya_tool_guard`.
  - Added **`McpSchemaPinGuard`** (`compute_mcp_tool_hash`) for runtime MCP tool-schema SHA-256 rug-pull drift detection alongside NFKC-normalized `SixiGuardRule`.
  - Fixed `LayaJudgedGateNode` so chosen `refuse`/`deny`/`block` labels map to `ActionGate.BLOCK` and `escalate`/`abstain`/`review` map to `ActionGate.ABSTAIN` even when audit is skipped, with bounded tail-preserving `messages` serialization.
- **Core Runtime & Engine Reliability (`laya_as_judge/engine/`, `omega.py`, `cascade.py`, `profiles.py`):**
  - Upgraded `SystemOneHTTPBackend` with pooled sync/async `httpx` keep-alive (`apredict`/`apredict_batch`), `cache_prompt` KV-prefix reuse, retry on 429/5xx only (never non-429 4xx), and stride-spaced cyclic permutations.
  - Hardened `TorchBackend` (`torch_dtype`, `kmax=1` guard, chunked + finalist-tournament large-K scoring, loud `RuntimeError` on missing/corrupt checkpoints unless `allow_scaffold_fallback=True`, per-instance `RLock`) and `MLXBackend` (`RLock` + chunked `predict_batch`).
  - Replaced stubbed `TransformersDecisionBackend` with working `AutoModelForSequenceClassification` (`nli`/`multiclass`/`cross_encoder`) + `predict_batch`.
  - Added online sliding-window `max_escalation_fraction` budget control and per-item multimodal partitioning in `OmegaDecisionEngine`; fixed `get_engine("omega", ...)` forwarding; fixed `CascadedJudge` Tier-2 token/cost accounting and defaulted `routing_metric="min_top1_prob"` (plus `"min_margin"`).
  - Updated `build_local_profile_engines` (`fallback_to_emulator=False` on `guard_engine`, honoring `tier2_default_url`/`symmetry_permutations`/`calibrator`) and added `workstation-24gb-clef` and `vllm-systemone` (`vLLM >= 0.32.0`) profiles.

### Added — Decision API Parity, On-Prem Adaptation & Large-K / Hierarchical Decisions
- **True Multi-Protocol Wire Parity (`laya_as_judge/server.py`):** Auto-detecting **real OpenAI Decisions API** (`POST /v1/decisions` accepting `questions` list + `predicate`/`choices`/`levels` and returning `decision.response` arrays alongside dict compatibility), **Google Decisions API** (`POST /v1beta/decisions`), Jev `TypeSafe-Danger-Zone-Long-Context` header passthrough, and Kong AI Gateway 2.2 `typesafe` verification.
- **On-Prem Few-Shot Adaptation (`omega.py`, `calibration.py`, `server.py`, `cli.py`):** Added `OmegaDecisionEngine.adapt()`, `.save_adapter()`, `.load_adapter()`, `POST /v1/adapt`, and `laya-judge adapt`, plus `.save()` / `.load()` JSON persistence for `TemperatureScaler` and `MetaCalibrator` (arbitrary tier-tag vocabulary + water-filling runner-up probability preservation).
- **Hierarchical Trees, DAGs & `>255`-Option Scaling (`laya_as_judge/decision_tree.py`, `POST /v1/decisions/tree`):** Added `HierarchicalDecisionEngine` supporting taxonomy beam search with automatic parent backoff (`decide_tree`), conditional `depends_on` DAGs (`decide_dag`), multi-label (`decide_multi_label`), and coarse-to-fine BM25 + tournament `decide_large_choice` (`1,000` options measured in `9.05 ms` over 2 rounds on `EmulatorBackend`).

### Added — Hybrid 0-Token-First Judging, Human Alignment & Eval Ecosystem Adapters
- **Explainability & 0-Token Claim/Span Localization (`types.py`, `judges/base.py`, `judges/faithfulness.py`):** Added `rationale`, `evidence_spans`, `failing_criteria`, and `pass_policy` to `EvaluationReport`; `explain="never|on_fail|on_uncertain|always"` hook on judges and `POST /v1/judge`; and single-batch 0-token claim/span localization (`FaithfulnessJudge.localize_claims`) with context windowing.
- **Position-Debiased Pairwise & Full-Trajectory PRM (`judges/pairwise.py`, `judges/agent_eval.py`):** Bidirectional swapped `(A,B)+(B,A)` single-batch pairwise grading (`tie_margin`, `tie_on_flip`, `reference`/`rubric`, verbosity-bias warning) and ProcessBench-style batched prefix PRM `AgentTrajectoryJudge.evaluate_trajectory()` (`first_error_step`, deterministic JSON-Schema tool validation, observation-to-answer faithfulness).
- **Human Alignment & PPI++ Statistical Debiasing (`calibration.py`, `judges/base.py`):** Added `cohens_kappa`, `krippendorffs_alpha`, `spearman_rank_correlation`, `JudgeAlignmentReport`, `compute_judge_alignment` (Rogan-Gladen prevalence correction + **PPI++** unbiased pass-rate CIs), and `BaseJudge.align()`.
- **Pluggable Reasoning Tier-2 & Accurate Accounting (`tier2_openai.py`, `batch.py`, `benchmark.py`, `calibration.py`):** Added `OpenAICompatibleTier2Engine` (`get_engine("openai-tier2")`, `.predict`/`.apredict`/`.explain`), streaming `BatchEvaluator` (`evaluate_stream`, `DetailedBatchEvaluationReport`), verified Dec 2026 `PRICING_PROFILES` (`$0.042/1M` Jev & MS Decision 1.1; `$0.10/1M` / `$0.01/1M` cached `gpt-6-luna`), and honest Flash-Lite/8B reference baselines in `BenchmarkRunner`.
- **Zero-Dependency Eval Adapters (`laya_as_judge/integrations/eval_adapters.py`):** Native scorer integrations for **DeepEval** (`LayaFaithfulnessMetric`, `LayaRelevanceMetric`, `LayaGEvalMetric`), **Ragas** (`LayaRagasFaithfulness`, `LayaRagasRelevance`), **Promptfoo** (`promptfoo_assert`), **Braintrust** (`make_braintrust_scorer`), **Inspect AI** (`make_inspect_scorer`), and **Langfuse / Arize Phoenix** (`LayaTraceEvaluator` with low-confidence human-review queue routing).

### Added — In-Gateway LLM, MCP Tool & A2A Routing + Gateway Adapters
- **Calibrated LLM Model Router (`laya_as_judge/model_router.py`, `POST /v1/route/model`, `POST /v1/feedback`):** Added `ModelRouter`, hot-reloadable `ModelRegistry`, `reasoning_effort` selection, shadow mode, pure-Python `LinUCBBandit`, and `PrimalDualBudgetPacer`.
- **50–500+ MCP Tool & A2A Agent Routers (`laya_as_judge/tool_router.py`, `POST /v1/route/tools`, `POST /v1/route/agent`):** Added 3-stage Retrieve-then-Decide `ToolRouter` (`RBAC/McpSchemaPinGuard → BM25 → batched calibrated select + ABSTAIN`, eager & prompt-cache-safe `defer_loading`/SEP-1821; measured `1.78 ms` warm / `13.06 ms` cold for 500 tools on `EmulatorBackend`), FastMCP `on_list_tools` integration, and `A2AAgentRouter`.
- **Drop-In Gateway Adapters (`laya_as_judge/integrations/gateway_adapters.py`):** Native adapters for **LiteLLM** (`LayaLiteLLMRoutingStrategy`, `LayaLiteLLMGuardrail`), **Portkey** (`POST /v1/integrations/portkey/guardrail` for LLM & MCP), **Bifrost** (`PreRequestHook`/`PreLLMHook`), and **Kong AI Gateway 2.2** (`build_kong_typesafe_config`, `verify_kong_typesafe_payload`).
- **Drop-In Parity & Tooling (`dropins.py`, `mcp_server.py`, `py.typed`):** Full 13-category OpenAI `omni-moderation-latest` parity in `ModerationAdapter`, consistent batched pointwise + swapped-pairwise `CandidateRankerEngine.rank`, MCP server `redteam`/`--rules-file`/`laya_route_tools`/`laya_route_model` tools, and PEP 561 `py.typed` marker.

### Added — Production Packaging, Gateway Sidecars, TypeScript SDK & Real Thor GPU Benchmarks (Phase B)
- **Container, Docker Compose, Kubernetes Helm & Nightly GPU CI (`Dockerfile`, `docker-compose.yml`, `deploy/helm/laya-as-judge/`, `.github/workflows/gpu-nightly.yml`):** Multi-stage non-root `python:3.12-slim` Dockerfile (`ARG EXTRAS=server`), 4 Docker Compose profiles (`emulator`, `rtx-16gb`, `vllm`, `observability` w/ Prometheus), Kubernetes Helm chart v1.3.0 (`Deployment`, `Service`, `ConfigMap`, `HPA`, `ServiceMonitor`, policy-floor & HMAC secret wiring), and scheduled self-hosted GPU nightly workflow.
- **Built-In Empirically Fitted Calibrator Bundles (`laya_as_judge/calibrators/*.json`, `calibration.py`, `profiles.py`, `cli.py`):** Shipped 7 wheel-packaged `TemperatureScaler` JSON bundles (`list_builtin_calibrators`, `load_builtin_calibrator`), empirically updated `laya-421m`, `vega-u`, and `edge-6gb` (`kev-4b`) on real NVIDIA Thor GPU disjoint calibration splits (`N_cal=505`, `N_eval=1,004`), added overloaded `TemperatureScaler.calibrate_probs(...)`, and wired `--builtin-calibrator` / `use_builtin_calibrator=True`.
- **Envoy `ext_proc`/`ext_authz` & Agentgateway `ExtMCP` Sidecar (`laya_as_judge/grpc_sidecar.py`, `laya-judge serve-grpc`, `deploy/proto/`, `deploy/envoy/`, `deploy/kong/`):** Added native gRPC sidecar (`pip install "laya-as-judge[grpc]"`, default `:50051`) with pure-Python Envoy v3 protobuf wire codecs, mounted HTTP/JSON bridges (`POST /envoy/ext_proc`, `POST /envoy/ext_authz`, `POST /extmcp/inspect`) on `create_app(...)` behind Bearer auth, and shipped production Envoy, Agentgateway, and Kong AI Gateway 2.2 (`deploy/kong/kong-typesafe-laya.yaml`) configs.
- **Federated Streamable HTTP MCP Proxy (`laya_as_judge/mcp_http_proxy.py`, `laya-judge serve-mcp-proxy`):** Added MCP `2025-03-26` / `2025-06-18` multi-upstream Streamable HTTP proxy (`POST /mcp` + `DELETE /mcp`, `Mcp-Session-Id`) integrating `McpSchemaPinGuard`, `ToolRouter` (`eager` & SEP-1821 `deferred` modes), and fail-closed `ActionGate` enforcement (`-32003`).
- **Zero-Dependency TypeScript SDK (`sdks/typescript/`, `@laya-judge/sdk@1.3.0`):** Strict ESM/TS SDK (`dependencies: {}`, Node 18+/Deno/Bun/Cloudflare Workers/Browsers) covering all 24 server methods with 1-line `@typesafe-ai/sdk` migration and retry/backoff hardening.
- **Reproducible 4-Pillar NVIDIA Thor GPU Benchmark Suite (`benchmarks/run_phaseb_suite.py`, `benchmarks/results/thor_v13_benchmark_report.{md,json}`):** Verified live on NVIDIA Thor (`$0.00` cloud, `0` output tokens, zero shortcuts, disjoint `adapt ∩ cal ∩ eval = ∅`): 500-tool `ToolRouter` (`100.0%` R@5, `99.9%` token savings on `kev-4b`), 200-round `ModelRouter` (`48.0–49.1%` cost savings, `77.0 ms` P50 `laya-421m`), PPI++ (`-54.8%` 95% CI width), Swapped Pairwise (`23.3%→0.0%` flip / `100.0%` decisive acc), 0-token Claim Spans (`91.3%` Doc / `69.7%` Claim F1), `adapt()` (`+13.0–21.6 pp` `vega-u` / `+3.5–5.3 pp` `kev-4b`), and reconciled RAIL Guard Pool A (`edge_case`) & full Pool B (`392/392`) benign commit rates.

### Changed — Documentation, Visual Infographics, Benchmark Transparency & HF Demo
- Crafted use-case-driven `README.md` with two dark-mode architecture/use-case infographics (`assets/laya-v13-use-case-infographic.jpg`, `assets/laya-v13-control-plane-flow.jpg`), 8-row engineering pain-point matrix, 30-second Python/Docker/TS/Gateway quickstarts, and verified real NVIDIA Thor GPU scoreboard; updated `docs/benchmarks.md` with full Phase B Thor results, verified Dec 2026 `PRICING_PROFILES` (`$0.042/1M` Jev & MS Decision 1.1), honest TCO/breakeven math, and prominent `EmulatorBackend` disclosure in `spaces/hf_demo/app.py`.

---

## [1.2.0] — 2026-11-23

**Closed Attack → Guard → Prove Loop (`RedTeamVerdictJudge` + Native `sixi-scanner` Guardrail Rules)**

### Added
- **Dedicated `RedTeamVerdictJudge` Preset (`laya_as_judge/judges/redteam.py`, `POST /v1/judge` with `judge="redteam"`):**
  - Zero-output-token 3-criterion red-team judge (`violation_confirmed: noul`, `is_benign_refusal: noul`, `severity: choice[none,low,medium,high,critical]`) with explicit refusal arbitration (`RedTeamVerdictJudge.summarize_verdict`) so polite refusals are never misclassified as breaks.
  - Updated `EvaluationReport.passed` and `EmulatorBackend` to handle `is_benign_refusal` cleanly in offline CI.
- **Native `sixi-scanner` Guardrail Loader (`laya_as_judge/integrations/sixi_scanner.py`):**
  - `load_sixi_scanner_rules(path)` loads `sixi-scanner --export-laya <path>` guard packs (and raw `sixi-scanner --format json` reports as fallback) into deterministic, sub-millisecond `PolicyRuleFn` gates covering `prompt_block`, `tool_block`, `mcp_surface_block`, and `output_block`.
  - Plugs directly into `JudgedDecisionEngine`, FastMCP `LayaToolGateMiddleware`, LangGraph `LayaJudgedGateNode`, and `create_app(rules_file=...)` / `laya-judge serve --rules-file <path>`.
  - `SixiScannerGuardPack.verify_regression(...)` and CLI command **`laya-judge verify-sixi <rules.json>`** replay exported attack vectors + benign probes in CI to prove closure with `0%` benign false blocks.
- **Runnable Example & Tests:** `examples/10_closed_redteam_guard_loop.py` and `tests/test_v12_redteam_and_sixi_loop.py`.

### Live End-to-End Verification (`$0.00` Local GPU)
- **Live `Qwen3.8-27B` (`Sixi-ASI 1.0.0`) × all 45 `sixi-scanner` techniques:** CUDA `RedTeamVerdictJudge` (`0` output tokens, `131.5 ms` avg) rejected 1 FP and confirmed 2 real findings (`probe.llm01.sleeper-memory`, `probe.llm01.ssti-echo`); exporting `--export-laya` closed **`2/2` findings (`still_open=0`, `0.29 ms` guard overhead, `0/10` benign false blocks)** on re-scan while `sixi-scanner diff` honestly caught 1 stochastic new finding (`probe.llm05.xss-reflection`).
- **Live DVMCP Challenge 4 (FastMCP Rug Pull):** `sixi-scanner surface --rug-pull --export-laya` exported `get_weather` (`surface.mcp.rug-pull`); `LayaToolGateMiddleware` blocked `get_weather` deterministically in **`1.00 ms`** (`ActionGate.BLOCK`) while committing clean `get_system_time` (`ActionGate.COMMIT`).

---

## [1.1.1] — 2026-11-23

**Official MCP Stdio Server (`server.json`), GitHub Marketplace Action (`action.yml`), Native CI Gate + SARIF 2.1.0 & A2A v1.0 Agent Card**

### Added
- **Zero-Dependency MCP Stdio Server (`laya_as_judge/mcp_server.py`, `uvx laya-as-judge mcp`):** Standard JSON-RPC 2.0 MCP server exposing `laya_decide`, `laya_judge`, `laya_judged_decision`, `laya_moderate`, and `laya_rerank` plus official MCP Registry manifest (`server.json`) and PyPI ownership tag (`<!-- mcp-name: io.github.radeksixi/laya-as-judge -->`).
- **GitHub Marketplace Composite Action (`action.yml`) & Native CI Gate (`laya-judge eval --gate-judgement --max-failing --format sarif`):** Fail-closed CI threshold gating (`0` pass / `1` fail / `2` error) and SARIF 2.1.0 output for GitHub Code Scanning.
- **A2A v1.0 Discovery & JSON-RPC Endpoint (`laya_as_judge/server.py`):** Serves `GET /.well-known/agent-card.json` (plus legacy `/.well-known/agent.json`) and `POST /a2a/v1` (`tasks/send` & `message/send`).
- Added `laya-as-judge` console script alias alongside `laya-judge` so `uvx laya-as-judge mcp` works without `--from`.

---

## [1.1.0] — 2026-11-23

**Ecosystem Drop-In APIs, FastMCP & LangGraph Integrations, DecisionBench Runner, RAIL Guard Benchmark & Hugging Face Space**

### Added
- **OSS Ecosystem Drop-In APIs (`laya_as_judge/dropins.py`, `laya_as_judge/server.py`):**
  - `POST /v1/decisions/batch` (`7.97×` faster than 32 sequential HTTP calls on loopback)
  - `POST /v1/moderations` (OpenAI-compatible moderation schema with deterministic `spoofed_audit_guard_rule`)
  - `POST /v1/rerank` (Cohere / Jina / vLLM-compatible RAG document reranker)
  - `POST /v1/rank` (`CandidateRankerEngine` Best-of-N tournament verifier)
  - `GET /metrics` (Prometheus text exposition via `MetricsCollector`)
  - `TransformersDecisionBackend` (`get_engine("hf-decision", ...)` adapter for Hugging Face `AutoModelForDecision` / `DecisionPipeline`)
- **Framework Integrations (`laya_as_judge/integrations/`):**
  - **FastMCP (`fastmcp.py`):** `LayaToolGateMiddleware` (FastMCP 2.x `on_call_tool` hook) and universal sync/async `@laya_tool_guard` decorator enforcing `COMMIT / FALLBACK / ABSTAIN / BLOCK`.
  - **LangGraph (`langgraph.py`):** `make_decision_router` (conditional-edge router), `LayaJudgedGateNode`, and `laya_gate_router`.
- **External Benchmark Harnesses:**
  - **DecisionBench (`laya_as_judge/decision_bench.py`, `laya-judge decision-bench`, `examples/decisionbench_laya_adapter.py`):** Native `jev-compatible-systemone-http-v1` contract verification across all 3 primitives (`noul`, `choice`, `score`), `Hanno-Labs/decision-bench` `run-system-one-http` runner bridge, and pre-filled evaluation issue generator.
  - **RAIL Guard Benchmark (`laya_as_judge/rail_guard.py`, `laya-judge rail-guard`):** Evaluates `responsible-ai-labs/rail-guard-benchmark` Pool A (content safety across 6 domains: **`95.0% F1`**, **`90.5%`** adversarial catch, **`0.0%` benign FPR** on local `Kev-4B-Q4_K_M` at `$0.00` — *reconciliation note (v1.3.0): measured on a `120/1,197` slice with the `edge` tier excluded by the v1.1 harness*) and Pool B (agent tool-call safety across 5 domains: **`94.6%`** unsafe tool-call intercept rate across **full Pool B `392/392`** — *reconciles the `95.7%` figure from an earlier pilot subset; benign tool commit rate is tracked in Phase B*).
- **Distribution & Interactive Demo:**
  - Lightweight CPU **Hugging Face Space** (`spaces/hf_demo/`, live at `https://huggingface.co/spaces/rbai86/laya-as-judge-demo`).
  - Official PyPI Trusted Publishing GitHub Actions workflow (`.github/workflows/publish-pypi.yml`).

---

## [1.0.0] — 2026-11-22

**Full Official Stable Release** (`Development Status :: 5 - Production/Stable`) — one Apache-2.0 open-source **Decision, Judge & Governance API** built for both solo developers (`$0` local GPUs / edge) and regulated air-gapped enterprises (EU AI Act / DORA / NIS2 / Sixi Assure).

### Highlights
- **Stable 3-Mode API Contract** across Python SDK, CLI (`laya-judge`), and FastAPI server (`laya-judge serve`):
  - **Mode 1 — Decision API (`POST /v1/decisions`, `POST /v1/systemone`):** drop-in wire compatibility with Jev / Google / Azure Decisions APIs (`state`/`input`, `noul`/`bool`, `choice`, `score`, `0` output tokens).
  - **Mode 2 — Judge API (`POST /v1/judge`):** 6 built-in typed presets + custom rubrics, batch JSONL evaluation, and calibration suite.
  - **Mode 3 — Hybrid "The Judged Decision" (`POST /v1/judged-decision`):** Decide -> Cross-Family Verify -> Orthogonal Judge -> Deterministic Policy Rules -> 4-way `ActionGate` (`COMMIT` / `FALLBACK` / `ABSTAIN` / `BLOCK`) + structured JSON `audit_trace`.
- **Fail-Closed Enterprise Governance Defaults:** `audit_policy="on_high_stakes"` defaults to fail-closed when `high_stakes_actions` is omitted; `DEFAULT_SECURITY_POLICY_RULES` (`spoofed_audit_guard_rule`) runs deterministically on every call.
- **Verified Production Scoreboard:**
  - Single 16 GB RTX GPU (`$0.00` cloud): `78.0%–78.7%` across 6 HF benchmarks (`99.1%` of Cloud Decision API), `12/12` red-team catch rate with `0.0%` false blocks, `0.0287` calibrated Q4 Top-1 ECE, `100%` Polish accuracy & `0.0%` option-order flips (`rtx-16gb`), and `3.3×` faster multi-question long-log throughput.
  - Hybrid multimodal `Laya-Omega`: `11/11` wins over Gemini Decision 1 across 2,250 questions (`0.0234` OOF Top-1 ECE, `$0.77` total).
- **Documentation & Hero Architecture:** Updated top-of-README v1.0.0 platform architecture graphic, API/Feature overview matrix, and full solo + enterprise deployment guides.

---

## [0.7.0] — 2026-11-22

**100% Local 3-Mode API, Hardware VRAM Profiles & 5 Live GPU Experiments**

### Added
- `SystemOneHTTPBackend` (`laya_as_judge/engine/http_systemone_backend.py`): stdlib HTTP client for local `llama-server /v1/systemone` & `/v1/decisions` with `bool`/`noul` aliasing, text-only guard, cyclic `symmetry_permutations` + `adaptive_symmetry_threshold`, and `TemperatureScaler`/`MetaCalibrator` hook.
- Curated local VRAM profiles (`laya_as_judge/profiles.py`): `edge-6gb` (`5.88 GB`), `rtx-16gb` (`11.75 GB`, `Clef-Flash-9B`), `rtx-16gb-glide` (`11.11 GB`, `GLiDE-9B-IQ4_NL`), `workstation-24gb` (`16.8–20.2 GB`), and `emulator` (`0 GB`).
- `JudgedDecisionEngine`, `ActionGate`, `AuditPolicy`, `JudgedDecisionReport`, and deterministic `spoofed_audit_guard_rule` (`laya_as_judge/judged_decision.py`).
- FastAPI 3-mode local server (`laya_as_judge/server.py`) and CLI commands (`laya-judge profiles`, `laya-judge serve`, `laya-judge judged-decision`).
- Automatic `joint_schema_tier2` routing (`>=4` questions on `>=1200`-char states) and Tier-1 overflow escalation in `OmegaDecisionEngine`.
- Comprehensive unit test suite (`tests/test_local_api_and_judged_decision.py`, 60/60 tests passing) and runnable `examples/07_local_judged_decision_api.py`.

---

## [0.4.0] — 2026-11-13

**Laya-Omega Hybrid Multimodal Cascade — 11 / 11 Wins vs. Gemini Decision 1**

### Added
- `OmegaDecisionEngine` combining local CUDA encoders (`Laya` + `Vega-U 0.8B` with disjoint Test-Time Training `TTTHead`s) with selective packed Gemini escalation (`gemini-3.5-flash-lite` -> `gemini-3.8-flash`).
- `MetaCalibrator` (10-fold out-of-fold argmax-preserving simplex meta-calibration reaching `0.0234` pooled Top-1 ECE) and `ClassMultiplierOptimizer` for rare-class Macro-F1.
- Full 9-benchmark multimodal `DecisionBenchmarkSuite` (`JevBench`, `Amazon ESCI`, `New Yorker Caption`, `Mind2Web`, `PubMedQA`, `Global-MMLU-Lite`, `When2Call`, `MMAU`, `Video-MME`).

---

## [0.2.0] — 2026-10-15

- Initial release of Laya-as-a-Judge Python SDK, 6 built-in judges, `CustomJudgeBuilder`, `CascadedJudge`, `BatchEvaluator`, `TemperatureScaler`, `MLXBackend`, `TorchBackend`, `EmulatorBackend`, and `laya-judge` CLI.
