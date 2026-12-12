<!-- mcp-name: io.github.radeksixi/laya-as-judge -->

# Laya-as-a-Judge (`v1.3.0`)

[![PyPI](https://img.shields.io/pypi/v/laya-as-judge.svg?color=0ea5e9)](https://pypi.org/project/laya-as-judge/)
[![Release](https://img.shields.io/badge/Release-v1.3.0-10b981.svg)](https://github.com/radeksixi/laya-as-judge/blob/main/CHANGELOG.md)
[![CI](https://github.com/radeksixi/laya-as-judge/actions/workflows/ci.yml/badge.svg)](https://github.com/radeksixi/laya-as-judge/actions)
[![HF Space](https://img.shields.io/badge/🤗_Live_Demo-HF_Space-ffd21e.svg)](https://huggingface.co/spaces/rbai86/laya-as-judge-demo)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://github.com/radeksixi/laya-as-judge/blob/main/LICENSE)

[![Attack → Guard → Prove — Unified Open-Source AI Security & Governance Loop](assets/sixi-closed-loop-offering-dark.png)](https://radeksixi.github.io/closed-loop-redteam-guard-sixi-scanner-laya-1-2/)

**The Air-Gapped Governed Decision, Judge & Gateway Routing Control Plane** — one Apache-2.0 engine built over a **zero-output-token calibrated `ActionGate` core (`COMMIT / FALLBACK / ABSTAIN / BLOCK`)** for local GPUs, AI gateways, and regulated enterprise AI agents ([Sixi Assure](https://sixi.ai/en/assure/)).

[Try Live on HF Space *(CPU Emulator Demo)*](https://huggingface.co/spaces/rbai86/laya-as-judge-demo) · [PyPI (`pip install laya-as-judge`)](https://pypi.org/project/laya-as-judge/) · [Closed-Loop Write-Up](https://radeksixi.github.io/closed-loop-redteam-guard-sixi-scanner-laya-1-2/) · [RAIL Guard Study](https://radeksixi.github.io/laya-as-judge-1-1-pypi-rail-guard-fastmcp-langgraph/) · [Benchmarks, TCO & Math (`docs/benchmarks.md`)](https://github.com/radeksixi/laya-as-judge/blob/main/docs/benchmarks.md)

---

## One Calibrated Core, Four Production Pillars (`v1.3.0`)

Raw `/v1/systemone` local serving is now commodity in `llama.cpp` (`v0.6.0`) and `vLLM` (`v0.32.0`). `laya-as-judge` is the **governed control plane on top of it**: every capability below is a thin surface over a single calibrated probability simplex + fail-closed `ActionGate` (`BLOCK > ABSTAIN > FALLBACK > COMMIT`) + tamper-evident audit sink.

### 1. Air-Gapped Decision API Control Plane *(vs. TypeSafe Jev & Cloud Decision APIs)*
- **True Multi-Protocol Wire Parity:** Swap `base_url` without rewriting clients — supports **TypeSafe Jev** (`POST /v1/systemone` with `TypeSafe-Danger-Zone-Long-Context` passthrough), **real OpenAI Decisions API** (`POST /v1/decisions` auto-detecting `questions` list + `predicate`/`choices`/`levels` returning `decision.response` arrays alongside dict compat), **Google Decisions API** (`POST /v1beta/decisions`), and **Kong AI Gateway 2.2** (`formats: [{type: typesafe}]`).
- **Fail-Closed Governance & Signed Audit Trail:** Server-enforced policy floors prevent untrusted callers from downgrading `audit_policy`, `min_top1_prob`, or `high_stakes_actions`; K-aware uncertainty gating & conformal `prediction_set` escalation feed an optional SHA-256 hash-chained / HMAC-signed **`AuditLogSink`** for EU AI Act, FINMA, DORA, and GDPR evidence.
- **On-Prem Few-Shot Adaptation (`adapt()`):** Closed cloud Decision APIs forbid customer weight adaptation. `OmegaDecisionEngine.adapt()` (`POST /v1/adapt`, `laya-judge adapt`) fits disjoint `TTTHead` adapters, `ClassMultiplierOptimizer`, and persisted `TemperatureScaler` / `MetaCalibrator` JSON bundles locally on 50–500 private examples with zero cloud egress.
- **Hierarchical Trees, DAGs & `>255`-Option Scaling:** `HierarchicalDecisionEngine` (`POST /v1/decisions/tree`) eliminates Jev's 255-option ceiling with taxonomy beam search + automatic parent backoff (`decide_tree`), conditional `depends_on` DAGs (`decide_dag`), multi-label scoring (`decide_multi_label`), and coarse-to-fine BM25 + tournament `decide_large_choice` to `1,000+` options.

### 2. Hybrid 0-Token-First Judging & Human Alignment *(vs. Generative LLM-as-a-Judge)*
- **0-Token Claim/Span Localization on Failure:** `FaithfulnessJudge` runs a single batched 0-token claim scan on failure (with context windowing) to populate exact `evidence_spans` (`claim`, `start`, `end`, `support_prob`) + `failing_criteria`, plus optional `explain="on_fail"` rationale synthesis only when a verdict fails.
- **Position-Debiased Pairwise & Full-Trajectory PRM:** `PairwiseComparisonJudge` batches `(A,B)` + `(B,A)` swaps in one pass (`0%` position bias, configurable `tie_margin`, `tie_on_flip`, `reference`, verbosity-bias warning). `AgentTrajectoryJudge.evaluate_trajectory()` runs ProcessBench-style batched prefix PRM scanning (`first_error_step`), deterministic JSON-Schema tool-argument checks, and observation-to-answer faithfulness.
- **Human Alignment & PPI++ Unbiased Pass Rates:** `judge.align()` / `compute_judge_alignment()` computes Cohen's κ, Krippendorff's α, Spearman's ρ, TPR/TNR, **Rogan-Gladen** prevalence correction, and **PPI++** confidence intervals exploiting continuous calibrated probabilities.
- **Pluggable Reasoning Tier-2 & Native Eval Adapters:** Acknowledge the reasoning "Solver Ceiling" on hard math/code by escalating only low-margin / low-`min_top1_prob` items to any OpenAI-compatible reasoning judge (`OpenAICompatibleTier2Engine`, `get_engine("openai-tier2")`). Ships zero-dependency native scorer adapters for **DeepEval, Ragas, Promptfoo, Braintrust, Inspect AI, Langfuse, and Arize Phoenix**.

### 3. In-Gateway LLM Selection *(Calibrated Routing Brain)*
- **Pareto Cost / Latency / SLO Routing (`ModelRouter`, `POST /v1/route/model`):** Uses calibrated query complexity, domain, and risk simplexes over a hot-reloadable `ModelRegistry` to select `{model, reasoning_effort, fallback_chain, gate, audit_trace}` — curbing commercial routers' over-routing of simple prompts.
- **Online CPU Adaptation & Safe Cutover:** Zero-GPU-retraining **`LinUCBBandit`** + **`PrimalDualBudgetPacer`** updated via `POST /v1/feedback`, plus counterfactual **shadow mode** before traffic cutover.
- **Drop-In Gateway Adapters:** Plug directly into **LiteLLM** (`LayaLiteLLMRoutingStrategy`, `LayaLiteLLMGuardrail`), **Portkey** (`POST /v1/integrations/portkey/guardrail` for LLM & MCP guardrails), **Bifrost** (`PreRequestHook`/`PreLLMHook`), and **Kong AI Gateway 2.2** (`build_kong_typesafe_config`).

### 4. In-Gateway Agent & Tool Selection *(50–500+ MCP Tools & A2A)*
- **3-Stage Retrieve-then-Decide (`ToolRouter`, `POST /v1/route/tools`):** Scales past the ~20–30 tool accuracy cliff via **(1)** deterministic RBAC / `sixi-scanner` / **`McpSchemaPinGuard`** schema-drift filter → **(2)** zero-dep BM25 shortlist → **(3)** single-pass batched calibrated selection + explicit **`ABSTAIN`** when no safe tool matches. Supports both eager filtering and prompt-cache-safe **`defer_loading` / MCP SEP-1821** manifests.
- **Hardened FastMCP, LangGraph & A2A Dispatch:** `LayaToolGateMiddleware` provides async `on_list_tools` (schema-pin + Top-K pruning) and `on_call_tool` (reachable `ABSTAIN`, active `max_judge_risk_score`, `asyncio.to_thread` offload); `LayaJudgedGateNode` enforces refuse/escalate labels; **`A2AAgentRouter`** (`POST /v1/route/agent`) dispatches across `.well-known/agent-card.json` catalogs under `ActionGate`.

---

## 30-Second Quickstart

```bash
# 1. Try immediately with 0 GB VRAM (heuristic EmulatorBackend for local dev & CI — NOT neural weights)
pip install "laya-as-judge[server]"
laya-judge serve --profile emulator --port 8000

# 2. Deploy 100% air-gapped on 1x 16 GB GPU ($0 cloud egress, 11.75 GB VRAM)
llama-server -hf ggml-org/Kev-4B-GGUF:Q4_K_M --port 8080 --ctx-size 8192 --parallel 2
llama-server -hf ggml-org/Clef-Flash-GGUF:Q4_K_M --port 8081 --ctx-size 8192 --parallel 2
laya-judge serve --profile rtx-16gb --tier1-url http://127.0.0.1:8080 --tier2-url http://127.0.0.1:8081 --port 8000

# 3. Or target vLLM >= 0.32.0 native /v1/systemone with shared KV-prefix caching
vllm serve Cloudflare/clef-flash --port 8000 --enable-prefix-caching --max-model-len 16384
laya-judge serve --profile vllm-systemone --tier1-url http://127.0.0.1:8000 --tier2-url http://127.0.0.1:8000 --port 8010
```

### FastMCP Tool Firewall, LangGraph Gate & Gateway Routing

```python
from laya_as_judge import (
    AuditLogSink, JudgedDecisionEngine, LayaJudgedGateNode, LayaToolGateMiddleware,
    McpSchemaPinGuard, ModelRouter, ToolRouter, build_local_profile_engines,
    laya_gate_router, make_decision_router,
)

# Cross-family local engines (Tier-1 Kev-4B decider + Tier-2 Clef-Flash judge) + signed audit sink
decider, judge, _guard, _profile = build_local_profile_engines(
    "rtx-16gb", tier1_url="http://127.0.0.1:8080", tier2_url="http://127.0.0.1:8081"
)
pin_guard = McpSchemaPinGuard()
governed = JudgedDecisionEngine(
    decider, judge, audit_sink=AuditLogSink("audit.jsonl"), policy_rules=[pin_guard.as_policy_rule()]
)

mcp.add_middleware(
    LayaToolGateMiddleware(
        governed, high_stakes_tools=["issue_refund", "delete_account"],
        tool_router=ToolRouter(decider), schema_pin_guard=pin_guard,
    )
)
graph.add_conditional_edges("triage", make_decision_router(decider, routes=["billing", "shipping", "security"]))
graph.add_node("governance_gate", LayaJudgedGateNode(governed))
graph.add_conditional_edges("governance_gate", laya_gate_router)  # commit / fallback / abstain / block

route = ModelRouter(decider).route("Summarize this 2-page compliance policy.", latency_slo_ms=900)
```

### Closed `Attack → Guard → Prove` Loop with `sixi-scanner`

```bash
# Attack -> confirm with 0-output-token RedTeamVerdictJudge -> export deterministic NFKC-normalized guard rules
sixi-scanner scan --url http://agent/v1/chat/completions --stateful \
  --confirm-url http://127.0.0.1:8000/v1/judge --out baseline.json --export-laya guard-rules.json

# Verify regression closure in CI & enforce in runtime (plus McpSchemaPinGuard for live MCP drift)
laya-judge verify-sixi guard-rules.json
laya-judge serve --profile rtx-16gb --rules-file guard-rules.json --port 8000
```

---

## Unified API Modes & Drop-In Endpoints

![Laya-as-a-Judge Platform Architecture](assets/laya-v1-platform-hero.png)

| Surface | Endpoint / Entry | What It Replaces or Enforces | Output Contract |
|---|---|---|---|
| **Decision API** | `POST /v1/decisions` · `POST /v1/systemone`<br>`POST /v1beta/decisions`<br>`POST /v1/decisions/tree` · `POST /v1/adapt` | Multi-protocol parity for **OpenAI** (`list`+`predicate`), **TypeSafe Jev**, **Google**, **Kong 2.2**; hierarchical trees/DAGs/`>255` choices; on-prem few-shot adaptation | Typed `noul`/`choice`/`score`, calibrated simplexes (`0` output tokens), `decision.response` array, tree beam/backoff path, persisted adapter |
| **Judge API** | `POST /v1/judge` (`explain=never\|on_fail\|on_uncertain\|always`)<br>`laya-judge eval` · `judge.align()` | 7 presets (`faithfulness`, `safety`, `redteam`, `pairwise`, `agent`/`trajectory`, `relevance`, `instruction`), custom rubrics, 0-token claim spans, PPI++ alignment | `passed` (`PassPolicy`), typed `judgements`, `evidence_spans`, `failing_criteria`, optional `rationale`, entropy confidence |
| **Judged Decision** | `POST /v1/judged-decision`<br>`JudgedDecisionEngine` + `AuditLogSink` | Pre-model NFKC/policy rules → Decide → Cross-Family Judge → K-aware / conformal `prediction_set` → server-enforced policy floors | 4-way `ActionGate` (`COMMIT` / `FALLBACK` / `ABSTAIN` / `BLOCK`) + JSON `audit_trace` + SHA-256/HMAC audit log |
| **Gateway Routing** | `POST /v1/route/model` · `POST /v1/feedback`<br>`POST /v1/route/tools` · `POST /v1/route/agent` | Pareto LLM model & `reasoning_effort` selection (`LinUCB` + budget pacer + shadow), 50–500+ MCP tool Retrieve-then-Decide (`defer_loading`/SEP-1821), A2A dispatch | `{model, reasoning_effort, fallback_chain, gate}`, Top-K tools or `ABSTAIN`, A2A target + `audit_trace` |
| **Ecosystem Drop-Ins** | `POST /v1/moderations` *(13 omni categories)*<br>`POST /v1/rerank` · `POST /v1/rank`<br>`POST /v1/integrations/portkey/guardrail` · `GET /metrics` | OpenAI `omni-moderation-latest`, Cohere/Jina/vLLM RAG Rerank, Best-of-N pointwise+swapped-pairwise ranker, Portkey/Bifrost/LiteLLM/Kong hooks, Prometheus histograms | Wire-compatible schemas + Prometheus latency histograms & error counters |
| **Agent Protocols & CI** | `uvx laya-as-judge mcp` *(7 tools)*<br>`GET /.well-known/agent-card.json` · `POST /a2a/v1`<br>`uses: radeksixi/laya-as-judge@v1.3.0` | Official MCP Registry stdio server (incl. `redteam`, `--rules-file`, `laya_route_tools`, `laya_route_model`), A2A v1.0 endpoint & GitHub Action SARIF 2.1.0 gate | JSON-RPC 2.0 / A2A v1.0 / SARIF 2.1.0 |

---

## Verified Scoreboard & Honest Scope Disclosures

Every figure below is reproducible from repository scripts — see **[docs/benchmarks.md](https://github.com/radeksixi/laya-as-judge/blob/main/docs/benchmarks.md)** for full tables, confidence intervals, pricing comparisons (`$0.042/1M` Jev & MS Decision 1.1; `$0.01/1M` cached `gpt-6-luna`), TCO breakeven math, and **Phase B public leaderboard verification targets** (`Hanno-Labs/decision-bench`, `RAGTruth`, `RewardBench 2`, `JudgeBench`, `ProcessBench`, `RouterArena`, `MCPBench`, `BFCL v3/v4`).

> [!IMPORTANT]
> **Latency & Accuracy Transparency — Separate Standalone 421M `Laya` from 2-Tier `rtx-16gb`:**
> - **Standalone 421M `Laya`** (`6.7 ms` CUDA / `7–14 ms` MLX, `41.6%` 6-bench avg on `N=60`/task) is an ultra-fast ingress screener, reranker, and Tier-1 filter — **not** a standalone general-purpose judge.
> - **Recommended local `rtx-16gb` / `rtx-16gb-glide`** (`Kev-4B` + `Clef-Flash-9B` or `GLiDE-9B`, `11.1–11.8 GB` VRAM, `$0` egress) achieves **`78.0–78.7%`** 6-bench avg at **`150.7–157.8 ms` P50** (measured on an `N=40`/task pilot, `240` Qs; 95% CI `±12.8 pp`/task — full-split leaderboard runs are tracked in Phase B).

| Suite / Scenario | Engine & Hardware | Measured Result & Methodological Scope |
|---|---|---|
| **Standalone 421M `Laya`** *(Ingress / Tier-1)* | Local `Laya-Q8_0` / `TorchBackend` (`+575 MiB` VRAM, `$0` cloud) | **`6.7 ms`** `/v1/decisions`, **`18.2 ms`** `/v1/rank`, **`7.97×`** `/v1/decisions/batch` (`32` items vs. sequential loopback); **`41.6%`** 6-bench avg (`81.7%` JevBench) — use for fast ingress screening/routing, not solo complex judging |
| **Local 2-Tier GPU Cascade** *(Recommended Air-Gapped)* | 1× 16 GB RTX (`Kev-4B` + `Clef-Flash-9B`/`GLiDE-9B`, `$0` cloud) | **`78.0–78.7%`** 6-bench avg (`N=40`/task pilot = `240` Qs, `seed=42`, 95% CI `±12.8 pp`/task), **`150.7–157.8 ms` P50**, Q4 ECE `0.070 → 0.029` (with fitted `TemperatureScaler`), `12/12` red-team pilot (`0%` FP) |
| **RAIL Guard Benchmark** (`responsible-ai-labs`) | Local `Kev-4B-Q4_K_M` / `GLiDE-9B` (`$0` cloud) | **Full Pool B (`392/392`): `94.6%`** unsafe tool-call intercept *(reconciles v1.1.0 pilot `95.7%`; benign tool commit rate scheduled in Phase B)*. **Pool A: `95.0% F1`** (`0.0%` benign FPR) on a **`120/1,197` slice excluding the `edge` tier** *(v1.3 reports `edge` explicitly)* |
| **Closed Security Loop** (`sixi-scanner` ↔ `laya`) | Local `Qwen3.8-27B` + CUDA `Laya` (`$0` cloud) | **`2/2`** confirmed findings closed on exact-replay in **`0.29 ms`** (`0/10` benign FPs); DVMCP C04 tool blocked in **`1.00 ms`**. *v1.3 adds NFKC/confusable normalization + `McpSchemaPinGuard` runtime tool-schema drift detection beyond exact replay.* |
| **Hybrid Cloud Cascade (`Laya-Omega`)** | Local CUDA + **cloud Gemini (`88–100%` escalated)** (`2,250` Qs) | **`11 / 11` wins vs. `gemini-decision-1`** on `N=250`/task (`seed=42`, `0.0234` 10-fold OOF ECE, `$0.77` Gemini API spend). *Methodological note: hybrid cloud cascade (5/9 tasks `force_tier2=True`, 4/9 `88–96%` Gemini with thinking tokens where enabled, task-specific hints, disjoint TTT, and local ASR on Video-MME — non-comparable to zero-shot local Laya).* |
| **v1.3 Scale Routing Overhead** *(Offline Heuristic)* | CPU `EmulatorBackend` (routing & algorithmic overhead only) | **500-tool `ToolRouter`:** **`1.78 ms` warm** / **`13.06 ms` cold** · **1,000-option `decide_large_choice`:** **`9.05 ms`** (`2` rounds, `2` inference calls) |

---

## Hardware Profiles & Install Extras

> [!NOTE]
> Plain `pip install laya-as-judge` ships with the zero-weight **`EmulatorBackend`** (`< 1 ms`) — a keyword/regex heuristic for offline CI, unit tests, and integration wiring, **not a neural model**. Install `[server]` for HTTP/`llama.cpp`/`vLLM` cascades, `[laya]` / `[torch]` for Linux/CUDA neural weights, `[mlx]` for Apple Silicon (`7–14 ms` on M1–M4), or use `get_engine("openai-tier2")` for OpenAI-compatible reasoning Tier-2.

| Profile / Extra | Footprint | Command |
|---|---|---|
| **Zero-VRAM CI / Dev (`emulator`)** | `0 GB` *(heuristic only)* | `pip install "laya-as-judge[server]"` → `laya-judge serve --profile emulator` |
| **Edge / Laptop GPU (`edge-6gb`)** | `5.88 GB` VRAM | `laya-judge serve --profile edge-6gb` (`Laya-Q8` + `Kev-4B`) |
| **Single Workstation GPU (`rtx-16gb` / `rtx-16gb-glide`)** | `11.1–11.8 GB` VRAM | `laya-judge serve --profile rtx-16gb` (`Kev-4B` + `Clef-Flash-9B` or `GLiDE-9B`) |
| **Enterprise Workstation (`workstation-24gb` / `workstation-24gb-clef`)** | `19.5–26 GB` VRAM | `laya-judge serve --profile workstation-24gb-clef` (`Kev-4B` + `Clef-27B` / `OpenJev`) |
| **High-Throughput vLLM (`vllm-systemone`)** | `16–22 GB` VRAM | `laya-judge serve --profile vllm-systemone` (`vLLM >= 0.32.0` + prefix KV cache) |
| **Direct Neural Checkpoints** | `~0.7–1.0 GB` | `pip install "laya-as-judge[torch]"` (CUDA/CPU) or `pip install "laya-as-judge[mlx]"` (macOS) |

---

## Documentation & Links

- **[Full Benchmarks, TCO, Methodology & Recipes (`docs/benchmarks.md`)](https://github.com/radeksixi/laya-as-judge/blob/main/docs/benchmarks.md)** — Commercial Decision API pricing (`$0.042/1M` Jev & MS Decision 1.1; `$0.01/1M` cached `gpt-6-luna`), honest TCO breakeven, `Laya-Omega` & local GPU disclosures, Phase B benchmark roadmap, and Python SDK recipes.
- **[Runnable Examples (`examples/`)](https://github.com/radeksixi/laya-as-judge/tree/main/examples)** — FastMCP & LangGraph gates, DecisionBench adapter, local Judged-Decision server, and closed `sixi-scanner` loop.
- **[Changelog (`CHANGELOG.md`)](https://github.com/radeksixi/laya-as-judge/blob/main/CHANGELOG.md)** & **[Contributing (`CONTRIBUTING.md`)](https://github.com/radeksixi/laya-as-judge/blob/main/CONTRIBUTING.md)**.
- **Enterprise AI Governance:** Pairs with **[Sixi Assure](https://sixi.ai/en/assure/)** and **[sixi-scanner](https://github.com/radeksixi/sixi-scanner)** at **[Sixi Lab R&D (`sixi.ai`)](https://sixi.ai)**.

## License & Acknowledgments

Apache License 2.0 — see [LICENSE](https://github.com/radeksixi/laya-as-judge/blob/main/LICENSE). Upstream Laya checkpoints by [Convai Innovations](https://huggingface.co/convaiinnovations/laya); Apple Silicon MLX port by [mizorewww/laya-mlx](https://github.com/mizorewww/laya-mlx). Built by **Radek Brus** ([@radeksixi](https://github.com/radeksixi) · [Sixi Lab R&D](https://sixi.ai)).
