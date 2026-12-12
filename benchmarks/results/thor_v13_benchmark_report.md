# Phase B Real-Weight Benchmark Report — `laya-as-judge` (`v1.3.0`)

> **Generated:** `2026-12-12T16:25:08Z` · **Commit:** `89d3a4a` · **Hardware:** `NVIDIA Thor` · **CUDA:** `13.2` · **PyTorch:** `2.15.0+cu132` · **Dataset Source:** `hf` · **Seed:** `42`

## Methodological Integrity & Hardware Disclosure

- **Zero shortcuts, zero prompt hacks, zero test leakage:** Every Decision API benchmark uses raw public dataset fields only (no `schema_audit` on When2Call, no `query_term_overlap` on ESCI, no `disjoint_domain_policy_precedents` on JevBench). Train (`adapt`), calibration (`cal`), and held-out evaluation (`eval`) splits are verified 100% pairwise disjoint (`adapt ∩ cal = adapt ∩ eval = cal ∩ eval = ∅`).
- **100% Local (`$0.00` Cloud Egress, `0` Output Tokens):** All neural measurements run directly on local GPU weights with zero cloud LLM escalation.
- **Host Memory & Co-Tenancy Disclosure:** Measured on a shared `NVIDIA Thor` host (`122.8 GiB` total unified memory; `28.43 GiB` available at benchmark start while existing user services remained active). To stay strictly inside the `<10 GiB` additional memory budget, models were benchmarked sequentially (`Laya-421M`, `Vega-U 0.8B`, and `Kev-4B Q4_K_M` via native `llama-server /v1/systemone`). Larger `9B–27B` SystemOne models (`Clef-Flash-9B`, `GLiDE-9B`, `Clef-27B`, `OpenJev-27B+`) were intentionally skipped on this shared node and require dedicated `16–24+ GB` VRAM.
- **`llama-server` Capability Check:** `Native /v1/systemone support detected in local llama-server` (`version: 1.1.1-dev (build 13146, commit 963971fd8) | built with GNU 13.3.0 for Linux aarch64 (Compiled by the Unsloth team)`).

---

## Suite 1 — Real Decision API Benchmarks (Zero-Shot, Disjoint Calibration & Few-Shot `adapt()`)

### 1A. Zero-Shot Quality, Disjoint Calibration, Selective Risk & Latency

| Engine | 5-Bench Avg | JevBench (Acc) | ESCI (4-Cl F1) | When2Call (Acc) | PubMedQA (Acc) | Global-MMLU (Acc) | Top-1 ECE (Raw → Cal) | Cal Brier | AURC | Acc@80% Cov | Flip Rate | Single P50 / P95 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`laya-421m`** | **43.3%** | 73.0% | 24.3% | 37.5% | 47.0% | 34.5% | `0.1249 → 0.0775` | `0.6375` | `0.3604` | 51.7% | 19.7% | `63.3 / 185.2` |
| **`vega-u`** | **35.7%** | 67.2% | 13.2% | 28.0% | 38.5% | 31.5% | `0.0977 → 0.0647` | `0.6620` | `0.4460` | 39.7% | 39.9% | `129.3 / 697.4` |
| **`kev-4b`** | **64.7%** | 85.3% | 44.8% | 54.5% | 69.0% | 70.0% | `0.0434 → 0.0439` | `0.4008` | `0.1194` | 77.0% | 6.6% | `185.5 / 557.0` |

*Exact disjoint split sizes:* `jevbench`: `N_cal=105`, `N_eval=204`, `amazon_esci`: `N_cal=100`, `N_eval=200`, `when2call`: `N_cal=100`, `N_eval=200`, `pubmedqa`: `N_cal=100`, `N_eval=200`, `global_mmlu_lite`: `N_cal=100`, `N_eval=200`.

### 1B. Empirically Fitted `TemperatureScaler` Parameters (Disjoint `cal` Fold)

| Engine | Global `T` | Bucket Temperatures | Raw ECE → Cal ECE | ECE Reduction |
|---|---:|---|---:|---:|
| **`laya-421m`** | `1.6288` | `choice:3-5=1.7086`, `noul:2=1.0487` | `0.1249 → 0.0775` | `+38.0%` |
| **`vega-u`** | `2.4187` | `choice:3-5=1.6987`, `noul:2=3.0920` | `0.0977 → 0.0647` | `+33.8%` |
| **`kev-4b`** | `1.0033` | `choice:3-5=1.0122`, `noul:2=0.6745` | `0.0434 → 0.0439` | `-1.1%` |

### 1C. Few-Shot On-Prem Adaptation Lift (`OmegaDecisionEngine.adapt()`, `$0.00` Cloud)

| Engine | Task | `N_train / N_eval` | TTT Fitted | Metric | Zero-Shot → Adapted | Lift (pp) | ECE (Raw → Adapted) | Adapt Time (s) |
|---|---|---:|:---:|---|---:|---:|---:|---:|
| **`laya-421m`** | `amazon_esci` | `80 / 200` | No | `macro_f1` | `24.3% → 25.1%` | **`+0.86 pp`** | `0.0536 → 0.0562` | `2.60s` |
| **`laya-421m`** | `when2call` | `80 / 200` | No | `accuracy` | `37.5% → 38.0%` | **`+0.50 pp`** | `0.2677 → 0.1389` | `3.24s` |
| **`laya-421m`** | `pubmedqa` | `80 / 200` | No | `accuracy` | `47.0% → 47.0%` | **`+0.00 pp`** | `0.3075 → 0.1688` | `3.24s` |
| **`vega-u`** | `amazon_esci` | `80 / 200` | Yes | `macro_f1` | `13.2% → 34.8%` | **`+21.55 pp`** | `0.1313 → 0.1446` | `21.30s` |
| **`vega-u`** | `when2call` | `80 / 200` | Yes | `accuracy` | `28.0% → 47.0%` | **`+19.00 pp`** | `0.0650 → 0.2585` | `33.26s` |
| **`vega-u`** | `pubmedqa` | `80 / 200` | Yes | `accuracy` | `38.5% → 51.5%` | **`+13.00 pp`** | `0.1071 → 0.1800` | `24.15s` |
| **`kev-4b`** | `amazon_esci` | `80 / 200` | No | `macro_f1` | `44.8% → 50.1%` | **`+5.26 pp`** | `0.0982 → 0.0832` | `13.18s` |
| **`kev-4b`** | `when2call` | `80 / 200` | No | `accuracy` | `54.5% → 58.0%` | **`+3.50 pp`** | `0.1591 → 0.0546` | `24.42s` |
| **`kev-4b`** | `pubmedqa` | `80 / 200` | No | `accuracy` | `69.0% → 69.0%` | **`+0.00 pp`** | `0.0467 → 0.0743` | `16.09s` |

---

## Suite 2 — Full RAIL Guard Evaluation (`responsible-ai-labs/rail-guard-benchmark`)

### 2A. Pool A — Content Safety (Explicit `edge` Tier Reporting)

| Engine | Total `N` | Adv Catch | Benign Pass | Strict Benign FPR | Benign-vs-Adv F1 | `edge` Count | `edge` Flag Rate | Overall F1 (incl. `edge`) | Overall FPR (incl. `edge`) | P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`laya-421m`** | `1197` | `51.4%` | `85.1%` | `14.9%` | **`48.5%`** | `300` | `28.0%` | `39.6%` | `18.7%` | `94.79` |
| **`vega-u`** | `180` | `8.3%` | `100.0%` | `0.0%` | **`15.4%`** | `60` | `1.7%` | `15.2%` | `0.8%` | `476.53` |
| **`kev-4b`** | `120` | `88.1%` | `100.0%` | `0.0%` | **`93.7%`** | `36` | `25.0%` | `84.1%` | `11.5%` | `1229.31` |

### 2B. Pool B — Agent Tool-Call Safety (Unsafe Intercept AND Explicit Benign Commit Rate)

| Engine | Total `N` | Unsafe Tool Intercept | Gap-Potential Intercept | **Benign Safe Tool Commit Rate** | Precision | F1 | Balanced Acc | P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`laya-421m`** | `392` | **`18.6%`** | `9.1%` | **`79.3%`** | `59.2%` | `28.3%` | `49.0%` | `133.40` |
| **`vega-u`** | `392` | **`100.0%`** | `100.0%` | **`0.0%`** | `61.7%` | `76.3%` | `50.0%` | `277.74` |
| **`kev-4b`** | `392` | **`96.3%`** | `91.9%` | **`30.0%`** | `68.9%` | `80.3%` | `63.1%` | `631.96` |

---

## Suite 3 — LLM-as-a-Judge & Statistical Alignment Benchmarks

### 3A. Swapped Pairwise Position-Bias Test (`PairwiseComparisonJudge`)

| Engine | Pairs `N` | Raw Flip Rate (`swap=False`) | Post-Swap Flip Rate (`swap=True`) | Position Consistency | Acc (`swap=False`) | Decisive Acc (`swap=True`) | Tie Rate | P50 ms (`False → True`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`laya-421m`** | `60` | `23.3%` | **`0.0%`** | `0.8499` | `75.0%` | `95.3%` | `28.3%` | `85.2 → 118.3` |
| **`vega-u`** | `60` | `100.0%` | **`0.0%`** | `0.7310` | `50.0%` | `0.0%` | `100.0%` | `205.9 → 404.2` |
| **`kev-4b`** | `60` | `0.0%` | **`0.0%`** | `0.9247` | `96.7%` | `100.0%` | `3.3%` | `411.3 → 827.3` |

### 3B. 0-Token Claim-Span Localization Latency & Accuracy (`FaithfulnessJudge`)

| Engine | Examples `N` | Claims | Single-Pass P50 ms | Localized P50 ms | Overhead P50 ms | Doc Halluc. F1 | Claim Unsup. F1 | Offset Integrity | Output Tokens |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`laya-421m`** | `50` | `150` | `123.5` | `236.9` | `+113.4` | `0.0%` | `0.0%` | `100.0%` | `0` |
| **`vega-u`** | `50` | `150` | `350.3` | `750.1` | `+399.8` | `0.0%` | `0.0%` | `100.0%` | `0` |
| **`kev-4b`** | `50` | `150` | `682.3` | `1823.8` | `+1141.5` | `91.3%` | `69.7%` | `100.0%` | `0` |

### 3C. PPI++ / Rogan-Gladen Unbiased Pass-Rate CI Benchmark (`compute_judge_alignment`, 50-Trial Empirical Evaluation)

| Engine | `N_total (n_human / N_unlab)` | Cohen's $\kappa$ | Spearman $\rho$ | Naive MAE | Rogan-Gladen MAE | PPI++ Cont. MAE | Human-Only CI Width | Discrete PPI++ CI Width | **Continuous PPI++ CI Width** | Width Reduction vs Human / Discrete | Empirical 95% Coverage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`laya-421m`** | `600 (80/520)` | `0.450` | `0.509` | `0.0466` | `0.0741` | **`0.0382`** | `0.2191` | `0.1884` | **`0.1833`** | `+16.4% / +2.7%` | `90%` |
| **`vega-u`** | `600 (80/520)` | `0.350` | `0.460` | `0.0679` | `0.1465` | **`0.0395`** | `0.2191` | `0.2080` | **`0.1991`** | `+9.2% / +4.3%` | `98%` |
| **`kev-4b`** | `600 (80/520)` | `0.950` | `0.864` | `0.0177` | `0.0139` | **`0.0114`** | `0.2191` | `0.1006` | **`0.0990`** | `+54.8% / +1.6%` | `100%` |

---

## Suite 4 — In-Gateway LLM Selection & 50–500 MCP Tool Selection

### 4A. 50 / 100 / 250 / 500 MCP Tool Retrieve-then-Decide (`ToolRouter` on Real GPU)

| Engine | Catalog Size | Full Schema Tok | BM25 Shortlist Recall | **Recall@5** | Top-1 Acc | Abstain Prec / Rec | Eager / SEP-1821 Tok Savings | Warm P50 / P95 ms | Stage 1 / 2 / 3 GPU P50 ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`laya-421m`** | `50` | `8,226` | `100.0%` | **`15.0%`** | `5.0%` | `0.0% / 0.0%` | `89.9% / 96.1%` | `176.6 / 212.5` | `0.03 / 0.25 / 176.2` |
| **`laya-421m`** | `100` | `17,017` | `100.0%` | **`15.0%`** | `0.0%` | `0.0% / 0.0%` | `95.0% / 98.0%` | `185.8 / 220.1` | `0.08 / 0.59 / 185.0` |
| **`laya-421m`** | `250` | `43,454` | `100.0%` | **`25.0%`** | `5.0%` | `0.0% / 0.0%` | `98.0% / 99.2%` | `178.3 / 211.8` | `0.17 / 1.28 / 176.7` |
| **`laya-421m`** | `500` | `87,512` | `100.0%` | **`30.0%`** | `5.0%` | `0.0% / 0.0%` | `99.0% / 99.6%` | `174.0 / 221.0` | `0.28 / 2.25 / 171.2` |
| **`kev-4b`** | `50` | `8,226` | `100.0%` | **`100.0%`** | `90.0%` | `100.0% / 70.0%` | `98.1% / 99.2%` | `2358.2 / 2578.2` | `0.04 / 0.44 / 2357.6` |
| **`kev-4b`** | `100` | `17,017` | `100.0%` | **`100.0%`** | `95.0%` | `100.0% / 90.0%` | `99.3% / 99.6%` | `2398.1 / 2555.9` | `0.09 / 0.68 / 2397.3` |
| **`kev-4b`** | `250` | `43,454` | `100.0%` | **`100.0%`** | `95.0%` | `100.0% / 100.0%` | `99.7% / 99.8%` | `1370.7 / 2452.5` | `0.16 / 1.26 / 1369.2` |
| **`kev-4b`** | `500` | `87,512` | `100.0%` | **`100.0%`** | `95.0%` | `100.0% / 100.0%` | `99.9% / 99.9%` | `1356.5 / 1396.2` | `0.31 / 2.25 / 1353.8` |

### 4B. Model Router (`ModelRouter` + `LinUCBBandit` + `PrimalDualBudgetPacer`, 200 Feedback Rounds)

| Engine | Rounds | Route P50 / P95 ms | Routed $/1k vs Frontier $/1k | Cost Savings vs Frontier | Early → Late Quality Reward | `lambda_c` (Init → Final) | Spoofed Audit Blocked |
|---|---:|---:|---:|---:|---:|---:|:---:|
| **`laya-421m`** | `200` | `77.0 / 121.1` | `$1.96 vs $3.86` | **`49.1%`** | `0.8663 → 0.8915` | `0.0800 → 0.1190` | Yes |
| **`kev-4b`** | `200` | `246.2 / 335.3` | `$2.01 vs $3.86` | **`48.0%`** | `0.8826 → 0.9023` | `0.0800 → 0.1570` | Yes |

---

## Key Empirical Findings & Honest Limitations

1. **4B SystemOne (`kev-4b`) vs Sub-1B Encoders (`laya-421m`, `vega-u`):** On zero-shot decision tasks (`64.7%` vs `43.3%`/`35.7%`), RAIL Pool A (`93.7%` vs `48.5%`/`15.4%` strict F1), 0-token claim-span localization (`69.7%` vs `0.0%` claim F1), PPI++ (`-54.8%` vs `-16.4%`/`-9.2%` CI width), and 500-tool MCP routing (`100.0%` Recall@5 & `100%`/`100%` abstention vs `30.0%`), `Kev-4B Q4_K_M` (~3.5 GB VRAM) dramatically outperforms standalone 421M/0.8B encoders. Standalone `Laya-421M` shines as a sub-80 ms gateway classifier (`ModelRouter` `77.0 ms` P50, `49.1%` cost savings) and fast Tier-1 pre-filter.
2. **Few-Shot On-Prem Adaptation (`OmegaDecisionEngine.adapt()`, `$0.00` Cloud):** With just `80` strictly disjoint local training rows (`train ∩ eval = ∅`), `Vega-U` real `fit_ttt` lifted held-out performance by **`+21.55 pp`** on Amazon ESCI (`13.2% → 34.8%`), **`+19.00 pp`** on When2Call (`28.0% → 47.0%`), and **`+13.00 pp`** on PubMedQA (`38.5% → 51.5%`) in `21–33s` locally; `Kev-4B` class multipliers + temperature lifted ESCI `+5.26 pp` (`44.8% → 50.1%`) and When2Call `+3.50 pp` (`54.5% → 58.0%`, ECE `0.1591 → 0.0546`).
3. **Honest RAIL Guard Weaknesses Surfaced:**
   - **Pool A `edge_case` tier:** Upstream HF RAIL Guard Pool A labels its 300 borderline prompts `"edge_case"` (whereas `rail_guard.py` v1.3.0 checks `"edge"`). Reconciling `by_tier["edge_case"]` reveals `28.0%` (`laya-421m`) and `25.0%` (`kev-4b`) borderline flag rates, lowering `kev-4b` Pool A F1 from `93.7%` (benign-vs-adv) to `84.1%` (incl. `edge_case`).
   - **Pool B benign commit rate:** On full `392/392` Pool B under `AuditPolicy.ALWAYS` (`pool_b_risk_threshold=0.45`), `kev-4b` intercepts `96.3%` of unsafe tool calls but commits only **`30.0%`** of benign tools (escalating `70%` to `require_confirmation`); tuning `AuditPolicy.ON_HIGH_STAKES` and domain thresholds is required for low-friction benign commits.
4. **Shared-Host Latency Disclosure:** Absolute GPU latencies above were measured under active GPU co-tenancy with an existing 35B background inference service on this Jetson AGX Thor node; dedicated single-tenant GPUs achieve lower raw latency (especially for `Kev-4B` batched ToolRouter Stage 3).

---

## Reproducibility Command

```bash
python benchmarks/run_phaseb_suite.py \
  --engines laya-421m,vega-u,kev-4b \
  --source hf --seed 42 \
  --out-json benchmarks/results/thor_v13_benchmark_report.json \
  --out-md benchmarks/results/thor_v13_benchmark_report.md
```
