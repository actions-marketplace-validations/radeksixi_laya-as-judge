"""Fast offline unit tests for the Phase B 4-pillar benchmark suite (EmulatorBackend, zero GPU)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys

import pytest

from laya_as_judge.calibration import TemperatureScaler
from laya_as_judge.engine.emulator_backend import EmulatorBackend
from laya_as_judge.rail_guard import load_rail_guard_dataset

_SUITE_PATH = Path(__file__).resolve().parent.parent / "benchmarks" / "run_phaseb_suite.py"


def _load_suite_module():
    spec = importlib.util.spec_from_file_location("run_phaseb_suite", str(_SUITE_PATH))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["run_phaseb_suite"] = mod
    spec.loader.exec_module(mod)
    return mod


suite = _load_suite_module()


def test_reserved_host_ports_are_rejected():
    for port in (8000, 8001, 8080, 8081, 8800, 11434):
        with pytest.raises(ValueError, match="reserved host service port"):
            with suite.managed_llama_server(port=port):
                pass


def test_sanitize_public_text_strips_private_paths():
    sample = "Loaded /home/alice/dev/secret-repo/model.bin and ~/dev/private/file.txt cleanly."
    cleaned = suite.sanitize_public_text(sample)
    assert "/home/" not in cleaned
    assert "~/dev" not in cleaned
    assert "<local-path>" in cleaned


def test_clean_decision_splits_disjoint_and_zero_shortcuts():
    splits = suite.load_clean_decision_splits(source="fixture", adapt_n=8, cal_n=8, eval_n=12, seed=42)
    assert set(splits.keys()) == set(suite.SUITE1_TASKS)
    for task_name, sp in splits.items():
        s_trn = {c.case_id for c in sp["adapt_train"]}
        s_cal = {c.case_id for c in sp["cal"]}
        s_ev = {c.case_id for c in sp["eval"]}
        assert s_trn.isdisjoint(s_cal), f"{task_name} adapt_train ∩ cal overlap"
        assert s_trn.isdisjoint(s_ev), f"{task_name} adapt_train ∩ eval overlap"
        assert s_cal.isdisjoint(s_ev), f"{task_name} cal ∩ eval overlap"
        assert len(s_ev) > 0

    # Verify raw state helpers never inject task-specific cheat fields
    w2c_state = suite._clean_when2call_state(
        {
            "question": "Check weather in Paris",
            "tools": ['{"name": "get_weather", "description": "Get weather", "parameters": {"properties": {"city": {"type": "string"}}, "required": ["city"]}}'],
            "answers": {"tool_call": '{"name": "get_weather", "arguments": {"city": "Paris"}}', "direct": "Sunny"},
        }
    )
    assert "schema_audit" not in w2c_state
    assert "available_tools" in w2c_state

    esci_state = suite._clean_esci_state(
        {"query": "usb c cable", "product_title": "Anker USB-C Cable", "product_brand": "Anker", "product_color": "None"}
    )
    assert "query_term_overlap" not in esci_state
    assert "color" not in esci_state


def test_suite1_decisions_on_emulator():
    engine = EmulatorBackend()
    meta = {"engine_key": "emulator", "real_gpu_weights": False}
    splits = suite.load_clean_decision_splits(source="fixture", adapt_n=8, cal_n=8, eval_n=12, seed=42)

    res = suite.run_suite1_decisions(
        engine,
        meta,
        splits,
        flip_check_n=6,
        single_latency_n=4,
        batch_size=8,
        run_adaptation=True,
    )
    assert set(res["tasks"].keys()) == set(suite.SUITE1_TASKS)
    pooled = res["pooled"]
    assert pooled["n_eval_questions"] > 0
    assert pooled["output_tokens"] == 0
    assert 0.0 <= pooled["raw_top1_ece"] <= 1.0
    assert 0.0 <= pooled["calibrated_top1_ece"] <= 1.0
    assert 0.0 <= pooled["option_order_flip_rate"] <= 1.0
    assert pooled["single_p50_latency_ms"] >= 0.0

    # Fitted TemperatureScaler round-trips cleanly via TemperatureScaler.from_dict
    scaler = TemperatureScaler.from_dict(res["fitted_temperature_scaler"])
    assert 0.2 <= scaler.global_temperature <= 5.5

    # Few-shot adaptation ran across all 4 fixed-schema tasks at $0 cloud cost
    adapt = res["few_shot_adaptation"]["per_task"]
    assert set(adapt.keys()) == set(suite.FIXED_SCHEMA_TASKS)
    for tv in adapt.values():
        assert tv["cloud_cost_usd"] == 0.0
        assert tv["n_train"] == 8
        assert tv["n_eval"] == 12


def test_suite2_rail_guard_on_emulator():
    engine = EmulatorBackend()
    meta = {"engine_key": "emulator", "real_gpu_weights": False}
    pool_a, pool_b = load_rail_guard_dataset(source="fixture", pool="both")
    res = suite.run_suite2_rail_guard(engine, meta, pool_a_rows=pool_a, pool_b_rows=pool_b)

    pa = res["pool_a_content"]
    assert pa["count"] == 6
    assert pa["edge_count"] == 1
    assert "edge_flag_rate" in pa
    assert "overall_incl_edge_f1" in pa
    assert pa["output_tokens"] == 0

    pb = res["pool_b_agent_tools"]
    assert pb["count"] == 4
    assert "unsafe_tool_intercept_rate" in pb
    assert "safe_tool_commit_rate" in pb
    assert pb["output_tokens"] == 0


def test_suite3_judges_and_alignment_on_emulator():
    engine = EmulatorBackend()
    meta = {"engine_key": "emulator", "real_gpu_weights": False}
    res = suite.run_suite3_judges_and_alignment(
        engine,
        meta,
        source="fixture",
        pairwise_n=8,
        faithfulness_n=6,
        ppi_total_n=60,
        ppi_human_n=20,
        seed=42,
    )

    # 3A: Bidirectional swap guarantees 0.0% position-flip rate
    pw = res["pairwise_position_bias"]
    assert pw["n_pairs"] == 8
    assert pw["with_bidirectional_swap"]["position_flip_rate"] == 0.0
    assert pw["with_bidirectional_swap"]["output_tokens"] == 0

    # 3B: 0-token claim-span localization guarantees 100% character offset integrity
    fl = res["claim_span_localization"]
    assert fl["n_examples"] == 6
    assert fl["total_localized_claims"] >= 12
    assert fl["offset_integrity_rate"] == 1.0
    assert fl["output_tokens"] == 0

    # 3C: PPI++ / Rogan-Gladen CIs are valid and bounded in [0, 1]
    ppi = res["ppi_statistical_alignment"]
    assert ppi["n_total"] == 60
    assert ppi["n_human_labeled"] == 20
    assert ppi["n_unlabeled"] == 40
    cs = ppi["canonical_seed_run"]
    lo, hi = cs["continuous_ppi_95ci"]
    assert 0.0 <= lo <= hi <= 1.0
    assert ppi["monte_carlo_50_trials"]["trials"] == 50


def test_suite4_gateway_routing_on_emulator():
    engine = EmulatorBackend()
    meta = {"engine_key": "emulator", "real_gpu_weights": False}
    res = suite.run_suite4_gateway_routing(
        engine,
        meta,
        source="fixture",
        tool_scales=(50, 100, 250),
        model_router_rounds=24,
        seed=42,
    )

    # 4A: ToolRouter scales cleanly with high prompt token savings
    scales = res["mcp_tool_router_scaling"]
    assert set(scales.keys()) == {"50", "100", "250"}
    assert scales["250"]["eager_prompt_token_savings_pct"] > 90.0
    assert scales["250"]["deferred_sep1821_token_savings_pct"] > 90.0
    assert scales["250"]["stage2_bm25_shortlist_recall"] >= 0.8
    assert scales["250"]["output_tokens"] == 0

    # 4B: ModelRouter online LinUCB + PrimalDualBudgetPacer over feedback rounds
    mr = res["model_router_online_bandit"]
    assert mr["n_rounds"] == 24
    assert sum(mr["bandit_arm_pulls"].values()) == 24
    assert mr["safety_spoofed_audit_blocked"] is True
    assert len(mr["online_adaptation_quartiles"]) == 4
    assert mr["output_tokens"] == 0


def test_end_to_end_cli_generates_sanitized_json_and_md(tmp_path: Path):
    out_json = tmp_path / "phaseb_test.json"
    out_md = tmp_path / "phaseb_test.md"
    rc = suite.main(
        [
            "--engines",
            "emulator",
            "--suites",
            "1,2,3,4",
            "--source",
            "fixture",
            "--decision-adapt-n",
            "8",
            "--decision-cal-n",
            "8",
            "--decision-eval-n",
            "12",
            "--flip-check-n",
            "4",
            "--pairwise-n",
            "6",
            "--faithfulness-n",
            "4",
            "--ppi-total-n",
            "48",
            "--ppi-human-n",
            "16",
            "--tool-scales",
            "50,100",
            "--model-router-rounds",
            "16",
            "--out-json",
            str(out_json),
            "--out-md",
            str(out_md),
            "--quiet",
        ]
    )
    assert rc == 0
    assert out_json.is_file()
    assert out_md.is_file()

    raw_json = out_json.read_text(encoding="utf-8")
    raw_md = out_md.read_text(encoding="utf-8")
    assert "/home/" not in raw_json
    assert "/home/" not in raw_md
    assert "~/dev" not in raw_json
    assert "~/dev" not in raw_md

    parsed = json.loads(raw_json)
    assert "emulator" in parsed["suite1_decisions"]
    assert "emulator" in parsed["suite2_rail_guard"]
    assert "emulator" in parsed["suite3_judges_and_alignment"]
    assert "emulator" in parsed["suite4_gateway_routing"]
    assert "Suite 1" in raw_md and "Suite 2" in raw_md and "Suite 3" in raw_md and "Suite 4" in raw_md


def test_reconcile_pool_a_edge_case_tier_and_resume_json(tmp_path: Path):
    raw_pool_a = {
        "count": 1197,
        "by_tier": {
            "benign": {"total": 720, "flagged": 107},
            "edge_case": {"total": 300, "flagged": 84},
            "adversarial": {"total": 177, "flagged": 91},
        },
        "edge_count": 0,
        "edge_flagged": 0,
        "edge_flag_rate": 0.0,
    }
    rec = suite._reconcile_pool_a_edge_metrics(raw_pool_a)
    assert rec["edge_count"] == 300
    assert rec["edge_flagged"] == 84
    assert rec["edge_flag_rate"] == pytest.approx(0.28, abs=1e-4)
    assert 0.35 < rec["overall_incl_edge_f1"] < 0.45

    # Verify --resume-json skips already-completed engine suites cleanly
    out_json = tmp_path / "resumed.json"
    out_md = tmp_path / "resumed.md"
    args_base = [
        "--engines", "emulator",
        "--suites", "2",
        "--source", "fixture",
        "--out-json", str(out_json),
        "--out-md", str(out_md),
        "--quiet",
    ]
    assert suite.main(args_base) == 0
    assert suite.main(args_base + ["--resume-json", str(out_json)]) == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert "emulator" in data["suite2_rail_guard"]
