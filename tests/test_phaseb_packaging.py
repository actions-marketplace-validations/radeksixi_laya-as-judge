"""Phase B Track 1 tests: Dockerfile, docker-compose, Helm chart, built-in calibrators, and GPU nightly CI."""

from __future__ import annotations

import json
from pathlib import Path
import re
import shutil
import subprocess
from typing import Any, Dict, List

import numpy as np
import pytest

from laya_as_judge.calibration import TemperatureScaler, rescale_probabilities
from laya_as_judge.calibrators import (
    get_builtin_calibrator_metadata,
    get_builtin_calibrator_path,
    list_builtin_calibrators,
    load_builtin_calibrator,
)
from laya_as_judge.engine.http_systemone_backend import SystemOneHTTPBackend
from laya_as_judge.types import ChoiceResult, DecisionType, NoulResult, ScoreResult

try:
    import yaml  # type: ignore[import-untyped]
except ImportError:  # pragma: no cover - optional fallback
    yaml = None  # type: ignore[assignment]

REPO_ROOT = Path(__file__).resolve().parent.parent
DOCKERFILE_PATH = REPO_ROOT / "Dockerfile"
COMPOSE_PATH = REPO_ROOT / "docker-compose.yml"
HELM_DIR = REPO_ROOT / "deploy" / "helm" / "laya-as-judge"
GPU_WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "gpu-nightly.yml"
CALIBRATORS_DIR = REPO_ROOT / "laya_as_judge" / "calibrators"

EXPECTED_CALIBRATORS = [
    "edge-6gb",
    "laya-421m",
    "rtx-16gb",
    "rtx-16gb-glide",
    "vega-u",
    "vllm-systemone",
    "workstation-24gb-clef",
]

VALID_DOCKERFILE_INSTRUCTIONS = {
    "FROM",
    "ARG",
    "ENV",
    "RUN",
    "COPY",
    "ADD",
    "WORKDIR",
    "USER",
    "EXPOSE",
    "HEALTHCHECK",
    "CMD",
    "ENTRYPOINT",
    "LABEL",
    "VOLUME",
    "STOPSIGNAL",
    "SHELL",
    "ONBUILD",
}


def _load_yaml(path: Path) -> Dict[str, Any]:
    if yaml is None:  # pragma: no cover
        pytest.skip("PyYAML is not installed")
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict), f"Expected top-level YAML mapping in {path}"
    return data


def _extract_dockerfile_instructions(text: str) -> List[str]:
    """Parse logical Dockerfile instructions (joining backslash line continuations)."""
    logical_lines: List[str] = []
    buf = ""
    for raw_line in text.splitlines():
        stripped = raw_line.strip()
        if not buf and (not stripped or stripped.startswith("#")):
            continue
        if stripped.endswith("\\"):
            buf += stripped[:-1] + " "
        else:
            buf += stripped
            logical_lines.append(buf.strip())
            buf = ""
    if buf.strip():
        logical_lines.append(buf.strip())
    return logical_lines


def _validate_go_template_balance(path: Path) -> None:
    """Verify balanced {{ }} delimiters and matched block open/end directives in Helm templates."""
    text = path.read_text(encoding="utf-8")
    assert text.count("{{") == text.count("}}"), f"Unbalanced Go template braces in {path}"

    # Strip template comments {{/* ... */}} before checking block nesting
    no_comments = re.sub(r"\{\{-?\s*/\*.*?\*/\s*-?\}\}", "", text, flags=re.DOTALL)
    tokens = re.findall(r"\{\{-?\s*(.*?)\s*-?\}\}", no_comments, flags=re.DOTALL)

    depth = 0
    for tok in tokens:
        head = tok.split()[0] if tok.split() else ""
        if head in {"if", "with", "range", "define", "block"}:
            depth += 1
        elif head == "end":
            depth -= 1
            assert depth >= 0, f"Unexpected 'end' in Helm template {path}"
        elif head == "else":
            assert depth >= 1, f"'else' outside conditional block in {path}"

    assert depth == 0, f"Unclosed Go template block (depth={depth}) in {path}"


# ---------------------------------------------------------------------------
# 1. Dockerfile Validation
# ---------------------------------------------------------------------------


def test_dockerfile_multistage_directives_and_security():
    assert DOCKERFILE_PATH.is_file(), "Dockerfile must exist at repository root"
    text = DOCKERFILE_PATH.read_text(encoding="utf-8")
    instructions = _extract_dockerfile_instructions(text)
    assert len(instructions) >= 10

    for line in instructions:
        kw = line.split()[0].upper()
        assert kw in VALID_DOCKERFILE_INSTRUCTIONS, f"Unexpected Dockerfile instruction: {kw!r}"

    from_lines = [line for line in instructions if line.upper().startswith("FROM ")]
    assert len(from_lines) >= 2, "Dockerfile must be multi-stage (>= 2 FROM stages)"
    assert all("python:3.12-slim" in line for line in from_lines)

    assert any(re.match(r"^ARG\s+EXTRAS=server\b", line) for line in instructions)
    assert any(".[${EXTRAS}]" in line for line in instructions)

    # Non-root runtime user
    assert any(re.match(r"^USER\s+laya\b", line) for line in instructions)

    # Sensible ENV defaults
    env_block = "\n".join(line for line in instructions if line.upper().startswith("ENV "))
    assert "LAYA_PROFILE=emulator" in env_block
    assert "LAYA_HOST=0.0.0.0" in env_block
    assert "LAYA_PORT=8000" in env_block

    # Ports 8000 (HTTP) and 50051 (optional gRPC sidecar)
    expose_lines = " ".join(line for line in instructions if line.upper().startswith("EXPOSE "))
    assert "8000" in expose_lines
    assert "50051" in expose_lines

    # Clean HEALTHCHECK hitting /health using LAYA_PORT
    health_lines = [line for line in instructions if line.upper().startswith("HEALTHCHECK ")]
    assert len(health_lines) == 1
    assert "/health" in health_lines[0]
    assert "LAYA_PORT" in health_lines[0]

    # Launches `laya-judge serve`
    cmd_lines = [line for line in instructions if line.upper().startswith(("CMD ", "ENTRYPOINT "))]
    assert any("laya-judge serve" in line for line in cmd_lines)


# ---------------------------------------------------------------------------
# 2. docker-compose.yml Validation
# ---------------------------------------------------------------------------


def test_docker_compose_profiles_and_services():
    assert COMPOSE_PATH.is_file(), "docker-compose.yml must exist at repository root"
    doc = _load_yaml(COMPOSE_PATH)

    services = doc.get("services")
    assert isinstance(services, dict) and services

    # Gather profiles across all services
    profile_to_services: Dict[str, List[str]] = {}
    for svc_name, svc_cfg in services.items():
        for prof in svc_cfg.get("profiles", []):
            profile_to_services.setdefault(prof, []).append(svc_name)

    for required_profile in ("emulator", "rtx-16gb", "vllm", "observability"):
        assert required_profile in profile_to_services, f"Missing compose profile: {required_profile}"

    # 1. emulator profile
    emu_svcs = profile_to_services["emulator"]
    assert len(emu_svcs) >= 1
    emu_cfg = services[emu_svcs[0]]
    emu_cmd = " ".join(str(x) for x in emu_cfg.get("command", []))
    assert "laya-judge" in emu_cmd and "--profile emulator" in emu_cmd
    assert any("8000" in str(p) for p in emu_cfg.get("ports", []))
    assert "healthcheck" in emu_cfg

    # 2. rtx-16gb profile
    assert {"llama-tier1", "llama-tier2", "laya-server"}.issubset(set(profile_to_services["rtx-16gb"]))
    t1_cmd = " ".join(str(x) for x in services["llama-tier1"]["command"])
    t2_cmd = " ".join(str(x) for x in services["llama-tier2"]["command"])
    srv_cmd = " ".join(str(x) for x in services["laya-server"]["command"])
    assert "Kev-4B-GGUF:Q4_K_M" in t1_cmd
    assert "Clef-Flash-GGUF:Q4_K_M" in t2_cmd
    assert "--profile rtx-16gb" in srv_cmd
    assert "--tier1-url" in srv_cmd and "--tier2-url" in srv_cmd

    for gpu_svc in ("llama-tier1", "llama-tier2"):
        devices = services[gpu_svc]["deploy"]["resources"]["reservations"]["devices"]
        assert any(d.get("driver") == "nvidia" and "gpu" in d.get("capabilities", []) for d in devices)
        assert "healthcheck" in services[gpu_svc]
        assert any("laya-model-cache" in str(v) for v in services[gpu_svc].get("volumes", []))

    assert "laya-model-cache" in (doc.get("volumes") or {})
    assert "healthcheck" in services["laya-server"]

    # 3. vllm profile
    vllm_svcs = set(profile_to_services["vllm"])
    assert "vllm-systemone" in vllm_svcs
    vllm_cfg = services["vllm-systemone"]
    assert "0.32.0" in str(vllm_cfg.get("image", ""))
    assert "--enable-prefix-caching" in " ".join(str(x) for x in vllm_cfg.get("command", []))
    vllm_devices = vllm_cfg["deploy"]["resources"]["reservations"]["devices"]
    assert any(d.get("driver") == "nvidia" and "gpu" in d.get("capabilities", []) for d in vllm_devices)

    laya_vllm_candidates = [s for s in vllm_svcs if s != "vllm-systemone"]
    assert len(laya_vllm_candidates) >= 1
    laya_vllm_cmd = " ".join(str(x) for x in services[laya_vllm_candidates[0]]["command"])
    assert "--profile vllm-systemone" in laya_vllm_cmd
    assert "--tier1-url" in laya_vllm_cmd and "--tier2-url" in laya_vllm_cmd

    # 4. observability profile (Prometheus scraping /metrics)
    obs_svcs = profile_to_services["observability"]
    assert "prometheus" in obs_svcs
    prom_cfg_raw = (doc.get("configs") or {}).get("prometheus_config", {}).get("content", "")
    assert prom_cfg_raw, "Expected embedded Prometheus scrape config"
    if yaml is not None:
        prom_doc = yaml.safe_load(prom_cfg_raw)
        scrape_cfgs = prom_doc.get("scrape_configs") or []
        assert any(sc.get("metrics_path") == "/metrics" for sc in scrape_cfgs)


@pytest.mark.parametrize(
    "profiles",
    [
        ["emulator"],
        ["rtx-16gb"],
        ["vllm"],
        ["observability"],
        ["rtx-16gb", "observability"],
    ],
)
def test_docker_compose_cli_config_validation(profiles: List[str]):
    docker_bin = shutil.which("docker")
    if not docker_bin:
        pytest.skip("docker CLI not installed")

    ver = subprocess.run([docker_bin, "compose", "version"], capture_output=True, text=True)
    if ver.returncode != 0:
        pytest.skip("docker compose plugin unavailable")

    cmd = [docker_bin, "compose", "-f", str(COMPOSE_PATH)]
    for prof in profiles:
        cmd.extend(["--profile", prof])
    cmd.extend(["config", "-q"])

    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True)
    assert proc.returncode == 0, f"`{' '.join(cmd)}` failed:\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 3. Helm Chart Validation
# ---------------------------------------------------------------------------


def test_helm_chart_metadata_and_values():
    chart_yaml = HELM_DIR / "Chart.yaml"
    values_yaml = HELM_DIR / "values.yaml"
    assert chart_yaml.is_file()
    assert values_yaml.is_file()

    chart = _load_yaml(chart_yaml)
    assert chart["apiVersion"] == "v2"
    assert chart["name"] == "laya-as-judge"
    assert chart["version"] == "1.3.0"
    assert chart["appVersion"] == "1.3.0"

    values = _load_yaml(values_yaml)
    assert values["replicaCount"] >= 1
    assert values["laya"]["profile"] == "emulator"
    assert values["laya"]["port"] == 8000
    assert values["laya"]["grpcPort"] == 50051
    assert "requests" in values["resources"] and "limits" in values["resources"]
    assert "resourceName" in values["gpu"] and values["gpu"]["resourceName"] == "nvidia.com/gpu"
    assert "secretRef" in values["apiKeys"]
    assert "enabled" in values["auditLog"] and "hmacSecretRef" in values["auditLog"]
    assert "enabled" in values["rulesConfigMap"] and "mountPath" in values["rulesConfigMap"]
    assert values["enforcePolicyFloors"]["enabled"] is True
    assert "enabled" in values["serviceMonitor"] and values["serviceMonitor"]["path"] == "/metrics"
    assert "enabled" in values["hpa"] and values["hpa"]["maxReplicas"] >= values["hpa"]["minReplicas"]


def test_helm_templates_exist_balanced_and_wired():
    templates_dir = HELM_DIR / "templates"
    required_templates = [
        "_helpers.tpl",
        "configmap.yaml",
        "deployment.yaml",
        "service.yaml",
        "hpa.yaml",
        "servicemonitor.yaml",
    ]
    for filename in required_templates:
        p = templates_dir / filename
        assert p.is_file(), f"Missing Helm template: {p}"
        _validate_go_template_balance(p)

    deploy_txt = (templates_dir / "deployment.yaml").read_text(encoding="utf-8")
    assert "kind: Deployment" in deploy_txt
    assert "--enforce-policy-floors" in deploy_txt
    assert "--rules-file" in deploy_txt
    assert "--audit-log" in deploy_txt
    assert "LAYA_API_KEYS" in deploy_txt
    assert "LAYA_AUDIT_HMAC_KEY" in deploy_txt
    assert "nvidia.com/gpu" in deploy_txt
    assert "livenessProbe" in deploy_txt and "readinessProbe" in deploy_txt

    svc_txt = (templates_dir / "service.yaml").read_text(encoding="utf-8")
    assert "kind: Service" in svc_txt
    assert "/metrics" in svc_txt

    cm_txt = (templates_dir / "configmap.yaml").read_text(encoding="utf-8")
    assert "kind: ConfigMap" in cm_txt
    assert "LAYA_PROFILE" in cm_txt

    hpa_txt = (templates_dir / "hpa.yaml").read_text(encoding="utf-8")
    assert "kind: HorizontalPodAutoscaler" in hpa_txt
    assert "autoscaling/v2" in hpa_txt

    sm_txt = (templates_dir / "servicemonitor.yaml").read_text(encoding="utf-8")
    assert "kind: ServiceMonitor" in sm_txt
    assert "monitoring.coreos.com/v1" in sm_txt
    assert "/metrics" in sm_txt

    # Verify every `include "laya-as-judge.*"` helper referenced in templates is defined in _helpers.tpl
    helpers_txt = (templates_dir / "_helpers.tpl").read_text(encoding="utf-8")
    defined_helpers = set(re.findall(r'define\s+"(laya-as-judge\.[^"]+)"', helpers_txt))
    assert defined_helpers, "Expected helper definitions in _helpers.tpl"
    values_keys = set(_load_yaml(HELM_DIR / "values.yaml").keys())

    for tpl_path in sorted(templates_dir.iterdir()):
        if not tpl_path.is_file():
            continue
        tpl_txt = tpl_path.read_text(encoding="utf-8")
        for ref_helper in re.findall(r'include\s+"(laya-as-judge\.[^"]+)"', tpl_txt):
            assert ref_helper in defined_helpers, f"Undefined helper {ref_helper!r} referenced in {tpl_path.name}"
        for ref_val in re.findall(r"\.Values\.([A-Za-z0-9_]+)", tpl_txt):
            assert ref_val in values_keys, f"Unknown top-level value .Values.{ref_val} referenced in {tpl_path.name}"

    helm_bin = shutil.which("helm")
    if helm_bin:
        proc = subprocess.run([helm_bin, "lint", str(HELM_DIR)], capture_output=True, text=True)
        assert proc.returncode == 0, f"helm lint failed:\n{proc.stdout}\n{proc.stderr}"


# ---------------------------------------------------------------------------
# 4. Built-In Pre-Fitted Calibrators Validation
# ---------------------------------------------------------------------------


def test_builtin_calibrator_discovery_and_path_validation():
    listed = list_builtin_calibrators()
    assert listed == sorted(EXPECTED_CALIBRATORS)

    # Case-insensitive and optional .json suffix normalization
    p1 = get_builtin_calibrator_path("rtx-16gb")
    p2 = get_builtin_calibrator_path("RTX-16GB.json")
    assert p1 == p2 and p1.is_file()

    # Unknown names & path traversal attempts rejected cleanly
    for bad in ("", "   ", "nonexistent-profile", "../pyproject.toml", "/etc/passwd", "rtx-16gb/../../x"):
        with pytest.raises(ValueError):
            get_builtin_calibrator_path(bad)
        with pytest.raises(ValueError):
            load_builtin_calibrator(bad)


@pytest.mark.parametrize("calibrator_name", EXPECTED_CALIBRATORS)
def test_builtin_calibrator_json_schema_and_valid_simplexes(calibrator_name: str):
    path = get_builtin_calibrator_path(calibrator_name)
    raw = json.loads(path.read_text(encoding="utf-8"))
    meta = get_builtin_calibrator_metadata(calibrator_name)
    assert meta == raw

    # Required TemperatureScaler fields matching TemperatureScaler.to_dict()
    assert raw["version"] == 1
    assert raw["type"] == "TemperatureScaler"
    assert 0.25 <= float(raw["global_temperature"]) <= 5.0
    assert isinstance(raw["bucket_temperatures"], dict) and len(raw["bucket_temperatures"]) >= 2
    for bkey, btemp in raw["bucket_temperatures"].items():
        assert isinstance(bkey, str) and ":" in bkey
        assert 0.25 <= float(btemp) <= 5.0
    assert int(raw["min_bucket_samples"]) >= 1
    assert float(raw["l2_prior_strength"]) >= 0.0

    # Required provenance metadata
    assert isinstance(raw.get("provenance"), str) and raw["provenance"].strip()
    assert isinstance(raw.get("source_dataset"), str) and raw["source_dataset"].strip()
    assert isinstance(raw.get("calibrated_ece"), (int, float))
    assert 0.0 <= float(raw["calibrated_ece"]) <= 1.0

    # Identical load via load_builtin_calibrator() and TemperatureScaler.load()
    scaler = load_builtin_calibrator(calibrator_name)
    direct = TemperatureScaler.load(path)
    assert isinstance(scaler, TemperatureScaler)
    assert scaler.global_temperature == pytest.approx(direct.global_temperature)
    assert scaler.bucket_temperatures == direct.bucket_temperatures
    assert scaler.min_bucket_samples == direct.min_bucket_samples
    assert scaler.l2_prior_strength == pytest.approx(direct.l2_prior_strength)

    # Produce valid calibrated probability simplexes across noul / choice / score cardinalities
    test_cases = [
        (DecisionType.NOUL, np.array([0.08, 0.92])),
        (DecisionType.CHOICE, np.array([0.85, 0.15])),
        (DecisionType.CHOICE, np.array([0.05, 0.78, 0.12, 0.05])),
        (DecisionType.CHOICE, np.array([0.02, 0.03, 0.65, 0.10, 0.08, 0.05, 0.04, 0.03])),
        (DecisionType.SCORE, np.array([0.04, 0.11, 0.72, 0.13])),
    ]
    for dtype, raw_p in test_cases:
        temp = scaler.temperature_for(dtype, len(raw_p))
        assert 0.25 <= temp <= 5.0
        cal_p = (
            scaler.calibrate_probs(raw_p)  # type: ignore[attr-defined]
            if hasattr(scaler, "calibrate_probs")
            else rescale_probabilities(raw_p, temp)
        )
        assert cal_p.shape == raw_p.shape
        assert np.all(np.isfinite(cal_p))
        assert np.all(cal_p >= 0.0) and np.all(cal_p <= 1.0)
        assert float(np.sum(cal_p)) == pytest.approx(1.0, abs=1e-6)
        assert int(np.argmax(cal_p)) == int(np.argmax(raw_p))

    # End-to-end JudgementResult calibration (Choice, Score, Noul)
    choice_res = scaler.calibrate_judgement(
        ChoiceResult(
            name="route",
            decision_type=DecisionType.CHOICE,
            confidence=0.80,
            top1_probability=0.82,
            choice="b",
            probabilities={"a": 0.08, "b": 0.82, "c": 0.10},
        )
    )
    assert isinstance(choice_res, ChoiceResult)
    assert choice_res.choice == "b"
    assert sum(choice_res.probabilities.values()) == pytest.approx(1.0, abs=1e-3)

    score_res = scaler.calibrate_judgement(
        ScoreResult(
            name="severity",
            decision_type=DecisionType.SCORE,
            confidence=0.75,
            top1_probability=0.80,
            score=2.0,
            legend=["0", "1", "2", "3"],
            level_probabilities={"0": 0.05, "1": 0.10, "2": 0.80, "3": 0.05},
        )
    )
    assert isinstance(score_res, ScoreResult)
    assert 0.0 <= score_res.score <= 3.0
    assert sum(score_res.level_probabilities.values()) == pytest.approx(1.0, abs=1e-3)

    noul_res = scaler.calibrate_judgement(
        NoulResult(
            name="is_faithful",
            decision_type=DecisionType.NOUL,
            confidence=0.70,
            top1_probability=0.90,
            holds=True,
            prob_true=0.90,
            threshold=0.5,
        )
    )
    assert isinstance(noul_res, NoulResult)
    t_noul = scaler.temperature_for(DecisionType.NOUL, 2)
    if t_noul > 1.0 + 1e-6:
        assert 0.5 < noul_res.prob_true < 0.90  # T > 1.0 softens overconfident probabilities
    elif t_noul < 1.0 - 1e-6:
        assert 0.90 < noul_res.prob_true < 1.0  # T < 1.0 sharpens underconfident probabilities
    else:
        assert noul_res.prob_true == pytest.approx(0.90, abs=1e-3)

    # End-to-end compatibility with SystemOneHTTPBackend._apply_calibrator
    backend = SystemOneHTTPBackend(base_url="http://127.0.0.1:8081", calibrator=scaler)
    sim = backend._apply_calibrator(np.array([0.05, 0.85, 0.10]), {"type": "choice"})
    assert float(np.sum(sim)) == pytest.approx(1.0, abs=1e-6)
    assert int(np.argmax(sim)) == 1


# ---------------------------------------------------------------------------
# 5. Nightly GPU CI Workflow Validation
# ---------------------------------------------------------------------------


def test_gpu_nightly_workflow_structure():
    assert GPU_WORKFLOW_PATH.is_file(), ".github/workflows/gpu-nightly.yml must exist"
    doc = _load_yaml(GPU_WORKFLOW_PATH)

    # PyYAML 1.1 parses bare `on:` as boolean True
    triggers = doc.get("on") if "on" in doc else doc.get(True)
    assert isinstance(triggers, dict)
    assert "schedule" in triggers and len(triggers["schedule"]) >= 1
    cron_expr = triggers["schedule"][0]["cron"]
    assert len(cron_expr.split()) == 5, f"Expected 5-field cron expression, got {cron_expr!r}"

    assert "workflow_dispatch" in triggers
    dispatch_inputs = (triggers["workflow_dispatch"] or {}).get("inputs") or {}
    assert "runner_labels" in dispatch_inputs

    jobs = doc.get("jobs") or {}
    assert len(jobs) >= 1
    job = next(iter(jobs.values()))
    runs_on = str(job.get("runs-on", ""))
    assert "self-hosted" in runs_on and "linux" in runs_on and "gpu" in runs_on

    all_step_scripts = "\n".join(str(step.get("run", "")) for step in job.get("steps", []))
    assert "TorchBackend" in all_step_scripts or 'backend="torch"' in all_step_scripts
    assert "llama-server" in all_step_scripts
    assert "fastmcp" in all_step_scripts
    assert "langgraph" in all_step_scripts
    assert "benchmarks/run_phaseb_suite.py" in all_step_scripts


# ---------------------------------------------------------------------------
# 6. Public-Surface Hygiene (Zero Machine-Local Paths)
# ---------------------------------------------------------------------------


def test_phaseb_packaging_files_contain_no_private_paths_or_leaks():
    local_path_patterns = (
        re.compile(r"(?:/home/|/Users/|~/dev/)[A-Za-z0-9._-]+"),
        re.compile(r"[A-Za-z]:\\{1,2}Users\\{1,2}[A-Za-z0-9._-]+"),
    )
    owned_files: List[Path] = [
        DOCKERFILE_PATH,
        COMPOSE_PATH,
        GPU_WORKFLOW_PATH,
        Path(__file__),
        *sorted(HELM_DIR.rglob("*")),
        *sorted(CALIBRATORS_DIR.rglob("*")),
    ]
    checked = 0
    for path in owned_files:
        if not path.is_file() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        checked += 1
        content = path.read_text(encoding="utf-8")
        for pattern in local_path_patterns:
            match = pattern.search(content)
            assert match is None, f"Machine-local path {match.group(0)!r} found in {path}"

    assert checked >= 15, f"Expected at least 15 packaging files checked, got {checked}"
