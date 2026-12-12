"""Factory and autodetection for Laya decision backends."""

from __future__ import annotations

import inspect
import logging
import platform
from typing import Any, Dict, Optional

from .base import BaseDecisionEngine
from .emulator_backend import EmulatorBackend

logger = logging.getLogger("laya_as_judge")

_EMULATOR_NOTICE_SHOWN = False
_UNSET = object()


def get_engine(
    backend: str = "auto",
    model_id: Optional[str] = None,
    **kwargs: Any,
) -> BaseDecisionEngine:
    """Create or autodetect the best available Laya decision engine.

    Args:
        backend: One of 'auto', 'mlx', 'torch', 'vega', 'systemone', 'hf-decision',
            'local-omega', 'gemini', 'openai-tier2', 'omega', or 'emulator'.
        model_id: Model checkpoint identifier or local directory path.
        **kwargs: Additional parameters passed to backend constructor.

    Returns:
        An instance of BaseDecisionEngine.
    """
    backend = backend.lower().strip()

    if backend == "mlx":
        from .mlx_backend import MLXBackend

        mid = model_id or "aac6fef/laya-mlx"
        return MLXBackend(model_id=mid, **kwargs)

    if backend in ("vega", "vegaml", "vega-u"):
        from .vega_backend import VegaBackend

        mid = model_id or "0.8b"
        return VegaBackend(model_id=mid, **kwargs)

    if backend in ("systemone", "http", "decisions"):
        from .http_systemone_backend import SystemOneHTTPBackend

        mid = model_id or "local-decision-model"
        return SystemOneHTTPBackend(model_id=mid, **kwargs)

    if backend in ("hf-decision", "hf_decision", "transformers-decision", "transformers"):
        from .transformers_decision_backend import TransformersDecisionBackend

        mid = model_id or "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"
        return TransformersDecisionBackend(model_id=mid, **kwargs)

    if backend in ("local-omega", "local_omega"):
        from ..profiles import build_local_profile_engines

        profile_name = kwargs.pop("profile", "edge-6gb")
        decider, _, _, _ = build_local_profile_engines(
            profile_name=profile_name,
            tier1_model=model_id,
            **kwargs,
        )
        return decider

    if backend == "gemini":
        from ..tier2_gemini import GeminiDecisionEngine

        mid = model_id or "gemini-3.5-flash-lite"
        return GeminiDecisionEngine(model_id=mid, **kwargs)

    if backend in ("openai-tier2", "openai_tier2", "openai-compat", "openai_compat"):
        from ..tier2_openai import OpenAICompatibleTier2Engine

        mid = model_id or "gpt-4o-mini"
        return OpenAICompatibleTier2Engine(model_id=mid, **kwargs)

    if backend == "omega":
        from ..omega import OmegaDecisionEngine
        from ..tier2_gemini import GeminiDecisionEngine

        device = kwargs.pop("device", None)
        torch_dtype = kwargs.pop("torch_dtype", None)
        laya_model_id = kwargs.pop("laya_model_id", "convaiinnovations/laya")
        vega_model_id = kwargs.pop("vega_model_id", "0.8b")
        max_budget_usd = float(kwargs.pop("max_budget_usd", 1.80))
        tier2_backend = kwargs.pop("tier2_backend", None)
        local_laya_arg = kwargs.pop("local_laya", _UNSET)
        local_vega_arg = kwargs.pop("local_vega", _UNSET)
        tier2_engine_arg = kwargs.pop("tier2_engine", None)

        if local_laya_arg is _UNSET:
            local_laya: Optional[BaseDecisionEngine] = None
            try:
                from .torch_backend import TorchBackend

                laya_kw: Dict[str, Any] = {"device": device}
                if torch_dtype is not None:
                    laya_kw["torch_dtype"] = torch_dtype
                local_laya = TorchBackend(model_id=laya_model_id, **laya_kw)
            except Exception as e:
                logger.debug("Omega local Laya unavailable: %s", e)
        else:
            local_laya = local_laya_arg

        if local_vega_arg is _UNSET:
            local_vega: Optional[BaseDecisionEngine] = None
            try:
                from .vega_backend import VegaBackend

                local_vega = VegaBackend(model_id=vega_model_id, device=device)
            except Exception as e:
                logger.debug("Omega local Vega unavailable: %s", e)
        else:
            local_vega = local_vega_arg

        if tier2_engine_arg is not None:
            t2: BaseDecisionEngine = tier2_engine_arg
        elif tier2_backend and str(tier2_backend).lower().strip() in (
            "openai",
            "openai-tier2",
            "openai_tier2",
            "openai-compat",
            "openai_compat",
        ):
            from ..tier2_openai import OpenAICompatibleTier2Engine

            t2_mid = model_id or "gpt-4o-mini"
            t2 = OpenAICompatibleTier2Engine(model_id=t2_mid, max_budget_usd=max_budget_usd)
        else:
            t2_mid = model_id or "gemini-3.5-flash-lite"
            t2 = GeminiDecisionEngine(model_id=t2_mid, max_budget_usd=max_budget_usd)

        valid_omega_params = set(inspect.signature(OmegaDecisionEngine.__init__).parameters.keys()) - {
            "self",
            "local_laya",
            "local_vega",
            "tier2_engine",
        }
        omega_kwargs: Dict[str, Any] = {"max_budget_usd": max_budget_usd}
        for k, v in kwargs.items():
            if k in valid_omega_params:
                omega_kwargs[k] = v
            else:
                logger.debug("Ignoring unsupported OmegaDecisionEngine kwarg '%s'", k)

        return OmegaDecisionEngine(
            local_laya=local_laya,
            local_vega=local_vega,
            tier2_engine=t2,
            **omega_kwargs,
        )

    if backend == "torch":
        from .torch_backend import TorchBackend

        mid = model_id or "convaiinnovations/laya"
        return TorchBackend(model_id=mid, **kwargs)

    if backend == "emulator":
        mid = model_id or "convaiinnovations/laya-emulator"
        return EmulatorBackend(model_id=mid, **kwargs)

    if backend == "auto":
        # 1. Check for Apple Silicon MLX
        if platform.system() == "Darwin" and platform.machine() == "arm64":
            try:
                from .mlx_backend import MLXBackend

                mid = model_id or "aac6fef/laya-mlx"
                logger.info("Auto-detected Apple Silicon: Initializing native MLX backend.")
                return MLXBackend(model_id=mid, **kwargs)
            except Exception as e:
                logger.debug("MLX backend not available on Darwin: %s", e)

        # 2. Check for upstream Laya runtime
        try:
            import laya  # noqa: F401
            from .torch_backend import TorchBackend

            mid = model_id or "convaiinnovations/laya"
            logger.info("Auto-detected Laya runtime: Initializing Torch/Laya backend.")
            return TorchBackend(model_id=mid, **kwargs)
        except Exception as e:
            logger.debug("Laya runtime not available: %s", e)

        # 3. Fallback to the heuristic EmulatorBackend (no model weights involved)
        global _EMULATOR_NOTICE_SHOWN
        if not _EMULATOR_NOTICE_SHOWN:
            _EMULATOR_NOTICE_SHOWN = True
            logger.warning(
                "laya-as-judge: no Laya model runtime found; using EmulatorBackend. "
                "The emulator is a calibrated keyword/heuristic backend, NOT the full Laya neural model: its "
                "verdicts and probabilities are illustrative only. Install "
                "'laya-as-judge[mlx]' on Apple Silicon or 'laya' for real model inference."
            )
        mid = model_id or "convaiinnovations/laya-emulator"
        return EmulatorBackend(model_id=mid, **kwargs)

    raise ValueError(
        f"Unknown backend '{backend}'; expected 'auto', 'mlx', 'torch', 'vega', "
        "'systemone', 'hf-decision', 'local-omega', 'gemini', 'openai-tier2', 'omega', or 'emulator'"
    )
