"""Strict lazy-loading wrapper for CTMDeploymentPredictor.

CRITICAL DEPLOYMENT RULE:
Never import torch, sentence_transformers, or ctm_predictor at module top level.
All heavy ML imports happen strictly inside @st.cache_resource and inference helpers.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DEPLOY_DIR = str((BASE_DIR / "ctm_final_deployment").resolve())


@st.cache_resource(show_spinner=False)
def _get_loader_state() -> dict[str, bool]:
    """Process-wide state whose lifetime matches @st.cache_resource (survives hot-reloads & clears with cache)."""
    return {"loaded": False}


def is_model_loaded() -> bool:
    """Return True if the cached CombinedTM + MPNet predictor has been initialized."""
    return bool(_get_loader_state().get("loaded", False))


@st.cache_resource(show_spinner=False)
def get_ctm_predictor(deploy_dir: str = DEFAULT_DEPLOY_DIR) -> Any:
    """Lazily load and cache CTMDeploymentPredictor on CPU."""
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "1")

    deploy_path = str(Path(deploy_dir).resolve())
    if deploy_path not in sys.path:
        sys.path.insert(0, deploy_path)

    from ctm_predictor import CTMDeploymentPredictor

    predictor = CTMDeploymentPredictor(deploy_path, device="cpu")
    _get_loader_state()["loaded"] = True
    return predictor


def run_ctm_prediction(
    text: str,
    already_cleaned: bool,
    n_samples: int | None = None,
    seed: int | None = None,
    deploy_dir: str = DEFAULT_DEPLOY_DIR,
) -> dict[str, Any]:
    """Load the cached predictor (if needed) and run CPU inference under torch.inference_mode.

    When `n_samples` or `seed` is omitted (`None`), the predictor uses `default_n_samples`
    and `locked_seed` from `ctm_final_deployment/deployment_config.json`.
    """
    predictor = get_ctm_predictor(deploy_dir=deploy_dir)
    _get_loader_state()["loaded"] = True

    import torch

    with torch.inference_mode():
        return predictor.predict_text(
            text=text,
            already_cleaned=already_cleaned,
            n_samples=n_samples,
            seed=seed,
        )
