"""Strict lazy-loading wrapper for CTMDeploymentPredictor.

CRITICAL DEPLOYMENT RULE:
Never import torch, sentence_transformers, or ctm_predictor at module top level.
All heavy ML imports happen strictly inside @st.cache_resource and inference helpers.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import streamlit as st

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_DEPLOY_DIR = str((BASE_DIR / "ctm_final_deployment").resolve())

_MODEL_LOADED: bool = False


def is_model_loaded() -> bool:
    """Return True if the cached CombinedTM + MPNet predictor has been initialized."""
    return _MODEL_LOADED


@st.cache_resource(show_spinner=False)
def get_ctm_predictor(deploy_dir: str = DEFAULT_DEPLOY_DIR) -> Any:
    """Lazily load and cache CTMDeploymentPredictor on CPU."""
    global _MODEL_LOADED

    deploy_path = str(Path(deploy_dir).resolve())
    if deploy_path not in sys.path:
        sys.path.insert(0, deploy_path)

    from ctm_predictor import CTMDeploymentPredictor

    predictor = CTMDeploymentPredictor(deploy_path, device="cpu")
    _MODEL_LOADED = True
    return predictor


def run_ctm_prediction(
    text: str,
    already_cleaned: bool,
    n_samples: int = 20,
    seed: int = 42,
    deploy_dir: str = DEFAULT_DEPLOY_DIR,
) -> dict[str, Any]:
    """Load the cached predictor (if needed) and run CPU inference under torch.inference_mode."""
    predictor = get_ctm_predictor(deploy_dir=deploy_dir)

    import torch

    with torch.inference_mode():
        return predictor.predict_text(
            text=text,
            already_cleaned=already_cleaned,
            n_samples=n_samples,
            seed=seed,
        )
