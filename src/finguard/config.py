"""Centralized configuration, hardware detection (MPS/CUDA/CPU) and DeepSeek client factory."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = PROJECT_ROOT / "data"
POLICIES_DIR = DATA_DIR / "policies"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)


def get_compute_device() -> str:
    """Returns 'mps' on Apple Silicon, 'cuda' on NVIDIA GPUs, else 'cpu'."""
    try:
        import torch
        if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
            return "mps"
        if torch.cuda.is_available():
            return "cuda"
    except ImportError:
        pass
    return "cpu"


@dataclass(frozen=True)
class Settings:
    deepseek_api_key: str = os.getenv("DEEPSEEK_API_KEY", "")
    deepseek_base_url: str = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1")
    deepseek_model: str = os.getenv("DEEPSEEK_MODEL", "deepseek-chat")
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    daily_budget_cap_usd: float = float(os.getenv("DAILY_BUDGET_CAP_USD", "0.25"))
    semantic_cache_threshold: float = float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.92"))

    @property
    def has_valid_deepseek_key(self) -> bool:
        return bool(
            self.deepseek_api_key
            and not self.deepseek_api_key.startswith("sk-replace")
            and len(self.deepseek_api_key) > 12
        )


def get_settings() -> Settings:
    return Settings(
        deepseek_api_key=os.getenv("DEEPSEEK_API_KEY", ""),
        deepseek_base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com/v1"),
        deepseek_model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        mlflow_tracking_uri=os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000"),
        daily_budget_cap_usd=float(os.getenv("DAILY_BUDGET_CAP_USD", "0.25")),
        semantic_cache_threshold=float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.92")),
    )


def configure_mlflow(experiment_name: str, fallback_local_dir: Optional[Path] = None) -> str:
    """Connects to MLflow tracking server; gracefully falls back to local ./mlruns if server is offline."""
    import urllib.request
    import mlflow

    settings = get_settings()
    uri = settings.mlflow_tracking_uri
    if uri.startswith("http"):
        try:
            urllib.request.urlopen(uri, timeout=1.5)
        except Exception:
            local_store = (fallback_local_dir or (PROJECT_ROOT / "mlruns")).resolve()
            local_store.mkdir(parents=True, exist_ok=True)
            uri = f"file://{local_store}"
    mlflow.set_tracking_uri(uri)
    mlflow.set_experiment(experiment_name)
    return uri


def call_deepseek_or_fallback(
    prompt: str,
    system_prompt: str = "You are FinGuard AI, a strict financial compliance assistant.",
    temperature: float = 0.1,
    max_tokens: int = 256,
    fallback_response: Optional[str] = None,
) -> dict:
    """Invokes DeepSeek OpenAI-compatible API if configured; otherwise returns a deterministic local fallback."""
    settings = get_settings()
    if settings.has_valid_deepseek_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=settings.deepseek_api_key, base_url=settings.deepseek_base_url)
            resp = client.chat.completions.create(
                model=settings.deepseek_model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": prompt},
                ],
                temperature=temperature,
                max_tokens=max_tokens,
            )
            usage = getattr(resp, "usage", None)
            in_tok = getattr(usage, "prompt_tokens", 0) or 0
            out_tok = getattr(usage, "completion_tokens", 0) or 0
            cost_usd = (in_tok * 0.27 + out_tok * 1.10) / 1_000_000.0
            return {
                "content": resp.choices[0].message.content.strip(),
                "provider": "deepseek-api",
                "input_tokens": in_tok,
                "output_tokens": out_tok,
                "cost_usd": round(cost_usd, 6),
            }
        except Exception as exc:
            err_note = f" (API fallback triggered: {exc.__class__.__name__})"
    else:
        err_note = " (offline local fallback — add DEEPSEEK_API_KEY in .env for live API)"

    default_text = fallback_response or (
        "Per FinGuard compliance controls (FIN-402, PCI-3.5.1, SR-11-7): "
        "wires exceeding 50,000 USD or ML fraud risk >= 0.70 require Tier-2 Compliance Officer HITL sign-off, "
        "and all PANs/PII must be masked locally before inference."
    )
    return {
        "content": default_text + err_note,
        "provider": "local-fallback",
        "input_tokens": len(prompt.split()),
        "output_tokens": len(default_text.split()),
        "cost_usd": 0.0,
    }
