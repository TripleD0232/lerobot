"""Shared helpers for scripts/checks/. Paid checks call `paid_guard()` first and `report_cost()` last."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from lekiwi_control.cap.llm import OpenRouterLlm, build_llm  # noqa: E402
from lekiwi_control.core.config import load_config  # noqa: E402


def config():
    return load_config(ROOT / "configs" / "default.yaml")   # + configs/local.yaml (model, key file)


def paid_guard(args, what: str) -> None:
    if not args.yes:
        sys.exit(f"PAID: {what}. Re-run with --yes to spend the money.")


def openrouter(cfg, max_tokens: int | None = None, temperature: float | None = None) -> OpenRouterLlm:
    """The OpenRouter client from cap.llm (the key is read, never printed)."""
    c = cfg.cap.llm
    if c.provider != "openrouter":
        c = c.model_copy(update={"provider": "openrouter"})
    if max_tokens is not None or temperature is not None:
        c = c.model_copy(update={k: v for k, v in (("max_tokens", max_tokens), ("temperature", temperature)) if v is not None})
    llm = build_llm(c, ROOT)
    assert isinstance(llm, OpenRouterLlm)
    return llm


def report_cost(llm: OpenRouterLlm) -> None:
    toks = [(u.get("prompt_tokens"), u.get("completion_tokens"),
             (u.get("completion_tokens_details") or {}).get("reasoning_tokens")) for u in llm.usage]
    print(f"\n[{llm.model}] {len(llm.usage)} call(s), tokens (in, out, of which reasoning): {toks}, "
          f"cost US$ {llm.total_cost:.5f}")


def frame(name: str, camera: str = "front", frames: Path | None = None) -> tuple[bytes, dict]:
    """A saved sim frame (capture_sim_frames.py) as JPEG bytes + its ground truth."""
    d = frames or ROOT / "outputs" / "frames"
    if not (d / "index.json").exists():
        sys.exit(f"no frames in {d}: run scripts/checks/capture_sim_frames.py first (free)")
    return (d / f"{name}_{camera}.jpg").read_bytes(), json.loads((d / f"{name}.json").read_text())
