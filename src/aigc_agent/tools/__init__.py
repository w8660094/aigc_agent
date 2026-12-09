"""Unified Tool Registry, Multi-Model Router, Vector Renderer & Multimodal Media Gateway."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "ComfyUIWorkflowExecutor": (".media_gateway", "ComfyUIWorkflowExecutor"),
    "OpenLuxClient": (".media_gateway", "OpenLuxClient"),
    "SmallModelExecutor": (".media_gateway", "SmallModelExecutor"),
    "encode_image_data_uri": (".media_gateway", "encode_image_data_uri"),
    "CostAccumulator": (".model_router", "CostAccumulator"),
    "ModelCapabilityEntry": (".model_router", "ModelCapabilityEntry"),
    "ModelCatalogRouter": (".model_router", "ModelCatalogRouter"),
    "ModelRouteDecision": (".model_router", "ModelRouteDecision"),
    "QualityTier": (".model_router", "QualityTier"),
    "ToolDefinition": (".registry", "ToolDefinition"),
    "UnifiedToolRegistry": (".registry", "UnifiedToolRegistry"),
    "resolve_template_refs": (".registry", "resolve_template_refs"),
    "render_korean_vector_overlay": (".vector_layout", "render_korean_vector_overlay"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
