"""Harness Genome, DGM Pareto Archive, Golden Visual Probes, Model Upgrade Adapter & RSI Proposer."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "BenchmarkDataset": (".dataset", "BenchmarkDataset"),
    "load_dataset": (".dataset", "load_dataset"),
    "Variant": (".benchmark", "Variant"),
    "compare_variants": (".benchmark", "compare_variants"),
    "GOLDEN_VISUAL_PROBES": (".eval_suite", "GOLDEN_VISUAL_PROBES"),
    "VisualProbeSpec": (".eval_suite", "VisualProbeSpec"),
    "run_l0_deterministic_gate": (".eval_suite", "run_l0_deterministic_gate"),
    "ControlKnobs": (".genome", "ControlKnobs"),
    "CrutchModule": (".genome", "CrutchModule"),
    "HarnessArchive": (".genome", "HarnessArchive"),
    "HarnessGenome": (".genome", "HarnessGenome"),
    "ModelCapabilityFingerprint": (".genome", "ModelCapabilityFingerprint"),
    "ModelUpgradeAdapter": (".model_upgrade_adapter", "ModelUpgradeAdapter"),
    "MetaHarnessRSIProposer": (".rsi_proposer", "MetaHarnessRSIProposer"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
