"""Domain Understanding & Personalization Agents (ItemUnderstandingAgent + UserProfileAgent)."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "ItemUnderstandingAgent": (".item_agent", "ItemUnderstandingAgent"),
    "UserProfileAgent": (".profile_agent", "UserProfileAgent"),
    "CandidateAudienceSegment": (".schemas", "CandidateAudienceSegment"),
    "ItemUnderstandingResult": (".schemas", "ItemUnderstandingResult"),
    "PersonalizationBrief": (".schemas", "PersonalizationBrief"),
    "PersonalizationMode": (".schemas", "PersonalizationMode"),
    "PriceSensitivity": (".schemas", "PriceSensitivity"),
    "UserBehaviorContext": (".schemas", "UserBehaviorContext"),
    "UserProfileResult": (".schemas", "UserProfileResult"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
