"""Enterprise Knowledge Base Subsystem (Data Catalog + Domain/Compliance Guides + Progressive Retrieval)."""

from __future__ import annotations

import importlib
from typing import Any

_EXPORTS = {
    "ColumnTrustLevel": (".schemas", "ColumnTrustLevel"),
    "DataColumnSpec": (".schemas", "DataColumnSpec"),
    "DataLayer": (".schemas", "DataLayer"),
    "DataTableSpec": (".schemas", "DataTableSpec"),
    "KBSearchHit": (".schemas", "KBSearchHit"),
    "KnowledgeDoc": (".schemas", "KnowledgeDoc"),
    "KnowledgeNamespace": (".schemas", "KnowledgeNamespace"),
    "KnowledgeBaseRegistry": (".store", "KnowledgeBaseRegistry"),
    "render_table_markdown": (".store", "render_table_markdown"),
}

__all__ = sorted(_EXPORTS.keys())


def __getattr__(name: str) -> Any:
    if name in _EXPORTS:
        mod_name, attr = _EXPORTS[name]
        mod = importlib.import_module(mod_name, __name__)
        return getattr(mod, attr)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
