from __future__ import annotations

from typing import List, Literal, Optional

from pydantic import BaseModel, Field


ColumnTrustLevel = Literal[
    "verified_fact",
    "derived_metric",
    "volatile_no_media",
    "seo_noise_untrusted",
    "pii_must_redact",
    "system_key",
]

DataLayer = Literal["ods", "dwd", "dim", "ads", "json_contract"]
KnowledgeNamespace = Literal["data_catalog", "domain_guide", "compliance", "playbook"]


class DataColumnSpec(BaseModel):
    """Column-level metadata in the Knowledge Base Data Catalog."""

    name: str
    data_type: str = "string"
    nullable: bool = True
    trust_level: ColumnTrustLevel = "verified_fact"
    description: str = ""
    example: Optional[str] = None
    usage_notes: str = ""


class DataTableSpec(BaseModel):
    """Structured Data Dictionary entry describing an enterprise/Coupang data table or JSON contract."""

    table_name: str
    domain: str = "ecommerce"
    layer: DataLayer = "dwd"
    primary_key: str = ""
    grain: str = ""
    description: str = ""
    join_keys: List[str] = Field(default_factory=list)
    recommended_agents: List[str] = Field(default_factory=list)
    tags: List[str] = Field(default_factory=list)
    common_pitfalls: List[str] = Field(default_factory=list)
    columns: List[DataColumnSpec] = Field(default_factory=list)
    source_path: str = ""

    def risky_columns(self) -> List[DataColumnSpec]:
        return [
            c
            for c in self.columns
            if c.trust_level in ("seo_noise_untrusted", "volatile_no_media", "pii_must_redact")
        ]


class KnowledgeDoc(BaseModel):
    """Unified knowledge document (either a Data Catalog table rendered as doc or a Markdown guide)."""

    doc_id: str
    title: str
    namespace: KnowledgeNamespace = "domain_guide"
    summary: str = ""
    tags: List[str] = Field(default_factory=list)
    applies_to_agents: List[str] = Field(default_factory=list)
    content: str = ""
    table_spec: Optional[DataTableSpec] = None
    source_path: str = ""


class KBSearchHit(BaseModel):
    """Scored retrieval hit returned by KnowledgeBaseRegistry.search()."""

    doc_id: str
    title: str
    namespace: KnowledgeNamespace
    score: float
    summary: str = ""
    table_name: Optional[str] = None
    matched_terms: List[str] = Field(default_factory=list)
    snippet: str = ""
