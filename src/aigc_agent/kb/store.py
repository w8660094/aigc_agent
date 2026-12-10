from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import yaml

from .schemas import DataTableSpec, KBSearchHit, KnowledgeDoc, KnowledgeNamespace


def _parse_md_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta = yaml.safe_load(parts[1]) or {}
    return meta, parts[2].strip()


def _tokenize_bilingual(text: str) -> Set[str]:
    """Extract normalized alphanumeric words + CJK/Hangul bigrams for fast bilingual ZH/KO/EN retrieval."""
    cleaned = re.sub(r"[^\w\u4e00-\u9fff\uac00-\ud7a3]+", " ", (text or "").lower()).strip()
    tokens: Set[str] = set()
    for w in cleaned.split():
        if len(w) >= 2:
            tokens.add(w)
            # Also split snake_case identifiers like coupang_product_pack
            if "_" in w:
                for part in w.split("_"):
                    if len(part) >= 2:
                        tokens.add(part)
    # Character bigrams for Chinese / Korean phrases without whitespace
    cjk_runs = re.findall(r"[\u4e00-\u9fff\uac00-\ud7a3]{2,}", cleaned)
    for run in cjk_runs:
        for i in range(len(run) - 1):
            tokens.add(run[i : i + 2])
    return tokens


def render_table_markdown(spec: DataTableSpec, compact: bool = False) -> str:
    """Render a DataTableSpec into concise, agent-readable Markdown with explicit column trust warnings."""
    lines = [
        f"### Data Table: `{spec.table_name}` ({spec.layer} | domain={spec.domain})",
        f"- **Description**: {spec.description}",
        f"- **Primary Key**: `{spec.primary_key}` | **Grain**: {spec.grain}",
    ]
    if spec.join_keys:
        lines.append(f"- **Join Keys**: {', '.join(f'`{k}`' for k in spec.join_keys)}")
    if spec.common_pitfalls:
        lines.append("- **CRITICAL DATA PITFALLS**:")
        for p in spec.common_pitfalls:
            lines.append(f"  - {p}")

    risky = spec.risky_columns()
    if risky:
        lines.append("- **Restricted / Caution Columns**:")
        for c in risky:
            lines.append(f"  - `{c.name}` [`{c.trust_level}`]: {c.description}")

    if not compact and spec.columns:
        lines.append("- **Columns**:")
        for c in spec.columns:
            ex = f" (e.g. `{c.example}`)" if c.example else ""
            lines.append(f"  - `{c.name}` ({c.data_type}, `{c.trust_level}`): {c.description}{ex}")
    return "\n".join(lines)


class KnowledgeBaseRegistry:
    """Two-Stage Progressive-Disclosure Enterprise Knowledge Base (Data Catalog + Domain Guides).

    Supports:
    - Structured YAML Data Catalog tables (`data_catalog/*.yaml`) describing tables, columns,
      trust levels (`verified_fact`, `seo_noise_untrusted`, `volatile_no_media`, `pii_must_redact`),
      join keys, and pitfalls.
    - Markdown Domain & Compliance Guides (`**/*.md` with YAML frontmatter).
    - Stage-1 lightweight index (`list_catalog_index`) + Stage-2 bilingual retrieval (`search`, `get_table_schema`)
      + Role-scoped proactive context injection (`build_role_context`).
    """

    def __init__(self, kb_root: Optional[str | Path] = None) -> None:
        self.kb_root = Path(kb_root).expanduser().resolve() if kb_root else None
        self._docs: Dict[str, KnowledgeDoc] = {}
        self._tables: Dict[str, DataTableSpec] = {}
        if self.kb_root is not None and self.kb_root.exists():
            self.reload()

    def reload(self) -> None:
        self._docs.clear()
        self._tables.clear()
        if self.kb_root is None or not self.kb_root.exists():
            return

        # 1. Load YAML Data Catalog tables
        for yml in sorted(self.kb_root.rglob("*.yaml")):
            raw = yaml.safe_load(yml.read_text(encoding="utf-8"))
            if not isinstance(raw, dict):
                continue
            if "tables" in raw and isinstance(raw["tables"], list):
                for item in raw["tables"]:
                    if isinstance(item, dict) and item.get("table_name"):
                        spec = DataTableSpec.model_validate({**item, "source_path": str(yml)})
                        self.register_table(spec)
            elif raw.get("table_name"):
                spec = DataTableSpec.model_validate({**raw, "source_path": str(yml)})
                self.register_table(spec)

        # 2. Load Markdown Domain / Compliance / Playbook guides
        for md_file in sorted(self.kb_root.rglob("*.md")):
            raw_text = md_file.read_text(encoding="utf-8")
            meta, body = _parse_md_frontmatter(raw_text)
            doc_id = str(meta.get("doc_id") or md_file.stem)
            ns_raw = str(meta.get("namespace") or "domain_guide")
            ns: KnowledgeNamespace = (
                ns_raw if ns_raw in ("data_catalog", "domain_guide", "compliance", "playbook") else "domain_guide"  # type: ignore[assignment]
            )
            doc = KnowledgeDoc(
                doc_id=doc_id,
                title=str(meta.get("title") or md_file.stem),
                namespace=ns,
                summary=str(meta.get("summary") or (body.splitlines()[0][:140] if body else "")),
                tags=list(meta.get("tags") or []),
                applies_to_agents=list(meta.get("applies_to_agents") or []),
                content=body,
                source_path=str(md_file),
            )
            self.register_doc(doc)

    def register_table(self, spec: DataTableSpec) -> None:
        """Register a DataTableSpec into both the table dictionary and unified document index."""
        self._tables[spec.table_name] = spec
        doc_id = f"table:{spec.table_name}"
        doc = KnowledgeDoc(
            doc_id=doc_id,
            title=f"Data Table `{spec.table_name}` ({spec.domain})",
            namespace="data_catalog",
            summary=spec.description or spec.grain,
            tags=list(dict.fromkeys([spec.table_name, spec.domain, spec.layer] + list(spec.tags))),
            applies_to_agents=list(spec.recommended_agents),
            content=render_table_markdown(spec, compact=False),
            table_spec=spec,
            source_path=spec.source_path,
        )
        self._docs[doc_id] = doc

    def register_doc(self, doc: KnowledgeDoc) -> None:
        self._docs[doc.doc_id] = doc

    def list_tables(self) -> List[str]:
        return sorted(self._tables.keys())

    def get_table_schema(self, table_name: str) -> Optional[DataTableSpec]:
        if table_name in self._tables:
            return self._tables[table_name]
        low = table_name.strip().lower()
        for k, v in self._tables.items():
            if k.lower() == low:
                return v
        return None

    def get_doc(self, doc_id: str) -> Optional[KnowledgeDoc]:
        return self._docs.get(doc_id)

    def list_catalog_index(
        self,
        namespace: Optional[str] = None,
        agent_role: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Stage-1 Lightweight Zero-Body Index for Progressive Disclosure."""
        items: List[Dict[str, Any]] = []
        for doc in self._docs.values():
            if namespace and doc.namespace != namespace:
                continue
            if agent_role and doc.applies_to_agents and agent_role not in doc.applies_to_agents:
                continue
            entry: Dict[str, Any] = {
                "doc_id": doc.doc_id,
                "title": doc.title,
                "namespace": doc.namespace,
                "summary": doc.summary,
                "tags": doc.tags[:8],
            }
            if doc.table_spec is not None:
                entry["table_name"] = doc.table_spec.table_name
                entry["primary_key"] = doc.table_spec.primary_key
                entry["risky_columns"] = [f"{c.name}({c.trust_level})" for c in doc.table_spec.risky_columns()]
            items.append(entry)
        return items

    def search(
        self,
        query: str,
        *,
        namespace: Optional[str] = None,
        agent_role: Optional[str] = None,
        top_k: int = 3,
    ) -> List[KBSearchHit]:
        """Fast $0 deterministic bilingual search over Data Catalog & Domain Guides."""
        q_tokens = _tokenize_bilingual(query)
        q_low = (query or "").strip().lower()
        scored: List[Tuple[float, KnowledgeDoc, List[str]]] = []

        for doc in self._docs.values():
            if namespace and doc.namespace != namespace:
                continue
            score = 0.0
            matched: List[str] = []

            title_toks = _tokenize_bilingual(doc.title + " " + " ".join(doc.tags))
            body_toks = _tokenize_bilingual(doc.summary + "\n" + doc.content)

            if doc.table_spec and doc.table_spec.table_name.lower() in q_low:
                score += 6.0
                matched.append(doc.table_spec.table_name)

            title_hits = sorted(q_tokens & title_toks)
            body_hits = sorted((q_tokens & body_toks) - set(title_hits))
            score += len(title_hits) * 2.5 + len(body_hits) * 0.8
            matched.extend(title_hits[:5] + body_hits[:5])

            if agent_role and doc.applies_to_agents:
                if agent_role in doc.applies_to_agents:
                    score += 1.5
                elif not q_tokens:
                    continue

            # If query is empty but agent_role matched, still surface role-assigned knowledge!
            if score > 0.0 or (not q_tokens and agent_role and agent_role in doc.applies_to_agents):
                scored.append((round(score, 3), doc, list(dict.fromkeys(matched))[:8]))

        scored.sort(key=lambda kv: (-kv[0], kv[1].doc_id))
        hits: List[KBSearchHit] = []
        for sc, doc, mterms in scored[: max(1, top_k)]:
            snippet = (
                render_table_markdown(doc.table_spec, compact=True)
                if doc.table_spec is not None
                else doc.content[:600].strip()
            )
            hits.append(
                KBSearchHit(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    namespace=doc.namespace,
                    score=sc,
                    summary=doc.summary,
                    table_name=doc.table_spec.table_name if doc.table_spec else None,
                    matched_terms=mterms,
                    snippet=snippet,
                )
            )
        return hits

    def build_role_context(
        self,
        agent_role: str,
        query: str = "",
        *,
        top_k: int = 3,
        max_chars: int = 2400,
    ) -> Tuple[str, List[Dict[str, Any]]]:
        """Retrieve concise, role-scoped KB context + structured citations for proactive agent grounding."""
        hits = self.search(query=query, agent_role=agent_role, top_k=top_k)
        if not hits:
            return "", []

        blocks: List[str] = [f"=== ENTERPRISE KNOWLEDGE BASE CONTEXT (role={agent_role}) ==="]
        citations: List[Dict[str, Any]] = []
        used_chars = len(blocks[0])

        for h in hits:
            doc = self._docs.get(h.doc_id)
            if doc is None:
                continue
            body = (
                render_table_markdown(doc.table_spec, compact=True)
                if doc.table_spec is not None
                else f"### {doc.title}\n{doc.content}"
            )
            remain = max_chars - used_chars
            if remain <= 120:
                break
            chunk = body[:remain]
            blocks.append(chunk)
            used_chars += len(chunk) + 2
            citations.append(
                {
                    "doc_id": h.doc_id,
                    "title": h.title,
                    "namespace": h.namespace,
                    "table_name": h.table_name,
                    "score": h.score,
                    "agent_role": agent_role,
                }
            )
        return "\n\n".join(blocks), citations
