from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Set, Tuple, Union

import yaml
from pydantic import BaseModel, Field

from ..schemas import EvidenceFactSheet
from .spec import SOPEvaluationPolicy, TextTaskEvalSpec, merge_evaluation_policies, merge_text_specs


SkillKind = Literal["category", "campaign", "style", "workflow"]
_OPENAI_FN_NAME_SANITIZE_RE = re.compile(r"[^a-zA-Z0-9_-]+")


def _to_openai_fn_name(raw_name: str, prefix: str = "") -> str:
    base = _OPENAI_FN_NAME_SANITIZE_RE.sub("_", (raw_name or "skill").strip()).strip("_") or "skill"
    full = f"{prefix}{base}" if prefix else base
    return full[:64]


PrereadPaths = Union[str, List[str]]


def preread_paths(value: Optional[PrereadPaths]) -> List[str]:
    """Accept legacy single paths and composed requirements in declaration order."""
    if not value:
        return []
    return [value] if isinstance(value, str) else value


class ToolPolicy(BaseModel):
    allowed_tools: List[str] = Field(default_factory=list)
    mandatory_prereads: Dict[str, PrereadPaths] = Field(default_factory=dict)
    enforcement: str = "enforce"  # enforce | warn
    mode: str = "restrict"        # restrict | permissive
    max_parallel_media: int = 5
    max_auto_corrections: int = 2


class CompiledSkill(BaseModel):
    name: str
    title: str
    description: str
    version: str = "1.0.0"
    namespace: str = "industry"
    kind: SkillKind = "category"
    category_match: List[str] = Field(default_factory=list)
    triggers: List[str] = Field(default_factory=list)
    default_typography_mode: str = "track_a_vector"
    category_banned_ko_terms: List[str] = Field(default_factory=list)
    tool_policy: ToolPolicy = Field(default_factory=ToolPolicy)
    evaluation_policy: SOPEvaluationPolicy = Field(default_factory=SOPEvaluationPolicy)
    parameters_schema: Dict[str, Any] = Field(
        default_factory=dict,
        description="Optional OpenAI-compatible JSON Schema parameters when this skill is exposed/registered as a tool.",
    )
    markdown_body: str
    source_path: str
    manifest_hash: str

    def to_openai_tool(self, tool_name_prefix: str = "use_skill_") -> Dict[str, Any]:
        """Export this Skill as a standard OpenAI Chat Completions `tools` function descriptor."""
        params = dict(self.parameters_schema) if (
            isinstance(self.parameters_schema, dict)
            and self.parameters_schema.get("type") == "object"
            and isinstance(self.parameters_schema.get("properties"), dict)
        ) else {
            "type": "object",
            "properties": {
                "goal": {
                    "type": "string",
                    "description": f"Optional task goal or section focus when loading skill '{self.name}'.",
                }
            },
            "required": [],
        }
        desc_parts = [self.description or self.title]
        if self.triggers:
            desc_parts.append(f"Triggers: {', '.join(self.triggers[:6])}")
        desc_parts.append(f"[skill={self.name} kind={self.kind} v{self.version}]")
        return {
            "type": "function",
            "function": {
                "name": _to_openai_fn_name(self.name, prefix=tool_name_prefix),
                "description": " | ".join(p for p in desc_parts if p)[:1024],
                "parameters": params,
            },
        }


class SkillRoutingDecision(BaseModel):
    primary_skill: str
    secondary_skills: List[str] = Field(
        default_factory=list,
        description="0 to 2 complementary overlay skills (e.g., campaign/style/workflow)",
    )
    reasoning: str = ""
    skipped_skills: List[str] = Field(default_factory=list)


class ComposedSkillBundle(BaseModel):
    """Result of composing 1 Primary Skill + 0..N Secondary Overlay Skills.

    Least-Privilege Security Composition Rules:
    - allowed_tools: INTERSECTION across all `mode='restrict'` skills (overlay skills cannot escalate privileges!)
    - mandatory_prereads: UNION across all active skills
    - category_banned_ko_terms: UNION across all active skills (strictest compliance stacks additively)
    - max_parallel_media / max_auto_corrections: MIN across all active skills
    """

    primary_skill: CompiledSkill
    secondary_skills: List[CompiledSkill] = Field(default_factory=list)
    routing_decision: SkillRoutingDecision
    merged_policy: ToolPolicy
    merged_banned_ko_terms: List[str] = Field(default_factory=list)
    merged_evaluation_policy: SOPEvaluationPolicy = Field(default_factory=SOPEvaluationPolicy)
    composed_markdown: str
    manifest_hash: str

    @property
    def evaluation_policy(self) -> SOPEvaluationPolicy:
        return self.merged_evaluation_policy

    @property
    def name(self) -> str:
        return self.primary_skill.name

    @property
    def active_skill_names(self) -> List[str]:
        return [self.primary_skill.name] + [s.name for s in self.secondary_skills]

    @property
    def tool_policy(self) -> ToolPolicy:
        return self.merged_policy

    @property
    def markdown_body(self) -> str:
        return self.composed_markdown

    @property
    def category_banned_ko_terms(self) -> List[str]:
        return self.merged_banned_ko_terms


class ToolPolicyViolation(PermissionError):
    """Raised when Agent tries to invoke a disallowed tool or skips a mandatory skill_file pre-read."""


def _parse_frontmatter(text: str) -> Tuple[Dict[str, Any], str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    meta = yaml.safe_load(parts[1]) or {}
    body = parts[2].strip()
    return meta, body


def compose_skills(
    primary: CompiledSkill,
    secondaries: List[CompiledSkill],
    decision: Optional[SkillRoutingDecision] = None,
) -> ComposedSkillBundle:
    """Safely compose a primary skill with 0..N overlay skills using least-privilege policy merging."""
    dedup_sec: List[CompiledSkill] = []
    seen = {primary.name}
    for s in secondaries:
        if s.name not in seen:
            seen.add(s.name)
            dedup_sec.append(s)

    all_skills = [primary] + dedup_sec

    # 1. allowed_tools: INTERSECTION of all enforcing restrict-mode skills
    # NOTE: Do NOT skip empty allowed_tools on a restrict-mode skill — empty allowlist means ZERO tools permitted (fail-closed)!
    restrict_sets: List[Set[str]] = [
        set(s.tool_policy.allowed_tools)
        for s in all_skills
        if s.tool_policy.enforcement == "enforce"
        and s.tool_policy.mode == "restrict"
    ]
    if restrict_sets:
        allowed_set = set.intersection(*restrict_sets)
        # Preserve deterministic ordering from primary skill
        merged_allowed = [t for t in primary.tool_policy.allowed_tools if t in allowed_set]
        for t in sorted(allowed_set):
            if t not in merged_allowed:
                merged_allowed.append(t)
        merged_mode = "restrict"
    else:
        merged_allowed = []
        merged_mode = "permissive"

    # 2. mandatory_prereads: UNION
    paths_by_tool: Dict[str, List[str]] = {}
    for skill in all_skills:
        for tool, requirement in skill.tool_policy.mandatory_prereads.items():
            paths = paths_by_tool.setdefault(tool, [])
            for path in preread_paths(requirement):
                if path and path not in paths:
                    paths.append(path)
    merged_prereads = {
        tool: paths[0] if len(paths) == 1 else paths
        for tool, paths in paths_by_tool.items() if paths
    }

    # 3. strictest resource bounds: MIN
    max_par = min(s.tool_policy.max_parallel_media for s in all_skills)
    max_corr = min(s.tool_policy.max_auto_corrections for s in all_skills)

    # 4. compliance blacklists: UNION (preserving order)
    merged_banned: List[str] = []
    for s in all_skills:
        for term in s.category_banned_ko_terms:
            if term and term not in merged_banned:
                merged_banned.append(term)

    # 4b. Unified Multimodal SOP Evaluation Policy: strictest-union merge across all active skills
    merged_eval_policy = merge_evaluation_policies([s.evaluation_policy for s in all_skills])
    if merged_banned:
        base_global_text = merged_eval_policy.text_tasks.get("*") or TextTaskEvalSpec()
        merged_eval_policy.text_tasks["*"] = merge_text_specs(
            base_global_text, TextTaskEvalSpec(banned_terms=merged_banned)
        )

    # 5. Composed Markdown instructions with explicit priority hierarchy
    sections = [
        "## 多 Skill 组合优先级（Conflict Resolution）\n"
        "1. 用户当前明确指令（如指定逐字韩文、指定比例、禁用视频）优先级最高；\n"
        "2. 事实防幻觉禁令与主品类合规黑名单不可违背；\n"
        f"3. 主品类 Skill：`{primary.name}`（v{primary.version}）；\n"
        f"4. 辅助叠加 Skills：{', '.join(f'`{s.name}` (v{s.version})' for s in dedup_sec) or '无'}。\n",
        f"---\n### [PRIMARY SKILL · {primary.kind}] {primary.title} (`{primary.name}`)\n\n{primary.markdown_body}",
    ]
    for s in dedup_sec:
        sections.append(
            f"---\n### [OVERLAY SKILL · {s.kind}] {s.title} (`{s.name}`)\n\n{s.markdown_body}"
        )

    composed_md = "\n\n".join(sections)
    hash_input = "|".join(f"{s.name}:{s.version}:{s.manifest_hash}" for s in all_skills)
    composed_hash = hashlib.sha256(hash_input.encode("utf-8")).hexdigest()

    if decision is None:
        decision = SkillRoutingDecision(
            primary_skill=primary.name,
            secondary_skills=[s.name for s in dedup_sec],
            reasoning="Direct composition",
        )

    return ComposedSkillBundle(
        primary_skill=primary,
        secondary_skills=dedup_sec,
        routing_decision=decision,
        merged_policy=ToolPolicy(
            allowed_tools=merged_allowed,
            mandatory_prereads=merged_prereads,
            enforcement="enforce",
            mode=merged_mode,
            max_parallel_media=max_par,
            max_auto_corrections=max_corr,
        ),
        merged_banned_ko_terms=merged_banned,
        merged_evaluation_policy=merged_eval_policy,
        composed_markdown=composed_md,
        manifest_hash=composed_hash,
    )


class SkillRegistry:
    """Progressive-disclosure Skill registry + Lovart-grade tool_policy sandbox."""

    def __init__(self, skills_root: str | Path) -> None:
        self.skills_root = Path(skills_root).expanduser().resolve()
        self._skills: Dict[str, CompiledSkill] = {}
        self.reload()

    def reload(self) -> None:
        self._skills.clear()
        if not self.skills_root.exists():
            return
        for skill_md in sorted(self.skills_root.glob("*/SKILL.md")):
            raw = skill_md.read_text(encoding="utf-8")
            meta, body = _parse_frontmatter(raw)
            extended = meta.get("extended") or {}
            policy_raw = extended.get("tool_policy") or {}
            policy = ToolPolicy(**policy_raw)
            eval_pol_raw = extended.get("evaluation_policy")
            eval_policy = (
                SOPEvaluationPolicy.model_validate(eval_pol_raw)
                if isinstance(eval_pol_raw, dict) and eval_pol_raw
                else SOPEvaluationPolicy()
            )
            digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
            skill = CompiledSkill(
                name=str(meta.get("name") or skill_md.parent.name),
                title=str(meta.get("title") or skill_md.parent.name),
                description=str(meta.get("description") or ""),
                version=str(meta.get("version") or "1.0.0"),
                namespace=str(meta.get("namespace") or "industry"),
                kind=meta.get("kind") or "category",
                category_match=list(meta.get("category_match") or []),
                triggers=list(meta.get("triggers") or []),
                default_typography_mode=str(
                    extended.get("default_typography_mode") or "track_a_vector"
                ),
                category_banned_ko_terms=list(extended.get("category_banned_ko_terms") or []),
                tool_policy=policy,
                evaluation_policy=eval_policy,
                markdown_body=body,
                source_path=str(skill_md),
                manifest_hash=digest,
            )
            self._skills[skill.name] = skill

    def list_index(self) -> List[Dict[str, Any]]:
        """Stage-1 Lightweight index for Progressive-Disclosure LLM Skill Routing (never includes full body)."""
        return [
            {
                "name": s.name,
                "kind": s.kind,
                "title": s.title,
                "version": s.version,
                "description": s.description,
                "category_match": s.category_match,
                "triggers": s.triggers,
                "manifest_hash": s.manifest_hash[:12],
            }
            for s in self._skills.values()
        ]

    def match_for_category_with_score(self, category_path: List[str], title: str = "") -> Tuple[CompiledSkill, int]:
        """Deterministic scored category matcher returning (best_skill, score)."""
        if not self._skills:
            raise ValueError(f"No skills found under {self.skills_root}")
        cat_skills = [s for s in self._skills.values() if s.kind == "category"] or list(self._skills.values())
        leaf = (category_path[-1] if category_path else "").lower()
        full = " ".join(category_path + [title]).lower()

        best_skill: Optional[CompiledSkill] = None
        best_score = -1
        for skill in cat_skills:
            score = 0
            for kw in skill.category_match:
                kl = kw.lower()
                if kl in leaf:
                    score += 10 + len(kl)
                elif kl in full:
                    score += 3 + len(kl)
            if score > best_score:
                best_score = score
                best_skill = skill
        assert best_skill is not None
        return best_skill, best_score

    def match_for_category(self, category_path: List[str], title: str = "") -> CompiledSkill:
        """Deterministic scored category matcher (only considers `kind=='category'` skills first)."""
        skill, _ = self.match_for_category_with_score(category_path, title)
        return skill

    def get(self, name: str) -> CompiledSkill:
        if name not in self._skills:
            raise KeyError(f"Unknown skill: {name}")
        return self._skills[name]

    def register_skill(self, skill: CompiledSkill) -> CompiledSkill:
        """Programmatically register a CompiledSkill in the registry."""
        self._skills[skill.name] = skill
        return skill

    def register_openai_skill(
        self,
        openai_tool: Dict[str, Any],
        *,
        markdown_body: str = "",
        kind: SkillKind = "workflow",
        version: str = "1.0.0",
        namespace: str = "openai_registered",
        category_match: Optional[List[str]] = None,
        triggers: Optional[List[str]] = None,
        tool_policy: Optional[ToolPolicy] = None,
        evaluation_policy: Optional[SOPEvaluationPolicy] = None,
        category_banned_ko_terms: Optional[List[str]] = None,
    ) -> CompiledSkill:
        """Register a Skill directly from a standard OpenAI tool/function specification.

        Accepts either:
        - `{"type": "function", "function": {"name": ..., "description": ..., "parameters": {...}}}`
        - `{"name": ..., "description": ..., "parameters": {...}}`
        """
        fn = openai_tool.get("function") if isinstance(openai_tool.get("function"), dict) else openai_tool
        if not isinstance(fn, dict) or not str(fn.get("name") or "").strip():
            raise ValueError("Invalid OpenAI skill spec: missing non-empty 'function.name'.")
        name = str(fn["name"]).strip()
        desc = str(fn.get("description") or name).strip()
        params = fn.get("parameters") if isinstance(fn.get("parameters"), dict) else {"type": "object", "properties": {}, "required": []}
        body = (markdown_body or desc).strip()
        digest = hashlib.sha256(
            json.dumps({"name": name, "desc": desc, "params": params, "body": body}, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        skill = CompiledSkill(
            name=name,
            title=str(fn.get("title") or name),
            description=desc,
            version=version,
            namespace=namespace,
            kind=kind,
            category_match=list(category_match or []),
            triggers=list(triggers or []),
            category_banned_ko_terms=list(category_banned_ko_terms or []),
            tool_policy=tool_policy or ToolPolicy(mode="permissive", enforcement="warn"),
            evaluation_policy=evaluation_policy or SOPEvaluationPolicy(),
            parameters_schema=params,
            markdown_body=body,
            source_path=f"openai://skill/{name}",
            manifest_hash=digest,
        )
        return self.register_skill(skill)

    def get_openai_skill_loader_tool(self) -> Dict[str, Any]:
        """Export a single OpenAI-format progressive-disclosure `load_skill` tool with all registered skills."""
        skill_names = sorted(self._skills.keys())
        catalog_lines = [
            f"- {s.name} ({s.kind}): {s.description or s.title}"
            for s in self._skills.values()
        ]
        desc = (
            "Progressive-disclosure Skill Loader: load full SOP instructions, compliance rules, and tool policy "
            "for a registered skill by name.\nAvailable skills:\n" + "\n".join(catalog_lines)
        )
        skill_name_prop: Dict[str, Any] = {
            "type": "string",
            "description": "Exact registered skill name to load.",
        }
        if skill_names:
            skill_name_prop["enum"] = skill_names
        return {
            "type": "function",
            "function": {
                "name": "load_skill",
                "description": desc[:1024],
                "parameters": {
                    "type": "object",
                    "properties": {
                        "skill_name": skill_name_prop,
                        "include_references": {
                            "type": "boolean",
                            "description": "Whether to include mandatory_prereads reference paths in response.",
                        },
                    },
                    "required": ["skill_name"],
                },
            },
        }

    def list_openai_skill_tools(
        self,
        kinds: Optional[List[SkillKind]] = None,
        tool_name_prefix: str = "use_skill_",
    ) -> List[Dict[str, Any]]:
        """Export registered skills as standard OpenAI Chat Completions `tools` definitions."""
        out: List[Dict[str, Any]] = []
        for s in self._skills.values():
            if kinds and s.kind not in kinds:
                continue
            out.append(s.to_openai_tool(tool_name_prefix=tool_name_prefix))
        return out

    def resolve_openai_skill_tool_name(
        self, tool_name: str, tool_name_prefix: str = "use_skill_"
    ) -> Optional[CompiledSkill]:
        """Resolve an OpenAI skill tool call name (e.g. `use_skill_kr_coupang_hair_accessories`) back to CompiledSkill."""
        if tool_name in self._skills:
            return self._skills[tool_name]
        for s in self._skills.values():
            if _to_openai_fn_name(s.name, prefix=tool_name_prefix) == tool_name:
                return s
        return None

    def read_reference_file(
        self,
        relative_path: str,
        skill_name: Optional[str] = None,
        extra_skill_names: Optional[List[str]] = None,
    ) -> str:
        """Read progressive reference file from active skills or _core/ fallback."""
        rel = Path(relative_path)
        if rel.is_absolute() or ".." in rel.parts:
            raise ToolPolicyViolation(f"Unsafe skill reference path: {relative_path}")

        candidates: List[Path] = []
        for sname in ([skill_name] if skill_name else []) + list(extra_skill_names or []):
            if sname and sname in self._skills:
                candidates.append(Path(self._skills[sname].source_path).parent / rel)
        candidates.append(self.skills_root / "_core" / rel)

        for c in candidates:
            resolved = c.resolve()
            try:
                contained = os.path.commonpath([str(self.skills_root), str(resolved)]) == str(self.skills_root)
            except ValueError:
                contained = False
            if not contained:
                raise ToolPolicyViolation(f"Unsafe skill reference symlink/path outside skills_root: {relative_path}")
            if resolved.is_file():
                return resolved.read_text(encoding="utf-8")
        raise FileNotFoundError(f"Skill reference file not found: {relative_path}")


class ProgressiveSkillRouter:
    """Two-stage Progressive-Disclosure LLM Skill Router + Multi-Skill Composer.

    Stage 1 (Zero-Body Index): Feeds only lightweight `SkillRegistry.list_index()` to LLM.
    Stage 2 (Deterministic Pin + Safe Composition):
    - Pins deterministic category compliance skill when product category is known (prevents LLM dropping compliance!).
    - Adds 0..2 LLM-selected overlay skills (campaign/style/workflow) and composes them via `compose_skills()`.
    """

    def __init__(
        self,
        registry: SkillRegistry,
        client: Any,
        llm_model: Optional[str] = None,
        use_openai_tool_calling: bool = False,
    ) -> None:
        self.registry = registry
        self.client = client
        self.llm_model = llm_model
        self.use_openai_tool_calling = use_openai_tool_calling

    async def route_and_compose(
        self,
        user_prompt: str,
        fact_sheet: Optional[EvidenceFactSheet] = None,
        max_secondary_skills: int = 2,
        cost_accumulator: Optional[Any] = None,
        model_router: Optional[Any] = None,
    ) -> ComposedSkillBundle:
        index = self.registry.list_index()
        if not index:
            raise ValueError(f"No skills loaded in SkillRegistry ({self.registry.skills_root})")
        pinned_primary: Optional[CompiledSkill] = None
        fallback_primary: Optional[CompiledSkill] = None
        if fact_sheet and (fact_sheet.category_path or fact_sheet.title_raw):
            cand_primary, score = self.registry.match_for_category_with_score(
                fact_sheet.category_path, fact_sheet.title_raw
            )
            fallback_primary = cand_primary
            # Only deterministically pin a Coupang compliance category skill for real e-commerce product packs
            # (not arbitrary open-ended creative queries where `platform == "custom"`).
            if score > 0 and fact_sheet.platform != "custom":
                pinned_primary = cand_primary

        schema_json = json.dumps(SkillRoutingDecision.model_json_schema(), ensure_ascii=False)
        sys_prompt = (
            "You are a Progressive-Disclosure Skill Router for a Korean E-Commerce Multimodal Design Agent.\n"
            "Inspect ONLY the lightweight Skill Index below (full SKILL.md bodies are NOT loaded yet).\n"
            "Select:\n"
            "1. `primary_skill`: the single best `kind='category'` skill matching the product category.\n"
            f"2. `secondary_skills`: 0 to {max_secondary_skills} complementary overlay skills (`kind` in 'campaign'|'style'|'workflow') "
            "ONLY when clearly matched by the user's request (e.g. promotional poster -> kr-promo-campaign-poster; "
            "Korean minimalist vanity/editorial mood -> kr-minimal-editorial-lookbook). Do NOT attach unrelated category skills.\n"
            "3. `skipped_skills`: briefly list non-selected skills.\n"
            f"Return STRICT JSON matching schema:\n{schema_json}"
        )
        user_msg = (
            f"AVAILABLE SKILL INDEX:\n{json.dumps(index, ensure_ascii=False, indent=2)}\n\n"
            f"DETERMINISTIC CATEGORY CANDIDATE: {pinned_primary.name if pinned_primary else 'none'}\n"
            f"PRODUCT CATEGORY: {fact_sheet.category_path if fact_sheet else []}\n"
            f"PRODUCT TITLE: {fact_sheet.title_raw if fact_sheet else ''}\n"
            f"USER REQUEST:\n{user_prompt}\n"
        )
        try:
            if self.use_openai_tool_calling and hasattr(self.client, "chat_completion"):
                from ..tools.registry import inline_openai_json_schema

                select_tool = {
                    "type": "function",
                    "function": {
                        "name": "select_skills",
                        "description": "Select the primary category skill and 0..2 complementary overlay skills.",
                        "parameters": inline_openai_json_schema(SkillRoutingDecision.model_json_schema()),
                    },
                }
                res = await self.client.chat_json(
                    model=self.llm_model,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.0,
                    tools=[select_tool],
                    tool_choice={"type": "function", "function": {"name": "select_skills"}},
                )
            else:
                res = await self.client.chat_json(
                    model=self.llm_model,
                    messages=[
                        {"role": "system", "content": sys_prompt},
                        {"role": "user", "content": user_msg},
                    ],
                    temperature=0.0,
                )
            if cost_accumulator is not None and model_router is not None:
                cost_accumulator.record_llm(
                    "skill_router", res.get("model") or self.llm_model or "", res.get("usage") or {}, model_router
                )
            decision = SkillRoutingDecision.model_validate(res["data"])
        except Exception:
            # Safe deterministic fallback if router LLM call fails
            primary_name = pinned_primary.name if pinned_primary else index[0]["name"]
            decision = SkillRoutingDecision(
                primary_skill=primary_name,
                secondary_skills=[],
                reasoning="Fallback to deterministic category match.",
            )

        # Safety guarantee: if deterministic category skill matched (score > 0), enforce it as primary compliance anchor
        if pinned_primary is not None:
            primary_skill = pinned_primary
            decision.primary_skill = pinned_primary.name
        else:
            try:
                chosen = self.registry.get(decision.primary_skill)
                if chosen.kind == "category":
                    primary_skill = chosen
                else:
                    primary_skill = fallback_primary or self.registry.match_for_category([], "")
                    decision.primary_skill = primary_skill.name
            except KeyError:
                primary_skill = fallback_primary or self.registry.match_for_category([], "")
                decision.primary_skill = primary_skill.name

        # Resolve valid secondary overlay skills (never allow a mismatched category skill to pollute compliance!)
        secondaries: List[CompiledSkill] = []
        valid_sec_names: List[str] = []
        for sname in decision.secondary_skills[:max_secondary_skills]:
            if sname == primary_skill.name:
                continue
            try:
                cand = self.registry.get(sname)
                if cand.kind != "category":
                    secondaries.append(cand)
                    valid_sec_names.append(cand.name)
            except KeyError:
                continue
        decision.secondary_skills = valid_sec_names
        decision.skipped_skills = [
            s["name"] for s in index if s["name"] not in ([primary_skill.name] + valid_sec_names)
        ]

        return compose_skills(primary_skill, secondaries, decision=decision)


class SkillPolicyGuard:
    """Enforces Lovart-style tool_policy allowlist + mandatory pre-reads for single or composed skills."""

    def __init__(self, skill: CompiledSkill | ComposedSkillBundle) -> None:
        self.skill = skill
        self.read_files: Set[str] = set()

    def record_file_read(self, relative_path: str) -> None:
        self.read_files.add(relative_path)

    def check_tool_call(self, tool_name: str) -> None:
        policy = self.skill.tool_policy
        if policy.enforcement != "enforce":
            return
        if policy.mode == "restrict":
            if tool_name not in policy.allowed_tools:
                raise ToolPolicyViolation(
                    f"Tool '{tool_name}' blocked by skill '{self.skill.name}' tool_policy.allowed_tools={policy.allowed_tools}"
                )
        for required_ref in preread_paths(policy.mandatory_prereads.get(tool_name)):
            if required_ref not in self.read_files:
                raise ToolPolicyViolation(
                    f"Tool '{tool_name}' requires mandatory pre-read of '{required_ref}' via read_skill_file first."
                )
