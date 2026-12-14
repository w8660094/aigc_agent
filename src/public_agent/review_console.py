from __future__ import annotations

import hashlib
import json
import os
from collections import Counter
from contextlib import asynccontextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, Dict, List, Optional

import aiosqlite
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .harness.genome import HarnessArchive
from .memory.project_memory import ProjectMemoryCategory, ProjectMemoryConflict, ProjectMemoryStore
from .memory.store import LongTermMemoryStore
from .orchestrator import ThreadOrchestrator
from .schemas import KoreanAIFieldsOutput
from .memory.session import ThreadSessionStore
from .sop.skill_engine import SkillRegistry
from .sop.skill_evolver import SkillSelfEvolver
from .tools.vector_layout import render_korean_vector_overlay


_COPY_DRAFT = ".review_copy_draft.json"
_PREVIEWS = {
    "ai_fields.json": "human_vector_rerender.png",
    "orchestrator_result.json": "human_vector_rerender_dag.png",
}


class HumanReviewUpdateRequest(BaseModel):
    revision: Optional[str] = None
    ai_title_ko: Optional[str] = None
    ai_title_zh: Optional[str] = None
    ai_summary_ko: Optional[str] = None
    ai_selling_points_ko: Optional[List[str]] = None
    ai_hero_headline_ko: Optional[str] = None
    ai_hero_subheadline_ko: Optional[str] = None
    mark_approved: bool = True
    accept_copy_artifact: bool = False
    review_note: str = ""
    evolve_pattern_key: Optional[str] = Field(
        default=None,
        description="Optional recurring issue key to report to L4 Skill Self-Evolver (e.g. HUMAN_BANNED_TERM:최고급)",
    )


class VectorRerenderRequest(BaseModel):
    revision: Optional[str] = None
    base_image_rel: Optional[str] = None
    headline_ko: str
    subheadline_ko: str
    position: str = "auto"


class ThreadTurnRequest(BaseModel):
    user_prompt: str
    thread_id: Optional[str] = None
    product_json_path: Optional[str] = None
    main_image_path: Optional[str] = None
    extra_reference_images: List[Dict[str, str]] = Field(default_factory=list)
    allow_ask_human: bool = False
    user_override_note: Optional[str] = None
    project_ids: Optional[List[str]] = None
    write_project_ids: Optional[List[str]] = None
    auto_write_project_lesson: bool = False


class ThreadResumeRequest(BaseModel):
    human_answers: Dict[str, str]


class ProjectMemoryWriteRequest(BaseModel):
    project_ids: List[str]
    content: str
    category: ProjectMemoryCategory = "brand_guideline"
    title: str = ""
    memory_key: Optional[str] = None
    tags: List[str] = Field(default_factory=list)
    importance: float = Field(default=0.8, ge=0.0, le=1.0)
    author: str = "human_console"


class ProjectMemoryArchiveRequest(BaseModel):
    memory_id: Optional[str] = None
    memory_key: Optional[str] = None
    actor: str = "human_console"


def _discover_checkpoints(outputs_roots: List[Path]) -> Dict[str, Path]:
    # Overlapping roots may point to the same checkpoint. A directory may also
    # contain two different checkpoints, one for each engine.
    paths = dict.fromkeys(
        marker.resolve()
        for root in outputs_roots
        for marker in sorted(root.rglob("*.json"))
        if marker.name in _PREVIEWS and marker.is_file() and not marker.is_symlink()
    )
    counts = Counter(path.parent.name for path in paths)
    found = {}
    for path in paths:
        name = path.parent.name
        # Keep existing simple URLs. Reserve "~" for path-specific IDs so that
        # a newly discovered run can never take another run's generated ID.
        run_id = name
        if counts[name] > 1 or name.startswith("~") or any(c in name for c in "#?%"):
            run_id = "~" + hashlib.sha256(os.fsencode(path)).hexdigest()
        found[run_id] = path
    return found


def _checkpoint_for(outputs_roots: List[Path], run_id: str) -> Path:
    checkpoints = _discover_checkpoints(outputs_roots)
    if run_id in checkpoints:
        return checkpoints[run_id]
    matches = [path for path in checkpoints.values() if path.parent.name == run_id]
    if len(matches) == 1:
        return matches[0]
    if matches:
        raise HTTPException(status_code=409, detail="任务名称不唯一，请刷新并选择具体任务")
    raise HTTPException(status_code=404, detail="SKU run not found")


def _read_checkpoint(
    path: Path, expected: Optional[str] = None
) -> tuple[Dict[str, Any], str, Optional[Dict[str, Any]], Dict[str, Any]]:
    # Compare, display and reconcile the very same bytes covered by the revision.
    try:
        content = path.read_bytes()
        payload = json.loads(content)
        if not isinstance(payload, dict):
            raise ValueError("Expected an object")
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="SKU run not found") from exc
    except (OSError, ValueError) as exc:
        raise HTTPException(status_code=409, detail="任务记录损坏或暂时无法读取") from exc
    digest = hashlib.sha256(os.fsencode(path) + b"\0" + content)
    fields = None
    draft = {}
    if path.name == "orchestrator_result.json":
        output = _dag_copy_output(payload) or {}
        if output.get("artifact_path"):
            artifact = path.with_name("copy_fields.json")
            if artifact.is_symlink() or Path(output["artifact_path"]).resolve() != artifact.resolve():
                raise HTTPException(status_code=409, detail="文案文件与当前任务不匹配")
            try:
                raw = artifact.read_bytes()
                fields = json.loads(raw)
            except (OSError, ValueError) as exc:
                raise HTTPException(status_code=409, detail="无法读取文案文件") from exc
            if not isinstance(fields, dict) or any(
                fields.get(k) != output[k] for k in ("platform", "product_id") if k in output
            ):
                raise HTTPException(status_code=409, detail="文案文件格式或商品信息与当前任务不匹配")
            digest.update(b"\0" + raw)
        if payload.get("blocked_tasks"):
            draft_path = path.with_name(_COPY_DRAFT)
            if draft_path.is_symlink():
                raise HTTPException(status_code=409, detail="文案草稿不能是符号链接")
            if draft_path.exists():
                try:
                    raw = draft_path.read_bytes()
                    draft = json.loads(raw)
                    if not isinstance(draft, dict) or not isinstance(draft.get("fields"), dict):
                        raise ValueError("Expected a copy draft")
                except (OSError, ValueError) as exc:
                    raise HTTPException(status_code=409, detail="文案草稿损坏或暂时无法读取") from exc
                digest.update(b"\0draft\0" + raw)
    revision = digest.hexdigest()
    if expected is not None and expected != revision:
        raise HTTPException(status_code=409, detail="任务已变更，请刷新后核对最新内容再提交")
    return payload, revision, fields, draft


def _review_blocked_reason(checkpoint: Path, payload: Dict[str, Any], *, draft: bool = False) -> str:
    if checkpoint.with_name(f".{checkpoint.name}.pending").exists():
        return "批处理尚未成功结束，请先完成或重试该任务"
    if checkpoint.name == "orchestrator_result.json":
        if payload.get("blocked_tasks") and payload.get("status") in ("completed", "incomplete"):
            if draft:
                return ""
            reason = "仍有下游任务未执行，可保存文案草稿，补齐产物后才能验收"
            if not payload.get("review_input_hash"):
                reason += "。旧版任务缺少输入指纹，重跑时不会自动沿用草稿"
            return reason
        if payload.get("status") != "completed":
            return "DAG 尚未完成，请先恢复或重试该任务"
    return ""


def _dag_copy_task_id(payload: Dict[str, Any]) -> Optional[str]:
    tasks = (payload.get("plan") or {}).get("tasks") or []
    copy_ids = [t["task_id"] for t in tasks if t.get("tool_name") == "generate_korean_copy"]
    if len(copy_ids) > 1:
        return None
    return copy_ids[0] if copy_ids else "copy_fields"


def _dag_copy_output(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    task_id = _dag_copy_task_id(payload)
    output = (payload.get("task_outputs") or {}).get(task_id)
    return output if isinstance(output, dict) else None


def _replace_json(path: Path, data: Dict[str, Any]) -> None:
    with NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        staged = Path(tmp.name)
    try:
        staged.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        if path.exists():
            staged.chmod(path.stat().st_mode)
        staged.replace(path)
    finally:
        staged.unlink(missing_ok=True)


def _save_blocked_copy_draft(
    checkpoint: Path, payload: Dict[str, Any], before: Dict[str, Any], previous: Dict[str, Any],
) -> None:
    # Reruns regenerate the rest of the copy, including fields that failed QC.
    output = _dag_copy_output(payload)
    if output is None:
        return
    identity = {k: payload.get(k) for k in ("product_key", "user_prompt", "review_input_hash")}
    identity["task_id"] = _dag_copy_task_id(payload)
    prior = previous.get("fields", {}) if all(previous.get(k) == v for k, v in identity.items()) else {}
    edits = {
        k: v for k, v in output.items()
        if k.startswith("ai_") and k in KoreanAIFieldsOutput.model_fields
        and (before.get(k) != v or (k in prior and prior[k] == v))
    }
    if edits:
        _replace_json(checkpoint.with_name(_COPY_DRAFT), {
            **identity, "fields": edits, "review_note": payload.get("review_note", ""),
        })


def _copy_conflicts(output: Dict[str, Any], fields: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    if fields is None:
        return {}
    differences = {}
    for key in sorted(output.keys() | fields.keys()):
        if not key.startswith("ai_"):
            continue
        if key not in fields or fields[key] is None or (key in output and type(output[key]) is not type(fields[key])):
            raise HTTPException(status_code=409, detail="文案字段缺失或类型错误，请先核对文案文件")
        if output.get(key) != fields[key]:
            differences[key] = {"checkpoint": output.get(key), "artifact": fields[key]}
    return differences


def _update_dag_copy(
    checkpoint: Path, payload: Dict[str, Any], changes: Dict[str, Any],
    fields: Optional[Dict[str, Any]], accept_artifact: bool,
) -> None:
    output = _dag_copy_output(payload)
    if accept_artifact:
        if fields is None or output is None or not _copy_conflicts(output, fields):
            raise HTTPException(status_code=409, detail="当前没有待核对的文案差异")
        output.update({k: v for k, v in fields.items() if k.startswith("ai_")})
        return
    if output is None:
        # Older clients also send empty input values for image-only plans.
        if any(changes.values()):
            raise HTTPException(status_code=409, detail="无法确定唯一的文案任务")
        return

    if fields is not None:
        artifact = checkpoint.with_name("copy_fields.json")
        conflicts = _copy_conflicts(output, fields)
        # An interrupted save may replay the exact values already on disk.
        # Never let a full stale form overwrite differences present at page load.
        writes_artifact = any(fields.get(k) != v for k, v in changes.items())
        if conflicts and (writes_artifact or conflicts.keys() - changes.keys()):
            raise HTTPException(status_code=409, detail="文案文件与任务记录不一致，请核对后重新提交")
        if writes_artifact:
            # Revoke the old approval before changing the artifact. Only the final
            # checkpoint write may make the new copy eligible for batch skipping.
            if payload.get("needs_human_review") is False:
                _replace_json(checkpoint, {**payload, "needs_human_review": True, "human_reviewed": False})
            _replace_json(artifact, {**fields, **changes})
    output.update(changes)


def _load_sku_summary(run_id: str, checkpoint: Path) -> Dict[str, Any]:
    run_dir = checkpoint.parent
    ev_file = run_dir / "evidence_fact_sheet.json"
    preview = _PREVIEWS[checkpoint.name]
    data, revision, fields, _ = _read_checkpoint(checkpoint)
    blocked_reason = _review_blocked_reason(checkpoint, data)
    draft_allowed = not _review_blocked_reason(checkpoint, data, draft=True)
    conflicts = {}
    source_kind = "runtime"
    if checkpoint.name == "orchestrator_result.json":
        source_kind = "orchestrator"
        raw = data
        copy_out = _dag_copy_output(raw) or {}
        conflicts = _copy_conflicts(copy_out, fields)
        if conflicts and not blocked_reason:
            blocked_reason = "文案文件与任务记录不一致，请核对差异后再验收"
        imgs = []
        for tid, out in (raw.get("task_outputs") or {}).items():
            if isinstance(out, dict) and out.get("path") and str(out["path"]).lower().endswith((".png", ".jpg", ".jpeg", ".webp")):
                imgs.append(
                    {
                        "role": tid,
                        "one_id": out.get("one_id", ""),
                        "path": out["path"],
                        "model": out.get("model", ""),
                        "qc_passed": out.get("qc_passed", True),
                        "qc_score": out.get("qc_score", 1.0),
                    }
                )
        data = {
            "product_key": raw.get("product_key", run_dir.name),
            "skill_used": raw.get("skill_used", ""),
            "active_skills": raw.get("active_skills") or ([raw.get("skill_used")] if raw.get("skill_used") else []),
            "skill_routing": raw.get("skill_routing") or {},
            "typography_mode": "dynamic_dag",
            "needs_human_review": raw.get("needs_human_review"),
            "human_reviewed": raw.get("human_reviewed", False),
            "review_note": raw.get("review_note", ""),
            "ai_text_fields": copy_out,
            "ai_images": imgs,
            "critic_summary": [v for vs in (raw.get("task_verdicts") or {}).values() for v in vs],
            "plan_summary": (raw.get("plan") or {}).get("plan_summary", ""),
        }

    evidence = json.loads(ev_file.read_text(encoding="utf-8")) if ev_file.exists() else {}

    # Convert image paths to console-served relative URLs
    resolved_run_dir = run_dir.resolve()
    images_out = []
    for img in data.get("ai_images") or []:
        raw_p = str(img.get("path") or "").strip()
        p = Path(raw_p).expanduser().resolve() if raw_p else None
        rel = None
        if p is not None and p.is_file():
            try:
                rel = str(p.relative_to(resolved_run_dir))
            except ValueError:
                rel = None
        images_out.append({**img, "rel_path": rel, "url": f"/api/skus/{run_id}/asset/{rel}" if rel else None})

    # Find local raw images too (for instant zero-cost Track A vector re-render)
    raw_candidates = []
    img_dir = run_dir / "ai_images"
    if img_dir.exists():
        for f in sorted(img_dir.glob("*.png")):
            if f.name not in _PREVIEWS.values():
                raw_candidates.append(f"ai_images/{f.name}")

    return {
        "run_id": run_id,
        "run_name": run_dir.name,
        "revision": revision,
        "source_kind": source_kind,
        "product_key": data.get("product_key", run_dir.name),
        "skill_used": data.get("skill_used", ""),
        "active_skills": data.get("active_skills") or ([data.get("skill_used")] if data.get("skill_used") else []),
        "skill_routing": data.get("skill_routing") or {},
        "typography_mode": data.get("typography_mode", ""),
        "review_blocked_reason": blocked_reason,
        "copy_conflicts": conflicts,
        "draft_allowed": draft_allowed,
        "needs_human_review": bool(blocked_reason) or data.get("needs_human_review") is not False,
        "human_reviewed": bool(data.get("human_reviewed", False)),
        "review_note": data.get("review_note", ""),
        "plan_summary": data.get("plan_summary", ""),
        "ai_text_fields": data.get("ai_text_fields") or {},
        "ai_images": images_out,
        "raw_image_candidates": raw_candidates,
        "vector_preview_url": (
            f"/api/skus/{run_id}/asset/ai_images/{preview}" if (img_dir / preview).is_file() else None
        ),
        "critic_summary": data.get("critic_summary") or [],
        "missing_fields": (evidence.get("forbidden_claims") or {}).get("missing_fields", []),
        "output_dir": str(run_dir),
    }


REVIEW_CONSOLE_HTML = r"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>public_agent · 轻量 SKU 审校与 Skill 自进化台</title>
<style>
  :root { --bg: #0f1117; --card: #181b24; --border: #2a2f3e; --text: #e6e9f2; --muted: #939bb0; --accent: #6c8cff; --ok: #2ecc71; --warn: #f39c12; --bad: #e74c3c; }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); }
  header { padding: 16px 24px; border-bottom: 1px solid var(--border); display: flex; justify-content: space-between; align-items: center; background: #131620; }
  header h1 { margin: 0; font-size: 18px; }
  .tabs { display: flex; gap: 8px; }
  .tab { background: var(--card); border: 1px solid var(--border); color: var(--text); padding: 8px 14px; border-radius: 8px; cursor: pointer; font-size: 13px; }
  .tab.active { background: var(--accent); border-color: var(--accent); color: #fff; font-weight: 600; }
  main { padding: 20px 24px; max-width: 1400px; margin: 0 auto; }
  .grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(560px, 1fr)); gap: 18px; }
  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 16px; display: flex; flex-direction: column; gap: 12px; }
  .row { display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .badge { font-size: 11px; padding: 3px 8px; border-radius: 999px; font-weight: 600; }
  .badge.ok { background: rgba(46,204,113,.15); color: var(--ok); }
  .badge.dlq { background: rgba(231,76,60,.18); color: #ff7675; }
  .badge.info { background: rgba(108,140,255,.15); color: var(--accent); }
  .imgs { display: flex; gap: 10px; overflow-x: auto; }
  .img-box { width: 170px; flex-shrink: 0; background: #10131b; border: 1px solid var(--border); border-radius: 8px; padding: 6px; font-size: 11px; }
  .img-box img { width: 100%; height: 156px; object-fit: cover; border-radius: 6px; display: block; margin-bottom: 4px; }
  label { font-size: 12px; color: var(--muted); display: block; margin-top: 6px; }
  input, textarea, select { width: 100%; background: #10131b; border: 1px solid var(--border); color: var(--text); border-radius: 6px; padding: 7px 9px; font-size: 13px; margin-top: 3px; }
  textarea { min-height: 62px; resize: vertical; }
  .btn { background: var(--accent); border: none; color: #fff; padding: 8px 12px; border-radius: 7px; cursor: pointer; font-size: 12px; font-weight: 600; }
  .btn.secondary { background: #262c3d; color: var(--text); }
  .btn.danger { background: #c0392b; }
  .btn.ok { background: #27ae60; }
  pre.diff { background: #0b0d13; border: 1px solid var(--border); padding: 12px; border-radius: 8px; overflow-x: auto; font-size: 12px; line-height: 1.5; white-space: pre-wrap; color: #c7d2fe; }
  .muted { color: var(--muted); font-size: 12px; }
</style>
</head>
<body>
<header>
  <h1>public_agent · 韩国电商 SKU 审校与 Skill 自进化台（无画布轻量版）</h1>
  <div class="tabs">
    <button class="tab active" onclick="switchTab('all', this)">全部 SKU</button>
    <button class="tab" onclick="switchTab('dlq', this)">待人工审校 (DLQ)</button>
    <button class="tab" onclick="switchTab('passed', this)">已通过</button>
    <button class="tab" onclick="switchTab('evolve', this)">L4 Skill 自进化提案</button>
    <button class="tab" onclick="switchTab('harness', this)">Harness RSI 基因与模型指纹</button>
    <button class="tab" onclick="switchTab('memory', this)">记忆中心 (Memory)</button>
  </div>
</header>
<main id="app">加载中...</main>
<script>
let currentTab = 'all';
let selectedMemoryProject = null;
async function loadData() {
  const app = document.getElementById('app');
  if (currentTab === 'memory') {
    const ovRes = await fetch('/api/memories/overview');
    const ov = await ovRes.json();
    const projects = ov.projects || [];
    if (!selectedMemoryProject && projects.length) {
      selectedMemoryProject = projects[0].project_id;
    }
    const pills = projects.map(p =>
      `<button class="btn ${p.project_id===selectedMemoryProject?'':'secondary'}" onclick="selectMemoryProject('${escapeAttr(p.project_id)}')">${escapeHtml(p.project_id)} (${Number(p.active_memories)||0})${p.sync_conflict?' · 同步冲突':''}</button>`
    ).join(' ') || '<span class="muted">暂无项目记忆，请在下方写入或在 data/project_memories/&lt;project_id&gt;/entries/ 放入 .md 文件</span>';

    let projDetailHtml = '<div class="muted">选择一个项目查看明文 MEMORY.md 与条目</div>';
    if (selectedMemoryProject) {
      const pRes = await fetch('/api/memories/projects/' + encodeURIComponent(selectedMemoryProject));
      if (pRes.status === 409) {
        const conflict = await pRes.json();
        projDetailHtml = '<div class="muted">请先核对项目文件与数据库版本。' + escapeHtml(conflict.detail) + '</div>';
      } else if (pRes.ok) {
        const pd = await pRes.json();
        const entriesHtml = (pd.entries || []).map(e => {
          const fpath = (pd.entry_files || {})[e.memory_id] || '';
          return `<div style="padding:8px 0;border-bottom:1px solid var(--border)">
            <div class="row">
              <div><strong>${escapeHtml(e.title || e.memory_key || e.memory_id)}</strong> <span class="badge info">${escapeHtml(e.category)}</span> ${e.memory_key ? `<code>key=${escapeHtml(e.memory_key)}</code>` : ''} <span class="muted">v${Number(e.version)||1} · imp=${Number(e.importance).toFixed(2)}</span></div>
              <button class="btn danger" onclick="archiveProjectMemory('${escapeAttr(pd.project_id)}','${escapeAttr(e.memory_id)}')">归档</button>
            </div>
            <div style="margin-top:4px;font-size:13px;white-space:pre-wrap">${escapeHtml(e.content)}</div>
            ${fpath ? `<div class="muted" style="margin-top:3px">明文文件: <code>${escapeHtml(fpath)}</code></div>` : ''}
          </div>`;
        }).join('') || '<div class="muted">该项目下暂无活跃记忆条目</div>';
        projDetailHtml = `<div class="muted">目录: <code>${escapeHtml(pd.entries_dir || '')}</code>（支持直接修改 .md 文件，下次读取自动双向同步）</div>
          <div>${entriesHtml}</div>
          <label>MEMORY.md 明文索引 (${escapeHtml(pd.memory_md_path || '')})</label>
          <pre class="diff">${escapeHtml(pd.memory_md_content || '(empty)')}</pre>`;
      }
    }

    app.innerHTML = `<div class="grid">
      <div class="card">
        <strong>写入项目记忆（支持同时写入多个项目）</strong>
        <label>目标项目 ID（逗号分隔，如 brand-core,kr-q4）</label>
        <input id="pm-projects" value="${escapeAttr(selectedMemoryProject || 'brand-core')}" />
        <div class="row">
          <div style="flex:1"><label>分类 (category)</label>
            <select id="pm-category">
              <option value="brand_guideline">brand_guideline</option>
              <option value="decision">decision</option>
              <option value="preference">preference</option>
              <option value="fact">fact</option>
              <option value="lesson">lesson</option>
              <option value="asset_ref">asset_ref</option>
            </select>
          </div>
          <div style="flex:1"><label>稳定槽位键 memory_key（可选，用于幂等覆盖）</label><input id="pm-key" placeholder="如 hero_bg_palette" /></div>
        </div>
        <div class="row">
          <div style="flex:2"><label>标题 (title)</label><input id="pm-title" placeholder="简短标题" /></div>
          <div style="flex:1"><label>重要度 (0~1)</label><input id="pm-imp" type="number" step="0.05" min="0" max="1" value="0.85" /></div>
        </div>
        <label>标签（逗号分隔，可选）</label>
        <input id="pm-tags" placeholder="visual, hero, coupang" />
        <label>记忆内容 (content)</label>
        <textarea id="pm-content" placeholder="输入可被多个项目共享或覆盖的规则/经验..."></textarea>
        <div class="row"><button class="btn ok" onclick="writeProjectMemory()">保存并同步明文 Markdown</button></div>
      </div>
      <div class="card">
        <strong>多项目合并召回测试（左→右优先级覆盖）</strong>
        <label>项目列表（逗号分隔，一般→具体，右侧覆盖左侧同 key）</label>
        <input id="pm-recall-pids" value="${escapeAttr(projects.map(p=>p.project_id).slice(0,3).join(','))}" placeholder="brand-core,kr-q4,hair-promo" />
        <label>检索关键词 (query，留空按重要度排序)</label>
        <input id="pm-recall-q" placeholder="如 背景 色调 卖点" />
        <div class="row"><button class="btn" onclick="testMultiProjectRecall()">执行多项目召回</button></div>
        <pre class="diff" id="pm-recall-out">点击上方按钮预览注入 Prompt 的上下文块与冲突覆盖记录...</pre>
      </div>
    </div>
    <div class="card" style="margin-top:16px">
      <div class="row"><strong>项目明文记忆库 (Project Memories)</strong><div class="row">${pills}</div></div>
      ${projDetailHtml}
    </div>
    <div class="grid" style="margin-top:16px">
      <div class="card">
        <div class="row"><strong>L2 语义记忆明文视图 (SEMANTIC_MEMORY.md)</strong><span class="badge info">${Number(ov.semantic_count)||0} 条</span></div>
        <div class="muted">路径: <code>${escapeHtml(ov.semantic_md_path || '')}</code></div>
        <pre class="diff">${escapeHtml(ov.semantic_md_content || '(empty)')}</pre>
      </div>
      <div class="card">
        <div class="row"><strong>L3 情景案例明文视图 (EPISODIC_CASES.md)</strong><span class="badge info">${Number(ov.episodic_count)||0} 条</span></div>
        <div class="muted">路径: <code>${escapeHtml(ov.episodic_md_path || '')}</code></div>
        <pre class="diff">${escapeHtml(ov.episodic_md_content || '(empty)')}</pre>
      </div>
    </div>`;
    return;
  }
  if (currentTab === 'harness') {
    const [gRes, fRes] = await Promise.all([fetch('/api/harness/genomes'), fetch('/api/harness/fingerprints')]);
    const gData = await gRes.json();
    const fData = await fRes.json();
    const bindings = gData.active_bindings || {};
    const bindHtml = Object.entries(bindings).map(([mk, stack]) => {
      const activeGid = Array.isArray(stack) ? (stack[stack.length - 1] || '') : stack;
      return `<div class="row" style="padding:6px 0;border-bottom:1px solid var(--border)">
        <span><strong>${escapeHtml(mk)}</strong> → <code>${escapeHtml(activeGid)}</code></span>
        <button class="btn secondary" onclick="rollbackModel('${escapeAttr(mk)}')">一键回滚上一版</button>
      </div>`;
    }).join('') || '<div class="muted">暂无活跃绑定</div>';
    const fpHtml = (fData.fingerprints || []).map(fp =>
      `<div class="card" style="margin-bottom:10px">
        <div class="row"><strong>${escapeHtml(fp.model_id)}</strong><span class="badge info">均分 ${fp.overall_score} · $${fp.est_unit_cost_usd}/图 · ${fp.avg_latency_sec}s</span></div>
        <div class="muted">${escapeHtml(JSON.stringify(fp.probe_scores || {}))}</div>
      </div>`
    ).join('') || '<div class="muted">暂无模型能力指纹（运行 scripts/adapt_new_model.py 生成）</div>';
    const genHtml = (gData.genomes || []).map(g => {
      const activeC = (g.crutch_modules || []).filter(c => c.enabled);
      const prunedC = (g.crutch_modules || []).filter(c => !c.enabled);
      return `<div class="card" style="margin-bottom:12px">
        <div class="row">
          <div><strong>${escapeHtml(g.genome_id)}</strong> <span class="muted">(${escapeHtml(g.evolution_kind)} · bind: ${escapeHtml(g.model_binding_key)})</span></div>
          <span class="badge ${g.status==='active'?'ok':(g.status==='rejected'?'dlq':'info')}">${escapeHtml(g.status)} · Q=${g.overall_quality_score}</span>
        </div>
        <div class="muted">${escapeHtml(g.rationale || '')}</div>
        <pre class="diff">Diff: ${escapeHtml(g.diff_summary || 'baseline')}\nActive Crutches (${activeC.length}): ${escapeHtml(activeC.map(c=>c.module_id+'['+(c.applies_to_archetypes.join(',')||'global')+']').join(', '))}\nPruned Crutches (${prunedC.length}): ${escapeHtml(prunedC.map(c=>c.module_id).join(', ') || 'none')}</pre>
        ${g.status==='proposed' ? `<div class="row">
          <button class="btn ok" onclick="reviewGenome('${escapeAttr(g.genome_id)}','approve')">审批并绑定上线</button>
          <button class="btn danger" onclick="reviewGenome('${escapeAttr(g.genome_id)}','reject')">驳回候选基因</button>
        </div>` : ''}
      </div>`;
    }).join('');
    app.innerHTML = `<div class="card" style="margin-bottom:14px"><strong>当前活跃 (Model ↔ Genome) 绑定</strong>${bindHtml}</div>
      <h3 style="margin:12px 0 8px">模型能力指纹 (ModelCapabilityFingerprints)</h3>${fpHtml}
      <h3 style="margin:16px 0 8px">DGM 帕累托基因库 (Pareto Frontier: ${(gData.pareto_frontier_ids||[]).length})</h3>${genHtml}`;
    return;
  }
  if (currentTab === 'evolve') {
    const res = await fetch('/api/skills/proposals');
    const data = await res.json();
    app.innerHTML = `<div class="row" style="margin-bottom:14px">
      <div class="muted">L4 离线自进化引擎（累计 >=3 个独立 SKU 复现同一模式自动生成 SKILL.md 候选 Diff）</div>
      <button class="btn" onclick="scanProposals()">立即扫描信号并生成提案</button>
    </div>` + (data.proposals.length === 0 ? '<div class="card">暂无自进化提案</div>' :
      data.proposals.map(p => `<div class="card" style="margin-bottom:14px">
        <div class="row">
          <strong>${escapeHtml(p.skill_name)} · ${escapeHtml(p.pattern_key)} → v${escapeHtml(p.new_version)}</strong>
          <span class="badge ${p.status==='approved'?'ok':(p.status==='rejected'?'dlq':'info')}">${escapeHtml(p.status)} (${Number(p.sample_count)||0} SKUs)</span>
        </div>
        <div class="muted">${escapeHtml(p.proposed_rule)}</div>
        <pre class="diff">${escapeHtml(p.unified_diff)}</pre>
        ${p.status==='pending' ? `<div class="row">
          <button class="btn ok" onclick="reviewProposal('${escapeAttr(p.proposal_id)}','approve')">审批并发布新版本 SKILL.md</button>
          <button class="btn danger" onclick="reviewProposal('${escapeAttr(p.proposal_id)}','reject')">驳回提案</button>
        </div>` : ''}
      </div>`).join(''));
    return;
  }
  const res = await fetch('/api/skus?filter=' + currentTab);
  const data = await res.json();
  if (!data.skus.length) { app.innerHTML = '<div class="card">当前筛选下暂无 SKU</div>'; return; }
  app.innerHTML = '<div class="grid">' + data.skus.map(s => {
    if (s.unreadable) {
      return `<div class="card"><strong>${escapeHtml(s.run_name)}</strong>
        <div class="muted">${escapeHtml(s.output_dir)}</div>
        <div>${escapeHtml(s.review_blocked_reason)}</div></div>`;
    }
    const conflicts = Object.entries(s.copy_conflicts || {});
    const tf = s.ai_text_fields || {};
    const imgs = (s.ai_images || []).map(im => `<div class="img-box">
      ${im.url ? `<img src="${escapeAttr(im.url)}?t=${Date.now()}" />` : ''}
      <div><strong>${escapeHtml(im.role)}</strong></div>
      <div class="muted">${escapeHtml(im.model)} · QC ${im.qc_passed?'✅':'❌'} ${escapeHtml(im.qc_score)}</div>
    </div>`).join('');
    return `<div class="card" id="card-${escapeAttr(s.run_id)}" data-revision="${escapeAttr(s.revision)}">
      <div class="row">
        <div><strong>${escapeHtml(s.run_name)}</strong> <span class="muted">(${escapeHtml(s.product_key)} · ${escapeHtml(s.source_kind)})</span>
          ${s.run_id !== s.run_name ? '<div class="muted">' + escapeHtml(s.output_dir) + '</div>' : ''}
        </div>
        <div class="row">
          <span class="badge info">${escapeHtml(s.skill_used || 'unknown')}</span>
          <span class="badge ${s.needs_human_review ? 'dlq' : 'ok'}">${s.needs_human_review ? 'DLQ 待审校' : '已通过'}</span>
        </div>
      </div>
      <div class="imgs">
        <div class="img-box" id="preview-${escapeAttr(s.run_id)}" ${s.vector_preview_url ? '' : 'hidden'}>
          <img ${s.vector_preview_url ? 'src="' + escapeAttr(s.vector_preview_url) + '?t=' + Date.now() + '"' : ''} />
          矢量重排预览
        </div>
        ${imgs || '<span class="muted">无原始成品图</span>'}
      </div>
      <div class="muted">${escapeHtml(s.review_blocked_reason || s.review_note || '')}</div>
      ${conflicts.length ? `<div>
        ${conflicts.map(([key, pair]) => `<strong>${escapeHtml(key)}</strong>
          <pre class="diff">任务记录　${escapeHtml(JSON.stringify(pair.checkpoint))}\n文案文件　${escapeHtml(JSON.stringify(pair.artifact))}</pre>`).join('')}
        ${s.draft_allowed ? `<button class="btn secondary" data-run="${escapeAttr(s.run_id)}" onclick="saveSku(this.dataset.run, false, true)">采纳文案文件并保存草稿</button>` : ''}
      </div>` : `
      <label>韩语标题 (ai_title_ko)</label>
      <input id="title-ko-${escapeAttr(s.run_id)}" value="${escapeAttr(tf.ai_title_ko || '')}" />
      <label>中文标题 (ai_title_zh)</label>
      <input id="title-zh-${escapeAttr(s.run_id)}" value="${escapeAttr(tf.ai_title_zh || '')}" />
      <label>韩语主图标题 / 副标题 (用于 Track A 零成本矢量重排)</label>
      <div class="row">
        <input style="flex:1" id="hero-h-${escapeAttr(s.run_id)}" value="${escapeAttr(tf.ai_hero_headline_ko || '')}" />
        <input style="flex:1" id="hero-s-${escapeAttr(s.run_id)}" value="${escapeAttr(tf.ai_hero_subheadline_ko || '')}" />
      </div>
      <label>韩语商品摘要 (ai_summary_ko)</label>
      <textarea id="sum-ko-${escapeAttr(s.run_id)}">${escapeHtml(tf.ai_summary_ko || '')}</textarea>
      <div class="row">
        <input style="flex:1" id="evolve-key-${escapeAttr(s.run_id)}" placeholder="可选: 上报 L4 自进化模式键，如 HUMAN_BANNED_TERM:최고급" />
      </div>
      <div class="row">
        <button class="btn ok" ${s.review_blocked_reason ? 'disabled' : ''} data-run="${escapeAttr(s.run_id)}" onclick="saveSku(this.dataset.run)">保存修改并标记验收</button>
        ${s.draft_allowed ? `<button class="btn secondary" data-run="${escapeAttr(s.run_id)}" onclick="saveSku(this.dataset.run, false)">保存草稿</button>` : ''}
        <button class="btn secondary" data-run="${escapeAttr(s.run_id)}" onclick="rerenderVector(this.dataset.run)">一键 Track A 矢量重排 (0成本)</button>
      </div>`}
    </div>`;
  }).join('') + '</div>';
}
function escapeHtml(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function escapeAttr(s){return escapeHtml(s).replace(/"/g,'&quot;').replace(/'/g,'&#39;');}
function switchTab(t, el){
  currentTab = t;
  document.querySelectorAll('.tab').forEach(b=>b.classList.remove('active'));
  el.classList.add('active');
  loadData();
}
async function saveSku(runId, approve = true, adopt = false){
  const body = {
    revision: document.getElementById('card-'+runId).dataset.revision,
    mark_approved: approve,
    accept_copy_artifact: adopt,
  };
  if (!adopt) {
    const fields = {
      ai_title_ko: 'title-ko-', ai_title_zh: 'title-zh-', ai_summary_ko: 'sum-ko-',
      ai_hero_headline_ko: 'hero-h-', ai_hero_subheadline_ko: 'hero-s-',
    };
    for (const [key, prefix] of Object.entries(fields)) {
      const field = document.getElementById(prefix+runId);
      const initial = field.tagName === 'INPUT' ? field.defaultValue.replace(/[\r\n]/g, '') : field.defaultValue;
      if (field.value !== initial) body[key] = field.value;
    }
    body.evolve_pattern_key = document.getElementById('evolve-key-'+runId).value || null;
  }
  const r = await fetch('/api/skus/'+encodeURIComponent(runId)+'/review', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  if(!r.ok){ alert('保存失败 ' + await r.text()); return; }
  loadData();
}
async function rerenderVector(runId){
  const body = {
    revision: document.getElementById('card-'+runId).dataset.revision,
    headline_ko: document.getElementById('hero-h-'+runId).value,
    subheadline_ko: document.getElementById('hero-s-'+runId).value,
    position: 'auto',
  };
  const r = await fetch('/api/skus/'+encodeURIComponent(runId)+'/vector-rerender', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  if(!r.ok){ alert('重排失败: ' + await r.text()); return; }
  const preview = document.getElementById('preview-'+runId);
  const result = await r.json();
  preview.querySelector('img').src = result.vector_preview_url + '?t=' + Date.now();
  preview.hidden = false;
}
async function scanProposals(){
  await fetch('/api/skills/proposals/scan', {method:'POST'});
  loadData();
}
async function reviewProposal(pid, action){
  await fetch('/api/skills/proposals/'+encodeURIComponent(pid)+'/'+encodeURIComponent(action), {method:'POST'});
  loadData();
}
async function reviewGenome(gid, action){
  await fetch('/api/harness/genomes/'+encodeURIComponent(gid)+'/'+encodeURIComponent(action), {method:'POST'});
  loadData();
}
async function rollbackModel(mk){
  const r = await fetch('/api/harness/rollback/'+encodeURIComponent(mk), {method:'POST'});
  if(!r.ok){ alert('回滚失败: ' + await r.text()); return; }
  loadData();
}
function selectMemoryProject(pid){
  selectedMemoryProject = pid;
  loadData();
}
async function writeProjectMemory(){
  const pids = (document.getElementById('pm-projects').value || '').split(',').map(s=>s.trim()).filter(Boolean);
  const tags = (document.getElementById('pm-tags').value || '').split(',').map(s=>s.trim()).filter(Boolean);
  const body = {
    project_ids: pids,
    category: document.getElementById('pm-category').value,
    memory_key: (document.getElementById('pm-key').value || '').trim() || null,
    title: (document.getElementById('pm-title').value || '').trim(),
    importance: parseFloat(document.getElementById('pm-imp').value || '0.85'),
    tags: tags,
    content: (document.getElementById('pm-content').value || '').trim(),
  };
  const r = await fetch('/api/memories/projects/write', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  if(!r.ok){ alert('写入失败: ' + await r.text()); return; }
  if(pids.length) selectedMemoryProject = pids[0];
  loadData();
}
async function archiveProjectMemory(pid, mid){
  const r = await fetch('/api/memories/projects/'+encodeURIComponent(pid)+'/archive', {
    method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({memory_id: mid})
  });
  if(!r.ok){ alert('归档失败: ' + await r.text()); return; }
  loadData();
}
async function testMultiProjectRecall(){
  const pids = (document.getElementById('pm-recall-pids').value || '').trim();
  const q = (document.getElementById('pm-recall-q').value || '').trim();
  const out = document.getElementById('pm-recall-out');
  const r = await fetch('/api/memories/projects-recall?project_ids='+encodeURIComponent(pids)+'&query='+encodeURIComponent(q));
  if(!r.ok){ out.textContent = '召回失败: ' + await r.text(); return; }
  const data = await r.json();
  out.textContent = (data.context_block || '(无命中记忆)') + '\n\n--- conflicts_resolved ---\n' + JSON.stringify(data.conflicts_resolved || [], null, 2);
}
loadData();
</script>
</body>
</html>
"""


def create_review_app(
    outputs_roots: List[Path],
    db_path: Path,
    skills_root: Path,
    threads_root: Optional[Path] = None,
    thread_orchestrator: Optional[ThreadOrchestrator] = None,
    harness_archive_root: Optional[Path] = None,
    project_memory_store: Optional[ProjectMemoryStore] = None,
) -> FastAPI:
    registry = SkillRegistry(skills_root)
    memory_store = LongTermMemoryStore(db_path)
    if project_memory_store is not None:
        project_memory = project_memory_store
    elif (
        thread_orchestrator is not None
        and getattr(thread_orchestrator, "orchestrator", None) is not None
        and getattr(thread_orchestrator.orchestrator, "project_memory", None) is not None
    ):
        project_memory = thread_orchestrator.orchestrator.project_memory
    else:
        project_memory = ProjectMemoryStore(db_path, export_root=db_path.parent / "project_memories")
    evolver = SkillSelfEvolver(db_path, registry)
    harness_archive = HarnessArchive(harness_archive_root or (db_path.parent / "harness_archive"))
    harness_archive.ensure_baseline()
    session_store = (
        thread_orchestrator.store
        if thread_orchestrator is not None
        else ThreadSessionStore(threads_root or (db_path.parent / "threads"))
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        await memory_store.init_schema()
        await project_memory.init_schema()
        await evolver.init_schema()
        yield

    app = FastAPI(title="public_agent Review Console", version="0.3.0", lifespan=_lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return REVIEW_CONSOLE_HTML

    @app.get("/api/skus")
    async def list_skus(filter: str = "all") -> Dict[str, Any]:
        checkpoints = _discover_checkpoints(outputs_roots)
        skus = []
        for rid, path in checkpoints.items():
            try:
                skus.append(_load_sku_summary(rid, path))
            except (HTTPException, OSError, ValueError) as exc:
                # One partially written file must not hide unrelated SKUs.
                skus.append({
                    "run_id": rid, "run_name": path.parent.name, "output_dir": str(path.parent),
                    "needs_human_review": True, "unreadable": True,
                    "review_blocked_reason": exc.detail if isinstance(exc, HTTPException) else "无法读取任务文件",
                })
        if filter == "dlq":
            skus = [s for s in skus if s["needs_human_review"]]
        elif filter == "passed":
            skus = [s for s in skus if not s["needs_human_review"]]
        return {"total": len(skus), "skus": skus}

    @app.get("/api/skus/{run_id}/asset/{rel_path:path}")
    async def get_asset(run_id: str, rel_path: str) -> FileResponse:
        base_dir = _checkpoint_for(outputs_roots, run_id).parent
        target = (base_dir / rel_path).resolve()
        try:
            contained = os.path.commonpath([str(base_dir), str(target)]) == str(base_dir)
        except ValueError:
            contained = False
        if not contained or not target.exists() or not target.is_file():
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(target)

    @app.post("/api/skus/{run_id}/review")
    async def save_review(run_id: str, req: HumanReviewUpdateRequest) -> Dict[str, Any]:
        target_file = _checkpoint_for(outputs_roots, run_id)
        # Serialize the read/check/replace sequence across console workers using
        # the same SQLite store. Release before recording the evolution signal.
        async with aiosqlite.connect(memory_store.db_path) as db:
            await db.execute("BEGIN IMMEDIATE")
            payload, _, fields, previous = _read_checkpoint(target_file, req.revision)
            blocked_reason = _review_blocked_reason(target_file, payload, draft=not req.mark_approved)
            if blocked_reason:
                raise HTTPException(status_code=409, detail=blocked_reason)

            changes = {k: v for k, v in req.model_dump(exclude_none=True).items() if k.startswith("ai_")}
            if req.accept_copy_artifact and (not req.revision or req.mark_approved or changes or fields is None):
                raise HTTPException(status_code=409, detail="采纳文件版本时须提供当前版本号并单独保存为草稿")
            if "review_note" in req.model_fields_set:
                payload["review_note"] = req.review_note
            if target_file.name == "orchestrator_result.json":
                before = dict(_dag_copy_output(payload) or {})
                _update_dag_copy(target_file, payload, changes, fields, req.accept_copy_artifact)
                if payload.get("blocked_tasks"):
                    _save_blocked_copy_draft(target_file, payload, before, previous)
            elif changes:
                payload.setdefault("ai_text_fields", {}).update(changes)

            payload["needs_human_review"] = not req.mark_approved
            payload["human_reviewed"] = req.mark_approved

            _replace_json(target_file, payload)

        signal_count = 0
        if req.evolve_pattern_key:
            skill_name = payload.get("skill_used") or "kr-coupang-hair-accessories"
            sku_key = payload.get("product_key") or target_file.parent.name
            signal_count = await memory_store.record_evolve_signal(
                skill_name=skill_name,
                pattern_key=req.evolve_pattern_key,
                description=req.review_note or f"Human review edit on {sku_key}: {req.evolve_pattern_key}",
                sku_key=sku_key,
            )

        return {"status": "saved", "run_id": run_id, "evolve_signal_count": signal_count}

    @app.post("/api/skus/{run_id}/vector-rerender")
    async def vector_rerender(run_id: str, req: VectorRerenderRequest) -> Dict[str, Any]:
        checkpoint = _checkpoint_for(outputs_roots, run_id)
        _read_checkpoint(checkpoint, req.revision)
        run_dir = checkpoint.parent
        preview = _PREVIEWS[checkpoint.name]
        img_dir = run_dir / "ai_images"
        base_path: Optional[Path] = None
        if req.base_image_rel:
            base_dir = run_dir.resolve()
            cand_path = (base_dir / req.base_image_rel).resolve()
            try:
                contained = os.path.commonpath([str(base_dir), str(cand_path)]) == str(base_dir)
            except ValueError:
                contained = False
            if not contained:
                raise HTTPException(status_code=400, detail="Invalid base_image_rel outside run directory")
            base_path = cand_path
        else:
            for cand in ("hero_clean_raw.png", "scene_base.png", "lifestyle_scene_raw.png"):
                if (img_dir / cand).exists():
                    base_path = img_dir / cand
                    break
            if base_path is None and img_dir.exists():
                pngs = sorted(p for p in img_dir.glob("*.png") if p.name not in _PREVIEWS.values())
                if pngs:
                    base_path = pngs[0]

        if not base_path or not base_path.is_file():
            raise HTTPException(status_code=400, detail="No base PNG image available for vector re-render")

        out_path = img_dir / preview
        if base_path.resolve().name in _PREVIEWS.values():
            raise HTTPException(status_code=400, detail="请选择原始底图")
        res = render_korean_vector_overlay(
            base_image_path=base_path,
            output_path=out_path,
            headline_ko=req.headline_ko,
            subheadline_ko=req.subheadline_ko,
            position=req.position,
        )
        return {"status": "rendered", "vector_preview_url": f"/api/skus/{run_id}/asset/ai_images/{preview}", **res}

    @app.get("/api/skills/proposals")
    async def list_proposals(status: Optional[str] = None) -> Dict[str, Any]:
        props = await evolver.list_proposals(status=status)
        return {"proposals": [p.model_dump() for p in props]}

    @app.post("/api/skills/proposals/scan")
    async def scan_proposals(min_samples: int = 3) -> Dict[str, Any]:
        created = await evolver.scan_and_propose(min_samples=min_samples)
        return {"created": [p.model_dump() for p in created]}

    @app.post("/api/skills/proposals/{proposal_id}/approve")
    async def approve_proposal(proposal_id: str) -> Dict[str, Any]:
        try:
            prop = await evolver.approve_proposal(proposal_id)
            return {"proposal": prop.model_dump()}
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/skills/proposals/{proposal_id}/reject")
    async def reject_proposal(proposal_id: str) -> Dict[str, Any]:
        try:
            prop = await evolver.reject_proposal(proposal_id)
            return {"proposal": prop.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- P1 Multi-Turn Thread Session & Real-Time SSE Streaming APIs ---
    @app.get("/api/threads")
    async def list_threads() -> Dict[str, Any]:
        return {"threads": session_store.list_threads()}

    @app.get("/api/threads/{thread_id}")
    async def get_thread(thread_id: str) -> Dict[str, Any]:
        try:
            return session_store.load(thread_id).model_dump()
        except FileNotFoundError:
            raise HTTPException(status_code=404, detail=f"Thread not found: {thread_id}")

    @app.post("/api/threads/turn")
    async def run_thread_turn(req: ThreadTurnRequest) -> Dict[str, Any]:
        if thread_orchestrator is None:
            raise HTTPException(status_code=503, detail="ThreadOrchestrator not attached to Review Console")
        try:
            return await thread_orchestrator.run_turn(
                user_prompt=req.user_prompt,
                thread_id=req.thread_id,
                product_json_path=req.product_json_path,
                main_image_path=req.main_image_path,
                extra_reference_images=req.extra_reference_images,
                allow_ask_human=req.allow_ask_human,
                user_override_note=req.user_override_note,
                project_ids=req.project_ids,
                write_project_ids=req.write_project_ids,
                auto_write_project_lesson=req.auto_write_project_lesson,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/threads/{thread_id}/resume")
    async def resume_thread_turn(thread_id: str, req: ThreadResumeRequest) -> Dict[str, Any]:
        if thread_orchestrator is None:
            raise HTTPException(status_code=503, detail="ThreadOrchestrator not attached to Review Console")
        try:
            return await thread_orchestrator.resume_turn(thread_id=thread_id, human_answers=req.human_answers)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/threads/{thread_id}/events")
    async def stream_thread_events(thread_id: str, replay: bool = True) -> StreamingResponse:
        if thread_orchestrator is None:
            raise HTTPException(status_code=503, detail="ThreadOrchestrator not attached to Review Console")
        try:
            session_store.state_path(thread_id)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        bus = thread_orchestrator.get_event_bus(thread_id)
        return StreamingResponse(bus.subscribe_sse(replay_history=replay), media_type="text/event-stream")

    # --- RSI Harness Archive & Base Model Upgrade HITL Governance APIs ---
    @app.get("/api/harness/genomes")
    async def list_harness_genomes(status: Optional[str] = None) -> Dict[str, Any]:
        genomes = harness_archive.list_genomes(status=status)  # type: ignore[arg-type]
        frontier_ids = [g.genome_id for g in harness_archive.pareto_frontier()]
        return {
            "total": len(genomes),
            "pareto_frontier_ids": frontier_ids,
            "active_bindings": harness_archive.get_bindings(),
            "genomes": [g.model_dump() for g in genomes],
        }

    @app.get("/api/harness/fingerprints")
    async def list_model_fingerprints() -> Dict[str, Any]:
        fps = harness_archive.list_fingerprints()
        return {"total": len(fps), "fingerprints": [f.model_dump() for f in fps]}

    @app.post("/api/harness/genomes/{genome_id}/approve")
    async def approve_harness_genome(genome_id: str, model_key: Optional[str] = None) -> Dict[str, Any]:
        try:
            g = harness_archive.approve_genome(genome_id, model_key=model_key)
            return {"status": "approved", "genome": g.model_dump(), "active_bindings": harness_archive.get_bindings()}
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/harness/genomes/{genome_id}/reject")
    async def reject_harness_genome(genome_id: str, reason: str = "") -> Dict[str, Any]:
        try:
            g = harness_archive.reject_genome(genome_id, reason=reason)
            return {"status": "rejected", "genome": g.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/harness/rollback/{model_key}")
    async def rollback_harness_genome(model_key: str) -> Dict[str, Any]:
        try:
            g = harness_archive.rollback_genome(model_key)
            return {"status": "rolled_back", "active_genome": g.model_dump(), "active_bindings": harness_archive.get_bindings()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- Memory Center (Plaintext Project + L2 Semantic + L3 Episodic Views) ---
    @app.get("/api/memories/overview")
    async def memories_overview() -> Dict[str, Any]:
        views = await memory_store.export_markdown_views()
        sem_items = await memory_store.list_semantic_memories(include_pending=True)
        epi_items = await memory_store.list_episodic_cases(limit=120)
        projects = await project_memory.list_projects(sync_disk_edits=True)
        sem_path = Path(views["semantic_md"])
        epi_path = Path(views["episodic_md"])
        return {
            "projects": projects,
            "semantic_count": len(sem_items),
            "semantic_md_path": str(sem_path),
            "semantic_md_content": sem_path.read_text(encoding="utf-8") if sem_path.is_file() else "",
            "episodic_count": len(epi_items),
            "episodic_md_path": str(epi_path),
            "episodic_md_content": epi_path.read_text(encoding="utf-8") if epi_path.is_file() else "",
        }

    @app.get("/api/memories/projects")
    async def list_memory_projects() -> Dict[str, Any]:
        return {"projects": await project_memory.list_projects(sync_disk_edits=True)}

    @app.get("/api/memories/projects/{project_id}")
    async def get_memory_project(project_id: str) -> Dict[str, Any]:
        try:
            return await project_memory.get_project_markdown_info(project_id)
        except ProjectMemoryConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/memories/projects/write")
    async def write_memory_projects(req: ProjectMemoryWriteRequest) -> Dict[str, Any]:
        try:
            res = await project_memory.upsert_memory(
                project_ids=req.project_ids,
                content=req.content,
                category=req.category,
                title=req.title,
                memory_key=req.memory_key,
                tags=req.tags,
                importance=req.importance,
                source="human",
                author=req.author,
            )
            return res.model_dump()
        except ProjectMemoryConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.post("/api/memories/projects/{project_id}/archive")
    async def archive_memory_project_entry(
        project_id: str, req: ProjectMemoryArchiveRequest
    ) -> Dict[str, Any]:
        try:
            affected = await project_memory.archive_memory(
                project_id,
                memory_id=req.memory_id,
                memory_key=req.memory_key,
                actor=req.actor,
            )
            return {"status": "archived", "project_id": project_id, "affected": affected}
        except ProjectMemoryConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc))

    @app.get("/api/memories/projects-recall")
    async def recall_memory_projects(
        project_ids: str, query: str = "", top_k: int = 12
    ) -> Dict[str, Any]:
        pids = [p.strip() for p in (project_ids or "").split(",") if p.strip()]
        if not pids:
            raise HTTPException(status_code=400, detail="project_ids query parameter is required")
        try:
            res = await project_memory.recall_multi_project(
                pids, query=query, top_k=max(1, min(50, int(top_k)))
            )
            return res.model_dump()
        except ProjectMemoryConflict as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    return app
