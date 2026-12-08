from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from contextlib import asynccontextmanager
from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel, Field

from .harness_genome import HarnessArchive
from .judge_rsi import JudgeArchive, JudgeCalibrationSample
from .memory import LongTermMemoryStore
from .orchestrator import ThreadOrchestrator
from .session import ThreadSessionStore
from .skill_engine import SkillRegistry
from .skill_evolver import SkillSelfEvolver
from .vector_layout import render_korean_vector_overlay


class HumanReviewUpdateRequest(BaseModel):
    ai_title_ko: Optional[str] = None
    ai_title_zh: Optional[str] = None
    ai_summary_ko: Optional[str] = None
    ai_selling_points_ko: Optional[List[str]] = None
    ai_hero_headline_ko: Optional[str] = None
    ai_hero_subheadline_ko: Optional[str] = None
    mark_approved: bool = True
    review_note: str = ""
    evolve_pattern_key: Optional[str] = Field(
        default=None,
        description="Optional recurring issue key to report to L4 Skill Self-Evolver (e.g. HUMAN_BANNED_TERM:최고급)",
    )
    judge_feedback_split: str = Field(
        default="train",
        description="Split ('train'|'holdout') when recording human-vs-AutoJudge disagreement samples.",
    )


class VectorRerenderRequest(BaseModel):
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


class ThreadResumeRequest(BaseModel):
    human_answers: Dict[str, str]


def _discover_run_dirs(outputs_roots: List[Path]) -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    for root in outputs_roots:
        if not root.exists():
            continue
        for marker in sorted(root.rglob("*.json")):
            if marker.name in ("ai_fields.json", "orchestrator_result.json"):
                run_dir = marker.parent
                run_id = run_dir.name
                if run_id not in found:
                    found[run_id] = run_dir
    return found


def _load_sku_summary(run_id: str, run_dir: Path) -> Dict[str, Any]:
    ai_file = run_dir / "ai_fields.json"
    orch_file = run_dir / "orchestrator_result.json"
    ev_file = run_dir / "evidence_fact_sheet.json"

    data: Dict[str, Any] = {}
    source_kind = "runtime"
    if ai_file.exists():
        data = json.loads(ai_file.read_text(encoding="utf-8"))
    elif orch_file.exists():
        source_kind = "orchestrator"
        raw = json.loads(orch_file.read_text(encoding="utf-8"))
        copy_out = (raw.get("task_outputs") or {}).get("copy_fields") or {}
        imgs = []
        for tid, out in (raw.get("task_outputs") or {}).items():
            if isinstance(out, dict) and out.get("path") and str(out["path"]).endswith((".png", ".jpg", ".webp")):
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
            "product_key": raw.get("product_key", run_id),
            "skill_used": raw.get("skill_used", ""),
            "active_skills": raw.get("active_skills") or ([raw.get("skill_used")] if raw.get("skill_used") else []),
            "skill_routing": raw.get("skill_routing") or {},
            "typography_mode": "dynamic_dag",
            "needs_human_review": raw.get("needs_human_review", False),
            "ai_text_fields": copy_out,
            "ai_images": imgs,
            "critic_summary": [v for vs in (raw.get("task_verdicts") or {}).values() for v in vs],
            "plan_summary": (raw.get("plan") or {}).get("plan_summary", ""),
        }

    evidence = json.loads(ev_file.read_text(encoding="utf-8")) if ev_file.exists() else {}

    # Convert image paths to console-served relative URLs
    images_out = []
    for img in data.get("ai_images") or []:
        p = Path(img.get("path", ""))
        rel = None
        if p.exists():
            try:
                rel = str(p.relative_to(run_dir))
            except ValueError:
                rel = p.name
        images_out.append({**img, "rel_path": rel, "url": f"/api/skus/{run_id}/asset/{rel}" if rel else None})

    # Find local raw images too (for instant zero-cost Track A vector re-render)
    raw_candidates = []
    img_dir = run_dir / "ai_images"
    if img_dir.exists():
        for f in sorted(img_dir.glob("*.png")):
            raw_candidates.append(f"ai_images/{f.name}")

    return {
        "run_id": run_id,
        "source_kind": source_kind,
        "product_key": data.get("product_key", run_id),
        "skill_used": data.get("skill_used", ""),
        "active_skills": data.get("active_skills") or ([data.get("skill_used")] if data.get("skill_used") else []),
        "skill_routing": data.get("skill_routing") or {},
        "typography_mode": data.get("typography_mode", ""),
        "needs_human_review": bool(data.get("needs_human_review", False)),
        "human_reviewed": bool(data.get("human_reviewed", False)),
        "review_note": data.get("review_note", ""),
        "plan_summary": data.get("plan_summary", ""),
        "ai_text_fields": data.get("ai_text_fields") or {},
        "ai_images": images_out,
        "raw_image_candidates": raw_candidates,
        "critic_summary": data.get("critic_summary") or [],
        "missing_fields": (evidence.get("forbidden_claims") or {}).get("missing_fields", []),
        "output_dir": str(run_dir),
    }


REVIEW_CONSOLE_HTML = """<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>aigc_agent · 轻量 SKU 审校与 Skill 自进化台</title>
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
  <h1>aigc_agent · 韩国电商 SKU 审校与 Skill 自进化台（无画布轻量版）</h1>
  <div class="tabs">
    <button class="tab active" onclick="switchTab('all', this)">全部 SKU</button>
    <button class="tab" onclick="switchTab('dlq', this)">待人工审校 (DLQ)</button>
    <button class="tab" onclick="switchTab('passed', this)">已通过</button>
    <button class="tab" onclick="switchTab('evolve', this)">L4 Skill 自进化提案</button>
    <button class="tab" onclick="switchTab('harness', this)">Harness RSI 基因与模型指纹</button>
  </div>
</header>
<main id="app">加载中...</main>
<script>
let currentTab = 'all';
async function loadData() {
  const app = document.getElementById('app');
  if (currentTab === 'harness') {
    const [gRes, fRes] = await Promise.all([fetch('/api/harness/genomes'), fetch('/api/harness/fingerprints')]);
    const gData = await gRes.json();
    const fData = await fRes.json();
    const bindings = gData.active_bindings || {};
    const bindHtml = Object.entries(bindings).map(([mk, gid]) =>
      `<div class="row" style="padding:6px 0;border-bottom:1px solid var(--border)">
        <span><strong>${escapeHtml(mk)}</strong> → <code>${escapeHtml(gid)}</code></span>
        <button class="btn secondary" onclick="rollbackModel('${escapeAttr(mk)}')">一键回滚上一版</button>
      </div>`
    ).join('') || '<div class="muted">暂无活跃绑定</div>';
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
          <strong>${p.skill_name} · ${p.pattern_key} → v${p.new_version}</strong>
          <span class="badge ${p.status==='approved'?'ok':(p.status==='rejected'?'dlq':'info')}">${p.status} (${p.sample_count} SKUs)</span>
        </div>
        <div class="muted">${p.proposed_rule}</div>
        <pre class="diff">${escapeHtml(p.unified_diff)}</pre>
        ${p.status==='pending' ? `<div class="row">
          <button class="btn ok" onclick="reviewProposal('${p.proposal_id}','approve')">审批并发布新版本 SKILL.md</button>
          <button class="btn danger" onclick="reviewProposal('${p.proposal_id}','reject')">驳回提案</button>
        </div>` : ''}
      </div>`).join(''));
    return;
  }
  const res = await fetch('/api/skus?filter=' + currentTab);
  const data = await res.json();
  if (!data.skus.length) { app.innerHTML = '<div class="card">当前筛选下暂无 SKU</div>'; return; }
  app.innerHTML = '<div class="grid">' + data.skus.map(s => {
    const tf = s.ai_text_fields || {};
    const imgs = (s.ai_images || []).map(im => `<div class="img-box">
      ${im.url ? `<img src="${im.url}?t=${Date.now()}" />` : ''}
      <div><strong>${im.role}</strong></div>
      <div class="muted">${im.model} · QC ${im.qc_passed?'✅':'❌'} ${im.qc_score}</div>
    </div>`).join('');
    return `<div class="card" id="card-${s.run_id}">
      <div class="row">
        <div><strong>${s.run_id}</strong> <span class="muted">(${s.product_key})</span></div>
        <div class="row">
          <span class="badge info">${s.skill_used || 'unknown'}</span>
          <span class="badge ${s.needs_human_review ? 'dlq' : 'ok'}">${s.needs_human_review ? 'DLQ 待审校' : '已通过'}</span>
        </div>
      </div>
      <div class="imgs">${imgs || '<span class="muted">无图片</span>'}</div>
      <label>韩语标题 (ai_title_ko)</label>
      <input id="title-ko-${s.run_id}" value="${escapeAttr(tf.ai_title_ko || '')}" />
      <label>中文标题 (ai_title_zh)</label>
      <input id="title-zh-${s.run_id}" value="${escapeAttr(tf.ai_title_zh || '')}" />
      <label>韩语主图标题 / 副标题 (用于 Track A 零成本矢量重排)</label>
      <div class="row">
        <input style="flex:1" id="hero-h-${s.run_id}" value="${escapeAttr(tf.ai_hero_headline_ko || '')}" />
        <input style="flex:1" id="hero-s-${s.run_id}" value="${escapeAttr(tf.ai_hero_subheadline_ko || '')}" />
      </div>
      <label>韩语商品摘要 (ai_summary_ko)</label>
      <textarea id="sum-ko-${s.run_id}">${escapeHtml(tf.ai_summary_ko || '')}</textarea>
      <div class="row">
        <input style="flex:1" id="evolve-key-${s.run_id}" placeholder="可选: 上报 L4 自进化模式键，如 HUMAN_BANNED_TERM:최고급" />
      </div>
      <div class="row">
        <button class="btn ok" onclick="saveSku('${s.run_id}')">保存修改并标记验收</button>
        <button class="btn secondary" onclick="rerenderVector('${s.run_id}')">一键 Track A 矢量重排 (0成本)</button>
      </div>
    </div>`;
  }).join('') + '</div>';
}
function escapeHtml(s){return String(s).replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}
function escapeAttr(s){return escapeHtml(s).replace(/"/g,'&quot;');}
function switchTab(t, el){
  currentTab = t;
  document.querySelectorAll('.tab').forEach(b=>b.classList.remove('active'));
  el.classList.add('active');
  loadData();
}
async function saveSku(runId){
  const body = {
    ai_title_ko: document.getElementById('title-ko-'+runId).value,
    ai_title_zh: document.getElementById('title-zh-'+runId).value,
    ai_summary_ko: document.getElementById('sum-ko-'+runId).value,
    ai_hero_headline_ko: document.getElementById('hero-h-'+runId).value,
    ai_hero_subheadline_ko: document.getElementById('hero-s-'+runId).value,
    mark_approved: true,
    evolve_pattern_key: document.getElementById('evolve-key-'+runId).value || null,
  };
  await fetch('/api/skus/'+runId+'/review', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  loadData();
}
async function rerenderVector(runId){
  const body = {
    headline_ko: document.getElementById('hero-h-'+runId).value,
    subheadline_ko: document.getElementById('hero-s-'+runId).value,
    position: 'auto',
  };
  const r = await fetch('/api/skus/'+runId+'/vector-rerender', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(body)});
  if(!r.ok){ alert('重排失败: ' + await r.text()); return; }
  loadData();
}
async function scanProposals(){
  await fetch('/api/skills/proposals/scan', {method:'POST'});
  loadData();
}
async function reviewProposal(pid, action){
  await fetch('/api/skills/proposals/'+pid+'/'+action, {method:'POST'});
  loadData();
}
async function reviewGenome(gid, action){
  await fetch('/api/harness/genomes/'+gid+'/'+action, {method:'POST'});
  loadData();
}
async function rollbackModel(mk){
  const r = await fetch('/api/harness/rollback/'+encodeURIComponent(mk), {method:'POST'});
  if(!r.ok){ alert('回滚失败: ' + await r.text()); return; }
  loadData();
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
    judge_archive_root: Optional[Path] = None,
) -> FastAPI:
    registry = SkillRegistry(skills_root)
    memory_store = LongTermMemoryStore(db_path)
    evolver = SkillSelfEvolver(db_path, registry)
    harness_archive = HarnessArchive(harness_archive_root or (db_path.parent / "harness_archive"))
    harness_archive.ensure_baseline()
    judge_archive = JudgeArchive(judge_archive_root or (db_path.parent / "judge_archive"))
    judge_archive.ensure_baseline()
    session_store = (
        thread_orchestrator.store
        if thread_orchestrator is not None
        else ThreadSessionStore(threads_root or (db_path.parent / "threads"))
    )

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        await memory_store.init_schema()
        await evolver.init_schema()
        yield

    app = FastAPI(title="aigc_agent Review Console", version="0.3.0", lifespan=_lifespan)

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return REVIEW_CONSOLE_HTML

    @app.get("/api/skus")
    async def list_skus(filter: str = "all") -> Dict[str, Any]:
        run_dirs = _discover_run_dirs(outputs_roots)
        skus = [_load_sku_summary(rid, rdir) for rid, rdir in run_dirs.items()]
        if filter == "dlq":
            skus = [s for s in skus if s["needs_human_review"]]
        elif filter == "passed":
            skus = [s for s in skus if not s["needs_human_review"]]
        return {"total": len(skus), "skus": skus}

    @app.get("/api/skus/{run_id}/asset/{rel_path:path}")
    async def get_asset(run_id: str, rel_path: str) -> FileResponse:
        run_dirs = _discover_run_dirs(outputs_roots)
        if run_id not in run_dirs:
            raise HTTPException(status_code=404, detail="SKU run not found")
        target = (run_dirs[run_id] / rel_path).resolve()
        if not str(target).startswith(str(run_dirs[run_id].resolve())) or not target.exists():
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(target)

    @app.post("/api/skus/{run_id}/review")
    async def save_review(run_id: str, req: HumanReviewUpdateRequest) -> Dict[str, Any]:
        run_dirs = _discover_run_dirs(outputs_roots)
        if run_id not in run_dirs:
            raise HTTPException(status_code=404, detail="SKU run not found")
        run_dir = run_dirs[run_id]
        ai_file = run_dir / "ai_fields.json"
        orch_file = run_dir / "orchestrator_result.json"

        target_file = ai_file if ai_file.exists() else orch_file
        if not target_file.exists():
            raise HTTPException(status_code=404, detail="No JSON output found for SKU")

        payload = json.loads(target_file.read_text(encoding="utf-8"))
        text_obj = (
            payload.setdefault("ai_text_fields", {})
            if target_file == ai_file
            else payload.setdefault("task_outputs", {}).setdefault("copy_fields", {})
        )
        for field in (
            "ai_title_ko",
            "ai_title_zh",
            "ai_summary_ko",
            "ai_selling_points_ko",
            "ai_hero_headline_ko",
            "ai_hero_subheadline_ko",
        ):
            val = getattr(req, field)
            if val is not None:
                text_obj[field] = val

        prev_needs_review = bool(payload.get("needs_human_review", False))
        if req.mark_approved:
            payload["needs_human_review"] = False
            payload["human_reviewed"] = True
        else:
            payload["needs_human_review"] = True
            payload["human_reviewed"] = True
        if req.review_note:
            payload["review_note"] = req.review_note

        target_file.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

        # Automatically capture Human vs Auto-Judge disagreements as Judge RSI Calibration Samples!
        judge_sample_recorded: Optional[str] = None
        auto_judge_passed = not prev_needs_review
        if auto_judge_passed != bool(req.mark_approved):
            source_kind = "review_console_fp" if (auto_judge_passed and not req.mark_approved) else "review_console_fn"
            img_candidate = ""
            arch_candidate = "hero_multi_item"
            for _tid, out in (payload.get("task_outputs") or {}).items():
                if isinstance(out, dict) and out.get("path"):
                    img_candidate = str(out["path"])
                    arch_candidate = str(out.get("judge_archetype") or arch_candidate)
                    break
            ref_candidate = ""
            for ref in payload.get("reference_ledger") or []:
                if isinstance(ref, dict) and ref.get("local_path"):
                    ref_candidate = str(ref["local_path"])
                    break
            if img_candidate:
                sample = judge_archive.record_calibration_sample(
                    JudgeCalibrationSample(
                        sample_id=f"rc_{run_id}_{source_kind}",
                        split="holdout" if req.judge_feedback_split == "holdout" else "train",
                        archetype=arch_candidate,
                        reference_image_path=ref_candidate or img_candidate,
                        generated_image_path=img_candidate,
                        task_goal=str(payload.get("user_prompt") or ""),
                        gt_pass=bool(req.mark_approved),
                        gt_tier=4 if req.mark_approved else 2,
                        human_note=req.review_note or f"Human review override ({source_kind}) on {run_id}",
                        source=source_kind,  # type: ignore[arg-type]
                    )
                )
                judge_sample_recorded = sample.sample_id

        signal_count = 0
        if req.evolve_pattern_key:
            skill_name = payload.get("skill_used") or "kr-coupang-hair-accessories"
            sku_key = payload.get("product_key") or run_id
            signal_count = await memory_store.record_evolve_signal(
                skill_name=skill_name,
                pattern_key=req.evolve_pattern_key,
                description=req.review_note or f"Human review edit on {sku_key}: {req.evolve_pattern_key}",
                sku_key=sku_key,
            )

        return {
            "status": "saved",
            "run_id": run_id,
            "evolve_signal_count": signal_count,
            "judge_calibration_sample_id": judge_sample_recorded,
        }

    @app.post("/api/skus/{run_id}/vector-rerender")
    async def vector_rerender(run_id: str, req: VectorRerenderRequest) -> Dict[str, Any]:
        run_dirs = _discover_run_dirs(outputs_roots)
        if run_id not in run_dirs:
            raise HTTPException(status_code=404, detail="SKU run not found")
        run_dir = run_dirs[run_id]
        img_dir = run_dir / "ai_images"
        base_path: Optional[Path] = None
        if req.base_image_rel:
            base_path = (run_dir / req.base_image_rel).resolve()
        else:
            for cand in ("hero_clean_raw.png", "scene_base.png", "lifestyle_scene_raw.png"):
                if (img_dir / cand).exists():
                    base_path = img_dir / cand
                    break
            if base_path is None and img_dir.exists():
                pngs = sorted(img_dir.glob("*.png"))
                if pngs:
                    base_path = pngs[0]

        if not base_path or not base_path.exists():
            raise HTTPException(status_code=400, detail="No base PNG image available for vector re-render")

        out_path = img_dir / "human_vector_rerender.png"
        res = render_korean_vector_overlay(
            base_image_path=base_path,
            output_path=out_path,
            headline_ko=req.headline_ko,
            subheadline_ko=req.subheadline_ko,
            position=req.position,
        )
        return {"status": "rendered", **res}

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
        return await thread_orchestrator.run_turn(
            user_prompt=req.user_prompt,
            thread_id=req.thread_id,
            product_json_path=req.product_json_path,
            main_image_path=req.main_image_path,
            extra_reference_images=req.extra_reference_images,
            allow_ask_human=req.allow_ask_human,
            user_override_note=req.user_override_note,
        )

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

    @app.post("/api/harness/rollback/{model_key}")
    async def rollback_harness_genome(model_key: str) -> Dict[str, Any]:
        try:
            g = harness_archive.rollback_genome(model_key)
            return {"status": "rolled_back", "active_genome": g.model_dump(), "active_bindings": harness_archive.get_bindings()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    # --- Judge RSI Archive & Human Calibration Governance APIs ---
    @app.get("/api/judge/genomes")
    async def list_judge_genomes(status: Optional[str] = None) -> Dict[str, Any]:
        genomes = judge_archive.list_genomes(status=status)  # type: ignore[arg-type]
        active = judge_archive.get_active_genome()
        return {
            "total": len(genomes),
            "active_judge_genome_id": active.judge_genome_id,
            "genomes": [g.model_dump() for g in genomes],
        }

    @app.post("/api/judge/genomes/{judge_genome_id}/approve")
    async def approve_judge_genome(judge_genome_id: str) -> Dict[str, Any]:
        try:
            g = judge_archive.approve_genome(judge_genome_id)
            return {"status": "approved", "judge_genome": g.model_dump()}
        except (KeyError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.post("/api/judge/genomes/{judge_genome_id}/reject")
    async def reject_judge_genome(judge_genome_id: str, reason: str = "") -> Dict[str, Any]:
        try:
            g = judge_archive.reject_genome(judge_genome_id, reason=reason)
            return {"status": "rejected", "judge_genome": g.model_dump()}
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc))

    @app.post("/api/judge/rollback")
    async def rollback_judge_genome() -> Dict[str, Any]:
        try:
            g = judge_archive.rollback_genome()
            return {"status": "rolled_back", "active_judge_genome": g.model_dump()}
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc))

    @app.get("/api/judge/calibration-samples")
    async def list_judge_calibration_samples(split: Optional[str] = None) -> Dict[str, Any]:
        samples = judge_archive.list_calibration_samples(split=split)  # type: ignore[arg-type]
        return {"total": len(samples), "samples": [s.model_dump() for s in samples]}

    return app
