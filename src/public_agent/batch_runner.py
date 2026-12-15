from __future__ import annotations

import asyncio
import hashlib
import json
import math
import sqlite3
from contextlib import closing, contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .coupang_pack import resolve_pack_image
from .orchestrator import DAGReActOrchestrator
from .planner import ExecutionPlan
from .runtime import DesignAgentRuntime
from .schemas import TypographyMode, utc_now_iso
from .tools.model_router import CostAccumulator


@dataclass
class BatchSKUItem:
    sku_id: str
    product_json_path: Path
    main_image_path: Optional[Path] = None
    user_prompt: Optional[str] = None
    user_context: Optional[Dict[str, Any]] = None
    target_segment_id: Optional[str] = None


def discover_product_packs(packs_root: str | Path) -> List[BatchSKUItem]:
    """Scan a directory tree for korea-ecommerce-product-pack-v1 folders containing product.json."""
    root = Path(packs_root).expanduser().resolve()
    items: List[BatchSKUItem] = []
    for pj in sorted(root.rglob("product.json")):
        sku_id = pj.parent.name
        items.append(BatchSKUItem(sku_id=sku_id, product_json_path=pj))
    return items


_MANIFEST = "batch_manifest.json"
_LOCK = ".batch.lock"


@contextmanager
def _batch_lease(root: Path):
    # One manifest per root. SQLite releases the lock on process exit, unlike
    # the pending markers, which must survive an interrupted batch.
    with closing(sqlite3.connect(root / _LOCK, timeout=0)) as db:
        try:
            db.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError("Cannot acquire batch output lock; use a separate output root or retry") from exc
        yield


def _checkpoint_version(path: Path):
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_ino, stat.st_mtime_ns, stat.st_size


_MEDIA_TOOLS = {
    "generate_image", "edit_image", "touch_edit", "render_vector_overlay",
    "semantic_ocr_text_edit", "generate_video", "comfy_layer_separation",
}


def _nonempty_file(value: Any, directory: Path) -> bool:
    if not isinstance(value, str) or not value.strip():
        return False
    try:
        path = directory / value
        return path.is_file() and path.stat().st_size > 0
    except (OSError, ValueError):
        return False


def _deliverables_available(directory: Path, data: Dict[str, Any]) -> bool:
    outputs = data.get("task_outputs") or {}
    plan = data.get("plan") or {}
    if not isinstance(outputs, dict) or not isinstance(plan, dict):
        return False
    # Verify final outputs, not source references, intermediate attempts or QA files.
    tasks = plan.get("tasks") or []
    if not isinstance(tasks, list):
        return False
    references = set()
    for task in tasks:
        if not isinstance(task, dict):
            return False
        tool, task_id = task.get("tool_name"), task.get("task_id")
        if not isinstance(tool, str) or not isinstance(task_id, str):
            return False
        if tool == "curate_references":
            references.add(task_id)
            continue
        if tool in _MEDIA_TOOLS:
            field = "path"
        elif tool in ("generate_text_artifact", "generate_korean_copy"):
            field = "artifact_path"
        else:
            continue
        output = outputs.get(task_id)
        if not isinstance(output, dict) or not output.get(field):
            return False
    for task_id, output in outputs.items():
        if not isinstance(output, dict):
            return False
        if task_id in references:
            continue
        if output.get("path") and not _nonempty_file(output["path"], directory):
            return False
        paths = output.get("output_paths") or []
        if not isinstance(paths, list) or any(not _nonempty_file(p, directory) for p in paths):
            return False
        if not output.get("artifact_path"):
            continue
        if not _nonempty_file(output["artifact_path"], directory):
            return False
    return _copy_in_sync(directory, data)


def _copy_in_sync(directory: Path, data: Dict[str, Any]) -> bool:
    outputs = data.get("task_outputs") or {}
    if not isinstance(outputs, dict):
        return False
    for output in outputs.values():
        if not isinstance(output, dict) or not output.get("artifact_path"):
            continue
        text = {k: v for k, v in output.items() if k.startswith("ai_") or k in ("platform", "product_id")}
        if not any(k.startswith("ai_") for k in text):
            continue
        artifact = directory / "copy_fields.json"
        try:
            if artifact.is_symlink() or (directory / output["artifact_path"]).resolve() != artifact.resolve():
                return False
            saved = json.loads(artifact.read_bytes())
        except (OSError, RuntimeError, TypeError, ValueError):
            return False
        if not isinstance(saved, dict) or any(saved.get(k) != v for k, v in text.items()):
            return False
    return True


def _bound_signature(fingerprint: str, checkpoint: Path) -> str:
    # Bind the sidecar to the generated result. Only exclude fields that the
    # review console edits in place, so a human approval can still be resumed.
    data = json.loads(checkpoint.read_bytes())
    for key in ("needs_human_review", "human_reviewed", "review_note", "ai_text_fields"):
        data.pop(key, None)
    for output in (data.get("task_outputs") or {}).values():
        if isinstance(output, dict):
            for key in list(output):
                if key.startswith("ai_"):
                    del output[key]
    return hashlib.sha256(json.dumps([fingerprint, data], sort_keys=True).encode()).hexdigest()


def _policy_config(engine: Any) -> Dict[str, Any]:
    policy = {"quality_tier": getattr(engine, "quality_tier", None)}
    for key in ("auto_judge", "text_auto_judge", "video_auto_judge"):
        registry = getattr(getattr(engine, key, None), "registry", None)
        if registry is not None:
            policy[key] = [op.model_dump(mode="json") for op in registry.list_operators()]
    skills = getattr(engine, "skills", None)
    if skills is not None:
        policy["skills"] = skills.list_index()
    # Match the orchestrator's hot reload instead of hashing a cached genome.
    genome = getattr(engine, "_pinned_harness_genome", None)
    if genome is None:
        archive = getattr(engine, "harness_archive", None)
        genome = (archive.get_active_genome(getattr(engine, "image_model", None) or "default")
                  if archive is not None else getattr(engine, "harness_genome", None))
    if genome is not None:
        policy["harness"] = genome.fingerprint_hash()
    return policy


def _input_digest(item: BatchSKUItem, engine: Any, options: Dict[str, Any]) -> str:
    product = Path(item.product_json_path).expanduser().resolve()
    raw = json.loads(product.read_bytes()) if product.is_file() else None
    image = Path(item.main_image_path).expanduser().resolve() if item.main_image_path else None
    if isinstance(raw, dict) and (image is None or not image.is_file()):
        image = resolve_pack_image(product, raw, None)
    config = {
        key: getattr(engine, key, None)
        for key in ("llm_model", "planner_model", "text_model", "text_judge_model", "vlm_model",
                    "image_model", "video_model", "fallback_image_models", "use_openai_tool_calling")
    }
    inputs = {"product": raw, "options": options, "models": config, "policy": _policy_config(engine)}
    digest = hashlib.sha256(json.dumps(inputs, sort_keys=True, default=str).encode())
    if image is not None and image.is_file():
        digest.update(b"\0")
        with image.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
    return digest.hexdigest()


class AsyncBatchRunner:
    """Native Async Multi-SKU Batch Orchestrator (checkpoint-resumable + USD budget circuit breaker + DLQ routing).

    Supports:
    - Primary mode (`orchestrator=DAGReActOrchestrator`): full Dynamic DAG + Multimodal SOP (Text/Image/Video) +
      Harness Genome + Pluggable Auto-Judge + USD admission limit based on recorded costs.
    - Legacy mode (`runtime=DesignAgentRuntime`): preserved for backward compatibility with existing callers.
    """

    def __init__(
        self,
        runtime: Optional[DesignAgentRuntime] = None,
        output_root: str | Path = "data/batch_outputs",
        max_concurrency: int = 3,
        *,
        orchestrator: Optional[DAGReActOrchestrator] = None,
        max_budget_usd: Optional[float] = None,
    ) -> None:
        if orchestrator is None and runtime is None:
            raise ValueError("AsyncBatchRunner requires either `orchestrator` or `runtime`.")
        if max_budget_usd is not None:
            if not math.isfinite(max_budget_usd) or max_budget_usd < 0:
                raise ValueError("max_budget_usd must be finite and non-negative.")
            if orchestrator is None and max_budget_usd > 0:
                raise ValueError("A positive max_budget_usd requires an orchestrator with cost tracking.")
        self.orchestrator = orchestrator
        self.runtime = runtime
        self._checkpoint_name = "orchestrator_result.json" if orchestrator is not None else "ai_fields.json"
        self._pending_name = f".{self._checkpoint_name}.pending"
        self.output_root = Path(output_root).expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.max_concurrency = max(1, max_concurrency)
        self.max_budget_usd = max_budget_usd

    def _is_already_passed(
        self, sku_out_dir: Path, prompt: Optional[str] = None, product_path: Optional[Path] = None
    ) -> bool:
        # An engine may write its result before its final persistence steps fail.
        if (sku_out_dir / self._pending_name).exists():
            return False
        try:
            data = json.loads((sku_out_dir / self._checkpoint_name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict) or data.get("needs_human_review") is not False or data.get("blocked_tasks"):
            return False
        if product_path and data.get("product_key"):
            try:
                raw = json.loads(Path(product_path).read_bytes())
            except (OSError, ValueError):
                return False
            if isinstance(raw, dict) and raw.get("product_id"):
                key = f"{raw.get('platform') or 'coupang'}:{raw['product_id']}:{raw.get('item_id') or '0'}"
                if key != data["product_key"]:
                    return False
        if self.orchestrator is None:
            return True
        return (
            data.get("status") == "completed"
            and (prompt is None or data.get("user_prompt", prompt) == prompt)
            and _deliverables_available(sku_out_dir, data)
        )

    async def run_batch(
        self,
        items: List[BatchSKUItem],
        typography_mode: TypographyMode = TypographyMode.TRACK_A_VECTOR,
        generate_images: bool = True,
        generate_video: bool = False,
        force: bool = False,
        user_prompt: str = "Generate Coupang-compliant Korean listing copy and visual assets.",
        plan_builder: Optional[Callable[[BatchSKUItem], ExecutionPlan]] = None,
        enable_progressive_routing: bool = True,
        enable_item_understanding: bool = False,
        enable_user_profiling: bool = False,
    ) -> Dict[str, Any]:
        sem = asyncio.Semaphore(self.max_concurrency)
        spent_usd = 0.0
        budget_halted = False
        started_at = utc_now_iso()
        active: Dict[Path, CostAccumulator] = {}

        # Validate the whole batch before starting any billable work.
        destinations: Dict[Path, BatchSKUItem] = {}
        for item in items:
            if not item.sku_id or "/" in item.sku_id or "\\" in item.sku_id or item.sku_id in (".", ".."):
                raise ValueError(f"Unsafe sku_id for batch output directory: '{item.sku_id}'")
            sku_dir = (self.output_root / item.sku_id).resolve()
            if sku_dir.parent != self.output_root:
                raise ValueError(f"Unsafe sku_id path traversal detected: '{item.sku_id}'")
            if sku_dir.name.casefold() in (_MANIFEST, _LOCK):
                raise ValueError(f"Reserved sku_id for batch output: '{item.sku_id}'")
            if sku_dir in destinations:
                raise ValueError(f"Duplicate SKU output directory: '{item.sku_id}'")
            destinations[sku_dir] = item

        async def _process_one(sku_dir: Path, item: BatchSKUItem) -> Dict[str, Any]:
            nonlocal spent_usd, budget_halted
            prompt = item.user_prompt or user_prompt
            signature = sku_dir / f".{self._checkpoint_name}.inputs.sha256"
            checkpoint = sku_dir / self._checkpoint_name
            pending = sku_dir / self._pending_name
            base = {"sku_id": item.sku_id, "output_dir": str(sku_dir), "cost_usd": 0.0}
            async with sem:
                legacy = not signature.exists()
                can_resume = not force and self._is_already_passed(
                    sku_dir, prompt, item.product_json_path
                )
                # Legacy runtime files have only their original metadata to compare.
                # An unsigned DAG result cannot attest to the active judge policy.
                if can_resume and legacy and self.orchestrator is None:
                    return {**base, "status": "skipped_passed"}
                if self.max_budget_usd is not None:
                    recorded = spent_usd + sum(c.total_cost_usd for c in active.values())
                    budget_halted = round(recorded, 12) >= self.max_budget_usd
                if budget_halted and not can_resume:
                    return {**base, "status": "skipped_budget_cap"}
                costs = CostAccumulator()
                active[sku_dir] = costs
                try:
                    if not can_resume:
                        # A divergent file can hold a newer manual edit. Leave the console
                        # usable for reconciliation instead of creating a pending run.
                        if (self.orchestrator is not None and not force and not pending.exists()
                                and checkpoint.is_file() and (sku_dir / "copy_fields.json").is_file()):
                            try:
                                prior = json.loads(checkpoint.read_bytes())
                            except ValueError:
                                prior = None
                            if isinstance(prior, dict) and not _copy_in_sync(sku_dir, prior):
                                raise ValueError("Review conflicting copy before resuming this SKU")
                        pending.touch()
                    if self.orchestrator is not None:
                        plan = plan_builder(item) if plan_builder is not None else None
                        fingerprint = _input_digest(item, self.orchestrator, {
                            "prompt": prompt, "plan": plan.model_dump(mode="json") if plan is not None else None,
                            "context": item.user_context, "segment": item.target_segment_id,
                            "routing": enable_progressive_routing, "understanding": enable_item_understanding,
                            "profiling": enable_user_profiling,
                        })
                    else:
                        fingerprint = _input_digest(item, self.runtime, {
                            "typography": typography_mode, "images": generate_images, "video": generate_video,
                        })
                    if can_resume:
                        if not legacy and signature.read_text(encoding="ascii") == _bound_signature(fingerprint, checkpoint):
                            return {**base, "status": "skipped_passed"}
                        if budget_halted:
                            return {**base, "status": "skipped_budget_cap"}
                        pending.touch()
                    previous = _checkpoint_version(checkpoint)
                    if self.orchestrator is not None:
                        res_dict = await self.orchestrator.execute_complex_prompt(
                            user_prompt=prompt,
                            product_json_path=item.product_json_path,
                            main_image_path=item.main_image_path,
                            output_dir=sku_dir,
                            prebuilt_plan=plan,
                            cost_accumulator=costs,
                            enable_progressive_routing=enable_progressive_routing,
                            user_context=item.user_context,
                            target_segment_id=item.target_segment_id,
                            enable_item_understanding=enable_item_understanding,
                            enable_user_profiling=enable_user_profiling,
                        )
                        # Use the same ledger on success and failure. A returned
                        # summary can also report costs from a custom orchestrator.
                        reported = float((res_dict.get("cost_summary") or {}).get("total_cost_usd", 0.0))
                        if not math.isfinite(reported) or reported < 0:
                            raise ValueError("Invalid total_cost_usd in orchestrator result")
                        costs.total_cost_usd = max(costs.total_cost_usd, reported)
                        status = res_dict.get("status")
                        finished = status in ("completed", "incomplete")
                        dlq = (
                            status != "completed"
                            or bool(res_dict.get("blocked_tasks"))
                            or res_dict.get("needs_human_review") is not False
                        )
                        final_verdicts = [
                            vs[-1] for vs in (res_dict.get("task_verdicts") or {}).values() if vs
                        ]
                        record = {
                            "sku_id": item.sku_id,
                            "product_key": res_dict.get("product_key", item.sku_id),
                            "status": "dlq_needs_review" if dlq else "passed",
                            "cost_usd": round(costs.total_cost_usd, 12),
                            "active_skills": res_dict.get("active_skills") or [],
                            "harness_genome_id": res_dict.get("harness_genome_id"),
                            "min_qc_score": min((float(v.get("score", 0.0)) for v in final_verdicts), default=1.0),
                            "output_dir": str(sku_dir),
                        }
                    else:
                        # Legacy DesignAgentRuntime path (preserved for backward compatibility)
                        assert self.runtime is not None
                        res = await self.runtime.run_product_enrichment(
                            product_json_path=item.product_json_path,
                            main_image_path=item.main_image_path,
                            output_dir=sku_dir,
                            typography_mode=typography_mode,
                            generate_images=generate_images,
                            generate_video=generate_video,
                        )
                        ai_data = json.loads((sku_dir / "ai_fields.json").read_text(encoding="utf-8"))
                        finished = True
                        dlq = ai_data.get("needs_human_review") is not False
                        record = {
                            "sku_id": item.sku_id,
                            "product_key": res.product_key,
                            "status": "dlq_needs_review" if dlq else "passed",
                            "cost_usd": 0.0,
                            "output_dir": str(sku_dir),
                            "images": len(res.generated_images),
                            "videos": len(res.generated_videos),
                            "min_qc_score": min((v.score for v in res.critic_verdicts), default=0.0),
                        }
                    # Release the writing marker for finalized drafts too. The status
                    # and blocked_tasks checks above still prevent a false pass.
                    if finished:
                        current = _checkpoint_version(checkpoint)
                        if previous is not None and current == previous:
                            raise RuntimeError("Engine returned without updating the previous checkpoint")
                        if current is None:
                            # A custom engine may return results without persisting them.
                            pending.unlink()
                        else:
                            pending.write_text(_bound_signature(fingerprint, checkpoint), encoding="ascii")
                            pending.replace(signature)
                    return record
                except Exception as exc:
                    return {
                        "sku_id": item.sku_id,
                        "status": "failed",
                        "cost_usd": round(costs.total_cost_usd, 12),
                        "error": f"{type(exc).__name__}: {exc}",
                        "output_dir": str(sku_dir),
                    }
                finally:
                    del active[sku_dir]
                    spent_usd = round(spent_usd + costs.total_cost_usd, 12)
                    if self.max_budget_usd is not None and spent_usd >= self.max_budget_usd:
                        budget_halted = True

        with _batch_lease(self.output_root):
            # Resolve aliases using this volume's actual case and Unicode rules.
            seen = set()
            for path in destinations:
                path.mkdir(exist_ok=True)
                stat = path.stat()
                identity = (stat.st_dev, stat.st_ino)
                if identity in seen:
                    raise ValueError(f"Duplicate SKU output directory: '{path.name}'")
                seen.add(identity)

            workers = [asyncio.create_task(_process_one(path, item)) for path, item in destinations.items()]
            try:
                records = await asyncio.gather(*workers)
            except BaseException:
                # Cancelling one child does not automatically cancel its siblings.
                # The lease must outlive their final writes and cancellation cleanup.
                for worker in workers:
                    worker.cancel()
                await asyncio.gather(*workers, return_exceptions=True)
                raise
            summary = {
                "engine": "DAGReActOrchestrator" if self.orchestrator is not None else "DesignAgentRuntime",
                "started_at": started_at,
                "finished_at": utc_now_iso(),
                "total": len(records),
                "passed": sum(1 for r in records if r["status"] == "passed"),
                "skipped_passed": sum(1 for r in records if r["status"] == "skipped_passed"),
                "dlq_needs_review": sum(1 for r in records if r["status"] == "dlq_needs_review"),
                "skipped_budget_cap": sum(1 for r in records if r["status"] == "skipped_budget_cap"),
                "failed": sum(1 for r in records if r["status"] == "failed"),
                "total_cost_usd": round(spent_usd, 12),
                "max_budget_usd": self.max_budget_usd,
                "budget_halted": budget_halted,
                "records": records,
            }
            (self.output_root / _MANIFEST).write_text(
                json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            return summary
