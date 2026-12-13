from __future__ import annotations

import asyncio
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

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

    def _is_already_passed(self, sku_out_dir: Path) -> bool:
        # An engine may write its result before its final persistence steps fail.
        if (sku_out_dir / self._pending_name).exists():
            return False
        try:
            data = json.loads((sku_out_dir / self._checkpoint_name).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return False
        if not isinstance(data, dict) or data.get("needs_human_review") is not False:
            return False
        return self.orchestrator is None or data.get("status") == "completed"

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
            if sku_dir in destinations:
                raise ValueError(f"Duplicate SKU output directory: '{item.sku_id}'")
            destinations[sku_dir] = item

        async def _process_one(sku_dir: Path, item: BatchSKUItem) -> Dict[str, Any]:
            nonlocal spent_usd, budget_halted
            if not force and self._is_already_passed(sku_dir):
                return {
                    "sku_id": item.sku_id,
                    "status": "skipped_passed",
                    "cost_usd": 0.0,
                    "output_dir": str(sku_dir),
                }
            async with sem:
                # No await between admission and registration on this event loop.
                if self.max_budget_usd is not None:
                    recorded = spent_usd + sum(c.total_cost_usd for c in active.values())
                    budget_halted = round(recorded, 6) >= self.max_budget_usd
                if budget_halted:
                    return {
                        "sku_id": item.sku_id,
                        "status": "skipped_budget_cap",
                        "cost_usd": 0.0,
                        "output_dir": str(sku_dir),
                    }
                costs = CostAccumulator()
                active[sku_dir] = costs
                pending = sku_dir / self._pending_name
                try:
                    sku_dir.mkdir(parents=True, exist_ok=True)
                    pending.touch()
                    if self.orchestrator is not None:
                        plan = plan_builder(item) if plan_builder is not None else None
                        prompt = item.user_prompt or user_prompt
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
                        completed = res_dict.get("status") == "completed"
                        dlq = not completed or res_dict.get("needs_human_review") is not False
                        final_verdicts = [
                            vs[-1] for vs in (res_dict.get("task_verdicts") or {}).values() if vs
                        ]
                        record = {
                            "sku_id": item.sku_id,
                            "product_key": res_dict.get("product_key", item.sku_id),
                            "status": "dlq_needs_review" if dlq else "passed",
                            "cost_usd": round(costs.total_cost_usd, 6),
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
                        completed = True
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
                    # A completed DLQ item can still be approved in the review console.
                    if completed:
                        pending.unlink()
                    return record
                except Exception as exc:
                    return {
                        "sku_id": item.sku_id,
                        "status": "failed",
                        "cost_usd": round(costs.total_cost_usd, 6),
                        "error": f"{type(exc).__name__}: {exc}",
                        "output_dir": str(sku_dir),
                    }
                finally:
                    del active[sku_dir]
                    spent_usd = round(spent_usd + costs.total_cost_usd, 6)
                    if self.max_budget_usd is not None and spent_usd >= self.max_budget_usd:
                        budget_halted = True

        records = await asyncio.gather(*(_process_one(path, item) for path, item in destinations.items()))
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
            "total_cost_usd": round(spent_usd, 6),
            "max_budget_usd": self.max_budget_usd,
            "budget_halted": budget_halted,
            "records": records,
        }
        (self.output_root / "batch_manifest.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary
