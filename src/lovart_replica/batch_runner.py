from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from .runtime import DesignAgentRuntime
from .schemas import TypographyMode, utc_now_iso


@dataclass
class BatchSKUItem:
    sku_id: str
    product_json_path: Path
    main_image_path: Optional[Path] = None


def discover_product_packs(packs_root: str | Path) -> List[BatchSKUItem]:
    """Scan a directory tree for korea-ecommerce-product-pack-v1 folders containing product.json."""
    root = Path(packs_root).expanduser().resolve()
    items: List[BatchSKUItem] = []
    for pj in sorted(root.rglob("product.json")):
        sku_id = pj.parent.name
        items.append(BatchSKUItem(sku_id=sku_id, product_json_path=pj))
    return items


class AsyncBatchRunner:
    """Native Async Multi-SKU Batch Orchestrator (checkpoint-resumable + DLQ routing).

    Designed for high-throughput headless catalog enrichment (pre-Temporal / drop-in Temporal activity).
    """

    def __init__(
        self,
        runtime: DesignAgentRuntime,
        output_root: str | Path,
        max_concurrency: int = 3,
    ) -> None:
        self.runtime = runtime
        self.output_root = Path(output_root).expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.max_concurrency = max(1, max_concurrency)

    def _is_already_passed(self, sku_out_dir: Path) -> bool:
        ai_fields_file = sku_out_dir / "ai_fields.json"
        if not ai_fields_file.exists():
            return False
        try:
            data = json.loads(ai_fields_file.read_text(encoding="utf-8"))
            return data.get("needs_human_review") is False
        except Exception:
            return False

    async def run_batch(
        self,
        items: List[BatchSKUItem],
        typography_mode: TypographyMode = TypographyMode.TRACK_A_VECTOR,
        generate_images: bool = True,
        generate_video: bool = False,
        force: bool = False,
    ) -> Dict[str, Any]:
        sem = asyncio.Semaphore(self.max_concurrency)
        started_at = utc_now_iso()

        async def _process_one(item: BatchSKUItem) -> Dict[str, Any]:
            sku_dir = self.output_root / item.sku_id
            if not force and self._is_already_passed(sku_dir):
                return {
                    "sku_id": item.sku_id,
                    "status": "skipped_passed",
                    "output_dir": str(sku_dir),
                }
            async with sem:
                try:
                    res = await self.runtime.run_product_enrichment(
                        product_json_path=item.product_json_path,
                        main_image_path=item.main_image_path,
                        output_dir=sku_dir,
                        typography_mode=typography_mode,
                        generate_images=generate_images,
                        generate_video=generate_video,
                    )
                    ai_data = json.loads((sku_dir / "ai_fields.json").read_text(encoding="utf-8"))
                    dlq = bool(ai_data.get("needs_human_review", False))
                    return {
                        "sku_id": item.sku_id,
                        "product_key": res.product_key,
                        "status": "dlq_needs_review" if dlq else "passed",
                        "output_dir": str(sku_dir),
                        "images": len(res.generated_images),
                        "videos": len(res.generated_videos),
                        "min_qc_score": min((v.score for v in res.critic_verdicts), default=0.0),
                    }
                except Exception as exc:
                    return {
                        "sku_id": item.sku_id,
                        "status": "failed",
                        "error": f"{type(exc).__name__}: {exc}",
                        "output_dir": str(sku_dir),
                    }

        records = list(await asyncio.gather(*[_process_one(it) for it in items]))
        summary = {
            "started_at": started_at,
            "finished_at": utc_now_iso(),
            "total": len(records),
            "passed": sum(1 for r in records if r["status"] == "passed"),
            "skipped_passed": sum(1 for r in records if r["status"] == "skipped_passed"),
            "dlq_needs_review": sum(1 for r in records if r["status"] == "dlq_needs_review"),
            "failed": sum(1 for r in records if r["status"] == "failed"),
            "records": records,
        }
        (self.output_root / "batch_manifest.json").write_text(
            json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return summary
