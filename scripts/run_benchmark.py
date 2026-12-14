"""Compare matching product probes in existing output folders or via explicit live generation."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from public_agent.harness.benchmark import Variant, compare_variants
from public_agent.harness.dataset import load_dataset
from public_agent.harness.genome import HarnessGenome
from public_agent.tools.media_gateway import OpenLuxClient


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True, help="YAML or JSON benchmark manifest")
    parser.add_argument("--split", choices=("dev", "regression", "holdout"), default="regression")
    parser.add_argument("--allow-holdout", action="store_true", help="Enable a final, aggregate-only holdout run")
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, required=True, help="New directory for the report")
    parser.add_argument("--live", action="store_true", help="Explicitly use paid image generation and judge services")
    parser.add_argument("--max-budget-usd", type=float, help="Shared admission threshold for both arms (estimate)")
    parser.add_argument("--judge-model", help="Fixed OCR and visual judge model for live runs")
    for side in ("baseline", "candidate"):
        parser.add_argument(f"--{side}-dir", type=Path, help="Existing offline image directory")
        parser.add_argument(f"--{side}-model", help="Image model for live runs")
        parser.add_argument(f"--{side}-genome", type=Path, help="Optional HarnessGenome JSON for live runs")
    args = parser.parse_args()
    try:
        dataset = load_dataset(args.dataset)
        dataset.select(args.split, allow_holdout=args.allow_holdout)
        settings = {"split": args.split, "allow_holdout": args.allow_holdout, "repeats": args.repeats}
        if args.live:
            if args.baseline_dir or args.candidate_dir:
                parser.error("Use image directories only in offline mode")
            if not all((args.baseline_model, args.candidate_model, args.judge_model, args.max_budget_usd)):
                parser.error("--live requires both image models, --judge-model and --max-budget-usd")

            def variant(model, genome_path):
                if genome_path is None:
                    return Variant(model)
                return Variant(model, HarnessGenome.model_validate_json(genome_path.read_bytes()))

            baseline = variant(args.baseline_model, args.baseline_genome)
            candidate = variant(args.candidate_model, args.candidate_genome)
            load_dotenv(Path(__file__).resolve().parents[1] / ".env")
            settings.update(client=OpenLuxClient(), judge_model=args.judge_model, max_budget_usd=args.max_budget_usd)
        else:
            if any(v is not None for v in (args.baseline_model, args.candidate_model, args.baseline_genome,
                                            args.candidate_genome, args.judge_model, args.max_budget_usd)):
                parser.error("Model options require --live")
            baseline, candidate = args.baseline_dir, args.candidate_dir
            if not baseline or not candidate:
                parser.error("Offline mode requires --baseline-dir and --candidate-dir")
        report = asyncio.run(compare_variants(dataset, baseline, candidate, args.output_dir, **settings))
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: report[key] for key in ("mode", "split", "complete", "overall")}, indent=2))
    return 0 if report["complete"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
