from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from dotenv import load_dotenv

from public_agent.tools.media_gateway import OpenLuxClient
from public_agent.sop.compiler import SOPCompiler

REPO = Path(__file__).resolve().parents[1]
load_dotenv(REPO / ".env")


async def _main() -> None:
    parser = argparse.ArgumentParser(
        description="Compile a human-authored Business SOP document (Markdown/Text) into a drop-in Multimodal SKILL.md."
    )
    parser.add_argument("--sop-file", required=True, help="Path to the human-written SOP markdown/text file.")
    parser.add_argument("--skill-name", default=None, help="Optional kebab-case skill name (e.g. sop-beauty-listing).")
    parser.add_argument(
        "--kind",
        default="category",
        choices=["category", "campaign", "style", "workflow"],
        help="Skill kind in Progressive-Disclosure Skill Router.",
    )
    parser.add_argument(
        "--skills-root",
        default="skills",
        help="Target skills directory where `<skill-name>/SKILL.md` will be written and validated.",
    )
    parser.add_argument("--version", default="1.0.0", help="Semantic version for the compiled SKILL.md.")
    parser.add_argument("--llm-model", default=None, help="Optional LLM model override (e.g. 'cfm').")
    args = parser.parse_args()

    sop_path = Path(args.sop_file).expanduser().resolve()
    if not sop_path.exists():
        raise FileNotFoundError(f"SOP file not found: {sop_path}")
    raw_sop = sop_path.read_text(encoding="utf-8")

    client = OpenLuxClient()
    compiler = SOPCompiler(client, llm_model=args.llm_model)
    result = await compiler.compile_and_write_skill(
        raw_sop_text=raw_sop,
        skills_root=args.skills_root,
        skill_name=args.skill_name,
        kind=args.kind,
        version=args.version,
    )

    print(
        json.dumps(
            {k: v for k, v in result.items() if k != "draft"},
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    asyncio.run(_main())
