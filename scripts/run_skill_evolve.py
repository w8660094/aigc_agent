#!/usr/bin/env python3
"""CLI for L4 Offline Skill Self-Evolver: scan recurring signals -> generate SKILL.md Diff -> approve/reject."""
from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from public_agent.sop.skill_engine import SkillRegistry
from public_agent.sop.skill_evolver import SkillSelfEvolver


REPO_ROOT = Path(__file__).resolve().parents[1]


async def main() -> None:
    parser = argparse.ArgumentParser(description="L4 Offline Skill Self-Evolver CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_scan = sub.add_parser("scan")
    p_scan.add_argument("--min-samples", type=int, default=3)
    sub.add_parser("list")
    p_app = sub.add_parser("approve")
    p_app.add_argument("proposal_id")
    p_rej = sub.add_parser("reject")
    p_rej.add_argument("proposal_id")
    args = parser.parse_args()

    evolver = SkillSelfEvolver(REPO_ROOT / "data/memory.db", SkillRegistry(REPO_ROOT / "skills"))
    await evolver.init_schema()

    if args.cmd == "scan":
        props = await evolver.scan_and_propose(min_samples=args.min_samples)
        print(json.dumps([p.model_dump() for p in props], ensure_ascii=False, indent=2))
    elif args.cmd == "list":
        props = await evolver.list_proposals()
        print(json.dumps([p.model_dump() for p in props], ensure_ascii=False, indent=2))
    elif args.cmd == "approve":
        prop = await evolver.approve_proposal(args.proposal_id)
        print(f"Approved & published {prop.skill_name} -> v{prop.new_version}")
    elif args.cmd == "reject":
        prop = await evolver.reject_proposal(args.proposal_id)
        print(f"Rejected {prop.proposal_id}")


if __name__ == "__main__":
    asyncio.run(main())
