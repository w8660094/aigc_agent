#!/usr/bin/env python3
"""Launch the Lightweight SKU Review & L4 Skill Self-Evolution Console (No Canvas)."""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import uvicorn
from dotenv import load_dotenv

from public_agent.harness.genome import HarnessArchive
from public_agent.judge.l1_operators import register_default_l1_text_operators, register_default_l1_visual_operators
from public_agent.kb.store import KnowledgeBaseRegistry
from public_agent.memory.session import ThreadSessionStore
from public_agent.memory.store import LongTermMemoryStore
from public_agent.orchestrator import DAGReActOrchestrator, ThreadOrchestrator
from public_agent.review_console import create_review_app
from public_agent.sop.skill_engine import SkillRegistry
from public_agent.tools.media_gateway import OpenLuxClient


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    load_dotenv(REPO_ROOT / ".env")
    parser = argparse.ArgumentParser(description="Run public_agent Review Console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    parser.add_argument("--planner-model", default=None, help="Optional Planner/Router model override (e.g. 'cfm')")
    parser.add_argument("--text-model", default=None, help="Optional Text generation model override (e.g. 'cfm')")
    parser.add_argument("--use-openai-tool-calling", action="store_true", default=None)
    args = parser.parse_args()

    db_path = REPO_ROOT / "data/memory.db"
    skills_root = REPO_ROOT / "skills"
    threads_root = REPO_ROOT / "data/threads"
    harness_root = REPO_ROOT / "data/harness_archive"

    thread_orch = None
    if (
        os.environ.get("OPENLUX_API_KEY")
        or os.environ.get("OPENAI_API_KEY")
        or os.environ.get("CFM_BASE_URL")
    ):
        kb_root = REPO_ROOT / "knowledge_base"
        kb = KnowledgeBaseRegistry(kb_root) if kb_root.exists() else None
        orch = DAGReActOrchestrator(
            client=OpenLuxClient(),
            skill_registry=SkillRegistry(skills_root),
            memory_store=LongTermMemoryStore(db_path),
            planner_model=args.planner_model,
            text_model=args.text_model,
            harness_archive=HarnessArchive(harness_root),
            kb_registry=kb,
            use_openai_tool_calling=args.use_openai_tool_calling,
        )
        register_default_l1_visual_operators(orch.auto_judge)
        register_default_l1_text_operators(orch.text_auto_judge)
        thread_orch = ThreadOrchestrator(
            orchestrator=orch,
            session_store=ThreadSessionStore(threads_root),
        )

    app = create_review_app(
        outputs_roots=[REPO_ROOT / "data/outputs", REPO_ROOT / "data/batch_outputs"],
        db_path=db_path,
        skills_root=skills_root,
        threads_root=threads_root,
        thread_orchestrator=thread_orch,
        harness_archive_root=harness_root,
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
