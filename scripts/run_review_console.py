#!/usr/bin/env python3
"""Launch the Lightweight SKU Review & L4 Skill Self-Evolution Console (No Canvas)."""
from __future__ import annotations

import argparse
from pathlib import Path

import uvicorn

from lovart_replica.review_console import create_review_app


REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Lovart Replica Review Console")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8787)
    args = parser.parse_args()

    app = create_review_app(
        outputs_roots=[REPO_ROOT / "data/outputs", REPO_ROOT / "data/batch_outputs"],
        db_path=REPO_ROOT / "data/memory.db",
        skills_root=REPO_ROOT / "skills",
    )
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
