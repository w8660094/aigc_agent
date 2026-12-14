"""Keep build metadata and the public Python namespace in sync."""
import sys
from pathlib import Path

import public_agent
from public_agent.batch_runner import AsyncBatchRunner


def test_public_package_identity():
    assert public_agent.__name__ == "public_agent"
    assert AsyncBatchRunner.__module__ == "public_agent.batch_runner"
    if sys.version_info >= (3, 11):
        import tomllib

        project = Path(__file__).resolve().parents[1] / "pyproject.toml"
        metadata = tomllib.loads(project.read_text(encoding="utf-8"))["project"]
        assert metadata["name"] == public_agent.__name__
        assert metadata["version"] == public_agent.__version__
