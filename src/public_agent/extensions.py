"""Explicit, in-process extension API for trusted downstream code."""
from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any, Callable, Dict, Optional, Protocol, Sequence, TYPE_CHECKING, TypeVar

if TYPE_CHECKING:
    from .judge.image_judge import AutoJudgeEngine
    from .judge.text_judge import TextAutoJudgeEngine
    from .judge.video_judge import VideoAutoJudgeEngine
    from .tools.registry import UnifiedToolRegistry


EXTENSION_API_VERSION = 1
_Target = TypeVar("_Target")


class JsonModelProvider(Protocol):
    """JSON-only client subset. Media and streaming require additional methods."""

    async def chat_json(self, *, model: str, **kwargs: Any) -> Dict[str, Any]:
        ...


@dataclass(frozen=True)
class AgentPlugin:
    """Register callbacks in declaration order. Specify the API version you tested."""

    name: str
    api_version: int
    tools: Optional[Callable[[UnifiedToolRegistry], None]] = None
    image_judge: Optional[Callable[[AutoJudgeEngine], None]] = None
    text_judge: Optional[Callable[[TextAutoJudgeEngine], None]] = None
    video_judge: Optional[Callable[[VideoAutoJudgeEngine], None]] = None


class PluginSet:
    """Validate the complete set before calling any registrar."""

    def __init__(self, plugins: Sequence[AgentPlugin]):
        self.plugins = tuple(plugins)
        seen = set()
        for plugin in self.plugins:
            if not isinstance(plugin, AgentPlugin):
                raise TypeError("Expected an AgentPlugin")
            if type(plugin.api_version) is not int or plugin.api_version != EXTENSION_API_VERSION:
                raise ValueError(f"Unsupported extension API for {plugin.name!r}")
            if not isinstance(plugin.name, str) or not plugin.name.strip() or plugin.name.strip() in seen:
                raise ValueError(f"Empty or duplicate plugin name: {plugin.name!r}")
            seen.add(plugin.name.strip())
            for name in ("tools", "image_judge", "text_judge", "video_judge"):
                hook = getattr(plugin, name)
                if hook is None:
                    continue
                methods = (hook, getattr(hook, "__call__", None))
                if not callable(hook) or any(
                    inspect.iscoroutinefunction(f) or inspect.isasyncgenfunction(f) for f in methods
                ):
                    raise TypeError(f"{plugin.name}.{name} must be a synchronous registrar")

    def compose(
        self, name: str, existing: Optional[Callable[[_Target], None]]
    ) -> Optional[Callable[[_Target], None]]:
        hooks = tuple(getattr(p, name) for p in self.plugins if getattr(p, name) is not None)
        if not hooks:
            return existing

        def register(target: _Target) -> None:
            if existing is not None:
                existing(target)
            for hook in hooks:
                result = hook(target)
                if inspect.isawaitable(result) or inspect.isasyncgen(result):
                    if inspect.iscoroutine(result):
                        result.close()
                    raise TypeError(f"{name} must be a synchronous registrar")

        return register
