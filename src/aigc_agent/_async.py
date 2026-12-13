"""Coordination for concurrent work sharing a single run's cost accumulator."""
import asyncio
from typing import Any, Awaitable, List


async def gather_settled(*operations: Awaitable[Any]) -> List[Any]:
    """Finish in-flight siblings before propagating failure and finalizing costs."""
    results = await asyncio.gather(*operations, return_exceptions=True)
    for result in results:
        if isinstance(result, BaseException):
            raise result
    return results
