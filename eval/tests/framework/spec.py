"""
spec.py - Minimal, declarative data structures for defining multi-step agent evaluation tests.
"""

from dataclasses import dataclass, field
from typing import Any

from eval.config import DEFAULT_STEP_POINT

__all__ = ["Step", "Test"]


@dataclass
class Step:
    """A single sequential step in an agent evaluation test."""
    prompt: str
    checks: list[Any] = field(default_factory=list)
    name: str = ""
    point: int | float = DEFAULT_STEP_POINT
    hint: str | None = None
    assets_dir: str | None = None
    timeout_seconds: int | None = None
    verification_assets: dict[str, str] = field(default_factory=dict)


@dataclass
class Test:
    """A multi-step evaluation test specification."""
    name: str
    steps: list[Step] = field(default_factory=list)
    setup: list[str] = field(default_factory=list)
    isolate_steps: bool = False
    template: str | None = None
    assets_path: str | None = None
    mcp_servers: dict[str, Any] | None = None


