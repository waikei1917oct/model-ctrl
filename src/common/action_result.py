from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass
class ActionResult:
    ok: bool
    message: str = ""
    data: Any = None
    error: str | None = None

    @classmethod
    def success(cls, message: str = "", data: Any = None) -> "ActionResult":
        return cls(ok=True, message=message, data=data)

    @classmethod
    def failure(cls, error: str, data: Any = None) -> "ActionResult":
        return cls(ok=False, error=error, data=data)
