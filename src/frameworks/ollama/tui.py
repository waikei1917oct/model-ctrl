from __future__ import annotations

from tui.framework_screens import FrameworkDetailScreen


class OllamaTui(FrameworkDetailScreen):
    def __init__(self) -> None:
        super().__init__("ollama")


__all__ = ["OllamaTui"]
