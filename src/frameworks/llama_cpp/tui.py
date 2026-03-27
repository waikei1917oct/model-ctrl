from __future__ import annotations

from tui.framework_screens import FrameworkDetailScreen, ModelInstanceScreen


class LlamaCppTui(FrameworkDetailScreen):
    def __init__(self) -> None:
        super().__init__("llama.cpp")


__all__ = ["LlamaCppTui", "ModelInstanceScreen"]
