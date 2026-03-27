from __future__ import annotations

from abc import ABC, abstractmethod


class LlmFramework(ABC):
    """Abstract base for a managed LLM serving framework."""

    name: str
    port: int
    is_installed: bool
    is_running: bool
    active_model: str | None
    models: list[dict]

    @abstractmethod
    def refresh(self) -> None:
        """Poll the real process and update in-memory state."""

    @abstractmethod
    def start(self, *args, **kwargs) -> None:
        """Start the framework server."""

    @abstractmethod
    def stop(self) -> None:
        """Stop the framework server."""

    @abstractmethod
    def list_models(self, *args, **kwargs):
        """Return available models on disk or in registry."""
