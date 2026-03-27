from __future__ import annotations

import json

from llm_management.llm_management import LlmManagement


class System:
    """Minimal standalone system wrapper for model-ctrl."""

    def __init__(self) -> None:
        self.llm = LlmManagement()

    def print_status(self) -> None:
        self.llm.refresh_all()
        lc = self.llm.llama_cpp
        ol = self.llm.ollama
        out = {
            "llm": [
                {
                    "name": "llama.cpp",
                    "running": lc.is_running,
                    "installed": lc.is_installed,
                    "port": lc.port,
                    "active_model": lc.active_model,
                },
                {
                    "name": "ollama",
                    "running": ol.is_running,
                    "installed": ol.is_installed,
                    "port": ol.port,
                    "active_model": None,
                },
            ]
        }
        print(json.dumps(out, indent=2))
