from __future__ import annotations

from textual.app import App
from textual.screen import Screen
from textual.widgets import Static

from llm_management.tui import LlmScreen


class HomeScreen(Screen):
    def compose(self):
        yield Static("")

    def on_mount(self) -> None:
        self.app.push_screen(LlmScreen())


class ModelCtrlApp(App):
    TITLE = "model-ctrl"
    SUB_TITLE = "Standalone LLM Management"

    def __init__(self) -> None:
        super().__init__()
        from system.system import System

        self.system = System()

    def on_mount(self) -> None:
        self.push_screen(HomeScreen())


def run_tui() -> None:
    ModelCtrlApp().run()
