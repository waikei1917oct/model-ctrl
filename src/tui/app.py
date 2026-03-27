from __future__ import annotations

from textual.app import App

from tui.framework_screens import LlmScreen


class ModelCtrlApp(App):
    TITLE = "model-ctrl"
    SUB_TITLE = "Standalone LLM Management"
    DEFAULT_CSS = """
    Screen {
        background: #111111;
        color: #d7d7d7;
    }

    .panel {
        border: solid $primary;
        padding: 1 2;
        margin: 0 1;
        height: 1fr;
    }

    .panel-title {
        text-style: bold;
        color: $accent;
        padding: 0 1;
        height: 2;
        content-align: left middle;
    }

    .section-title {
        text-style: bold;
        color: $primary;
        padding: 0 1;
        height: 2;
        content-align: left middle;
    }

    .info-line-dim {
        padding: 0 2;
        height: 1;
        color: $text-muted;
    }

    .actions-bar {
        height: 3;
        align: center middle;
        padding: 0 1;
        dock: bottom;
        background: $surface-darken-1;
    }

    .actions-bar Button {
        margin: 0 1;
        min-width: 12;
    }

    .hidden {
        display: none;
    }

    #llm-layout {
        height: 1fr;
        width: 100%;
        padding: 1;
    }

    #llm-summary-grid {
        height: 1fr;
        width: 100%;
        margin-top: 1;
    }

    #llm-framework-column {
        width: 1fr;
        height: 1fr;
        margin-right: 1;
    }

    .llm-summary-panel {
        border: round #6f5846;
        background: #141414;
        color: #d7d7d7;
        padding: 1 2;
        margin-right: 1;
        height: 1fr;
        width: 1fr;
    }

    #llm-system-summary {
        width: 1fr;
    }

    #llm-command-help {
        width: 28;
        min-width: 24;
        height: 1fr;
        color: #d7d7d7;
        margin-right: 0;
    }

    #llm-command-input {
        width: 100%;
        border: round #ff9e64;
        background: #111111;
        color: #f2f2f2;
        margin-top: 1;
        margin-bottom: 1;
    }

    #llm-command-status {
        color: #8b8b8b;
        padding: 0 1;
    }

    #fw-screen-layout,
    #profile-layout,
    #svc-layout {
        height: 1fr;
        width: 100%;
        padding: 1;
    }

    #svc-shell-layout {
        height: 1fr;
        width: 100%;
    }

    #svc-info {
        width: 1fr;
        min-width: 0;
        height: 1fr;
        margin: 0 1 0 0;
    }

    #svc-command-card {
        width: 32;
        min-width: 28;
        height: 1fr;
        margin: 0 0 0 1;
        border: round #6f5846;
        background: #141414;
        padding: 0 1;
    }

    #svc-command-help {
        color: #d7d7d7;
        height: auto;
        margin: 0;
        padding: 0 1;
    }

    #svc-command-input {
        width: 100%;
        border: round #ff9e64;
        background: #111111;
        color: #f2f2f2;
        margin-top: 1;
    }

    #svc-command-suggestions {
        width: 100%;
        height: auto;
        max-height: 8;
        border: round #5a5a5a;
        background: #101010;
        color: #cfcfcf;
        padding: 0 1;
        margin-top: 0;
    }

    #svc-command-status {
        padding: 0 1;
        margin: 0;
        color: #8b8b8b;
    }

    #fw-shell-layout {
        height: 1fr;
        width: 100%;
    }

    #fw-main-column {
        width: 1fr;
        height: 1fr;
        min-width: 0;
    }

    #fw-command-card {
        width: 32;
        min-width: 28;
        height: 1fr;
        border: round #6f5846;
        background: #141414;
        padding: 0 1;
    }

    #models-table,
    #profiles-table {
        height: 1fr;
        width: 100%;
        margin: 0 1;
    }

    #fw-command-input,
    #profile-command-input,
    #profile-input,
    #fw-path-input {
        width: 100%;
        border: round #ff9e64;
        background: #111111;
        color: #f2f2f2;
        margin-top: 1;
    }

    #profile-command-help {
        color: #d7d7d7;
        height: auto;
        margin-top: 1;
        padding: 0 1;
        border: round #6f5846;
        background: #141414;
    }
    """

    def __init__(self) -> None:
        super().__init__()
        from model_ctrl import ModelCtrl

        model_ctrl = ModelCtrl()
        self.model_ctrl = model_ctrl
        self.system = type("SystemShim", (), {"llm": model_ctrl})()

    def on_mount(self) -> None:
        self.push_screen(LlmScreen())


def run_tui() -> None:
    ModelCtrlApp().run()
