from __future__ import annotations

from textual.app import ComposeResult
from textual.binding import Binding
from textual import events
from textual.containers import Horizontal, Vertical
from textual.screen import Screen
from textual.widgets import Footer, Header, Input, Static

from service import ModelCtrlService


class SystemScreen(Screen):
    COMMANDS = [
        "/install",
        "/uninstall",
        "/start",
        "/stop",
        "/restart",
        "/refresh",
        "/back",
        "/q",
        "/quit",
        "/exit",
    ]

    BINDINGS = [
        Binding("slash", "focus_command", "Command"),
        Binding("r", "refresh_status", "Refresh"),
        Binding("q", "pop_screen", "Back"),
    ]

    def __init__(self) -> None:
        super().__init__()
        self._svc = ModelCtrlService()
        self._suggestion_items: list[str] = []
        self._suggestion_index: int = 0

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)
        yield Footer()
        with Vertical(id="svc-layout"):
            with Horizontal(id="svc-shell-layout"):
                yield Static("", id="svc-info", classes="panel")
                with Vertical(id="svc-command-card", classes="panel"):
                    yield Static(
                        "/install\n/uninstall\n/start\n/stop\n/restart\n/refresh\n/back",
                        id="svc-command-help",
                    )
            yield Input(placeholder="/install", id="svc-command-input")
            yield Static("", id="svc-command-suggestions", classes="hidden")
            yield Static("", id="svc-command-status", classes="info-line-dim")

    def on_mount(self) -> None:
        self.query_one("#svc-info", Static).border_title = "System"
        self.query_one("#svc-command-card", Vertical).border_title = "Commands"
        self._refresh()
        self.query_one("#svc-command-input", Input).focus()

    def on_key(self, event: events.Key) -> None:
        focused = self.app.focused
        if not isinstance(focused, Input) or focused.id != "svc-command-input":
            return
        if event.key == "tab":
            event.prevent_default()
            event.stop()
            self._autocomplete_command(focused)
            return
        if event.key == "down":
            if self._move_suggestion_selection(1):
                event.prevent_default()
                event.stop()
            return
        if event.key == "up":
            if self._move_suggestion_selection(-1):
                event.prevent_default()
                event.stop()
            return

    def _refresh(self) -> None:
        info = self.query_one("#svc-info", Static)
        status = self._svc.status()
        api_port = self.app.system.llm.dir_repo.get_api_port()
        installed = status.get("installed", False)
        lines = [
            f"[bold]Service:[/bold] {self._svc.SERVICE_NAME}.service",
            f"[bold]Installed:[/bold] {'[green]YES[/green]' if installed else '[yellow]NO[/yellow]'}",
            f"[bold]Status:[/bold] {'[green]ACTIVE[/green]' if status.get('active') else '[red]INACTIVE[/red]'}",
            f"[bold]Boot:[/bold] {'[green]ENABLED[/green]' if status.get('enabled') else '[yellow]DISABLED[/yellow]'}",
            f"[bold]PID:[/bold] {status.get('pid') or 'N/A'}",
            f"[bold]Since:[/bold] {status.get('since') or 'N/A'}",
            f"[bold]API Port:[/bold] {api_port}",
            "",
            f"[bold]Service File:[/bold] {self._svc.SERVICE_PATH}",
            f"[bold]Exec:[/bold] {self._svc.EXEC_PATH}",
            "",
            "[bold]systemctl:[/bold]",
            f"systemctl status {self._svc.SERVICE_NAME}",
            f"systemctl enable {self._svc.SERVICE_NAME}",
            f"systemctl start {self._svc.SERVICE_NAME}",
        ]
        info.update("\n".join(lines))

    def _set_command_suggestions(self, items: list[str], *, selected_index: int = 0) -> None:
        self._suggestion_items = items
        self._suggestion_index = max(0, min(selected_index, len(items) - 1)) if items else 0
        suggestions = self.query_one("#svc-command-suggestions", Static)
        lines = []
        for index, item in enumerate(items):
            lines.append(f"[reverse]{item}[/reverse]" if index == self._suggestion_index else item)
        suggestions.update("\n".join(lines))
        suggestions.remove_class("hidden")

    def _clear_command_suggestions(self) -> None:
        self._suggestion_items = []
        self._suggestion_index = 0
        suggestions = self.query_one("#svc-command-suggestions", Static)
        suggestions.update("")
        suggestions.add_class("hidden")

    def _move_suggestion_selection(self, delta: int) -> bool:
        if not self._suggestion_items:
            return False
        self._suggestion_index = (self._suggestion_index + delta) % len(self._suggestion_items)
        self._set_command_suggestions(self._suggestion_items, selected_index=self._suggestion_index)
        self._apply_selected_suggestion_to_input()
        return True

    def _apply_selected_suggestion_to_input(self) -> None:
        if not self._suggestion_items:
            return
        inp = self.query_one("#svc-command-input", Input)
        inp.value = self._suggestion_items[self._suggestion_index]
        inp.cursor_position = len(inp.value)

    def _autocomplete_command(self, inp: Input) -> None:
        current = inp.value.strip().lower()
        status = self.query_one("#svc-command-status", Static)
        if not current:
            inp.value = "/"
            inp.cursor_position = len(inp.value)
            status.update("")
            self._clear_command_suggestions()
            return

        matches = [command for command in self.COMMANDS if command.startswith(current)]
        if not matches:
            self._clear_command_suggestions()
            status.update(f"No command match for: {current}")
            return
        if len(matches) == 1:
            inp.value = matches[0]
            inp.cursor_position = len(inp.value)
            self._clear_command_suggestions()
            status.update(matches[0])
            return

        prefix = self._common_prefix(matches)
        if prefix and prefix != current:
            inp.value = prefix
            inp.cursor_position = len(inp.value)
        self._set_command_suggestions(matches, selected_index=0)
        status.update("Tab to complete, Up/Down to choose")

    @staticmethod
    def _common_prefix(values: list[str]) -> str:
        prefix = values[0]
        for value in values[1:]:
            while not value.startswith(prefix) and prefix:
                prefix = prefix[:-1]
        return prefix

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id != "svc-command-input":
            return
        if self._suggestion_items:
            self._apply_selected_suggestion_to_input()
            self._clear_command_suggestions()
            event.input.focus()
            return
        command = event.value.strip().lower()
        event.input.value = ""
        status = self.query_one("#svc-command-status", Static)
        self._clear_command_suggestions()

        if command in {"/back", "/q", "/quit", "/exit"}:
            self.app.pop_screen()
            return
        if command == "/refresh":
            self._refresh()
            status.update("Refreshed")
            return
        if command == "/install":
            self._run_service_action("install", "Service installed and enabled", status)
            return
        if command == "/uninstall":
            self._run_service_action("uninstall", "Service uninstalled", status)
            return
        if command == "/start":
            self._run_service_action("start", "Service started", status)
            return
        if command == "/stop":
            self._run_service_action("stop", "Service stopped", status)
            return
        if command == "/restart":
            self._run_service_action("restart", "Service restarted", status)
            return
        if command:
            status.update(f"Unknown command: {command}")

    def _run_service_action(self, method_name: str, success_message: str, status_widget: Static) -> None:
        try:
            getattr(self._svc, method_name)()
            self._refresh()
            status_widget.update(success_message)
            self.notify(success_message, severity="information")
        except Exception as exc:
            status_widget.update(f"Error: {exc}")
            self.notify(f"Error: {exc}", severity="error")

    def action_focus_command(self) -> None:
        inp = self.query_one("#svc-command-input", Input)
        inp.focus()
        if not inp.value:
            inp.value = "/"

    def action_refresh_status(self) -> None:
        self._refresh()
        self.query_one("#svc-command-status", Static).update("Refreshed")

    def action_pop_screen(self) -> None:
        self.app.pop_screen()
